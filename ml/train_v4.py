"""Train, calibrate, select features for and evaluate company-match v4 (wide context).

usage: python -m ml.train_v4 OUT_MODEL.json GOLDEN.json REPORT.json \\
           --base BASE.jsonl.gz [...] --labels LABELLED.jsonl.gz --auto AUTO.jsonl.gz \\
           --synthetic SPLIT.jsonl.gz [--select] [--domain 80]
       python -m ml.train_v4 --recalibrate SHIPPED.json OUT.json --base ... --labels ...

Rows (every side a pooled SAME_AS cluster profile with the wide context):
- base: BASE Portugal pairs labelled by NIF;
- labels: country-balanced graph pairs labelled by hand (ml/build_label_set.py,
  the labellers' verdicts merged by ml/merge_labels.py); "unsure" is dropped;
  controls carry their identifier truth, which also measures the labeller;
- auto (not in the v4 release, see ml/README.md): graph pairs labelled by
  identifiers (conflicting VAT / LEI, or joined by an identifier rule);
- synthetic: one supplier's contracts split in two, a name varied (training
  only; not in the v4 release -- such pairs teach "shared contracts -> same",
  which a joint bid and its member also satisfy).

Countries are weighted in training (weights(): total weight ~ rows**ALPHA)
and reported one by one. Thresholds per regime from out-of-fold scores of RELIABLE negatives
only -- NIF labels and the labeller's "certain" verdicts -- so a "likely" label
can train the model but never set a threshold. Negatives labelled by an
identifier conflict train too, but neither set thresholds nor count as false
assertions: the rule vetoes an identifier conflict before it scores, so they
are not pairs production ever scores. --select drops
features whose permutation importance on held-out folds is not above zero and
retrains.
"""
# A training driver: one linear pipeline; the locals are its stages, the report lines wide.
# pylint: disable=too-many-locals,too-many-branches,line-too-long

import collections
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from ml import nif_holders
from ml.build_label_set import ID_METHODS
from ml.train import CANDIDATE_FPR, PARAMS, export_trees, sha256, thresholds
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import (FEATURES, FEATURES_V2, FEATURES_V4, in_domain_v2,
                                          pair_features, pair_features_v4)
from src.consolidator.ml.model import FORMAT
from src.consolidator.ml.profile import Profile
from src.consolidator.rules.company.ml_match import two_companies_by_name

FOLDS = 5
#: One mislabelled pair set the automatic line for every country (ml/README.md).
CORRECTIONS = Path(__file__).with_name("label_corrections.json")
TRAIN_ONLY = {"synthetic"}
# A search can return one generic record ("B&V", "UAB") against dozens of
# others; past this many labelled pairs a record would outweigh its country.
MAX_PER_RECORD = 5
# Every labelled pair is also scored with BOTH sides' contracts hidden: two
# register records (GLEIF, a register-only node) have none, and without these
# copies no positive in the data looks like that (ml/README.md, v4).
MASK_BOTH = "--no-mask-both" not in sys.argv
# Country weighting (see weights()). Measured out of fold on the hand labels
# (ml/README.md, v4): 0 cost Portugal a quarter of its recall, 1 took a third
# of everyone else's; 0.45 kept both on the final data.
ALPHA = 0.45


def args_after(flag: str) -> list[str]:
    if flag not in sys.argv:
        return []
    i, out = sys.argv.index(flag) + 1, []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        out.append(sys.argv[i])
        i += 1
    return out


def read_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def corrections() -> set[frozenset[str]]:
    """Pairs of NIFs labelled two companies that are one (label_corrections.json)."""
    with open(CORRECTIONS, encoding="utf-8") as fh:
        return {frozenset(p["numbers"]) for p in json.load(fh)["pairs"]}


def component_folds(raw: list[dict]) -> list[int]:
    """A fold per pair such that no company is in two: pairs that share a
    record, directly or through others, go together. Folds by side A alone
    leave 55% of Portugal's B sides in another fold too, which trees over
    numbers do not notice and a network that reads names can memorise."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in raw:
        ids = [f"{r['country']}:{i}" for side in (r["a"], r["b"])
               for i in (side.get("ref") or side["name"], *side.get("member_ids", ()))]
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    roots = [find(f"{r['country']}:{r['a'].get('ref') or r['a']['name']}") for r in raw]
    folds, size = {}, [0] * FOLDS
    for root, n in sorted(collections.Counter(roots).items(), key=lambda kv: (-kv[1], kv[0])):
        folds[root] = size.index(min(size))  # the largest first, each to the emptiest fold
        size[folds[root]] += n
    return [folds[root] for root in roots]


def _held(a: Profile, b: Profile) -> bool:
    sides = [{"name": p.name, "country": p.country} for p in (a, b)]
    return two_companies_by_name(*sides) is not None


def _row(info: dict, a: Profile, b: Profile, describe, **how) -> dict:
    text = {"text": describe(a, b)} if describe else {}
    return {**info, "x": pair_features_v4(a, b), "x1": pair_features(a, b), **text, **how}


def load(min_token_set: float, rng: random.Random, *, describe=None,
         by_component: bool = False) -> tuple[list[dict], dict]:
    """Feature rows from every source; returns (rows, counts). `describe`
    adds what it returns for the two profiles as each row's "text";
    `by_component` folds the pairs by connected records (component_folds)."""
    raw, counts = [], collections.Counter()
    one_firm = corrections()
    holders = nif_holders.read(args_after("--holders")[0]) if "--holders" in sys.argv else None
    for path in args_after("--base"):
        for r in read_jsonl(path):
            if r.get("pooling") == "single":
                continue  # the pooled file's single-node pairs repeat the base file's
            if r["label"] == 0 and frozenset((str(r["a"].get("ref")), str(r["b"].get("ref")))) in one_firm:
                counts["label_corrected"] += 1
                r = {**r, "label": 1, "corrected": True}
            elif holders is not None and r["label"] == 0 and not nif_holders.two_firms(
                    r["a"], r["b"], holders):
                counts["not_shown_to_be_two_firms"] += 1
                continue
            raw.append({**r, "country": "PRT", "reliable": True})
    per_record: collections.Counter = collections.Counter()
    for path in args_after("--labels"):  # ml/merge_labels.py: pairs with their final verdict
        for r in sorted(read_jsonl(path), key=lambda r: r["id"]):
            verdict = r.get("verdict") or {}
            if verdict.get("label") not in ("same", "different"):
                counts["label_unsure_or_none"] += 1
                continue
            if r.get("control") == "same" and r.get("method") not in ID_METHODS:
                # A successor LEI is a merger or takeover: two legal entities.
                counts["control_not_one_entity"] += 1
                continue
            sides = [(r["country"], r[k].get("ref")) for k in ("a", "b")]
            if not r.get("control") and any(per_record[s] >= MAX_PER_RECORD for s in sides):
                counts["label_capped_per_record"] += 1
                continue
            per_record.update(sides)
            if r.get("control"):  # identifier truth trains; the verdict is only measured
                raw.append({**r, "label": int(r["control"] == "same"), "basis": "control",
                            "source": "labelled", "reliable": True,
                            "vetoed": r["control"] == "different"})
                continue
            raw.append({**r, "label": int(verdict["label"] == "same"), "basis": "hand",
                        "source": "labelled", "reliable": verdict.get("confidence") == "certain"})
    for path in args_after("--auto"):
        for r in read_jsonl(path):
            raw.append({**r, "label": int(r["truth"] == "same"), "basis": "identifier",
                        "source": "graph", "reliable": True, "vetoed": r["truth"] == "different"})
    for path in args_after("--synthetic"):
        for r in read_jsonl(path):
            raw.append({**r, "reliable": True})
    rows = []
    folds = component_folds(raw) if by_component else [None] * len(raw)
    for r, component in zip(raw, folds):
        a, b = Profile.from_json(r["a"]), Profile.from_json(r["b"])
        if not in_domain_v2(a, b, min_token_set, closest=False):
            counts[("outside_domain", r["label"])] += 1
            continue
        base = {"y": r["label"], "country": r.get("country") or a.country or "?",
                "source": r.get("source", "?"), "basis": r.get("basis", "?"), "id": r["id"],
                "reliable": r["reliable"], "vetoed": r.get("vetoed", False),
                "corrected": r.get("corrected", False), "held": _held(a, b),
                "round": r.get("round"), "pool": r.get("pool"), "band": r.get("band"),
                "fold": component if by_component else int(hashlib.sha1(
                    str(r["a"].get("ref", r["id"])).encode()).hexdigest(), 16) % FOLDS}

        both = a.has_context and b.has_context
        rows.append(_row(base, a, b, describe, masked=False, regime="context" if both else "name_only"))
        if both:
            a2, b2 = (a.without_context(), b) if rng.random() < 0.5 else (a, b.without_context())
            rows.append(_row(base, a2, b2, describe, masked=True, regime="name_only"))
        if MASK_BOTH and (a.has_context or b.has_context):
            # Two register records (GLEIF, a register-only node) carry no
            # contracts at all; without this copy no positive ever looks like that.
            a3, b3 = a.without_context(), b.without_context()
            rows.append(_row(base, a3, b3, describe, masked=True, regime="name_only"))
        counts[(base["country"], base["basis"], r["label"])] += 1
    return rows, counts


def weights(rows: list[dict]) -> np.ndarray:
    """A country's total weight grows as its row count to the power ALPHA:
    0 would weigh every country the same (Portugal's 45,000 BASE pairs as one
    country's hundred labels), 1 every row the same (Portugal decides
    everything). Within a country every row weighs the same."""
    per = collections.Counter(r["country"] for r in rows)
    w = np.array([per[r["country"]] ** ALPHA / per[r["country"]] for r in rows])
    return w * len(rows) / w.sum()


def fit(rows: list[dict], cols: list[int]) -> HistGradientBoostingClassifier:
    x = np.array([[r["x"][c] for c in cols] for r in rows])
    return HistGradientBoostingClassifier(**PARAMS).fit(
        x, np.array([r["y"] for r in rows]), sample_weight=weights(rows))


def out_of_fold(rows: list[dict], cols: list[int]) -> np.ndarray:
    s = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        clf = fit([r for r in rows if r["fold"] != f], cols)
        s[held] = clf.predict_proba(np.array([[rows[i]["x"][c] for c in cols] for i in held]))[:, 1]
    return s


def calibrate(rows: list[dict], s: np.ndarray) -> dict:
    """Per regime: `candidate` above all but 0.1% of reliable negatives,
    `auto` above every one the rule could assert. A pair whose names say two
    companies (ml_match.two_companies_by_name: "X GmbH" / "X GmbH & Co. KG")
    is only ever proposed, so it does not set the automatic line."""
    th = {}
    for regime in ("context", "name_only"):
        neg = [(v, r["held"]) for r, v in zip(rows, s) if r["regime"] == regime and r["y"] == 0
               and r["reliable"] and not r["vetoed"]]
        th[regime] = {**thresholds(np.array([v for v, _ in neg])),
                      "auto": float(max(v for v, held in neg if not held))}
    return th


def recalibrate(model_path: str, out_path: str) -> None:
    """New thresholds for a shipped model, its trees unchanged: out-of-fold
    scores from the labels it was trained on, the lines drawn with the
    corrected ones (label_corrections.json). What was validated on scores
    the shipped trees gave stays valid."""
    with open(model_path, encoding="utf-8") as fh:
        model = json.load(fh)
    rows, _ = load(model["domain"]["min_token_set"], random.Random(83))
    cols = [FEATURES_V4.index(f) for f in model["features"]]
    trained_on = [{**r, "y": 0} if r["corrected"] else r for r in rows]
    s = out_of_fold(trained_on, cols)
    before, model["thresholds"] = model["thresholds"], calibrate(rows, s)
    real = [i for i, r in enumerate(rows) if not r["masked"] and r["basis"] not in TRAIN_ONLY]
    model["metrics"] = {"auc": float(roc_auc_score([rows[i]["y"] for i in real], s[real])),
                        "per_country": by_country(rows, s, model["thresholds"], "v4")}
    model["training"]["recalibrated"] = {"label_corrections": sha256(str(CORRECTIONS)),
                                         "thresholds_before": before}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print(json.dumps({"before": before, "after": model["thresholds"]}, indent=1))


def by_country(rows: list[dict], s: np.ndarray, th: dict, model_name: str) -> dict:
    """Per country, real pairs only: found (above candidate), asserted (above auto),
    false assertions and proposals among reliable negatives."""
    out = {}
    for cc in sorted({r["country"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["country"] == cc and not r["masked"]
               and r["basis"] not in TRAIN_ONLY]
        pos = [i for i in idx if rows[i]["y"] == 1]
        neg = [i for i in idx if rows[i]["y"] == 0 and rows[i]["reliable"] and not rows[i]["vetoed"]]
        if not pos or not neg:
            continue
        auto = [s[i] > th[rows[i]["regime"]]["auto"] and not rows[i]["held"] for i in pos]
        cand = [s[i] > th[rows[i]["regime"]]["candidate"] for i in pos]
        out[cc] = {"model": model_name, "positives": len(pos), "negatives": len(neg),
                   "found": float(np.mean(cand)), "asserted": float(np.mean(auto)),
                   "false_assert": int(sum(s[i] > th[rows[i]["regime"]]["auto"]
                                       and not rows[i]["held"] for i in neg)),
                   "false_propose": int(sum(s[i] > th[rows[i]["regime"]]["candidate"] for i in neg))}
    return out


def shipped_scores(rows: list[dict], path: str, features: list[str]) -> np.ndarray:
    model = ml_model.load(path)
    if list(model.features) == FEATURES:
        return np.array([model.probability(r["x1"]) for r in rows]), model
    return np.array([model.probability(r["x"][:len(features)]) for r in rows]), model


def select(rows: list[dict], cols: list[int]) -> list[int]:
    """Columns whose permutation importance (country-weighted AUC) on held-out
    folds is above zero."""
    imp = np.zeros(len(cols))
    for f in (0, 1):
        train = [r for r in rows if r["fold"] != f]
        held = [r for r in rows if r["fold"] == f and not r["masked"]]
        clf = fit(train, cols)
        x = np.array([[r["x"][c] for c in cols] for r in held])
        # Country-weighted, as training is: Portugal's rows are most of every
        # fold, and an unweighted AUC would keep what helps Portugal.
        res = permutation_importance(clf, x, np.array([r["y"] for r in held]), scoring="roc_auc",
                                     n_repeats=3, random_state=0, sample_weight=weights(held))
        imp += res.importances_mean
    ranked = sorted(zip(imp, cols), reverse=True)
    print("permutation importance (AUC drop, 2 folds):")
    for v, c in ranked:
        print(f"   {FEATURES_V4[c]:22} {v / 2:+.4f}")
    return sorted(c for v, c in ranked if v > 0)


def main() -> None:
    if "--recalibrate" in sys.argv:
        recalibrate(*args_after("--recalibrate"))
        return
    model_out, golden_out, report_out = sys.argv[1:4]
    min_ts = float(args_after("--domain")[0]) if "--domain" in sys.argv else 80.0
    rng = random.Random(83)
    rows, counts = load(min_ts, rng)
    cols = list(range(len(FEATURES_V4)))
    if "--select" in sys.argv:
        cols = select(rows, cols)
    s = out_of_fold(rows, cols)
    th = calibrate(rows, s)
    report = {"counts": {str(k): v for k, v in counts.items()}, "thresholds": th,
              "features": [FEATURES_V4[c] for c in cols], "per_country": {}}
    real = [i for i, r in enumerate(rows) if not r["masked"] and r["basis"] not in TRAIN_ONLY]
    report["auc"] = float(roc_auc_score([rows[i]["y"] for i in real], s[real]))
    report["per_country"]["v4"] = by_country(rows, s, th, "v4")
    for name, path, feats in (("v1", ml_model.DEFAULT_PATH, FEATURES),
                              ("v2", ml_model.DEFAULT_PATH.with_name("company_match_v2.json"), FEATURES_V2)):
        sc, m = shipped_scores(rows, str(path), feats)
        report["per_country"][name] = by_country(rows, sc, {k: {"auto": v.auto, "candidate": v.candidate}
                                                            for k, v in m.thresholds.items()}, name)
    clf = fit(rows, cols)
    model = {
        "format": FORMAT, "name": "company-match", "version": "4",
        "features": [FEATURES_V4[c] for c in cols], "all_features": FEATURES_V4,
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf), "thresholds": th, "domain": {"min_token_set": min_ts},
        "training": {"datasets": [{"file": p.rsplit("/", 1)[-1], "sha256": sha256(p)}
                                  for flag in ("--base", "--labels", "--auto", "--synthetic")
                                  for p in args_after(flag)],
                     "rows": len(rows), "folds": FOLDS, "scikit_learn": sklearn.__version__,
                     "params": PARAMS, "candidate_fpr": CANDIDATE_FPR, "pooling": True,
                     "spelling": "own", "calibration": "joint", "country_weight_alpha": ALPHA,
                     "max_labels_per_record": MAX_PER_RECORD,
                     "label_corrections": sha256(str(CORRECTIONS))},
        "metrics": {"auc": report["auc"], "per_country": report["per_country"]["v4"]},
    }
    with open(model_out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    pick = rng.sample(range(len(rows)), min(300, len(rows)))
    final = clf.predict_proba(np.array([[rows[i]["x"][c] for c in cols] for i in pick]))[:, 1]
    with open(golden_out, "w", encoding="utf-8") as fh:
        json.dump({"model": "company_match_v4.json",
                   "rows": [{"x": [None if math.isnan(rows[i]["x"][c]) else rows[i]["x"][c] for c in cols],
                             "p": float(p)} for i, p in zip(pick, final)]}, fh)
    with open(report_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({"auc": report["auc"], "thresholds": th, "n_features": len(cols)}, indent=1))


if __name__ == "__main__":
    main()
