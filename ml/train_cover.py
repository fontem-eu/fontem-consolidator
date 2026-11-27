"""Train the BASE <-> TED cover model from hand-labelled cases (``ml/cover_labelling_brief.md``).

usage:
  python -m ml.train_cover <model.json> <golden.json> <report.json> \
      --pairs pairs.jsonl.gz --cases r1/cases.jsonl [r2/cases.jsonl ...] \
      --labels r1/labels_*.jsonl [r2/labels_*.jsonl ...]

A labelled case is one TED procedure shown with up to five BASE candidates;
every shown candidate becomes a pair: 1 if the labeller named it, 0
otherwise. *Unsure* cases are dropped; *likely* ones train but never set a
threshold. Controls (shown without identifiers, truth from the value to the
euro and the winner's VAT) measure the labellers and are not trained on.

Folds are by buyer: one buyer's procedures resemble each other (the same
annual contracts), and splitting them would leak. Thresholds come from the
out-of-fold scores of *certain* negatives: ``auto`` above every one of them
(FP0), ``candidate`` above all but 0.1% (FP0.1). The pairs' features are
the run-time ones: ``pairs.jsonl.gz`` is what ``cover.features.candidates``
produced for every buyer, so a labelled pair the candidate step no longer
yields is reported, not trained on.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ml.train import CANDIDATE_FPR, PARAMS, export_trees
from src.consolidator.cover.decide import choose
from src.consolidator.cover.features import FEATURES
from src.consolidator.ml.model import FORMAT

FOLDS = 5
NAN = float("nan")


def args_after(flag: str) -> list[str]:
    if flag not in sys.argv:
        return []
    out = []
    for a in sys.argv[sys.argv.index(flag) + 1:]:
        if a.startswith("--"):
            break
        out.append(a)
    return out


def read_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def fold_of(buyer: str) -> int:
    return int(hashlib.sha1(buyer.encode()).hexdigest(), 16) % FOLDS


def load(pairs_path: str, case_paths: list[str],  # pylint: disable=too-many-locals
         label_paths: list[str]):
    cases = {c["case"]: c for p in case_paths for c in read_jsonl(p)}
    verdicts = {}
    for p in label_paths:
        for v in read_jsonl(p):
            verdicts[v["case"]] = v
    want = {}
    counts = collections.Counter()
    controls = []
    for cid, case in cases.items():
        v = verdicts.get(cid)
        if v is None:
            counts["no verdict"] += 1
            continue
        if case.get("control"):
            controls.append((case, v))
            continue
        if v.get("same") is None or v.get("certainty") == "unsure":
            counts["unsure"] += 1
            continue
        counts[f"case {v['certainty']}"] += 1
        named = set(v["same"])
        counts["cases with a match"] += bool(named)
        for letter, proc in case["candidates"].items():
            want[(case["ted"], proc)] = {
                "y": int(letter in named), "certain": v["certainty"] == "certain",
                "case": cid, "stratum": case["stratum"], "buyer": case["buyer"]}
    rows = []
    for r in read_jsonl(pairs_path):
        meta = want.pop((r["ted"], r["proc"]), None)
        if meta is not None:
            x = [NAN if v is None else float(v) for v in r["x"]]
            rows.append({**meta, "x": x, "ted": r["ted"], "proc": r["proc"],
                         "fold": fold_of(meta["buyer"])})
    counts["labelled pairs not candidates now"] = len(want)
    counts["labelled positives not candidates now"] = sum(m["y"] for m in want.values())
    return rows, controls, counts


def control_accuracy(controls) -> dict:
    out = collections.Counter()
    for case, v in controls:
        if v.get("same") is None:
            out["unsure"] += 1
        elif sorted(v["same"]) == sorted(case["control"]):
            out["correct"] += 1
        else:
            out["wrong"] += 1
    return dict(out)


def fit(rows: list[dict]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**PARAMS).fit(
        np.array([r["x"] for r in rows]), np.array([r["y"] for r in rows]))


def out_of_fold(rows: list[dict]) -> np.ndarray:
    scores = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        clf = fit([r for r in rows if r["fold"] != f])
        scores[held] = clf.predict_proba(np.array([rows[i]["x"] for i in held]))[:, 1]
    return scores


def thresholds(rows: list[dict], s: np.ndarray) -> dict:
    """``candidate``: above all but 0.1% of certain negatives' pair scores.
    ``auto``: above every certain negative the shipped rule could assert --
    one with no other pair of its case above ``candidate``. A negative that
    ties with its case's true pair (a buyer's identical annual contracts) is
    proposed by the rule, never asserted, so it does not set the bar;
    ``auto_raw`` (the bar without the rule) is reported alongside."""
    neg_idx = [i for i, r in enumerate(rows) if r["y"] == 0 and r["certain"]]
    neg = np.sort(s[neg_idx])[::-1]
    candidate = float(neg[int(len(neg) * CANDIDATE_FPR)])
    by_case: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_case.setdefault(r["case"], []).append(i)
    alone = [s[i] for i in neg_idx
             if not any(j != i and s[j] > candidate for j in by_case[rows[i]["case"]])]
    return {"auto": float(max(max(alone, default=0.0), candidate)), "candidate": candidate,
            "auto_raw": float(neg[0]), "negatives": int(len(neg))}


def metrics(rows: list[dict], s: np.ndarray, th: dict) -> dict:  # pylint: disable=too-many-locals
    """The shipped rule (cover.decide.choose) on out-of-fold scores, per labelled case:
    asserted = "assert"; proposed = "assert" or "propose"."""
    y = np.array([r["y"] for r in rows])
    out = {"pairs": len(rows), "positives": int(y.sum()), "auc": float(roc_auc_score(y, s))}
    by_case: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_case.setdefault(r["case"], []).append(i)
    chosen: dict[int, str] = {}
    for idx in by_case.values():
        picked = choose([(rows[i]["proc"], rows[i]["ted"], float(s[i])) for i in idx],
                        th["auto"], th["candidate"])
        for i in idx:
            hit = picked.get((rows[i]["proc"], rows[i]["ted"]))
            if hit:
                chosen[i] = hit[0]
    for kind, actions in (("asserted", {"assert"}), ("proposed", {"assert", "propose"})):
        kept = [i for i, a in chosen.items() if a in actions]
        tp = sum(1 for i in kept if rows[i]["y"] == 1)
        out[kind] = {"found": round(tp / max(1, int(y.sum())), 4), "true": tp,
                     "false": len(kept) - tp,
                     "false_certain": sum(1 for i in kept
                                          if rows[i]["y"] == 0 and rows[i]["certain"])}
    return out


def rule_baseline(rows: list[dict]) -> dict:
    """The rule a person would write: value to the euro and the winner's VAT."""
    f = {n: i for i, n in enumerate(FEATURES)}
    hit = [i for i, r in enumerate(rows) if r["x"][f["v_exact"]] == 1 and r["x"][f["w_vat"]] == 1]
    tp = sum(rows[i]["y"] for i in hit)
    pos = sum(r["y"] for r in rows)
    return {"found": round(tp / max(1, pos), 4), "true": tp, "false": len(hit) - tp}


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, report_out = sys.argv[1:4]
    rows, controls, counts = load(args_after("--pairs")[0], args_after("--cases"),
                                  args_after("--labels"))
    s = out_of_fold(rows)
    th = thresholds(rows, s)
    by_stratum = {}
    for stratum in sorted({r["stratum"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["stratum"] == stratum]
        sub = [rows[i] for i in idx]
        if len({r["y"] for r in sub}) == 2:
            by_stratum[stratum] = metrics(sub, s[idx], th)
    report = {"counts": dict(counts), "controls": control_accuracy(controls), "thresholds": th,
              "oof": metrics(rows, s, th), "rule_value_and_vat": rule_baseline(rows),
              "by_stratum": by_stratum}
    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "contract-cover", "version": "1", "features": list(FEATURES),
        "all_features": list(FEATURES),
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf),
        "thresholds": {"cover": {"auto": th["auto"], "candidate": th["candidate"]}},
        "domain": {"min_token_set": 0.0},
        "training": {"sklearn": sklearn.__version__, "params": PARAMS, "pairs": len(rows)},
        "metrics": report["oof"],
    }
    with open(model_out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    sample = rows[::max(1, len(rows) // 300)][:300]
    golden = [{"x": [None if np.isnan(v) else v for v in r["x"]], "p": float(p)}
              for r, p in zip(sample, clf.predict_proba(np.array([r["x"] for r in sample]))[:, 1])]
    with open(golden_out, "w", encoding="utf-8") as fh:
        json.dump({"model": model_out.rsplit("/", 1)[-1], "rows": golden}, fh)
    with open(report_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: report[k] for k in ("counts", "controls", "thresholds", "oof",
                                             "rule_value_and_vat")}, indent=1))


if __name__ == "__main__":
    main()
