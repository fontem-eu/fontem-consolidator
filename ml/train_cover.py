"""Train a register <-> TED cover model from hand-labelled cases
(``ml/cover_labelling_brief.md``, France: ``ml/cover_labelling_brief_fr.md``).

usage:
  python -m ml.train_cover <model.json> <golden.json> <report.json> \
      --pairs pairs.jsonl.gz --cases r1/cases.jsonl [r2/cases.jsonl ...] \
      --labels r1/labels_*.jsonl [r2/labels_*.jsonl ...] \
      [--register decp-fr --base base_by_buyer.tsv.gz] [--also labelled_pairs.jsonl.gz ...] \
      [--population contested=26951 confident=104698 ... --threshold 0.9]

``--base`` (ml.build_cover_pairs) is needed where the lots of one TED
procedure may be several register procedures (``Register.splits``): the rule
then asks whether two of them are lots of one award.
``--also`` adds labelled pairs of another register ({"x": [...], "y": 0|1}
per line; features it was built without count as unknown) to every training fold; they are never scored,
so the metrics and thresholds stay the register's own.
``--population`` gives the size of each stratum a round was drawn from at
random (ml.cover_select prints them), and the report then says what each
threshold asserts over the whole population and how much of it is right, every
*likely* "different" counted as an error. ``--threshold`` is the one chosen
from that table, in place of the single highest scoring negative: on hard
cases that one is a labelling slip as often as a real lookalike, and it alone
would decide how many true pairs are found.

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
from src.consolidator.cover.decide import choose, lots_of_one_award
from src.consolidator.cover.procedures import BaseContract, BaseProcedure
from src.consolidator.cover.registers import BASE_PT, REGISTERS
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


def sibling_test(base_path: str | None, rows: list[dict]):
    """Whether two register procedures may both be lots of one TED procedure
    (the run-time test, on the procedures of the labelled pairs); None for a
    register whose procedures never are."""
    if base_path is None:
        return None
    need = {(r["buyer"], r["proc"]) for r in rows}
    procs: dict[str, BaseProcedure] = {}
    with gzip.open(base_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            buyer, js = line.split("\t", 1)
            row = json.loads(js)
            proc = row.get("source_procedure_id") or row["contract_key"]
            if (buyer, proc) in need:
                procs.setdefault(proc, BaseProcedure(proc, buyer)).contracts.append(
                    BaseContract.of(row))
    return lambda a, b: a in procs and b in procs and lots_of_one_award(procs[a], procs[b])


def fit(rows: list[dict], also: list[dict] | None = None) -> HistGradientBoostingClassifier:
    rows = [*rows, *(also or [])]
    x = np.array([r["x"] for r in rows])
    # A feature the register never has (DECP states no base price) cannot be
    # binned; as a constant it is never split on, so what it holds at run
    # time does not matter.
    x[:, np.isnan(x).all(axis=0)] = 0.0
    return HistGradientBoostingClassifier(**PARAMS).fit(x, np.array([r["y"] for r in rows]))


def out_of_fold(rows: list[dict], also: list[dict] | None = None) -> np.ndarray:
    scores = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        clf = fit([r for r in rows if r["fold"] != f], also)
        scores[held] = clf.predict_proba(np.array([rows[i]["x"] for i in held]))[:, 1]
    return scores


def thresholds(rows: list[dict], s: np.ndarray, together=None) -> dict:
    """``candidate``: above all but 0.1% of certain negatives' pair scores.
    ``auto``: above every certain negative the shipped rule could assert --
    one with no other pair of its case above ``candidate``. A negative that
    ties with its case's true pair (a buyer's identical annual contracts) is
    proposed by the rule, never asserted, so it does not set the bar -- unless
    ``together`` would let the two stand side by side; ``auto_raw`` (the bar
    without the rule) is reported alongside."""
    neg_idx = [i for i, r in enumerate(rows) if r["y"] == 0 and r["certain"]]
    neg = np.sort(s[neg_idx])[::-1]
    candidate = float(neg[int(len(neg) * CANDIDATE_FPR)])
    by_case: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_case.setdefault(r["case"], []).append(i)
    alone = [s[i] for i in neg_idx
             if all(together is not None and together(rows[i]["proc"], rows[j]["proc"])
                    for j in by_case[rows[i]["case"]] if j != i and s[j] > candidate)]
    return {"auto": float(max(max(alone, default=0.0), candidate)), "candidate": candidate,
            "auto_raw": float(neg[0]), "negatives": int(len(neg))}


def population_precision(  # pylint: disable=too-many-locals
    rows: list[dict], s: np.ndarray, sizes: dict[str, float], bar: float, together=None,
) -> dict:
    """The rule at one threshold over the population the strata of ``sizes``
    were drawn from: how many pairs it asserts, how many of them are right
    (a *likely* "different" counts as wrong), and how many TED procedures it
    covers."""
    by_case: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["stratum"] in sizes:
            by_case.setdefault(r["case"], []).append(i)
    drawn = collections.Counter(rows[idx[0]]["stratum"] for idx in by_case.values())
    out = collections.Counter()
    for idx in by_case.values():
        stratum = rows[idx[0]]["stratum"]
        weight = sizes[stratum] / drawn[stratum]
        picked = choose([(rows[i]["proc"], rows[i]["ted"], float(s[i])) for i in idx],
                        bar, bar, together)
        hits = [i for i in idx
                if picked.get((rows[i]["proc"], rows[i]["ted"]), ("",))[0] == "assert"]
        out["pairs"] += weight * len(hits)
        out["right"] += weight * sum(rows[i]["y"] for i in hits)
        out["wrong_certain"] += weight * sum(
            1 for i in hits if not rows[i]["y"] and rows[i]["certain"])
        out["positives"] += weight * sum(rows[i]["y"] for i in idx)
        out["ted"] += weight
        out["ted_covered"] += weight * bool(hits)
    return {"threshold": bar, "pairs": round(out["pairs"]),
            "precision": round(out["right"] / max(1.0, out["pairs"]), 4),
            "precision_certain": round(
                out["right"] / max(1.0, out["right"] + out["wrong_certain"]), 4),
            "recall": round(out["right"] / max(1.0, out["positives"]), 4),
            "ted_procedures": round(out["ted"]), "ted_covered": round(out["ted_covered"])}


def metrics(  # pylint: disable=too-many-locals
    rows: list[dict], s: np.ndarray, th: dict, together=None,
) -> dict:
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
                        th["auto"], th["candidate"], together)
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


def rule_baseline(rows: list[dict], features: tuple[str, ...]) -> dict:
    """The rule a person would write: value to the euro and the winner's VAT."""
    f = {n: i for i, n in enumerate(features)}
    hit = [i for i, r in enumerate(rows) if r["x"][f["v_exact"]] == 1 and r["x"][f["w_vat"]] == 1]
    tp = sum(rows[i]["y"] for i in hit)
    pos = sum(r["y"] for r in rows)
    return {"found": round(tp / max(1, pos), 4), "true": tp, "false": len(hit) - tp}


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, report_out = sys.argv[1:4]
    rows, controls, counts = load(args_after("--pairs")[0], args_after("--cases"),
                                  args_after("--labels"))
    register = REGISTERS[(args_after("--register") or [BASE_PT.source])[0]]
    together = sibling_test((args_after("--base") or [None])[0], rows)
    if register.splits and together is None:
        raise SystemExit(f"{register.source} needs --base: its lots may be several procedures")
    width = len(register.features)
    also = [{"x": ([NAN if v is None else float(v) for v in r["x"]] + [NAN] * width)[:width],
             "y": r["y"]} for p in args_after("--also") for r in read_jsonl(p)]
    s = out_of_fold(rows, also)
    th = thresholds(rows, s, together)
    sizes = {k: float(v) for k, v in (a.split("=") for a in args_after("--population"))}
    population = [population_precision(rows, s, sizes, bar / 1000, together)
                  for bar in (500, 700, 800, 850, 900, 930, 950, 970, 980, 990)] if sizes else []
    if args_after("--threshold"):
        bar = float(args_after("--threshold")[0])
        th |= {"auto": bar, "candidate": bar}
    by_stratum = {}
    for stratum in sorted({r["stratum"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["stratum"] == stratum]
        sub = [rows[i] for i in idx]
        if len({r["y"] for r in sub}) == 2:
            by_stratum[stratum] = metrics(sub, s[idx], th, together)
    report = {"counts": dict(counts), "controls": control_accuracy(controls), "thresholds": th,
              "oof": metrics(rows, s, th, together), "rule_value_and_vat": rule_baseline(rows, register.features),
              "by_stratum": by_stratum, "population": population}
    clf = fit(rows, also)
    model = {
        "format": FORMAT, "name": "contract-cover" + ("-fr" if register.splits else ""),
        "version": "1", "features": list(register.features),
        "all_features": list(register.features),
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf),
        "thresholds": {"cover": {"auto": th["auto"], "candidate": th["candidate"]}},
        "domain": {"min_token_set": 0.0},
        "training": {"sklearn": sklearn.__version__, "params": PARAMS, "pairs": len(rows),
                     "also": len(also)},
        "metrics": {**report["oof"], "population": next(
            (p for p in population if p["threshold"] == th["auto"]), None)},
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
                                             "rule_value_and_vat", "population")}, indent=1))


if __name__ == "__main__":
    main()
