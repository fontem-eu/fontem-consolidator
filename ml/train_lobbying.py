"""Train the registrant model from hand-labelled cases (ml/lobbying_labelling_brief.md).

usage:
  python -m ml.train_lobbying <model.json> <golden.json> <report.json> \
      --pool pool.jsonl --cases r1/cases.jsonl [...] --labels r1/labels-*.jsonl [...] \
      [--strata r1/strata.json] [--datasets lobbying-pool-v1.jsonl.gz ...]

A case is one registrant shown with its shortlist (src/consolidator/lobbying/
features.py); every shown candidate becomes a pair: 1 if the labeller named it, 0
otherwise. *Unsure* cases are dropped; *likely* ones train but never loosen a
threshold. Folds are by registrant.

Thresholds come from the out-of-fold scores: ``candidate`` above all but 0.1% of the
*certain* negatives; ``auto`` the lowest score at which the lane's decision
(src/consolidator/lobbying/decide.py) asserts no link the labels call wrong, a
*likely* "different" counted as wrong (the owner's bar, 2026-12-25: 0.1% wrong at most).
The report says what the lane asserts on the labelled registrants at ``auto``, how
many of those are wrong, the upper 95% bound of the share wrong (rule of three when
none is), and, with ``--strata``, what that comes to over the population: the cases
are drawn by stratum (a candidate of the exact name or not), each weighed by its share.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ml.train import CANDIDATE_FPR, PARAMS, export_trees, sha256
from ml.train_holders import args_after, read_jsonl
from src.consolidator.lobbying.decide import ASSERT, Bars, decide, vetoed
from src.consolidator.lobbying.features import FEATURES, features, to_record
from src.consolidator.ml.model import FORMAT

FOLDS = 5
CORRECTIONS = "ml/lobbying_label_corrections.json"


def fold_of(tr_id: str) -> int:
    return int(hashlib.sha1(tr_id.encode()).hexdigest(), 16) % FOLDS


def verdicts(label_paths: list[str]) -> dict:
    """{case: verdict}, then the adjudicated corrections (CORRECTIONS, each with its reason)."""
    out = {v["case"]: v for p in label_paths for v in read_jsonl(p)}
    try:
        with open(CORRECTIONS, encoding="utf-8") as fh:
            for fix in json.load(fh):
                if fix["case"] in out:
                    out[fix["case"]] = {**out[fix["case"]], "same": fix["same"],
                                        "certainty": fix["certainty"], "note": fix["reason"]}
    except FileNotFoundError:
        pass
    return out


def load(pool_path: str, case_paths: list[str], labelled: dict):
    pool = {r["tr_id"]: r for r in read_jsonl(pool_path)}
    rows, records, counts = [], {}, collections.Counter()
    for path in case_paths:
        for case in read_jsonl(path):
            verdict = labelled.get(case["case"])
            if verdict is None:
                counts["unlabelled"] += 1
                continue
            if verdict.get("same") is None:
                counts["unsure"] += 1
                continue
            record = to_record(pool[case["tr_id"]])
            x = features(record)
            by_id = {c.gmr_id: c for c in record.candidates}
            records[case["case"]] = (record, case, verdict, x)
            counts["cases"] += 1
            counts["with_match"] += bool(verdict["same"])
            for letter, gmr_id in case["candidates"].items():
                if gmr_id not in x:
                    counts["pair_gone"] += 1
                    continue
                rows.append({"case": case["case"], "stratum": case["stratum"], "gmr_id": gmr_id,
                             "x": x[gmr_id], "y": int(letter in verdict["same"]),
                             "certain": verdict.get("certainty") == "certain",
                             "vetoed": vetoed(record, by_id[gmr_id], x[gmr_id]),
                             "fold": fold_of(case["tr_id"])})
    return rows, records, counts


def fit(rows: list[dict]) -> HistGradientBoostingClassifier:
    x = np.array([r["x"] for r in rows])
    x[:, np.isnan(x).all(axis=0)] = 0.0
    return HistGradientBoostingClassifier(**PARAMS).fit(x, np.array([r["y"] for r in rows]))


def out_of_fold(rows: list[dict]) -> np.ndarray:
    scores = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        if held:
            clf = fit([r for r in rows if r["fold"] != f])
            scores[held] = clf.predict_proba(np.array([rows[i]["x"] for i in held]))[:, 1]
    return scores


def simulate(rows: list[dict], s: np.ndarray, records: dict, th: dict) -> dict:
    """The lane at ``auto`` over the labelled registrants: links asserted, right and wrong."""
    by_case = collections.defaultdict(dict)
    for r, score in zip(rows, s):
        by_case[r["case"]][r["gmr_id"]] = float(score)
    tally = collections.Counter()
    wrong = []
    for case, (record, labelled, verdict, x) in records.items():
        scored = by_case.get(case, {})
        short = [c for c in record.candidates if c.gmr_id in scored]
        out = decide(record, short, scored, x, Bars(th["auto"], th["candidate"]))
        truth = {labelled["candidates"][letter] for letter in verdict["same"]}
        asserted = {d.gmr_id for d in out if d.action == ASSERT}
        st = labelled["stratum"]
        for key, n in (("records", 1), ("records_with_match", bool(truth)),
                       ("records_asserted", bool(asserted)),
                       ("records_found", bool(asserted & truth)),
                       ("links_asserted", len(asserted)), ("links_wrong", len(asserted - truth))):
            tally[key] += n
            tally[f"{st}:{key}"] += n
        if asserted - truth:
            wrong.append({"case": case, "asserted": sorted(asserted - truth),
                          "truth": sorted(truth), "note": verdict.get("note")})
    n, bad = tally["links_asserted"], tally["links_wrong"]
    bound = (3.0 / n if bad == 0 else None) if n else None
    return {**tally, "share_wrong_upper95": bound, "wrong": wrong[:20],
            "recall_records": tally["records_found"] / max(1, tally["records_with_match"])}


def strictest_clean(rows: list[dict], s: np.ndarray, records: dict, th: dict) -> float:
    """The lowest ``auto`` at which the lane asserts no link the labels call wrong."""
    best = 1.0
    for bar in sorted({float(v) for v in s if v >= th["candidate"]}, reverse=True):
        if simulate(rows, s, records, {**th, "auto": bar})["links_wrong"]:
            break
        best = bar
    return best


def population(sim: dict, strata_path: str | None) -> dict | None:
    """What the lane would do over every registrant, each stratum by its share."""
    if not strata_path:
        return None
    strata = json.load(open(strata_path, encoding="utf-8"))["population"]
    out = collections.Counter()
    for st, size in strata.items():
        seen = sim.get(f"{st}:records") or 0
        if seen:
            for key in ("records_asserted", "records_found", "links_asserted"):
                out[key] += round(size * sim.get(f"{st}:{key}", 0) / seen)
    out["registrants"] = sum(strata.values())
    return dict(out)


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, report_out = sys.argv[1:4]
    labelled = verdicts(args_after("--labels"))
    rows, records, counts = load(args_after("--pool")[0], args_after("--cases"), labelled)
    s = out_of_fold(rows)
    neg = np.sort([s[i] for i, r in enumerate(rows) if r["y"] == 0 and r["certain"]])[::-1]
    th = {"candidate": float(neg[int(len(neg) * CANDIDATE_FPR)]) if len(neg) else 1.0,
          "negatives": int(len(neg))}
    th["auto"] = max(strictest_clean(rows, s, records, th), th["candidate"])
    y = np.array([r["y"] for r in rows])
    sim = simulate(rows, s, records, th)
    strata = args_after("--strata")
    report = {"counts": dict(counts), "pairs": len(rows), "positives": int(y.sum()),
              "auc_oof": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
              "thresholds": th, "at_auto": sim,
              "population_estimate": population(sim, strata[0] if strata else None)}
    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "registrant-match", "version": "1",
        "features": list(FEATURES), "all_features": list(FEATURES),
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf),
        "thresholds": {"registrant": {"auto": th["auto"], "candidate": th["candidate"]}},
        "domain": {"min_token_set": 0.0},
        "training": {"sklearn": sklearn.__version__, "params": PARAMS, "pairs": len(rows),
                     "cases": counts["cases"],
                     "datasets": [{"file": p.rsplit("/", 1)[-1], "sha256": sha256(p)}
                                  for p in args_after("--datasets")]},
        "metrics": {k: v for k, v in sim.items() if k != "wrong"},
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
    print(json.dumps(report, indent=1)[:5000])


if __name__ == "__main__":
    main()
