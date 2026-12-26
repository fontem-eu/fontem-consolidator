"""Train the shareholder model from hand-labelled cases (ml/holder_labelling_brief.md).

usage:
  python -m ml.train_holders <model.json> <golden.json> <report.json> \
      --pool pool.jsonl --cases r1/cases.jsonl [r2/cases.jsonl ...] \
      --labels r1/labels-*.jsonl [...] [--twice r1/labels-00b.jsonl ...] [--population 2280] \
      [--skip-issuers wrong_issuers.json] [--datasets holder-pool-v1.jsonl.gz ...]

``--datasets``: the released files (ml/publish.py) the inputs were packed into; the model
records their sha256, as tests/unit/test_holders_release.py checks.

A case is one shareholder record shown with its shortlist (src/consolidator/
holders/features.py); every shown candidate becomes a pair: 1 if the labeller
named it, 0 otherwise. *Unsure* cases are dropped; *likely* ones train but
never set a threshold. ``--twice``: a second labeller's verdicts on cases
labelled already; agreement is reported, and a case the two disagree on is
dropped.

Folds are by issuer: one issuer's holders resemble each other year after year.
Thresholds come from the out-of-fold scores of the negatives the shipped rule
could assert (src/consolidator/holders/decide.py: not vetoed): ``auto`` above
every one of them, *likely* ones included (the owner's bar, 2026-12-25: 0.1%
wrong at most), ``candidate`` above all but 0.1% of the *certain* ones.
The report says what the rule asserts on the labelled records at ``auto``,
how many of those are wrong, and the upper 95% bound of the share wrong
(rule of three when none is), over records drawn at random from a population
of ``--population``.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ml.train import CANDIDATE_FPR, PARAMS, export_trees, sha256
from src.consolidator.holders.decide import ASSERT, Bars, decide, vetoed
from src.consolidator.holders.features import FEATURES, features
from src.consolidator.holders.graph import to_record
from src.consolidator.ml.model import FORMAT

FOLDS = 5


def args_after(flag: str) -> list[str]:
    """The arguments after a flag, up to the next flag."""
    if flag not in sys.argv:
        return []
    out = []
    for a in sys.argv[sys.argv.index(flag) + 1:]:
        if a.startswith("--"):
            break
        out.extend(sorted(glob.glob(a)) or [a])
    return out


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fold_of(issuer: str) -> int:
    return int(hashlib.sha1(issuer.encode()).hexdigest(), 16) % FOLDS


CORRECTIONS = "ml/holder_label_corrections.json"


def merged(label_paths: list[str], twice_paths: list[str]) -> tuple[dict, dict]:
    """{case: verdict}, with cases two labellers disagree on made unsure, then the
    adjudicated corrections (CORRECTIONS, each with its reason); and the agreement."""
    first = {v["case"]: v for p in label_paths for v in read_jsonl(p)}
    second = {v["case"]: v for p in twice_paths for v in read_jsonl(p)}
    agree = collections.Counter()
    for case, v in second.items():
        if case not in first:
            continue
        a, b = first[case].get("same"), v.get("same")
        same = (a is None and b is None) or (a is not None and b is not None and set(a) == set(b))
        agree["agree" if same else "disagree"] += 1
        decided = a is not None and b is not None
        agree["both_decided"] += decided
        agree["both_decided_agree"] += decided and same
        if not same:
            first[case] = {**first[case], "same": None, "certainty": "unsure",
                           "note": f"labellers disagree: {a} / {b}"}
        elif v.get("certainty") != "certain":
            first[case] = {**first[case], "certainty": v.get("certainty")}
    with open(CORRECTIONS, encoding="utf-8") as fh:
        for fix in json.load(fh):
            if fix["case"] in first:
                first[fix["case"]] = {**first[fix["case"]], "same": fix["same"],
                                      "certainty": fix["certainty"], "note": fix["reason"]}
                agree["corrected"] += 1
    return first, dict(agree)


def wrong_issuers() -> set[str]:
    """``--skip-issuers``: issuers whose company link is known wrong (a subsidiary's LEI):
    their records' pools are not those the job will see once the link is fixed."""
    paths = args_after("--skip-issuers")
    return set(json.load(open(paths[0], encoding="utf-8"))) if paths else set()


def load(pool_path: str, case_paths: list[str],
         verdicts: dict) -> tuple[list[dict], dict, collections.Counter]:
    pool = {(r["issuer"], r["key"]): r for r in read_jsonl(pool_path)}
    skipped = wrong_issuers()
    rows, records, counts = [], {}, collections.Counter()
    for path in case_paths:
        for case in read_jsonl(path):
            if case["issuer"] in skipped:
                counts["wrong_issuer"] += 1
                continue
            verdict = verdicts.get(case["case"])
            if verdict is None:
                counts["unlabelled"] += 1
                continue
            if verdict.get("same") is None:
                counts["unsure"] += 1
                continue
            record = to_record(pool[(case["issuer"], case["key"])])
            x = features(record)
            by_id = {c.gmr_id: c for c in record.candidates}
            records[case["case"]] = (record, case, verdict, x)
            counts["cases"] += 1
            counts["with_match"] += bool(verdict["same"])
            for letter, gmr_id in case["candidates"].items():
                if gmr_id not in x:
                    counts["pair_gone"] += 1
                    continue
                rows.append({"case": case["case"], "issuer": case["issuer"], "gmr_id": gmr_id,
                             "x": x[gmr_id], "y": int(letter in verdict["same"]),
                             "certain": verdict.get("certainty") == "certain",
                             "vetoed": vetoed(record, by_id[gmr_id], x[gmr_id]),
                             "fold": fold_of(case["issuer"])})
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


def thresholds(rows: list[dict], s: np.ndarray) -> dict:
    neg = np.sort([s[i] for i, r in enumerate(rows) if r["y"] == 0 and r["certain"]])[::-1]
    # every negative the rule could assert sets the bar, a *likely* one too: the owner's
    # bar is 0.1% wrong at most (2026-12-25), and a likely "different" may be right
    open_neg = np.sort([s[i] for i, r in enumerate(rows)
                        if r["y"] == 0 and not r["vetoed"]])[::-1]
    candidate = float(neg[int(len(neg) * CANDIDATE_FPR)]) if len(neg) else 1.0
    auto = float(np.nextafter(open_neg[0], 1.0)) if len(open_neg) else 1.0
    return {"auto": max(auto, candidate), "candidate": candidate, "auto_raw": float(neg[0]),
            "negatives": int(len(neg))}


def strictest_clean(rows: list[dict], s: np.ndarray, records: dict, th: dict) -> float:
    """The lowest ``auto`` at which the rule asserts no link the labels call wrong (a
    *likely* "different" counted as wrong): the decision, not single pairs, sets the bar
    (two lookalikes over it are proposed, not asserted)."""
    bars = sorted({float(v) for v in s if v >= th["candidate"]}, reverse=True)
    best = th["auto"]
    for bar in bars:
        if simulate(rows, s, records, {**th, "auto": bar})["links_wrong"]:
            break
        best = bar
    return best


def simulate(rows: list[dict], s: np.ndarray, records: dict, th: dict) -> dict:
    """The rule at ``auto`` over the labelled records: links asserted, right and wrong."""
    by_case = collections.defaultdict(dict)
    for r, score in zip(rows, s):
        by_case[r["case"]][r["gmr_id"]] = (float(score), r)
    tally = collections.Counter()
    wrong = []
    for case, (record, labelled, verdict, x) in records.items():
        scored = by_case.get(case, {})
        short = [c for c in record.candidates if c.gmr_id in scored]
        out = decide(record, short, {g: v[0] for g, v in scored.items()}, x,
                     Bars(th["auto"], th["candidate"]))
        truth = {labelled["candidates"][letter] for letter in verdict["same"]}
        asserted = {d.gmr_id for d in out if d.action == ASSERT}
        tally["records"] += 1
        tally["records_with_match"] += bool(truth)
        tally["records_asserted"] += bool(asserted)
        tally["records_found"] += bool(asserted & truth)
        tally["links_asserted"] += len(asserted)
        tally["links_wrong"] += len(asserted - truth)
        tally["links_certain_wrong"] += len(asserted - truth) * (verdict.get("certainty") == "certain")
        if asserted - truth:
            wrong.append({"case": case, "asserted": sorted(asserted - truth), "truth": sorted(truth)})
    n, bad = tally["links_asserted"], tally["links_wrong"]
    bound = (3.0 / n if bad == 0 else None) if n else None
    return {**tally, "share_wrong_upper95": bound, "wrong": wrong[:20],
            "recall_records": tally["records_found"] / max(1, tally["records_with_match"])}


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, report_out = sys.argv[1:4]
    pool_path = args_after("--pool")[0]
    verdicts, agreement = merged(args_after("--labels"), args_after("--twice"))
    rows, records, counts = load(pool_path, args_after("--cases"), verdicts)
    population = int(args_after("--population")[0]) if "--population" in sys.argv else None
    s = out_of_fold(rows)
    th = thresholds(rows, s)
    th["auto_pairs"] = th["auto"]
    th["auto"] = strictest_clean(rows, s, records, th)
    y = np.array([r["y"] for r in rows])
    sim = simulate(rows, s, records, th)
    report = {"counts": dict(counts), "pairs": len(rows), "positives": int(y.sum()),
              "agreement": agreement, "auc_oof": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
              "thresholds": th, "at_auto": sim}
    if population and sim["records"]:
        report["population_estimate"] = {
            "records": population,
            "links_asserted": round(population * sim["links_asserted"] / sim["records"]),
            "records_found": round(population * sim["records_found"] / sim["records"])}
    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "shareholder-match", "version": "1", "features": list(FEATURES),
        "all_features": list(FEATURES),
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf),
        "thresholds": {"holder": {"auto": th["auto"], "candidate": th["candidate"]}},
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
    print(json.dumps({k: v for k, v in report.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
