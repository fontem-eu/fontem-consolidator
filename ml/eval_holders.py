"""A shipped shareholder model on labelled cases it was not trained on.

usage:
  python -m ml.eval_holders <model.json> --pool pool.jsonl --cases r2/cases.jsonl \
      --labels r2/labels-*.jsonl [--twice r2/labels-03b.jsonl] [--skip-issuers wrong.json]

Scores each case's shortlist with the run-time evaluator, decides as the job does
(src/consolidator/holders/decide.py, the model's own thresholds) and counts the links
asserted and proposed, right and wrong by the labels (a *likely* "different" counted as
wrong), with the upper 95% bound of the share of asserted links wrong.
"""

from __future__ import annotations

import collections
import json
import sys

from ml.train_holders import args_after, merged, read_jsonl, wrong_issuers
from src.consolidator.holders.decide import ASSERT, PROPOSE, Bars, decide
from src.consolidator.holders.features import features
from src.consolidator.holders.graph import to_record
from src.consolidator.ml import model as ml_model


def main() -> None:  # pylint: disable=too-many-locals
    tree = ml_model.load(sys.argv[1])
    th = tree.thresholds["holder"]
    pool = {(r["issuer"], r["key"]): r for r in read_jsonl(args_after("--pool")[0])}
    verdicts, agreement = merged(args_after("--labels"), args_after("--twice"))
    tally, wrong = collections.Counter(), []
    skipped = wrong_issuers()
    for path in args_after("--cases"):
        for case in read_jsonl(path):
            if case["issuer"] in skipped:
                tally["wrong_issuer"] += 1
                continue
            verdict = verdicts.get(case["case"])
            if verdict is None or verdict.get("same") is None:
                tally["unsure_or_unlabelled"] += 1
                continue
            record = to_record(pool[(case["issuer"], case["key"])])
            shown = set(case["candidates"].values())
            short = [c for c in record.candidates if c.gmr_id in shown]
            x = features(record)
            scores = {c.gmr_id: tree.probability(x[c.gmr_id]) for c in short}
            out = decide(record, short, scores, x, Bars(th.auto, th.candidate))
            truth = {case["candidates"][letter] for letter in verdict["same"]}
            asserted = {d.gmr_id for d in out if d.action == ASSERT}
            proposed = {d.gmr_id for d in out if d.action == PROPOSE}
            tally["records"] += 1
            tally["records_with_match"] += bool(truth)
            tally["records_found"] += bool(asserted & truth)
            tally["links_asserted"] += len(asserted)
            tally["links_wrong"] += len(asserted - truth)
            tally["links_proposed"] += len(proposed)
            tally["proposed_right"] += len(proposed & truth)
            if asserted - truth:
                names = {c.gmr_id: c.name for c in short}
                wrong.append({"case": case["case"], "holder": record.names[-1],
                              "asserted": [names[g] for g in asserted - truth],
                              "truth": [names[g] for g in truth], "certainty": verdict["certainty"],
                              "note": verdict.get("note")})
    n, bad = tally["links_asserted"], tally["links_wrong"]
    print(json.dumps({"thresholds": {"auto": th.auto, "candidate": th.candidate},
                      "agreement": agreement, **tally,
                      "recall_records": tally["records_found"] / max(1, tally["records_with_match"]),
                      "share_wrong": bad / n if n else None,
                      "share_wrong_upper95_if_none": 3.0 / n if n and not bad else None,
                      "wrong": wrong}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
