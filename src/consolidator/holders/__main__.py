"""Shareholder records linked to the companies they are: the holder job.

    python -m src.consolidator.holders                       # dry run: read-only, report only
    python -m src.consolidator.holders --write               # assert and propose
    python -m src.consolidator.holders --report out.jsonl    # one JSON line per record
    python -m src.consolidator.holders --dump pool.jsonl     # records and pools, for training
    python -m src.consolidator.holders --issuer <gmr_id>     # one issuer's records only

Runs after fontem-api's info-financière load (its holders step mints the
records). A dry run opens READ_ACCESS sessions only and writes nothing anywhere.
The model (src/consolidator/ml/models/shareholder_match_v1.json) decides among
each record's shortlist; src/consolidator/holders/decide.py says how.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time

from loguru import logger

from src.consolidator.holders import decide as deciding
from src.consolidator.holders import graph
from src.consolidator.holders.features import features, shortlist
from src.consolidator.holders.write import write
from src.consolidator.ml import model as ml_model
from src.consolidator.neo4j.client import close_driver, get_driver

MODEL = ml_model.DEFAULT_PATH.with_name("shareholder_match_v1.json")
#: Records read for their pools at once.
CHUNK = 200
_DONE = {deciding.ASSERT: "asserted", deciding.PROPOSE: "proposed"}


def judged(record, tree_model) -> tuple[list[deciding.Decision], dict]:
    """A record's decisions, and what the report says of it."""
    short = shortlist(record)
    x = features(record)
    scores = {c.gmr_id: tree_model.probability(x[c.gmr_id]) for c in short}
    th = tree_model.thresholds["holder"]
    decisions = deciding.decide(record, short, scores, x, deciding.Bars(th.auto, th.candidate))
    said = {"record": record.gmr_id, "issuer": record.issuer, "name": record.names[-1],
            "pool": len(record.candidates),
            "shortlist": [{"gmr_id": c.gmr_id, "name": c.name, "score": round(scores[c.gmr_id], 6),
                           "veto": deciding.vetoed(record, c, x[c.gmr_id])} for c in short],
            "decisions": [d.__dict__ for d in decisions]}
    return decisions, said


async def _one(driver, d: dict, tree_model, opts: argparse.Namespace,
               report) -> collections.Counter:
    """One record with its pool: dumped, or decided (and written)."""
    if opts.dump:
        report.write(json.dumps(d, default=str) + "\n")
        return collections.Counter({"records dumped": 1})
    record = graph.to_record(d)
    decisions, said = judged(record, tree_model)
    counts = collections.Counter({"records": 1})
    counts.update(_DONE[x.action] for x in decisions)
    if report is not None:
        report.write(json.dumps(said, default=str) + "\n")
    if opts.write and decisions:
        funds = {c.gmr_id for c in record.candidates if c.fund}
        counts.update(await write(driver, record.gmr_id, decisions, funds))
    return counts


async def run(opts: argparse.Namespace, report) -> dict[str, int]:
    tree_model = None if opts.dump else ml_model.load(opts.model or MODEL)
    driver = await get_driver()
    totals: collections.Counter = collections.Counter()
    try:
        recs = await graph.records(driver, opts.issuer)
        if opts.limit:
            recs = recs[:opts.limit]
        started = time.monotonic()
        for i in range(0, len(recs), CHUNK):
            for d in await graph.pools(driver, recs[i:i + CHUNK]):
                totals.update(await _one(driver, d, tree_model, opts, report))
            logger.info("holders: {n}/{t} records, {c} ({s:.0f}s)", n=min(i + CHUNK, len(recs)),
                        t=len(recs), c=dict(totals), s=time.monotonic() - started)
    finally:
        await close_driver()
    return dict(totals)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true",
                        help="assert and propose (default: dry run)")
    parser.add_argument("--issuer", help="only this issuer's records (its gmr_id)")
    parser.add_argument("--limit", type=int, default=0, help="at most this many records")
    parser.add_argument("--model", help=f"default: {MODEL}")
    parser.add_argument("--report", help="write one JSON line per record here")
    parser.add_argument("--dump", help="write each record with its pool here, and decide nothing")
    opts = parser.parse_args(argv)
    if opts.dump and opts.write:
        parser.error("--dump decides nothing; leave out --write")
    path = opts.dump or opts.report
    with (open(path, "w", encoding="utf-8") if path else open("/dev/null", "w",
                                                               encoding="utf-8")) as report:
        totals = asyncio.run(run(opts, report if path else None))
    logger.info("holders: done {t}", t=totals)
    print(json.dumps(totals))
    sys.exit(0)


if __name__ == "__main__":
    main()
