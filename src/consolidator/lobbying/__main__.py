"""Registrant records linked to the companies they are: the lobbying job.

    python -m src.consolidator.lobbying                       # dry run: read-only, report only
    python -m src.consolidator.lobbying --write               # assert and propose
    python -m src.consolidator.lobbying --report out.jsonl    # one JSON line per registrant
    python -m src.consolidator.lobbying --dump pool.jsonl     # registrants and pools, for training
    python -m src.consolidator.lobbying --pool pool.jsonl     # decide on a dump, offline
    python -m src.consolidator.lobbying --only 123-45,678-90  # those registrants only

Runs after fontem-api's EU Transparency Register load (it mints the records: one
:Company a registrant, its entry filed under it). A dry run opens READ_ACCESS sessions
only and writes nothing anywhere. The model (src/consolidator/ml/models/
registrant_match_v1.json) decides among each registrant's shortlist;
src/consolidator/lobbying/decide.py says how. Only a registrant whose record exists is
written.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time

from loguru import logger

from src.consolidator.lobbying import decide as deciding
from src.consolidator.lobbying import graph
from src.consolidator.lobbying.features import features, shortlist, to_record
from src.consolidator.lobbying.write import write
from src.consolidator.ml import model as ml_model
from src.consolidator.neo4j.client import close_driver, get_driver

MODEL = ml_model.DEFAULT_PATH.with_name("registrant_match_v1.json")
#: Registrants whose pools are read at once.
CONCURRENCY = 8
CHUNK = 400
_DONE = {deciding.ASSERT: "asserted", deciding.PROPOSE: "proposed"}


def judged(record, tree_model) -> tuple[list[deciding.Decision], dict]:
    """A registrant's decisions, and what the report says of it."""
    short = shortlist(record)
    x = features(record)
    scores = {c.gmr_id: tree_model.probability(x[c.gmr_id]) for c in short}
    th = tree_model.thresholds["registrant"]
    decisions = deciding.decide(record, short, scores, x, deciding.Bars(th.auto, th.candidate))
    said = {"tr_id": record.tr_id, "record": record.gmr_id, "name": record.names[0],
            "country": record.country, "pool": len(record.candidates),
            "shortlist": [{"gmr_id": c.gmr_id, "name": c.name,
                           "score": round(scores[c.gmr_id], 6),
                           "veto": deciding.vetoed(record, c, x[c.gmr_id])} for c in short],
            "decisions": [d.__dict__ for d in decisions]}
    return decisions, said


async def _pools(driver, recs: list[dict]) -> list[dict]:
    """The registrants with their pools and the pools' facts."""
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(rec: dict) -> None:
        async with gate:
            rec["cands"] = await graph.pool(driver, rec)

    await asyncio.gather(*(one(r) for r in recs))
    known = await graph.facts(driver, sorted({g for r in recs for g in r["cands"]}))
    for rec in recs:
        rec["cands"] = {g: {**how, **known[g]} for g, how in rec["cands"].items() if g in known}
    return recs


async def _one(driver, d: dict, tree_model, opts: argparse.Namespace,
               report) -> collections.Counter:
    """One registrant with its pool: dumped, or decided (and written)."""
    if opts.dump:
        report.write(json.dumps(d, default=str, ensure_ascii=False) + "\n")
        return collections.Counter({"registrants dumped": 1})
    record = to_record(d)
    decisions, said = judged(record, tree_model)
    counts = collections.Counter({"registrants": 1})
    counts.update(_DONE[x.action] for x in decisions)
    if report is not None:
        report.write(json.dumps(said, default=str, ensure_ascii=False) + "\n")
    if opts.write and decisions:
        if not d.get("minted"):
            counts["not minted yet"] += 1
        else:
            counts.update(await write(driver, record.gmr_id, decisions))
    return counts


def read_dump(path: str, only: set[str] | None) -> list[dict]:
    """A dump's registrants (those of ``only``), each with its pool."""
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [d for d in rows if not only or d["tr_id"] in only]


async def run(opts: argparse.Namespace, report, dumped: list[dict] | None = None) -> dict[str, int]:
    """The job: every registrant (or those asked for), chunk by chunk; ``dumped``: decide on
    those instead of the graph's."""
    tree_model = None if opts.dump else ml_model.load(opts.model or MODEL)
    only = set(opts.only.split(",")) if opts.only else None
    totals: collections.Counter = collections.Counter()
    if dumped is not None:
        for d in dumped:
            totals.update(await _one(None, d, tree_model, opts, report))
        return dict(totals)
    driver = await get_driver()
    try:
        recs = await graph.records(driver, only)
        if opts.limit:
            recs = recs[:opts.limit]
        started = time.monotonic()
        for i in range(0, len(recs), CHUNK):
            for d in await _pools(driver, recs[i:i + CHUNK]):
                totals.update(await _one(driver, d, tree_model, opts, report))
            logger.info("lobbying: {n}/{t} registrants, {c} ({s:.0f}s)",
                        n=min(i + CHUNK, len(recs)), t=len(recs), c=dict(totals),
                        s=time.monotonic() - started)
    finally:
        await close_driver()
    return dict(totals)


def main(argv: list[str] | None = None) -> None:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true",
                        help="assert and propose (default: dry run)")
    parser.add_argument("--only", help="comma-separated register ids")
    parser.add_argument("--limit", type=int, default=0, help="at most this many registrants")
    parser.add_argument("--model", help=f"default: {MODEL}")
    parser.add_argument("--report", help="write one JSON line per registrant here")
    parser.add_argument("--dump", help="write each registrant with its pool here, decide nothing")
    parser.add_argument("--pool", help="decide on a dump instead of the graph (never writes)")
    opts = parser.parse_args(argv)
    if opts.write and (opts.dump or opts.pool):
        parser.error("--write reads the graph and decides: leave out --dump and --pool")
    dumped = None
    if opts.pool:
        dumped = read_dump(opts.pool, set(opts.only.split(",")) if opts.only else None)
    path = opts.dump or opts.report
    with (open(path, "w", encoding="utf-8") if path else open("/dev/null", "w",
                                                               encoding="utf-8")) as report:
        totals = asyncio.run(run(opts, report if path else None, dumped))
    logger.info("lobbying: done {t}", t=totals)
    print(json.dumps(totals))
    sys.exit(0)


if __name__ == "__main__":
    main()
