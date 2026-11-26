"""BASE contracts covered by TED procedures: the cover job.

    python -m src.consolidator.cover                 # dry run: read-only, report only
    python -m src.consolidator.cover --write         # emit COVERED_BY, write proposals
    python -m src.consolidator.cover --nif 509574513 --report out.jsonl

Runs after the BASE load, one buyer (NIF) at a time. A dry run opens
READ_ACCESS sessions only and writes nothing anywhere; ``--report`` gets one
JSON line per decision either way.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time

from loguru import logger

from src.consolidator.cover import graph
from src.consolidator.cover.decide import MODEL_PATH, decide
from src.consolidator.cover.write import write
from src.consolidator.ml import model as ml_model
from src.consolidator.neo4j.client import close_driver, get_driver


async def run(opts: argparse.Namespace, report) -> dict[str, int]:
    tree_model = ml_model.load(opts.model)
    driver = await get_driver()
    totals: collections.Counter = collections.Counter()
    try:
        nifs = opts.nif or await graph.buyers(driver)
        if opts.limit:
            nifs = nifs[:opts.limit]
        started = time.monotonic()
        for i, nif in enumerate(nifs, 1):
            buyer = await graph.read_buyer(driver, nif)
            decisions, pairs = decide(buyer, tree_model)
            totals["buyers"] += 1
            totals["ted procedures"] += len(buyer.teds)
            totals["base procedures"] += len(buyer.bases)
            totals["pairs scored"] += len(pairs)
            for d in decisions:
                totals[d.action] += 1
                if report is not None:
                    report.write(json.dumps({"nif": nif, **d.__dict__}) + "\n")
            if opts.write and decisions:
                for k, v in (await write(driver, decisions)).items():
                    totals[k] += v
            if i % 100 == 0:
                logger.info("cover: {i}/{n} buyers, {t} ({s:.0f}s)", i=i, n=len(nifs),
                            t=dict(totals), s=time.monotonic() - started)
    finally:
        await close_driver()
    return dict(totals)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true",
                        help="emit COVERED_BY and write proposals (default: dry run)")
    parser.add_argument("--nif", action="append", help="only this buyer NIF (repeatable)")
    parser.add_argument("--limit", type=int, default=0, help="at most this many buyers")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--report", help="write one JSON line per decision here")
    opts = parser.parse_args(argv)
    if opts.report:
        with open(opts.report, "w", encoding="utf-8") as fh:
            totals = asyncio.run(run(opts, fh))
    else:
        totals = asyncio.run(run(opts, None))
    print(json.dumps({"write": opts.write, **totals}), file=sys.stdout)


if __name__ == "__main__":
    main()
