"""A register's contracts covered by TED procedures: the cover job.

    python -m src.consolidator.cover                 # dry run: read-only, report only
    python -m src.consolidator.cover --write         # emit COVERED_BY, write proposals
    python -m src.consolidator.cover --buyer 509574513 --report out.jsonl
    python -m src.consolidator.cover --register decp-fr --buyer 217500016

Runs after the register's load, one buyer (its NIF or SIREN) at a time. A dry run opens
READ_ACCESS sessions only and writes nothing anywhere; ``--report`` gets one
JSON line per decision either way.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
import time

from loguru import logger

from src.consolidator.cover import graph
from src.consolidator.cover.decide import decide
from src.consolidator.cover.registers import BASE_PT, REGISTERS, Register
from src.consolidator.cover.write import write
from src.consolidator.ml import model as ml_model
from src.consolidator.neo4j.client import close_driver, get_driver


async def run(opts: argparse.Namespace, report) -> dict[str, int]:
    register = REGISTERS[opts.register]
    tree_model = ml_model.load(opts.model or register.model)
    driver = await get_driver()
    totals: collections.Counter = collections.Counter()
    try:
        numbers = opts.buyer or await graph.buyers(driver, register)
        if opts.limit:
            numbers = numbers[:opts.limit]
        started = time.monotonic()
        for i, number in enumerate(numbers, 1):
            totals.update(await _one_buyer(driver, number, register, tree_model,
                                           opts.write, report))
            if i % 100 == 0:
                logger.info("cover: {i}/{n} buyers, {t} ({s:.0f}s)", i=i, n=len(numbers),
                            t=dict(totals), s=time.monotonic() - started)
    finally:
        await close_driver()
    return dict(totals)


async def _one_buyer(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    driver, number: str, register: Register, tree_model, write_: bool, report,
) -> collections.Counter:
    buyer = await graph.read_buyer(driver, number, register)
    decisions, pairs = decide(buyer, tree_model, register)
    counts = collections.Counter({"buyers": 1, "ted procedures": len(buyer.teds),
                                  "register procedures": len(buyer.bases),
                                  "pairs scored": len(pairs)})
    counts.update(d.action for d in decisions)
    if report is not None:
        for d in decisions:
            report.write(json.dumps({"buyer": number, **d.__dict__}) + "\n")
    if write_ and decisions:
        counts.update(await write(driver, decisions))
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true",
                        help="emit COVERED_BY and write proposals (default: dry run)")
    parser.add_argument("--register", choices=sorted(REGISTERS), default=BASE_PT.source)
    parser.add_argument("--buyer", "--nif", action="append",
                        help="only this buyer: its NIF or SIREN (repeatable)")
    parser.add_argument("--limit", type=int, default=0, help="at most this many buyers")
    parser.add_argument("--model", help="default: the register's own")
    parser.add_argument("--report", help="write one JSON line per decision here")
    opts = parser.parse_args(argv)
    if opts.write and not os.environ.get("EVENTS_DATABASE_URL"):
        # Without the event log every assertion would be dropped while the
        # run looked successful (the emitter no-ops when it is unset).
        parser.error("--write needs EVENTS_DATABASE_URL: assertions go out as events")
    if opts.report:
        with open(opts.report, "w", encoding="utf-8") as fh:
            totals = asyncio.run(run(opts, fh))
    else:
        totals = asyncio.run(run(opts, None))
    print(json.dumps({"write": opts.write, **totals}), file=sys.stdout)


if __name__ == "__main__":
    main()
