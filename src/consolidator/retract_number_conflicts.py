"""Retract fuzzy equivalences between names that carry different numbers.

fuzzy_name_same_country scored "SECTORUL 2 AL MUNICIPIULUI BUCURESTI"
against "SECTORUL 6 ..." at 0.978 and asserted them the same body; on
the shared graph 312 fuzzy :SAME_AS edges joined names whose numbers
disagree (Praha 10 / Praha 1, schools "N 1" / "N 2", housing
associations at Lembitu pst 15 / 16, numbered SPVs), 39 of a sample of
40 being different bodies. fontem-consolidator #412 stops the rule
proposing such pairs (rules/company/fuzzy.py `_numbers_agree`); this
command withdraws the ones it asserted before.

For every asserted pair the guard now rejects it does what
POST /same-as/{a}/{b}/correct does for one pair, in batches, the way
retract_junk_names does:

  1. RetractSameAs is emitted for the batch in one transaction
     (eventlog.emit_retract_same_as_many). The neo4j sink deletes the
     :SAME_AS edge, the virtuoso sink the owl:sameAs.
  2. Only once the batch has landed is the Neo4j side recorded
     (actions.record_correction): the approved :SAME_AS_CANDIDATE goes,
     :NOT_SAME_AS is MERGEd with reviewer / reason / retracted_method,
     and a decision-log row is written. :NOT_SAME_AS outranks every
     rule, so neither the trigger nor the sweeper re-asserts the pair.

A rejected pair is spared, and listed in the report, when:

  - both nodes hold the same LEI, VAT or register number (+ country):
    a hard identifier says they are one body whatever the names say;
  - a person decided it: the settled candidate carries a reviewer.

The guard is the rule's own function, imported, so this command and the
rule cannot disagree about what a number conflict is.

Idempotent: a pair already carrying :NOT_SAME_AS is skipped by the scan,
so a re-run only touches what a previous run did not finish (a batch
whose emit failed). Safe while the sinks are still catching up.

Usage::

    python -m src.consolidator.retract_number_conflicts --dry-run
    python -m src.consolidator.retract_number_conflicts --report /tmp/r.json
    python -m src.consolidator.retract_number_conflicts --batch 50

--dry-run only scans: the report holds every pair it would retract and
every pair it spares, with names, ids, confidence and the numbers each
name carries -- the list to sample before running for real.

Run it as its own Job with the consolidator's environment (Neo4j and
EVENTS_DATABASE_URL), not by exec'ing into the API or sweeper pod. A run
that stops short exits 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TextIO

from loguru import logger

from src.config import settings
from src.consolidator import eventlog
from src.consolidator.actions import Correction, entity_iri, record_correction
from src.consolidator.identifiers import normalise_id
from src.consolidator.neo4j.client import close_driver, get_driver
from src.consolidator.rules.company.fuzzy import _numbers, _numbers_agree

DEFAULT_METHODS: tuple[str, ...] = ("fuzzy_name_same_country",)
REASON = (
    "number conflict (fontem-consolidator #412): the names carry different "
    "numbers, so they name different bodies"
)
DEFAULT_REVIEWER = "retract_number_conflicts"

#: Every uncorrected equivalence of a fuzzy method between two companies
#: whose names both carry a digit: an asserted :SAME_AS, or an approved
#: candidate (an emitted AssertSameAs the sink may not have projected
#: yet). The digit filter is only the pre-filter; _numbers_agree decides.
#: The :SAME_AS edge is only ever written by the sink; this reads it.
_SCAN = """
MATCH (a:Company)-[e:SAME_AS|SAME_AS_CANDIDATE]->(b:Company)
WHERE (type(e) = 'SAME_AS' OR e.status = 'approved')
  AND coalesce(e.method, e.rule) IN $methods
  AND a.name =~ '.*[0-9].*' AND b.name =~ '.*[0-9].*'
  AND a.gmr_id <> b.gmr_id
  AND NOT EXISTS { (a)-[:NOT_SAME_AS]-(b) }
OPTIONAL MATCH (a)-[k:SAME_AS_CANDIDATE]-(b)
WITH a, b, e, collect(k.reviewer) AS reviewers
RETURN a.gmr_id AS a_id, a.name AS a_name, a.country AS a_country,
       a.lei AS a_lei, a.vat AS a_vat, a.registered_as AS a_reg,
       b.gmr_id AS b_id, b.name AS b_name, b.country AS b_country,
       b.lei AS b_lei, b.vat AS b_vat, b.registered_as AS b_reg,
       coalesce(e.method, e.rule) AS method, e.confidence AS confidence,
       [r IN reviewers WHERE r IS NOT NULL][0] AS reviewer
"""


@dataclass(frozen=True)
class Options:
    """One run's settings, as the CLI collects them."""

    dry_run: bool = False
    batch: int = 100
    reviewer: str = DEFAULT_REVIEWER
    methods: tuple[str, ...] = DEFAULT_METHODS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _same(x: str | None, y: str | None) -> bool:
    nx, ny = normalise_id(x), normalise_id(y)
    return bool(nx) and nx == ny


def corroborated(row: dict) -> str | None:
    """The hard identifier both ends share, if any: 'lei', 'vat' or
    'registered_as' (the last only within one country)."""
    if _same(row.get("a_lei"), row.get("b_lei")):
        return "lei"
    if _same(row.get("a_vat"), row.get("b_vat")):
        return "vat"
    if row.get("a_country") == row.get("b_country") and _same(
        row.get("a_reg"), row.get("b_reg"),
    ):
        return "registered_as"
    return None


def classify(row: dict) -> tuple[bool, str | None]:
    """(is a number conflict, why it is spared). A pair to retract is
    (True, None); a pair the guard passes is (False, None)."""
    if _numbers_agree(row.get("a_name") or "", row.get("b_name") or ""):
        return False, None
    hard = corroborated(row)
    if hard:
        return True, f"shared_{hard}"
    if row.get("reviewer"):
        return True, "reviewed"
    return True, None


def _pair(row: dict) -> dict:
    return {
        "a_id": row["a_id"], "a_name": row["a_name"],
        "b_id": row["b_id"], "b_name": row["b_name"],
        "country": row.get("a_country"),
        "method": row.get("method"),
        "confidence": row.get("confidence"),
        "numbers": [sorted(_numbers(row["a_name"])), sorted(_numbers(row["b_name"]))],
    }


async def scan(driver, database: str, methods: list[str]) -> tuple[list[dict], list[dict], int]:
    """(pairs to retract, pairs spared, pairs scanned). Each pair once:
    an asserted edge and its approved candidate are the same pair."""
    conflicts: list[dict] = []
    spared: list[dict] = []
    seen: set[frozenset[str]] = set()
    async with driver.session(database=database) as session:
        result = await session.run(_SCAN, methods=methods)
        async for rec in result:
            row = dict(rec)
            key = frozenset((row["a_id"], row["b_id"]))
            if key in seen:
                continue
            seen.add(key)
            conflict, why = classify(row)
            if not conflict:
                continue
            if why:
                spared.append({**_pair(row), "spared": why})
            else:
                conflicts.append(_pair(row))
    return conflicts, spared, len(seen)


def retract_rows(pairs: list[dict], reviewer: str) -> list[dict]:
    """The rows emit_retract_same_as_many takes, a -> b in the direction
    record_correction writes :NOT_SAME_AS, so the sink's MERGE lands on
    the same edge."""
    return [{
        "a_iri": entity_iri("Company", p["a_id"]),
        "b_iri": entity_iri("Company", p["b_id"]),
        "reason": REASON,
        "reviewer": reviewer,
        "retracted_method": p.get("method"),
        "domain": "company",
    } for p in pairs]


async def _retract_batch(session, pairs: list[dict], reviewer: str) -> bool:
    """Emit, then record. Nothing is recorded for a batch that did not
    land, so the next run finds the same pairs again."""
    sent = await eventlog.emit_retract_same_as_many(retract_rows(pairs, reviewer))
    if sent != len(pairs):
        logger.error(
            "retract: {sent}/{n} RetractSameAs landed for this batch; "
            "nothing recorded, stopping", sent=sent, n=len(pairs),
        )
        return False
    for p in pairs:
        await record_correction(session, Correction(
            label="Company", from_id=p["a_id"], to_id=p["b_id"],
            reviewer=reviewer, reason=REASON, retracted_method=p.get("method"),
        ))
    return True


async def retract(
    driver, database: str, pairs: list[dict], *, batch: int, reviewer: str,
) -> tuple[int, bool]:
    """Batch by batch; stops at the first batch whose events did not
    land. (pairs retracted, complete)."""
    done = 0
    async with driver.session(database=database) as session:
        for start in range(0, len(pairs), batch):
            chunk = pairs[start:start + batch]
            if not await _retract_batch(session, chunk, reviewer):
                return done, False
            done += len(chunk)
            logger.info("retract: {done}/{total} pairs retracted", done=done, total=len(pairs))
    return done, True


def report(
    scanned_out: tuple[list[dict], list[dict], int], methods: list[str],
    *, dry_run: bool, outcome: tuple[int, bool] = (0, True),
) -> dict:
    """The JSON a run writes: counts, then every pair to retract and every
    pair spared. `scanned_out` is what scan() returned, `outcome` what
    retract() did (pairs retracted, complete)."""
    conflicts, spared, scanned = scanned_out
    retracted, complete = outcome
    by_reason: dict[str, int] = {}
    for p in spared:
        by_reason[p["spared"]] = by_reason.get(p["spared"], 0) + 1
    return {
        "generated_at": _now(),
        "dry_run": dry_run,
        "methods": list(methods),
        "counts": {
            "scanned": scanned,
            "conflicts": len(conflicts),
            "spared": by_reason,
            "retracted": retracted,
        },
        "complete": complete,
        "conflicts": conflicts,
        "spared": spared,
    }


async def run(opts: Options, out: TextIO) -> bool:
    """Scan, optionally retract, write the report. True when complete."""
    driver = await get_driver()
    methods = list(opts.methods)
    try:
        scanned_out = await scan(driver, settings.neo4j_database, methods)
        conflicts, spared, scanned = scanned_out
        logger.info(
            "{mode}: {scanned} fuzzy pairs with digits on both sides, {n} number "
            "conflicts to retract, {s} spared",
            mode="DRY RUN" if opts.dry_run else "scan", scanned=scanned,
            n=len(conflicts), s=len(spared),
        )
        outcome = (0, True)
        if not opts.dry_run:
            outcome = await retract(
                driver, settings.neo4j_database, conflicts,
                batch=opts.batch, reviewer=opts.reviewer,
            )
        json.dump(
            report(scanned_out, methods, dry_run=opts.dry_run, outcome=outcome),
            out, indent=2, ensure_ascii=False,
        )
        out.write("\n")
        return outcome[1]
    finally:
        await close_driver()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true", help="scan and report; retract nothing")
    parser.add_argument("--batch", type=int, default=100,
                        help="pairs per RetractSameAs transaction")
    parser.add_argument("--report", help="write the JSON report here (default: stdout)")
    parser.add_argument("--reviewer", default=DEFAULT_REVIEWER,
                        help="recorded on :NOT_SAME_AS and in the decision log")
    parser.add_argument("--method", action="append", dest="methods",
                        help="equivalence method to check (repeatable); "
                             "default fuzzy_name_same_country")
    args = parser.parse_args(argv)
    opts = Options(
        dry_run=args.dry_run, batch=args.batch, reviewer=args.reviewer,
        methods=tuple(args.methods or DEFAULT_METHODS),
    )
    if args.report:
        with open(args.report, "w", encoding="utf-8") as out:
            complete = asyncio.run(run(opts, out))
    else:
        complete = asyncio.run(run(opts, sys.stdout))
    if not complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
