"""Demote Company <-> Authority assertions the fixed rule would only propose.

exact_name_country_company_authority first asserted every Company and
Authority with one cleaned name and country unless the name was short or
common; the owner's bar since 2026-11-23 is that anything merged has a
very low false-positive rate, so the rule now asserts only on an
identifier, a matching locality, or a name unique on both labels that is
no public-body template (rules/company/authority_twin.py). This command
takes the assertions the old rule made and the new one would not, and
turns each back into a proposal:

  1. RetractSameAs is emitted for the batch (one transaction). The neo4j
     sink deletes the :SAME_AS -- and, as for every retraction, writes a
     :NOT_SAME_AS and drops the settled candidate.
  2. Once the sink has applied the batch (the :SAME_AS gone, its
     :NOT_SAME_AS there), the :NOT_SAME_AS this command caused is lifted:
     only edges carrying its reviewer tag, between the pairs it demoted.
     A demotion is not a correction; nobody ruled these pairs different.
  3. The pair is proposed again, through actions.execute with a "flag"
     decision -- the consolidator's own proposal path -- so it waits in
     the review queue.

Pairs the fixed rule still asserts are untouched. Idempotent: a demoted
pair has no :SAME_AS left to find.

Usage::

    python -m src.consolidator.demote_company_authority --dry-run
    python -m src.consolidator.demote_company_authority --batch 100

Run it as its own Job, or a process with the consolidator's environment
(Neo4j, EVENTS_DATABASE_URL). A run that stops short exits 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import TextIO

from loguru import logger

from src.config import settings
from src.consolidator import actions, eventlog
from src.consolidator.rules.base import Decision
from src.consolidator.rules.company.authority_twin import CompanyAuthorityTwin, assert_reason

RULE = CompanyAuthorityTwin.name
REVIEWER = "demote_company_authority"
REASON = ("demoted: the fixed Company<->Authority rule only proposes this pair "
          "(owner's low-FPR bar, fontem/gitops#765); back in review")

#: Every assertion the rule made, with what the fixed rule decides on:
#: both nodes' properties and how many nodes of each label carry the name.
_SCAN = """
MATCH (c:Company)-[e:SAME_AS]-(a:Authority)
WHERE e.method = $rule OR e.rule = $rule
WITH DISTINCT c, a
RETURN c.gmr_id AS gmr_id, a.authority_id AS authority_id,
       c {.name, .country, .vat, .registered_as, .lei, .postal_code, .city} AS company,
       a {.name, .country, .national_id, .lei, .postal_code, .city, .town} AS authority,
       COUNT { MATCH (x:Company) WHERE x.name_clean = c.name_clean AND x.country = c.country }
         AS companies,
       COUNT { MATCH (y:Authority) WHERE y.name_clean = c.name_clean AND y.country = c.country }
         AS authorities
"""

#: How far the sink has got with a batch. Read only; the edge is bound to a
#: variable because test_merge_no_self_loops polices :SAME_AS writes by text.
_APPLIED = """
UNWIND $pairs AS p
MATCH (c:Company {gmr_id: p.gmr_id}), (a:Authority {authority_id: p.authority_id})
RETURN sum(CASE WHEN EXISTS { (c)-[s:SAME_AS]-(a) } THEN 1 ELSE 0 END) AS standing,
       sum(CASE WHEN EXISTS { (c)-[:NOT_SAME_AS {reviewer: $reviewer}]-(a) } THEN 1 ELSE 0 END)
         AS blocked
"""

_UNBLOCK = """
UNWIND $pairs AS p
MATCH (c:Company {gmr_id: p.gmr_id})-[n:NOT_SAME_AS {reviewer: $reviewer}]-
      (a:Authority {authority_id: p.authority_id})
DELETE n
RETURN count(n) AS lifted
"""

async def scan(driver, database: str) -> tuple[list[dict], int]:
    """(pairs to demote, assertions read)."""
    found: list[dict] = []
    n = 0
    async with driver.session(database=database) as session:
        result = await session.run(_SCAN, rule=RULE)
        async for rec in result:
            n += 1
            reason = assert_reason(rec["company"], rec["authority"],
                                   rec["companies"], rec["authorities"])
            if reason is None:
                found.append({
                    "gmr_id": rec["gmr_id"], "authority_id": rec["authority_id"],
                    "name": rec["company"].get("name"), "country": rec["company"].get("country"),
                    "companies": rec["companies"], "authorities": rec["authorities"],
                })
    return found, n


def _retract_rows(pairs: list[dict]) -> list[dict]:
    return [{
        "a_iri": actions.entity_iri("Company", p["gmr_id"]),
        "b_iri": actions.entity_iri("Authority", p["authority_id"]),
        "reason": REASON, "reviewer": REVIEWER, "retracted_method": RULE,
        "domain": "company",
    } for p in pairs]


async def _wait_applied(session, pairs: list[dict], timeout_s: float) -> bool:
    keys = [{"gmr_id": p["gmr_id"], "authority_id": p["authority_id"]} for p in pairs]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rec = await (await session.run(_APPLIED, pairs=keys, reviewer=REVIEWER)).single()
        if rec and rec["standing"] == 0 and rec["blocked"] == len(pairs):
            return True
        await asyncio.sleep(2)
    return False


async def _repropose(driver, database: str, pairs: list[dict]) -> None:
    for p in pairs:
        await actions.execute(driver, database, decision=Decision(
            rule_name=RULE, action="flag", source_id=p["gmr_id"],
            target_id=p["authority_id"], confidence=CompanyAuthorityTwin.confidence,
            entity_type="Company", target_type="Authority",
            details={"demoted": True},
        ))


async def demote(driver, database: str, pairs: list[dict], *, batch: int,
                 timeout_s: float = 300) -> tuple[int, bool]:
    """Batch by batch: retract, wait for the sink, lift the block, propose.
    Stops at the first batch that did not land. (pairs demoted, complete)."""
    done = 0
    async with driver.session(database=database) as session:
        for start in range(0, len(pairs), batch):
            chunk = pairs[start:start + batch]
            sent = await eventlog.emit_retract_same_as_many(_retract_rows(chunk))
            if sent != len(chunk):
                logger.error("demote: {s}/{n} RetractSameAs landed; stopping", s=sent, n=len(chunk))
                return done, False
            if not await _wait_applied(session, chunk, timeout_s):
                logger.error("demote: the sink did not apply the batch within {t}s; stopping "
                             "(re-run once it has: lifted blocks are idempotent)", t=timeout_s)
                return done, False
            keys = [{"gmr_id": p["gmr_id"], "authority_id": p["authority_id"]} for p in chunk]
            await session.run(_UNBLOCK, pairs=keys, reviewer=REVIEWER)
            await _repropose(driver, database, chunk)
            done += len(chunk)
            logger.info("demote: {d}/{t} pairs back in review", d=done, t=len(pairs))
    return done, True


async def run(dry_run: bool, batch: int, out: TextIO) -> bool:
    from src.consolidator.neo4j.client import close_driver, get_driver  # pylint: disable=import-outside-toplevel
    driver = await get_driver()
    try:
        pairs, read = await scan(driver, settings.neo4j_database)
        logger.info("{mode}: {r} assertions by {rule}, {d} to demote",
                    mode="DRY RUN" if dry_run else "scan", r=read, rule=RULE, d=len(pairs))
        demoted, complete = (0, True) if dry_run else await demote(
            driver, settings.neo4j_database, pairs, batch=batch)
        json.dump({"dry_run": dry_run, "assertions": read, "to_demote": len(pairs),
                   "demoted": demoted, "complete": complete, "pairs": pairs},
                  out, indent=2, ensure_ascii=False)
        out.write("\n")
        return complete
    finally:
        await close_driver()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--report", help="JSON report path (default: stdout)")
    args = parser.parse_args(argv)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as out:
            complete = asyncio.run(run(args.dry_run, args.batch, out))
    else:
        complete = asyncio.run(run(args.dry_run, args.batch, sys.stdout))
    if not complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
