"""Demote Authority <-> Authority name assertions the fixed rule would only propose.

exact_name_country_match_authority asserted every two TED buyers with one
cleaned name in one country. Most are one body spelled two ways, but a
generic name is many bodies: "Miejskie Przedsiębiorstwo Wodociągów i
Kanalizacji Sp. z o.o.", "Zakład Gospodarki Komunalnej", "Centre
Intercommunal d'Action Sociale", and, once accents are gone, Håbo and
Habo kommun. The owner's bar is that anything merged has a very low
false-positive rate (fontem/gitops#765), so the rule now asserts only on
a matching registry number, one NUTS-3 region, or a unique non-generic
name (rules/authority/name_gate.py), and proposes the rest.

This command finds the assertions the rule made and would not make now,
and turns each back into a proposal through demotion.demote: retract,
wait for the sink, lift the :NOT_SAME_AS the retraction caused, propose
again. Kept as they are, and counted in the report: pairs the rule still
asserts (with why) and pairs a person decided (the settled candidate
carries a reviewer).

The scan pages through authorities by authority_id (prod limits a
transaction to 90 s), reads each page's name groups in one more query,
and only reads; --dry-run stops there.

Usage::

    python -m src.consolidator.demote_authority_names --dry-run --report /tmp/r.json
    python -m src.consolidator.demote_authority_names --batch 100 --pause 2

Run it as its own Job, or a process with the consolidator's environment
(Neo4j, EVENTS_DATABASE_URL). A run that stops short exits 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TextIO

from loguru import logger

from src.config import settings
from src.consolidator import demotion
from src.consolidator.demotion import Demotion, Pace
from src.consolidator.rules.authority.basic import ExactNameCountryMatchAuthority
from src.consolidator.rules.authority.name_gate import gate

RULE = ExactNameCountryMatchAuthority.name
REVIEWER = "demote_authority_names"
REASON = ("demoted: exact_name_country_match_authority now asserts only on a registry "
          "number, one NUTS-3 region or a unique non-generic name (owner's low-FPR bar, "
          "fontem/gitops#765); back in review")
SPEC = Demotion(rule=RULE, reviewer=REVIEWER, reason=REASON,
                source_label="Authority", target_label="Authority")

_END = "￿"
#: The last authority_id of the next page.
_BOUNDARY = """
MATCH (a:Authority) WHERE a.authority_id > $after
RETURN a.authority_id AS id ORDER BY a.authority_id SKIP $skip LIMIT 1
"""
_PROPS = ".name, .name_clean, .country, .nuts, .national_id"
#: Every standing assertion of the rule from one page's start nodes, with
#: whether a person settled the pair.
_SCAN = f"""
MATCH (a:Authority)
WHERE a.authority_id > $after AND a.authority_id <= $upto
MATCH (a)-[e:SAME_AS]->(b:Authority)
WHERE coalesce(e.method, e.rule) = $rule AND a.authority_id <> b.authority_id
OPTIONAL MATCH (a)-[k:SAME_AS_CANDIDATE]-(b)
WITH a, b, collect(k.reviewer) AS reviewers
RETURN a.authority_id AS a_id, b.authority_id AS b_id, a {{{_PROPS}}} AS a,
       b {{{_PROPS}}} AS b, [r IN reviewers WHERE r IS NOT NULL][0] AS reviewer
"""
#: Every node carrying each of a page's names, read through the
#: name_clean range index.
_GROUPS = """
UNWIND $keys AS k
MATCH (x:Authority) WHERE x.name_clean = k[0] AND x.country = k[1]
RETURN k[0] AS name_clean, k[1] AS country, collect(x {.nuts, .national_id}) AS nodes
"""


@dataclass
class Scan:
    """What a scan found: pairs to demote, why pairs were kept, and a
    uniform random sample of the kept."""

    demote: list[dict] = field(default_factory=list)
    kept_why: Counter = field(default_factory=Counter)
    kept_sample: list[dict] = field(default_factory=list)
    sample_size: int = 500
    seen: set = field(default_factory=set)
    rng: random.Random = field(default_factory=lambda: random.Random(765))

    def keep(self, pair: dict, why: str) -> None:
        """Count a kept pair; reservoir-sample it."""
        self.kept_why[why] += 1
        n = sum(self.kept_why.values())
        if len(self.kept_sample) < self.sample_size:
            self.kept_sample.append({**pair, "kept": why})
        elif (slot := self.rng.randrange(n)) < self.sample_size:
            self.kept_sample[slot] = {**pair, "kept": why}

    @property
    def kept(self) -> int:
        return sum(self.kept_why.values())


def _key(props: dict) -> tuple[str, str]:
    return props.get("name_clean") or "", props.get("country") or ""


def _pair(row: dict, group: list[dict]) -> dict:
    a, b = row["a"], row["b"]
    return {"source_id": row["a_id"], "target_id": row["b_id"],
            "a_name": a.get("name"), "b_name": b.get("name"), "country": a.get("country"),
            "a_nuts": a.get("nuts"), "b_nuts": b.get("nuts"),
            "a_national_id": a.get("national_id"), "b_national_id": b.get("national_id"),
            "authorities_with_name": len(group)}


def classify(row: dict, group: list[dict], scan: Scan) -> None:
    """File one scanned pair: kept (with why) or to demote (with why)."""
    pair = _pair(row, group)
    reason, hold = gate(row["a"], row["b"], group or [row["a"], row["b"]])
    if reason:
        scan.keep(pair, reason)
    elif row.get("reviewer"):
        scan.keep(pair, "reviewed")
    else:
        scan.demote.append({**pair, "reason": hold,
                            "confidence": ExactNameCountryMatchAuthority.confidence,
                            "details": {"propose_reason": hold}})


async def _pages(session, page: int):
    """(after, upto] authority_id ranges of `page` authorities each, in order."""
    after = ""
    while True:
        result = await session.run(_BOUNDARY, after=after, skip=page - 1)
        rec = await result.single()
        upto = rec["id"] if rec else _END
        yield after, upto
        if rec is None:
            return
        after = upto


async def scan_graph(driver, database: str, page: int = 25_000,
                     kept_sample: int = 500) -> Scan:
    """Read every standing assertion of the rule, page by page, with the
    name groups its pairs belong to. Each page is read in full before the
    next query: one open result per session."""
    out = Scan(sample_size=kept_sample)
    async with driver.session(database=database) as session:
        async for after, upto in _pages(session, page):
            result = await session.run(_SCAN, rule=RULE, after=after, upto=upto)
            rows = []
            for rec in [dict(r) async for r in result]:
                key = frozenset((rec["a_id"], rec["b_id"]))
                if key not in out.seen:
                    out.seen.add(key)
                    rows.append(rec)
            if not rows:
                continue
            keys = sorted({_key(r["a"]) for r in rows})
            result = await session.run(_GROUPS, keys=[list(k) for k in keys])
            groups = {(g["name_clean"], g["country"]): g["nodes"]
                      for g in [dict(r) async for r in result]}
            for row in rows:
                classify(row, groups.get(_key(row["a"]), []), out)
    return out


def report(scan: Scan, *, dry_run: bool, outcome: tuple[int, bool]) -> dict:
    """Counts, every pair to demote, and a random sample of the kept."""
    demoted, complete = outcome
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "rule": RULE,
        "counts": {
            "assertions": len(scan.seen),
            "kept": dict(scan.kept_why),
            "to_demote": dict(Counter(p["reason"] for p in scan.demote)),
            "demoted": demoted,
        },
        "complete": complete,
        "demote": scan.demote,
        "kept_sample": scan.kept_sample,
    }


def _propose_stranded(_a: dict, _b: dict) -> tuple[float, dict]:
    return ExactNameCountryMatchAuthority.confidence, {"propose_reason": "interrupted"}


async def run(opts: argparse.Namespace, out: TextIO) -> bool:
    """Scan, optionally demote, write the report. True when complete."""
    from src.consolidator.neo4j.client import close_driver, get_driver  # pylint: disable=import-outside-toplevel
    driver = await get_driver()
    db = settings.neo4j_database
    try:
        if not opts.dry_run:
            await demotion.repair_stranded(driver, db, SPEC, _propose_stranded)
        scan = await scan_graph(driver, db, opts.page, opts.kept_sample)
        logger.info("{mode}: {n} assertions by {rule}; {k} kept, {d} to demote",
                    mode="DRY RUN" if opts.dry_run else "scan", n=len(scan.seen), rule=RULE,
                    k=scan.kept, d=len(scan.demote))
        outcome = (0, True) if opts.dry_run else await demotion.demote(
            driver, db, SPEC, scan.demote, batch=opts.batch,
            pace=Pace(batch=opts.batch, pause=opts.pause))
        json.dump(report(scan, dry_run=opts.dry_run, outcome=outcome),
                  out, indent=1, ensure_ascii=False)
        out.write("\n")
        return outcome[1]
    finally:
        await close_driver()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true", help="scan and report; change nothing")
    parser.add_argument("--batch", type=int, default=100, help="pairs per RetractSameAs batch")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between batches")
    parser.add_argument("--page", type=int, default=25_000,
                        help="authorities per scan transaction (prod limits one to 90 s)")
    parser.add_argument("--kept-sample", type=int, default=500,
                        help="kept pairs to list in the report, at random")
    parser.add_argument("--report", help="JSON report path (default: stdout)")
    args = parser.parse_args(argv)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as out:
            complete = asyncio.run(run(args, out))
    else:
        complete = asyncio.run(run(args, sys.stdout))
    if not complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
