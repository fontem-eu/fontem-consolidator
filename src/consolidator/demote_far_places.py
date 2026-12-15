"""Send back to review the name links between records far apart.

A supplier that gives no number in its notices is a record of its name, and
the name rules linked 169,100 such TED records to a registered company, or
to another record, by the name alone (prod, 2026-12-14). Roughly 1 to 5% of
those links are a namesake. The owner's call (2026-12-14): keep the link
where the places agree, send it to review where they are far apart. The
places came with the records' notice profiles (fontem-api
load_ted_company_profiles); place_check refuses new such links, and this
command finds the ones already standing.

A pair is demoted when a name rule (place_check.NAME_RULES) asserted it, one
end has no number, and the two ends, each read as itself and the members of
its class that carry a number, have no town and no postcode area in common
(places.far_apart). Kept: pairs whose places agree or are not known, and
pairs a person decided. A demoted pair is retracted, its block lifted and
proposed again with both sides' places (demotion.demote), so it waits in
review; nothing is deleted.

The scan pages through companies by gmr_id (prod limits a transaction to
90 s) and only reads; --dry-run stops there and prints what it would do.

Usage::

    python -m src.consolidator.demote_far_places --dry-run --sample 40
    python -m src.consolidator.demote_far_places --batch 200 --pause 1

Run it as its own Job, or a process with the consolidator's environment
(Neo4j, EVENTS_DATABASE_URL). A run that stops short exits 1; run it again.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from loguru import logger

from src.config import settings
from src.consolidator import demotion, place_check
from src.consolidator.demotion import Demotion
from src.consolidator.retract_number_conflicts import _pages

REVIEWER = "demote_far_places"
REASON = "demoted: a name link between records far apart (no town or postcode area in common)"

#: The name links of a page's records without a number, with whether a
#: person decided the pair.
_SCAN = """
MATCH (a:Company)
WHERE a.gmr_id > $after AND a.gmr_id <= $upto
  AND a.lei IS NULL AND a.vat IS NULL AND a.registered_as IS NULL AND a.cik IS NULL
MATCH (a)-[e:SAME_AS]-(b:Company)
WHERE coalesce(e.method, e.rule) IN $rules AND a.gmr_id <> b.gmr_id
  AND NOT EXISTS { (a)-[:NOT_SAME_AS]-(b) }
OPTIONAL MATCH (a)-[k:SAME_AS_CANDIDATE]-(b)
WITH a, b, e, [r IN collect(k.reviewer) WHERE r IS NOT NULL][0] AS reviewer
RETURN a.gmr_id AS a_id, b.gmr_id AS b_id,
       startNode(e).gmr_id AS source_id, endNode(e).gmr_id AS target_id,
       coalesce(e.method, e.rule) AS rule, coalesce(e.confidence, 0.95) AS confidence,
       reviewer, a.country AS country, a.name AS a_name, b.name AS b_name
"""
#: Pairs read per query.
_PAIR_CHUNK = 200


@dataclass
class Scan:
    """What a scan found."""

    demote: list[dict] = field(default_factory=list)
    kept: Counter = field(default_factory=Counter)
    seen: set = field(default_factory=set)


def spec(rule: str) -> Demotion:
    """The demotion of one rule's pairs."""
    return Demotion(rule=rule, reviewer=REVIEWER, reason=REASON)


async def _places(session, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for start in range(0, len(pairs), _PAIR_CHUNK):
        out.update(await place_check.read(session, pairs[start:start + _PAIR_CHUNK]))
    return out


def judge(row: dict, read: dict[tuple[str, str], dict], scan: Scan) -> None:
    """File one scanned pair: demote it, or count why it stays."""
    key = frozenset((row["source_id"], row["target_id"]))
    if key in scan.seen:
        return
    scan.seen.add(key)
    if row["reviewer"]:
        scan.kept["a person decided"] += 1
        return
    held = read.get((row["a_id"], row["b_id"]))
    if held is None:
        scan.kept["not read"] += 1
        return
    apart = place_check.judge(held)
    if apart is None:
        scan.kept["places agree or unknown"] += 1
        return
    scan.demote.append({
        "source_id": row["source_id"], "target_id": row["target_id"], "rule": row["rule"],
        "confidence": row["confidence"], "country": row["country"],
        "names": (row["a_name"], row["b_name"]),
        "details": {"conflict": True, "conflicting_property": place_check.PLACES,
                    "left": apart[0], "right": apart[1]},
    })


async def scan_graph(driver, database: str, page: int) -> Scan:
    """Every standing name link of a record without a number, judged."""
    scan = Scan()
    async with driver.session(database=database) as session:
        async for after, upto in _pages(session, page):
            result = await session.run(_SCAN, after=after, upto=upto,
                                       rules=sorted(place_check.NAME_RULES))
            rows = [dict(r) async for r in result]
            if not rows:
                continue
            read = await _places(session, sorted({(r["a_id"], r["b_id"]) for r in rows}))
            for row in rows:
                judge(row, read, scan)
            logger.info("scan: up to {u}: {d} to demote, kept {k}", u=upto[:8],
                        d=len(scan.demote), k=dict(scan.kept))
    return scan


def report(scan: Scan, sample: int) -> None:
    """What the scan found, with a sample of the pairs to demote."""
    by = Counter((p["rule"], p["country"]) for p in scan.demote)
    print(f"to demote: {len(scan.demote)}; kept: {dict(scan.kept)}")
    for (rule, country), n in by.most_common(25):
        print(f"  {rule:28s} {country or '?':4s} {n}")
    step = max(1, len(scan.demote) // max(sample, 1))
    for p in scan.demote[::step][:sample]:  # spread over the scan's gmr_id order
        print(f"  {p['names'][0]!r} [{p['details']['left']}]  ~  "
              f"{p['names'][1]!r} [{p['details']['right']}]")


async def run(opts: argparse.Namespace) -> bool:
    """Scan, report and (unless a dry run) demote. True when complete."""
    from src.consolidator.neo4j.client import close_driver, get_driver  # pylint: disable=import-outside-toplevel
    driver = await get_driver()
    database = settings.neo4j_database
    try:
        for rule in sorted(place_check.NAME_RULES):
            await demotion.repair_stranded(driver, database, spec(rule),
                                           lambda _a, _b: (0.9, {"demoted": True}))
        scan = await scan_graph(driver, database, opts.page)
        report(scan, opts.sample)
        if opts.dry_run:
            return True
        groups: dict[str, list[dict]] = defaultdict(list)
        for pair in scan.demote[:opts.limit]:
            groups[pair["rule"]].append(pair)
        complete = True
        for rule, pairs in groups.items():
            done, ok = await demotion.demote(
                driver, database, spec(rule), pairs, batch=opts.batch,
                pace=demotion.Pace(batch=opts.batch, pause=opts.pause))
            logger.info("demote: {r}: {d}/{n} back in review", r=rule, d=done, n=len(pairs))
            complete = complete and ok
        return complete
    finally:
        await close_driver()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true", help="scan and report; change nothing")
    parser.add_argument("--batch", type=int, default=200, help="pairs per RetractSameAs batch")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to rest between batches")
    parser.add_argument("--limit", type=int, default=None, help="demote at most this many pairs")
    parser.add_argument("--sample", type=int, default=30, help="pairs to show")
    parser.add_argument("--page", type=int, default=10_000,
                        help="companies per scan transaction (prod limits one to 90 s)")
    args = parser.parse_args(argv)
    if not asyncio.run(run(args)):
        sys.exit(1)


if __name__ == "__main__":
    main()
