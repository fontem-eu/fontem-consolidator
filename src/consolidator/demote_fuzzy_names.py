"""Demote fuzzy-name assertions the fixed rule would only propose.

fuzzy_name_same_country asserted every pair whose normalised names
scored Jaro-Winkler >= 0.97. Latvia's register load showed what that
lets through (prod, 2026-11-23): 15 of 57 new assertions were two
companies -- "A Tehnika" / "AD TEHNIKA", "GP Projects" / "GPT Projects",
"MOOZ!" with two different register numbers. The owner's bar is that
anything merged has a very low false-positive rate, so the rule now
asserts only the SAME name (legal form, punctuation, quotes, case and
diacritics aside) with no identifier conflict, and proposes the rest
(rules/company/fuzzy.py `demotion_reason`, `review_cap`).

This command finds the assertions the rule made and would not make now,
and turns each back into a proposal through demotion.demote: retract,
wait for the sink, lift the :NOT_SAME_AS the retraction caused, propose
again. An identifier conflict is proposed with the conflict recorded, so
the reviewer sees why.

Kept as they are, and listed in the report:
  - pairs the rule still asserts: the same name, no identifier conflict,
    and no other registered firm the name could mean (fuzzy.ambiguous_name);
  - pairs two hard identifiers tie together: the same LEI, VAT, CIK, or
    register number (+ country), or one's VAT being the other's register
    number (identifiers.register_number_in_vat);
  - pairs a person decided: the settled candidate carries a reviewer.

The scan pages through companies by gmr_id, one index range per
transaction (prod limits a transaction to 90 s and holds 1.07M fuzzy
:SAME_AS), and only reads; --dry-run stops there.

Usage::

    python -m src.consolidator.demote_fuzzy_names --dry-run --report /tmp/r.json
    python -m src.consolidator.demote_fuzzy_names --batch 200
    python -m src.consolidator.demote_fuzzy_names --batch 200 --pause 1 \
        --window 09:45-19:30 --tz Europe/Lisbon --no-pairs

--window makes one process work through daytime windows: outside the
window it sleeps; each window starts by finishing pairs an interrupted run
left blocked (demotion.repair_stranded), scans afresh and demotes until
the window closes; it exits once a scan finds nothing left to demote. A
killed run is resumed by starting it again. --no-pairs keeps the 300k
demoted pairs out of the report (prod: the Job's log).

--different-only demotes only the pairs the rule's evidence says are two
firms (DIFFERENT_REASONS): identifiers or numbers that disagree, another
country, or names too far apart for the rule to propose them
(fuzzy.names_far_apart). The rest it would demote -- a near variant of the
name, a name other firms carry, one word -- are kept and counted as
"not_different:<reason>". Prod, 2026-12-20: a record found by its VAT
takes the name of the last notice, and the links drawn under its old name
joined, for one, Philips Polska and Siemens Healthcare.

--restore FILE asserts again the pairs a JSON file lists (source_id,
target_id), through demotion.restore: for pairs a run demoted by mistake.
It scans nothing.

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
from datetime import datetime, time as dtime, timedelta, timezone
from typing import TextIO
from zoneinfo import ZoneInfo

from loguru import logger
from rapidfuzz.distance import JaroWinkler

from src.config import settings
from src.consolidator import demotion
from src.consolidator.demotion import Demotion
from src.consolidator.retract_number_conflicts import _pages, corroborated
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.fuzzy import (
    NAMES_DIFFER_CONFIDENCE,
    SINGLE_TOKEN_CONFIDENCE,
    FuzzyNameSameCountry,
    _normalise,
    ambiguous_name,
    demotion_reason,
    names_far_apart,
    read_relatives,
    relatives_prefix,
    same_company_name,
)
from src.consolidator.rules.conflict import find_conflict, vat_register_agrees

RULE = FuzzyNameSameCountry.name
REVIEWER = "demote_fuzzy_names"
REASON = ("demoted: fuzzy_name_same_country now asserts only the same name with no "
          "identifier conflict (owner's low-FPR bar, fontem/gitops#765); back in review")
SPEC = Demotion(rule=RULE, reviewer=REVIEWER, reason=REASON)

#: Demotion reasons that say the two records are two firms, whatever the
#: rest of the class says; names_differ only when the names are far apart.
DIFFERENT_REASONS = frozenset({"identifier_conflict", "numbers_differ", "country_differs"})

_PROPS = ".name, .name_clean, .country, .lei, .vat, .cik, .registered_as"
#: Every standing assertion of the rule, read once from its start node,
#: with whether a person settled the pair.
_SCAN = f"""
MATCH (a:Company)
WHERE a.gmr_id > $after AND a.gmr_id <= $upto
MATCH (a)-[e:SAME_AS]->(b:Company)
WHERE coalesce(e.method, e.rule) = $rule
  AND a.gmr_id <> b.gmr_id
  AND NOT EXISTS {{ (a)-[:NOT_SAME_AS]-(b) }}
OPTIONAL MATCH (a)-[k:SAME_AS_CANDIDATE]-(b)
WITH a, b, e, collect(k.reviewer) AS reviewers
RETURN a.gmr_id AS a_id, b.gmr_id AS b_id, a {{{_PROPS}}} AS a, b {{{_PROPS}}} AS b,
       e.confidence AS confidence, [r IN reviewers WHERE r IS NOT NULL][0] AS reviewer
"""


@dataclass
class Scan:
    """What a scan found: pairs to demote, why pairs were kept, and a
    uniform random sample of the kept (prod keeps ~1M; listing them all
    would not fit a workstation)."""

    demote: list[dict] = field(default_factory=list)
    kept_why: Counter = field(default_factory=Counter)
    kept_sample: list[dict] = field(default_factory=list)
    sample_size: int = 500
    different_only: bool = False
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


def _tied(a: dict, b: dict) -> str | None:
    """The hard identifier both nodes share, if any."""
    hard = corroborated({
        "a_lei": a.get("lei"), "b_lei": b.get("lei"),
        "a_vat": a.get("vat"), "b_vat": b.get("vat"),
        "a_reg": a.get("registered_as"), "b_reg": b.get("registered_as"),
        "a_country": a.get("country"), "b_country": b.get("country"),
    })
    if hard:
        return hard
    return "vat_registered_as" if vat_register_agrees(a, b) else None


def proposal(a: dict, b: dict, reason: str) -> tuple[float, dict]:
    """The confidence and details a demoted pair is proposed with."""
    sim = JaroWinkler.normalized_similarity(_normalise(a.get("name") or ""),
                                            _normalise(b.get("name") or ""))
    cap = SINGLE_TOKEN_CONFIDENCE if reason == "single_token" else NAMES_DIFFER_CONFIDENCE
    details: dict = {"jw_similarity": sim, "demotion_reason": reason}
    if reason == "identifier_conflict":
        prop, left, right = find_conflict(Entity("Company", "a", a),
                                          Candidate(Entity("Company", "b", b), {}))
        details.update(conflict=True, conflicting_property=prop, left=left, right=right)
    return min(sim, cap), details


def _pair(row: dict) -> dict:
    a, b = row["a"], row["b"]
    return {"source_id": row["a_id"], "target_id": row["b_id"],
            "a_name": a.get("name"), "b_name": b.get("name"), "country": a.get("country"),
            "a_ids": {k: a.get(k) for k in ("lei", "vat", "registered_as") if a.get(k)},
            "b_ids": {k: b.get(k) for k in ("lei", "vat", "registered_as") if b.get(k)},
            "asserted_confidence": row.get("confidence")}


def classify(row: dict, scan: Scan, relatives: list[dict] | None = None) -> None:
    """File one scanned pair: kept (with why) or to demote (with why and
    the proposal it becomes). `relatives` are the pair's
    (fuzzy.RELATIVES_QUERY) when it has one name; None there reads as
    "relatives_unread", as the rule fails closed."""
    a, b = row["a"], row["b"]
    pair = _pair(row)
    ambiguity = None
    if same_company_name(a, b):
        ambiguity = "relatives_unread" if relatives is None else ambiguous_name(a, b, relatives)
    reason = demotion_reason(a, b, ambiguity=ambiguity)
    kept = "asserted" if reason is None else None
    if kept is None and reason != "identifier_conflict":
        tie = _tied(a, b)
        kept = f"shared_{tie}" if tie else None
    if kept is None and row.get("reviewer"):
        kept = "reviewed"
    if kept is None and scan.different_only and not different(a, b, reason):
        kept = f"not_different:{reason}"
    if kept:
        scan.keep(pair, kept)
        return
    confidence, details = proposal(a, b, reason)
    scan.demote.append({**pair, "reason": reason, "confidence": confidence, "details": details})


def different(a: dict, b: dict, reason: str) -> bool:
    """Does the reason a pair is demoted say the records are two firms?
    (--different-only.)"""
    if reason in DIFFERENT_REASONS:
        return True
    return reason == "names_differ" and names_far_apart(
        a.get("name") or "", b.get("name") or "", a.get("country"))


async def classify_page(session, rows: list[dict], scan: Scan) -> None:
    """Classify one page of scanned edges, each pair once; the pairs with
    one name have their relatives read in one query first."""
    fresh = []
    for row in rows:
        key = frozenset((row["a_id"], row["b_id"]))
        if key not in scan.seen:
            scan.seen.add(key)
            fresh.append(row)
    asks = [{"key": f"{row['a_id']}|{row['b_id']}",
             "prefix": relatives_prefix(row["a"], row["b"]), "country": row["a"].get("country")}
            for row in fresh if same_company_name(row["a"], row["b"])]
    relatives = await read_relatives(session, asks) if asks else {}
    for row in fresh:
        classify(row, scan, relatives.get(f"{row['a_id']}|{row['b_id']}"))


async def scan_graph(driver, database: str, page: int = 10_000,  # pylint: disable=too-many-arguments
                     kept_sample: int = 500, *, different_only: bool = False) -> Scan:
    """Read every standing assertion of the rule, page by page. Each page's
    rows are read in full before the next query: one open result per
    session."""
    out = Scan(sample_size=kept_sample, different_only=different_only)
    async with driver.session(database=database) as session:
        async for after, upto in _pages(session, page):
            result = await session.run(_SCAN, rule=RULE, after=after, upto=upto)
            rows = [dict(rec) async for rec in result]
            await classify_page(session, rows, out)
    return out


def report(scan: Scan, *, dry_run: bool, outcome: tuple[int, bool]) -> dict:
    """Counts, every pair to demote, and a random sample of the kept."""
    demoted, complete = outcome
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "different_only": scan.different_only,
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


def next_window(now: datetime, start: dtime, end: dtime) -> tuple[datetime, datetime]:
    """The work window `now` is in, or the next one: (opens, closes), in
    `now`'s timezone. A window closed for today opens again tomorrow."""
    day = now.date()
    opens = datetime.combine(day, start, now.tzinfo)
    closes = datetime.combine(day, end, now.tzinfo)
    if now >= closes:
        opens, closes = opens + timedelta(days=1), closes + timedelta(days=1)
    return max(opens, now), closes


def _parse_window(text: str) -> tuple[dtime, dtime]:
    start, end = (dtime.fromisoformat(t.strip()) for t in text.split("-"))
    if end <= start:
        raise ValueError(f"--window {text}: the window must close after it opens")
    return start, end


def _zone(name: str):
    """The window's timezone. "UTC" needs no tz database, which the image
    does not carry (Chainguard python has no /usr/share/zoneinfo and
    tzdata is not installed): Lisbon is UTC until the end of March."""
    if name.upper() in ("UTC", "Z"):
        return timezone.utc
    return ZoneInfo(name)


def _propose_stranded(a: dict, b: dict) -> tuple[float, dict]:
    reason = demotion_reason(a, b) or "interrupted"
    return proposal(a, b, reason)


async def run_once(driver, opts: argparse.Namespace, out: TextIO,
                   until: float | None = None) -> bool:
    """Repair, scan, demote (until `until`), write the report. True when
    nothing is left to demote."""
    if not opts.dry_run:
        await demotion.repair_stranded(driver, settings.neo4j_database, SPEC, _propose_stranded)
    scan = await scan_graph(driver, settings.neo4j_database, opts.page, opts.kept_sample,
                            different_only=opts.different_only)
    logger.info("{mode}: {n} assertions by {rule}; {k} kept, {d} to demote",
                mode="DRY RUN" if opts.dry_run else "scan", n=len(scan.seen), rule=RULE,
                k=scan.kept, d=len(scan.demote))
    outcome = (0, True) if opts.dry_run else await demotion.demote(
        driver, settings.neo4j_database, SPEC, scan.demote, batch=opts.batch,
        pace=demotion.Pace(batch=opts.batch, pause=opts.pause, until=until))
    rep = report(scan, dry_run=opts.dry_run, outcome=outcome)
    if opts.no_pairs:
        rep.pop("demote")
    json.dump(rep, out, indent=1, ensure_ascii=False)
    out.write("\n")
    out.flush()
    return outcome[1]


RESTORED = ("asserted again: demote_fuzzy_names --different-only took the pair back "
            "for words after the legal form alone (2026-12-20)")


def read_pairs(path: str) -> list[dict]:
    """The pairs a --restore file lists, keys only."""
    with open(path, encoding="utf-8") as f:
        return [{"source_id": p["source_id"], "target_id": p["target_id"]} for p in json.load(f)]


async def run_restore(driver, path: str, out: TextIO) -> bool:
    """--restore: assert again the pairs the file lists. True when every
    batch landed."""
    pairs = read_pairs(path)
    asserted, proposed = await demotion.restore(
        driver, settings.neo4j_database, SPEC, pairs,
        confidence=FuzzyNameSameCountry.auto_merge_threshold, reason=RESTORED)
    complete = asserted + proposed == len(pairs)
    json.dump({"restore": path, "pairs": len(pairs), "asserted": asserted,
               "proposed": proposed, "complete": complete}, out)
    out.write("\n")
    return complete


async def run(opts: argparse.Namespace, out: TextIO) -> bool:
    """Once, or window by window until nothing is left. True when complete."""
    from src.consolidator.neo4j.client import close_driver, get_driver  # pylint: disable=import-outside-toplevel
    driver = await get_driver()
    try:
        if getattr(opts, "restore", None):
            return await run_restore(driver, opts.restore, out)
        if not opts.window:
            return await run_once(driver, opts, out)
        start, end = _parse_window(opts.window)
        tz = _zone(opts.tz)
        while True:
            opens, closes = next_window(datetime.now(tz), start, end)
            wait = (opens - datetime.now(tz)).total_seconds()
            if wait > 0:
                logger.info("demote: outside the window; resuming at {t}", t=opens.isoformat())
                await asyncio.sleep(wait)
            if await run_once(driver, opts, out, until=closes.timestamp()):
                return True
    finally:
        await close_driver()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true", help="scan and report; change nothing")
    parser.add_argument("--batch", type=int, default=200, help="pairs per RetractSameAs batch")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to rest between batches")
    parser.add_argument("--window", help="work only between these local times, e.g. 09:45-19:30")
    parser.add_argument("--tz", default="Europe/Lisbon", help="the window's timezone")
    parser.add_argument("--no-pairs", action="store_true",
                        help="leave the demoted pairs out of the report")
    parser.add_argument("--different-only", action="store_true",
                        help="demote only pairs the evidence says are two firms")
    parser.add_argument("--restore", metavar="FILE",
                        help="assert again the pairs a JSON file lists; scan nothing")
    parser.add_argument("--page", type=int, default=10_000,
                        help="companies per scan transaction (prod limits one to 90 s)")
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
