"""Split the SAME_AS classes that hold two companies.

Rules link pairs, and a class is everything the links join. So a class can
hold two companies that nobody compared: "SASU Renovation Services" and
"Renovation Services" are two firms by their SIREN, joined through a record
that has the name alone. actions.py no longer makes such a class (it asks
class_conflict first); this command takes the older ones apart.

For each class whose official numbers contradict each other
(company_numbers.contradiction):

  1. Its records are joined again, link by link, the best founded first:
     what a person decided, then identifiers, the models, GLEIF's successors,
     and names, the same name before a similar one. A link that would put two
     contradicting numbers into one part is left out.
  2. The links between the parts that result go back to review, through
     demotion.demote: retracted, and proposed again with the two numbers.
     Nothing is ruled different; the parts may be joined by a reviewer.

A class that a person's own decisions join against the numbers is reported
and left alone.

The classes are found in memory with the graph library (prod: 16 s for
768,000 companies); following the links from each record would not end.

Usage::

    python -m src.consolidator.split_classes --dry-run --report /tmp/r.json
    python -m src.consolidator.split_classes --batch 200

Idempotent: a second run finds what the first left. Run it as its own Job
with the consolidator's environment (Neo4j, EVENTS_DATABASE_URL). A run that
stops short exits 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from loguru import logger

from src.config import settings
from src.consolidator import demotion
from src.consolidator.class_conflict import CLASS_NUMBERS, MAX_CLASS
from src.consolidator.company_numbers import Number, contradiction, official_numbers

REVIEWER = "split-classes"
REASON = "the two sides of this link carry two companies' official numbers"
#: A proposal's confidence: under the line above which a rule asserts.
REVIEW_CONFIDENCE = 0.95

#: How well founded a rule's link is; a similar name (any other rule) least.
_STRENGTH = {
    "exact_lei_match": 6, "exact_vat_match": 5, "exact_cik_match": 5,
    "exact_register_number_match": 5, "ml_company_match": 4, "ml_same_name_match": 4,
    "sanction_company_review": 4, "successor_lei_match": 3,
}
_A_PERSONS = 10

GRAPH = "split_same_as_classes"
_DROP = "CALL gds.graph.drop($graph, false) YIELD graphName RETURN graphName"
#: Reads: the edge is bound as `link`, since test_merge_no_self_loops polices
#: :SAME_AS writes by text.
_PROJECT = """
MATCH (a:Company)-[link:SAME_AS]->(b:Company)
WITH gds.graph.project($graph, a, b, {}, {undirectedRelationshipTypes: ['*']}) AS g
RETURN g.nodeCount AS nodes
"""
_NUMBERED = """
CALL gds.wcc.stream($graph) YIELD nodeId, componentId
WITH componentId AS class, gds.util.asNode(nodeId) AS c
WHERE c.vat IS NOT NULL OR c.registered_as IS NOT NULL
RETURN class, c.gmr_id AS id, c.vat AS vat, c.registered_as AS registered_as,
       c.country AS country
"""
_CLASS = """
MATCH (first:Company {gmr_id: $id})
CALL apoc.path.subgraphNodes(first, {relationshipFilter: 'SAME_AS',
     labelFilter: '+Company', limit: $max_class}) YIELD node
RETURN node.gmr_id AS id, node.name AS name, node.vat AS vat,
       node.registered_as AS registered_as, node.country AS country
"""
_LINKS = """
MATCH (a:Company)-[link:SAME_AS]->(b:Company)
WHERE a.gmr_id IN $ids AND b.gmr_id IN $ids
OPTIONAL MATCH (a)-[c:SAME_AS_CANDIDATE]-(b) WHERE c.reviewer IS NOT NULL
RETURN a.gmr_id AS source_id, b.gmr_id AS target_id, link.rule AS rule,
       link.confidence AS confidence, count(c) > 0 AS a_persons
"""


def _folded(name: str | None) -> str:
    return re.sub(r"\W+", "", (name or "").lower())


class _Parts:
    """The parts a class falls into, with the numbers each holds."""

    def __init__(self, numbers: dict[str, frozenset[Number]]) -> None:
        self._parent = {record: record for record in numbers}
        self._numbers = {record: set(held) for record, held in numbers.items()}

    def of(self, record: str) -> str:
        """The part a record is in."""
        while self._parent[record] != record:
            self._parent[record] = self._parent[self._parent[record]]
            record = self._parent[record]
        return record

    def numbers(self, record: str) -> set[Number]:
        """The numbers of the part a record is in."""
        return self._numbers[self.of(record)]

    def join(self, a: str, b: str) -> bool:
        """Join two parts; False if their numbers forbid it."""
        a, b = self.of(a), self.of(b)
        if a != b:
            if contradiction(self._numbers[a] | self._numbers[b]):
                return False
            self._parent[a] = b
            self._numbers[b] |= self._numbers[a]
        return True


def divide(members: dict[str, dict], links: list[dict]) -> tuple[_Parts, list[dict]]:
    """The class taken apart, and the links that run between its parts."""
    def order(link: dict) -> tuple:
        a, b = members[link["source_id"]], members[link["target_id"]]
        return (-(_A_PERSONS if link["a_persons"] else _STRENGTH.get(link["rule"], 1)),
                _folded(a["name"]) != _folded(b["name"]), -(link["confidence"] or 0),
                link["source_id"], link["target_id"])

    parts = _Parts({record: official_numbers(m) for record, m in members.items()})
    for link in sorted(links, key=order):
        parts.join(link["source_id"], link["target_id"])
    return parts, [link for link in links
                   if parts.of(link["source_id"]) != parts.of(link["target_id"])]


@dataclass
class Plan:
    """What a run would do: the links to take back, by the rule that made them."""

    demote: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    classes: int = 0
    examples: list[dict] = field(default_factory=list)
    a_persons: list[dict] = field(default_factory=list)

    def add(self, members: dict[str, dict], links: list[dict]) -> None:
        """Plan one contradictory class."""
        parts, between = divide(members, links)
        decided = [link for link in between if link["a_persons"]]
        if decided:
            self.a_persons += decided
            return
        self.classes += 1
        for link in between:
            clash = contradiction(
                parts.numbers(link["source_id"]) | parts.numbers(link["target_id"]))
            details = {"conflict": True, "conflicting_property": CLASS_NUMBERS,
                       "left": clash[1], "right": clash[2]} if clash else {}
            self.demote[link["rule"]].append({
                "source_id": link["source_id"], "target_id": link["target_id"],
                "confidence": REVIEW_CONFIDENCE, "details": details})
        by_part = defaultdict(list)
        for record, member in members.items():
            by_part[parts.of(record)].append(member["name"])
        self.examples.append({
            "parts": sorted(([len(names), names[0], sorted(n for _, n in parts.numbers(part))]
                             for part, names in by_part.items()), reverse=True),
            "links_cut": len(between)})

    def summary(self) -> dict:
        """Counts for the report and the log."""
        return {"classes": self.classes,
                "links": {rule: len(pairs) for rule, pairs in sorted(self.demote.items())},
                "parts": dict(Counter(len(e["parts"]) for e in self.examples)),
                "left_to_a_person": len(self.a_persons)}


def contradictory(rows: Iterable[dict]) -> list[str]:
    """One record of each class whose official numbers contradict."""
    held: dict[int, set[Number]] = defaultdict(set)
    record: dict[int, str] = {}
    for row in rows:
        numbers = official_numbers(row)
        if numbers:
            held[row["class"]] |= numbers
            record[row["class"]] = row["id"]
    return sorted(record[c] for c, numbers in held.items() if contradiction(numbers))


async def _rows(session, query: str, **params) -> list[dict]:
    result = await session.run(query, **params)
    return [dict(record) async for record in result]


async def plan(driver, database: str) -> Plan:
    """Read the classes and plan their division. Writes nothing but the
    graph library's copy in memory, which it drops."""
    made = Plan()
    async with driver.session(database=database) as session:
        await _rows(session, _DROP, graph=GRAPH)
        try:
            await _rows(session, _PROJECT, graph=GRAPH)
            found = contradictory(await _rows(session, _NUMBERED, graph=GRAPH))
        finally:
            await _rows(session, _DROP, graph=GRAPH)
        for record in found:
            members = {m["id"]: m for m in await _rows(
                session, _CLASS, id=record, max_class=MAX_CLASS)}
            made.add(members, await _rows(session, _LINKS, ids=sorted(members)))
    return made


async def run(opts: argparse.Namespace, out) -> bool:
    """Plan, report, and (unless --dry-run) split. False if it stopped short."""
    from src.consolidator.neo4j.client import close_driver, get_driver  # pylint: disable=import-outside-toplevel
    driver = await get_driver()
    complete = True
    try:
        made = await plan(driver, settings.neo4j_database)
        logger.info("split_classes: {s}", s=made.summary())
        json.dump({**made.summary(), "dry_run": opts.dry_run, "examples": made.examples,
                   "a_persons": made.a_persons}, out, ensure_ascii=False, indent=1)
        if opts.dry_run:
            return True
        for rule, pairs in sorted(made.demote.items()):
            spec = demotion.Demotion(rule=rule, reviewer=REVIEWER, reason=REASON)
            done, complete = await demotion.demote(
                driver, settings.neo4j_database, spec, pairs, batch=opts.batch)
            logger.info("split_classes: {r}: {d}/{t} links back in review",
                        r=rule, d=done, t=len(pairs))
            if not complete:
                break
    finally:
        await close_driver()
    return complete


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (module doc)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true", help="plan and report; change nothing")
    parser.add_argument("--batch", type=int, default=200, help="links per RetractSameAs batch")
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
