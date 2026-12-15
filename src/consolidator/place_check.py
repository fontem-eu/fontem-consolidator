"""May a link that rests on a name join two records far apart?

Asked just before a name rule's equivalence is published (actions.py), when
one end has no number: a TED supplier that gave none, linked by its name
(owner, 2026-12-14: keep the link where the places agree, send it to review
where they are far apart).

The end without a number is read alone: its places are what is in
question. The other end is read with the members of its SAME_AS class that
carry a number, whose places are the company's for certain, the class
walked without passing through the first end (a standing link would
otherwise make the two sides one class, and a namesake bridging two firms
would lend it the other firm's places).

Far apart (places.far_apart): no town and no postcode area in common. The
pair is proposed instead, with both sides' places, so the reviewer sees why.
"""
from __future__ import annotations

from typing import Mapping

from neo4j import AsyncDriver

from src.consolidator import places
from src.consolidator.class_conflict import MAX_CLASS

#: The rules that link companies by their names. An identifier rule's
#: number is the company's; a name is any namesake's.
NAME_RULES = frozenset({
    "fuzzy_name_same_country", "exact_name_country_match", "ml_company_match",
    "ml_same_name_match",
})
#: ``conflicting_property`` of the proposal a refused assertion becomes.
PLACES = "places"

_PLACE_PROPS = (".country, .postal_code, .city, .hq_postal_code, .hq_city, .hq_country, "
                ".notice_postal_codes, .notice_cities")

#: For each pair: the end without a number (n), alone, and the other end
#: (o) with its class's numbered members, the class walked around n. A
#: pair whose n carries a number returns nothing.
PAIRS = f"""
UNWIND $pairs AS p
MATCH (n:Company {{gmr_id: p.n}}), (o:Company {{gmr_id: p.o}})
WHERE n.lei IS NULL AND n.vat IS NULL AND n.registered_as IS NULL AND n.cik IS NULL
CALL apoc.path.subgraphNodes(o, {{relationshipFilter: 'SAME_AS', labelFilter: '+Company',
     limit: $max_class, blacklistNodes: [n]}}) YIELD node
WITH p, n, o, node
WHERE node = o OR node.lei IS NOT NULL OR node.vat IS NOT NULL
   OR node.registered_as IS NOT NULL OR node.cik IS NOT NULL
RETURN p.n AS n, p.o AS o, n.country AS country, n {{{_PLACE_PROPS}}} AS own,
       collect(DISTINCT node {{{_PLACE_PROPS}}}) AS members
"""


def describe(where: places.Places) -> str:
    """A side's places, short, for the reviewer."""
    return " · ".join(filter(None, (", ".join(sorted(where.areas)[:8]),
                                    ", ".join(sorted(where.towns)[:5]))))


def verdict(country: str | None, left: list[Mapping],
            right: list[Mapping]) -> tuple[str, str] | None:
    """(left's places, right's) when the two sides are far apart; None otherwise."""
    a, b = places.of_all(left, country), places.of_all(right, country)
    return (describe(a), describe(b)) if places.far_apart(a, b) else None


async def read(session, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """{(n, o): row of PAIRS} for (record without a number, other end) pairs."""
    result = await session.run(PAIRS, pairs=[{"n": n, "o": o} for n, o in pairs],
                               max_class=MAX_CLASS)
    return {(r["n"], r["o"]): dict(r) async for r in result}


def judge(row: Mapping) -> tuple[str, str] | None:
    """(the record's places, the other side's) when far apart; None otherwise."""
    return verdict(row["country"], [row["own"]], row["members"])


async def far(driver: AsyncDriver, database: str, rule: str,
              a: str, b: str) -> tuple[str, str] | None:
    """(a's places, b's) when a name rule would join a record without a
    number to one far from it; None otherwise."""
    if rule not in NAME_RULES:
        return None
    async with driver.session(database=database) as session:
        rows = await read(session, [(a, b), (b, a)])
    if (a, b) in rows:
        return judge(rows[(a, b)])
    if (b, a) in rows:
        apart = judge(rows[(b, a)])
        return (apart[1], apart[0]) if apart else None
    return None
