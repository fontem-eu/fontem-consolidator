"""May these two SAME_AS classes become one?

Asked just before a rule's equivalence is published (actions.py): joining A
and B joins everything either is already the same as.

The graph shows a link only once the sink has applied its event, and two
records swept together are often alike. On 2026-12-14 "Sähkö-Äijät Oy", a
name without a number, was joined to both Finnish companies of that name
within half a second: the second check could not see the first link. So a
class is read with what is agreed and not yet drawn:

- pairs marked approved (actions.mark_asserted writes that itself, right
  after the event);
- pairs this process accepted and may not have marked yet, its own run's or
  another's.

What stays open is two processes (the sweeper, the API's replicas) accepting
within the same run's length; the data-quality check finds those.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque

from neo4j import AsyncDriver

from src.consolidator.company_numbers import Number, contradiction, official_numbers

#: ``conflicting_property`` of the proposal a refused assertion becomes.
CLASS_NUMBERS = "class_official_number"
#: The largest class in prod has 805 members (2026-12-14).
MAX_CLASS = 2000
#: A run marks its pairs when it ends; runs take seconds.
REMEMBERED_SECONDS = 300

_MEMBERS = """
UNWIND $ids AS id
MATCH (first:Company {gmr_id: id})
CALL apoc.path.subgraphNodes(first, {relationshipFilter: 'SAME_AS',
     labelFilter: '+Company', limit: $max_class}) YIELD node
WITH DISTINCT node
RETURN node.gmr_id AS id, node.vat AS vat, node.registered_as AS registered_as,
       node.country AS country,
       [(node)-[d:SAME_AS_CANDIDATE]-(other:Company) WHERE d.status = 'approved'
        | other.gmr_id] AS approved
"""

Clash = tuple[str, str, str]


class AcceptedPairs:
    """The pairs this process accepted in the last minutes."""

    def __init__(self) -> None:
        self._pairs: deque[tuple[float, str, str]] = deque()
        self.lock = asyncio.Lock()

    def add(self, a: str, b: str) -> None:
        """Remember a pair."""
        self._pairs.append((time.monotonic(), a, b))

    def partners(self, ids: set[str]) -> set[str]:
        """What ``ids`` were joined to."""
        oldest = time.monotonic() - REMEMBERED_SECONDS
        while self._pairs and self._pairs[0][0] < oldest:
            self._pairs.popleft()
        return {end for _, a, b in self._pairs if a in ids or b in ids for end in (a, b)}


_ACCEPTED = AcceptedPairs()


async def find(driver: AsyncDriver, database: str, *ids: str) -> Clash | None:
    """(property, one number, another) when the classes of ``ids``, taken
    together, hold two companies' official numbers; None otherwise."""
    numbers: set[Number] = set()
    seen: set[str] = set()
    ahead = set(ids)
    async with driver.session(database=database) as session:
        while ahead and len(seen) < MAX_CLASS:
            seen |= ahead
            agreed: set[str] = set()
            result = await session.run(_MEMBERS, ids=sorted(ahead), max_class=MAX_CLASS)
            async for record in result:
                seen.add(record["id"])
                agreed.update(record["approved"])
                numbers |= official_numbers(dict(record))
            ahead = (agreed | _ACCEPTED.partners(seen)) - seen
    clash = contradiction(numbers)
    return (CLASS_NUMBERS, clash[1], clash[2]) if clash else None


async def accept(driver: AsyncDriver, database: str, a: str, b: str) -> Clash | None:
    """Accept the pair, or say what forbids it. One at a time: of two runs
    that join the same record to two companies, the second must see the first."""
    async with _ACCEPTED.lock:
        clash = await find(driver, database, a, b)
        if clash is None:
            _ACCEPTED.add(a, b)
        return clash
