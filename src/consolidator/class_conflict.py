"""May these two SAME_AS classes become one?

Asked just before a rule's equivalence is published (actions.py): joining A
and B joins everything either is already the same as.
"""
from __future__ import annotations

from neo4j import AsyncDriver

from src.consolidator.company_numbers import Number, contradiction, official_numbers

#: ``conflicting_property`` of the proposal a refused assertion becomes.
CLASS_NUMBERS = "class_official_number"
#: The largest class in prod has 805 members (2026-12-14).
MAX_CLASS = 2000

_NUMBERED_MEMBERS = """
UNWIND $ids AS id
MATCH (first:Company {gmr_id: id})
CALL apoc.path.subgraphNodes(first, {relationshipFilter: 'SAME_AS',
     labelFilter: '+Company', limit: $max_class}) YIELD node
WITH node WHERE node.vat IS NOT NULL OR node.registered_as IS NOT NULL
RETURN DISTINCT node.vat AS vat, node.registered_as AS registered_as, node.country AS country
"""


async def find(driver: AsyncDriver, database: str, *ids: str) -> tuple[str, str, str] | None:
    """(property, one number, another) when the classes of ``ids``, taken
    together, hold two companies' official numbers; None otherwise."""
    numbers: set[Number] = set()
    async with driver.session(database=database) as session:
        result = await session.run(_NUMBERED_MEMBERS, ids=list(ids), max_class=MAX_CLASS)
        async for record in result:
            numbers |= official_numbers(dict(record))
    clash = contradiction(numbers)
    return (CLASS_NUMBERS, clash[1], clash[2]) if clash else None
