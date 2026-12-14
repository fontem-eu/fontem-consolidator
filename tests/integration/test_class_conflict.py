"""May two classes become one, asked of a real Neo4j.

"Sähkö-Äijät Oy" is two Finnish companies and a record with the name alone.
"""
from __future__ import annotations

import pytest

from src.consolidator import class_conflict

_SEED = """
CREATE (:Company {gmr_id: 'old', name: 'Sähkö-Äijät Oy', country: 'FIN', vat: 'FI19008301'})
CREATE (g:Company {gmr_id: 'old-lei', name: 'Sähkö-Äijät Oy', country: 'FIN',
                   registered_as: '1900830-1'})
CREATE (b:Company {gmr_id: 'bare', name: 'Sähkö-Äijät Oy', country: 'FIN'})
CREATE (:Company {gmr_id: 'new', name: 'Sähkö-Äijät oy', country: 'FIN', vat: 'FI34796158'})
CREATE (c:Company {gmr_id: 'bare-too', name: 'Sähkö-Äijät', country: 'FIN'})
CREATE (b)-[:SAME_AS]->(c)
"""
_MARK = """
MATCH (a:Company {gmr_id: 'old-lei'}), (b:Company {gmr_id: 'bare'})
CREATE (a)-[:SAME_AS_CANDIDATE {status: $status}]->(b)
"""


async def _with_mark(driver, status):
    async with driver.session() as s:
        await (await s.run(_SEED)).consume()
        await (await s.run(_MARK, status=status)).consume()


@pytest.mark.asyncio
@pytest.mark.parametrize("status, forbidden", [("approved", True), ("pending", False)])
async def test_an_approved_pair_is_one_class_before_its_link_is_drawn(driver, status, forbidden):
    await _with_mark(driver, status)
    clash = await class_conflict.find(driver, "neo4j", "new", "bare-too")
    assert clash == ((class_conflict.CLASS_NUMBERS, "19008301", "34796158") if forbidden else None)
    assert await class_conflict.find(driver, "neo4j", "old", "bare-too") is None
