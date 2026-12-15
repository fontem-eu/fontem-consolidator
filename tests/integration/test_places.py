"""Where two records are, asked of a real Neo4j.

Trescal is in Rungis by its register and in Toulouse by its notices; a
"Trescal" without a number supplies a hospital in Lyon, another one in
Toulouse.
"""
from __future__ import annotations

import pytest

from src.consolidator import demote_far_places, place_check

_SEED = """
CREATE (reg:Company {gmr_id: 'reg', name: 'TRESCAL', country: 'FRA', registered_as: '562047050',
                     postal_code: '94150', city: 'RUNGIS'})
CREATE (ted:Company {gmr_id: 'ted', name: 'Trescal', country: 'FRA', vat: 'FR22562047050',
                     notice_postal_codes: ['31000'], notice_cities: ['Toulouse']})
CREATE (lyon:Company {gmr_id: 'lyon', name: 'Trescal', country: 'FRA',
                      notice_postal_codes: ['69003'], notice_cities: ['Lyon']})
CREATE (tls:Company {gmr_id: 'tls', name: 'TRESCAL', country: 'FRA',
                     notice_postal_codes: ['31100'], notice_cities: ['TOULOUSE']})
CREATE (ted)-[:SAME_AS {rule: 'exact_vat_match'}]->(reg)
CREATE (lyon)-[:SAME_AS {rule: 'fuzzy_name_same_country', confidence: 0.97}]->(reg)
CREATE (tls)-[:SAME_AS {rule: 'fuzzy_name_same_country', confidence: 0.97}]->(reg)
"""


async def _seed(driver):
    async with driver.session() as s:
        await (await s.run(_SEED)).consume()


@pytest.mark.asyncio
async def test_a_class_is_read_with_its_numbered_members_only(driver):
    await _seed(driver)
    # reg's class: reg and ted carry numbers; lyon and tls do not.
    assert await place_check.far(driver, "neo4j", "fuzzy_name_same_country", "lyon", "reg") == (
        "69 · lyon", "31, IDF · rungis, toulouse")
    assert await place_check.far(driver, "neo4j", "fuzzy_name_same_country", "tls", "reg") is None
    assert await place_check.far(driver, "neo4j", "exact_vat_match", "lyon", "reg") is None


@pytest.mark.asyncio
async def test_the_scan_finds_the_far_link_alone(driver):
    await _seed(driver)
    scan = await demote_far_places.scan_graph(driver, "neo4j", page=2)
    assert [(p["source_id"], p["target_id"]) for p in scan.demote] == [("lyon", "reg")]
    assert scan.kept == {"places agree or unknown": 1}
