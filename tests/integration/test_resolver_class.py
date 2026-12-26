"""/resolve over records joined by :SAME_AS, against a real Neo4j.

M - G - R hold one company (M a bare mint, G with the LEI, R from a
register), R only through L, which carries another name. H is a homonym
nothing joins to them. The buyer is held twice, once also as a :Company.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from src.consolidator import resolver

_SEED = """
CREATE (m:Company {gmr_id: 'A-mint', name: 'Edeis Concessions', country: 'FRA'})
CREATE (g:Company {gmr_id: 'G-lei', name: 'EDEIS CONCESSIONS', country: 'FRA',
                   lei: '969500NEFLF4T2B9UX82'})
CREATE (l:Company {gmr_id: 'L-link', name: 'Edeis', country: 'FRA'})
CREATE (r:Company {gmr_id: 'R-register', name: 'EDEIS Concessions', country: 'FRA',
                   registered_as: '507859213'})
CREATE (:Company {gmr_id: 'H-homonym', name: 'Alba SRL', country: 'ITA'})
CREATE (:Company {gmr_id: 'H-other', name: 'ALBA S.R.L.', country: 'ITA'})
CREATE (m)-[:SAME_AS]->(g) CREATE (l)-[:SAME_AS]->(g) CREATE (l)-[:SAME_AS]->(r)
CREATE (p:Authority {authority_id: 'a-bare', name: 'Regione Piemonte', country: 'ITA'})
CREATE (q:Authority {authority_id: 'b-numbered', name: 'REGIONE PIEMONTE', country: 'ITA',
                     national_id: '80087670016'})
CREATE (p)-[:SAME_AS]->(q)
WITH 1 AS _
MATCH (n) WHERE n.name IS NOT NULL SET n.name_clean = apoc.text.clean(n.name)
"""


@pytest_asyncio.fixture(name="seeded")
async def _seeded(driver):
    async with driver.session() as s:
        await (await s.run(_SEED)).consume()
    return driver


async def _ask(driver, name, country, entity_type="Company"):
    return await resolver.resolve(
        driver, "neo4j", entity_type=entity_type, name=name, country=country)


@pytest.mark.asyncio
async def test_the_best_identified_record_answers_for_the_class(seeded):
    got = await _ask(seeded, "Edeis Concessions", "FRA")
    assert (got.hint, got.match.gmr_id, got.match.records) == ("matched", "G-lei", 3)


@pytest.mark.asyncio
async def test_homonyms_nothing_joins_stay_ambiguous(seeded):
    got = await _ask(seeded, "Alba Srl", "ITA")
    assert got.hint == "ambiguous"
    assert len(got.candidates) == 2


@pytest.mark.asyncio
async def test_a_buyer_held_twice_is_one_match(seeded):
    got = await _ask(seeded, "Regione Piemonte", "ITA", "Authority")
    assert (got.match.gmr_id, got.match.records) == ("b-numbered", 2)


@pytest.mark.asyncio
async def test_a_proposal_joins_nothing(seeded):
    """:SAME_AS_CANDIDATE is a guess; only :SAME_AS is identity."""
    async with seeded.session() as s:
        await (await s.run(
            "MATCH (a:Company {gmr_id: 'H-homonym'}), (b:Company {gmr_id: 'H-other'}) "
            "CREATE (a)-[:SAME_AS_CANDIDATE]->(b)")).consume()
    assert (await _ask(seeded, "Alba Srl", "ITA")).hint == "ambiguous"


@pytest.mark.asyncio
async def test_a_class_past_the_cap_stays_ambiguous(seeded, monkeypatch):
    monkeypatch.setattr(resolver, "MAX_CLASS", 2)
    assert (await _ask(seeded, "Edeis Concessions", "FRA")).hint == "ambiguous"
