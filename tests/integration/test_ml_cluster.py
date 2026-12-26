"""SAME_AS clusters read and matched against a real Neo4j (APOC path expansion).

A - B - C are one cluster (C carries an LEI, B the contracts); D is another
company with the same kind of name and a different LEI; E is unrelated.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from src.config import settings
from src.consolidator.ml.cluster import load_cluster_profiles
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.ml_match import MlCompanyMatch

_SEED = """
CREATE (a:Company {gmr_id: 'A', name: 'Euroimmun Polska Sp. z o.o.', country: 'POL'})
CREATE (b:Company {gmr_id: 'B', name: 'EUROIMMUN POLSKA SPÓŁKA Z O.O.', country: 'POL'})
CREATE (c:Company {gmr_id: 'C', name: 'Euroimmun Polska Sp z o o', country: 'POL',
                   lei: '529900T8BM49AURSDO55'})
CREATE (d:Company {gmr_id: 'D', name: '"EUROIMMNUN POLSKA" Sp. z o.o.', country: 'POL',
                   lei: '549300ICP32QH9HJFZ73'})
CREATE (e:Company {gmr_id: 'E', name: 'Euroimmun Polska Sp. z o.o. Oddział Lublin', country: 'POL'})
CREATE (a)-[:SAME_AS {method: 'fuzzy_name_same_country'}]->(b)
CREATE (c)-[:SAME_AS {method: 'exact_vat_match'}]->(b)
WITH b, d, e
UNWIND range(1, 3) AS i
CREATE (k:Contract {ted_notice_id: 'k' + i, nuts: 'PL911', cpv: '33696500',
                    publication_date: '2025-0' + i + '-01', value_eur: 1000.0})
CREATE (:Authority {authority_id: 'h' + i})-[:AWARDED]->(k)
CREATE (k)-[:AWARDED_TO]->(b)
CREATE (k)-[:AWARDED_TO]->(d)
CREATE (k)-[:AWARDED_TO]->(e)
"""


@pytest_asyncio.fixture(name="seeded")
async def _seeded(driver):
    async with driver.session() as s:
        await s.run(_SEED)
        await s.run("CALL db.awaitIndexes(60)")
    return driver


@pytest.mark.asyncio
async def test_a_cluster_pools_its_members(seeded):
    got = await load_cluster_profiles(seeded, "neo4j", ["A", "D"], max_contracts=200)
    a = got["A"]
    assert set(a.member_ids) == {"A", "B", "C"}
    assert a.member_ids[0] == "A"
    assert a.name == "Euroimmun Polska Sp. z o.o."
    assert len(a.spellings) == 3
    assert a.contracts == 3  # B's, which A has none of
    assert a.identifiers == {"lei": ["529900T8BM49AURSDO55"]}  # C's
    assert got["D"].members == 1


@pytest.mark.asyncio
async def test_the_cluster_read_is_capped(seeded):
    got = await load_cluster_profiles(seeded, "neo4j", ["A"], max_contracts=200, max_members=2)
    assert got["A"].members == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("seeded")
async def test_pooled_rule_skips_members_and_vetoes_cluster_conflicts(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", True)
    monkeypatch.setattr(settings, "ml_match_pooling", True)
    entity = Entity("Company", "A", {"gmr_id": "A", "name": "Euroimmun Polska Sp. z o.o.",
                                     "country": "POL"})
    rule = MlCompanyMatch()
    candidates = {c.entity.id: c for c in await rule.find_candidates(entity)}
    assert not {"B", "C"} & set(candidates)  # already the same company
    # D's LEI differs from the one C holds: A never sees an LEI of its own.
    assert candidates["D"].context["ml_cluster_conflict"] == "lei"
    decision = await rule.resolve(entity, candidates["D"])
    assert decision.action == "noop"
    assert decision.details["skipped"] == "cluster_id_conflict"
    assert decision.details["ml_model"] == "company-match/2"
