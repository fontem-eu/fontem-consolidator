"""The same-name population read and rule against a real Neo4j.

The index hint, the pair's exclusion and apoc.text.clean for a name with
no node only run against a database.
"""

from __future__ import annotations

import math

import pytest
import pytest_asyncio

from src.config import settings
from src.consolidator.ml.population import load_population
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.ml_same_name import MlSameNameMatch

_SEED = """
CREATE (:Company {gmr_id: 'A', name: 'Farmácia Central, Lda', name_clean: 'farmaciacentrallda', country: 'PRT'})
CREATE (:Company {gmr_id: 'B', name: 'FARMACIA CENTRAL LDA', name_clean: 'farmaciacentrallda', country: 'PRT'})
CREATE (:Company {gmr_id: 'C', name: 'Farmácia Central Lda', name_clean: 'farmaciacentrallda', country: 'PRT',
                  vat: 'PT501234567'})
CREATE (:Company {gmr_id: 'D', name: 'Farmacia Central, Lda.', name_clean: 'farmaciacentrallda', country: 'PRT',
                  vat: 'PT509876543', registered_as: '509876543'})
CREATE (:Company {gmr_id: 'E', name: 'Farmácia Central, Lda', name_clean: 'farmaciacentrallda', country: 'ESP'})
WITH 1 AS one
MATCH (b:Company {gmr_id: 'B'})
CREATE (:Authority {authority_id: 'h'})-[:AWARDED]->(:Contract {ted_notice_id: 'k1', publication_date: '2025-01-01'})-[:AWARDED_TO]->(b)
"""


@pytest_asyncio.fixture(name="seeded")
async def _seeded(driver):
    async with driver.session() as s:
        await s.run(_SEED)
    return driver


@pytest.mark.asyncio
async def test_population_counts_the_others_in_the_country(seeded):
    got = await load_population(seeded, "neo4j", [
        {"key": "pair", "clean": "farmaciacentrallda", "name": None, "country": "PRT",
         "exclude": ["A", "B"]},
        {"key": "no-node", "clean": None, "name": "Farmácia Central, Lda", "country": "PRT",
         "exclude": []},
    ])
    nodes, registered, vats, with_contracts = got["pair"]
    assert nodes == pytest.approx(math.log1p(2))  # C and D; A, B excluded, E is Spanish
    assert registered == 1
    assert vats == 2
    assert with_contracts == 0
    # A name with no node of its own is cleaned in the query, as the sink does.
    assert got["no-node"][0] == pytest.approx(math.log1p(4))
    assert got["no-node"][3] == pytest.approx(math.log1p(1))


@pytest.mark.asyncio
@pytest.mark.usefixtures("seeded")
async def test_rule_scores_the_namesakes(monkeypatch):
    monkeypatch.setattr(settings, "ml_same_name_enabled", True)
    entity = Entity("Company", "A", {"gmr_id": "A", "name": "Farmácia Central, Lda",
                                     "name_clean": "farmaciacentrallda", "country": "PRT"})
    rule = MlSameNameMatch()
    candidates = {c.entity.id: c for c in await rule.find_candidates(entity)}
    assert set(candidates) == {"B", "C", "D"}
    assert candidates["B"].context["ml_regime"] == "name_only"  # A has no contracts
    for candidate in candidates.values():
        decision = await rule.resolve(entity, candidate)
        assert decision.details["ml_model"] == "company-same-name/1"
