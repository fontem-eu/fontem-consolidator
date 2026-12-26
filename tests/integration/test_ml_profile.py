"""The company-match profile query and rule against a real Neo4j.

The unit tests fake the read; this is where the Cypher itself runs: the
scoped CALL subquery, the most-recent-first contract cap, one buyer per
contract, the buyer's AWARDED degree, and a company with no contracts
still coming back (as a profile with none).
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from src.config import settings
from src.consolidator.ml.profile import load_profiles
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.ml_match import MlCompanyMatch

_SEED = """
CREATE (b1:Authority {authority_id: 'b1', name: 'Szpital Wojewódzki'})
CREATE (b2:Authority {authority_id: 'b2', name: 'Uniwersytet Medyczny'})
CREATE (a:Company {gmr_id: 'A', name: 'Euroimmun Polska Sp. z o.o.', country: 'POL'})
CREATE (b:Company {gmr_id: 'B', name: '"EUROIMMNUN POLSKA" Sp. z o.o.', country: 'POL'})
CREATE (g:Company {gmr_id: 'G', name: 'EUROIMMUN Polska Spółka z o.o.', country: 'POL',
                   lei: '2594007XIACKNMUAW223'})
CREATE (x:Company {gmr_id: 'X', name: 'Euroimmun Polska Sp. z o.o.', country: 'POL'})
WITH b1, b2, a, b
UNWIND range(1, 5) AS i
CREATE (k:Contract {ted_notice_id: 'ka' + i, nuts: 'PL911', cpv: '33696500',
                    publication_date: '2025-0' + i + '-01', value_eur: 1000.0 * i})
CREATE (b1)-[:AWARDED]->(k)-[:AWARDED_TO]->(a)
WITH DISTINCT b1, b2, b
UNWIND range(1, 3) AS i
CREATE (k:Contract {ted_notice_id: 'kb' + i, nuts: 'PL911', cpv: '33696500',
                    publication_date: '2024-0' + i + '-01', value_eur: 2000.0})
CREATE (k)-[:AWARDED_TO]->(b)
WITH b1, b2, i, k
CALL (b1, b2, i, k) {
  WITH b1, b2, i, k WHERE i < 3 CREATE (b1)-[:AWARDED]->(k)
  UNION
  WITH b1, b2, i, k WHERE i = 3 CREATE (b2)-[:AWARDED]->(k)
}
"""


@pytest_asyncio.fixture(name="seeded")
async def _seeded(driver):
    async with driver.session() as s:
        await s.run(_SEED)
    return driver


@pytest.mark.asyncio
async def test_profiles_aggregate_contracts(seeded):
    got = await load_profiles(seeded, "neo4j", ["A", "B", "G", "missing"], max_contracts=200)
    assert set(got) == {"A", "B", "G"}
    a = got["A"]
    assert a.contracts == 5
    assert a.buyers == {"b1": 5}
    assert a.buyer_contracts == {"b1": 7}  # b1 also awarded two of B's
    assert a.nuts == {"PL911": 5}
    assert a.cpv == {"33696500": 5}
    assert a.years == {"2025": 5}
    assert a.value_median == pytest.approx(3.4771, abs=1e-3)  # log10 3000
    assert got["B"].buyers == {"b1": 2, "b2": 1}
    assert got["G"].contracts == 0
    assert not got["G"].has_context


@pytest.mark.asyncio
async def test_profile_keeps_the_most_recent_contracts(seeded):
    got = await load_profiles(seeded, "neo4j", ["A"], max_contracts=2)
    assert got["A"].contracts == 2
    # The two most recent of 2025-01..05 cost 4000 and 5000; the median of
    # their log10 prices is log10 of the geometric mean, sqrt(4000 * 5000).
    assert got["A"].value_median == pytest.approx(3.6505, abs=1e-3)


@pytest.mark.asyncio
@pytest.mark.usefixtures("seeded")
async def test_rule_scores_variants_and_skips_the_identical_name(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", True)
    rule = MlCompanyMatch()
    entity = Entity("Company", "A", {"gmr_id": "A", "name": "Euroimmun Polska Sp. z o.o.",
                                     "country": "POL"})
    assert await rule.applies(entity)
    candidates = {c.entity.id: c for c in await rule.find_candidates(entity)}
    # X folds to the same name: the same-name problem, not this model's.
    assert "X" not in candidates
    assert candidates["B"].context["ml_regime"] == "context"
    assert candidates["G"].context["ml_regime"] == "name_only"
    for candidate in candidates.values():
        decision = await rule.resolve(entity, candidate)
        assert decision.action in {"merge", "flag", "noop"}
        assert decision.details["ml_model"] == "company-match/1"
