"""fuzzy_name_same_country takes only the same name since 2026-12-20.

Names that differ are ml_company_match's (owner, 2026-12-20): it found more
of them with fewer false proposals. settings.fuzzy_propose_names_differ
brings the old path back.
"""
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.fuzzy import FuzzyNameSameCountry
from tests.unit.test_fuzzy_name import _fake_driver

ENTITY = {"name": "SIA GP Projects", "country": "LVA"}
TYPO = {"gmr_id": "B", "name": "SIA GPT Projects", "country": "LVA"}
SAME = {"gmr_id": "C", "name": "GP Projects, SIA", "country": "LVA"}


async def _candidates():
    rule = FuzzyNameSameCountry()
    driver = _fake_driver([{"node": TYPO, "score": 9.0, "key": "B", "relatives": []},
                           {"node": SAME, "score": 9.0, "key": "C", "relatives": []}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        return [c.entity.id for c in await rule.find_candidates(Entity("Company", "A", ENTITY))]


@pytest.mark.asyncio
async def test_names_that_differ_are_left_to_the_model():
    assert await _candidates() == ["C"]


@pytest.mark.asyncio
async def test_the_setting_brings_the_old_path_back(monkeypatch):
    monkeypatch.setattr(settings, "fuzzy_propose_names_differ", True)
    assert await _candidates() == ["B", "C"]
