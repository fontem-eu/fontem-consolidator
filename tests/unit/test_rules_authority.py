from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator.rules.authority.basic import (
    ExactAuthorityIdMatch,
    ExactNameCountryMatchAuthority,
)
from src.consolidator.rules.base import Entity


def _fake_driver(records):
    session = AsyncMock()

    class _Result:
        def __init__(self, recs):
            self._recs = recs
            self._it = iter(recs)

        def __aiter__(self):
            self._it = iter(self._recs)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    session.run = AsyncMock(return_value=_Result(records))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = AsyncMock()
    driver.session = MagicMock(return_value=ctx)
    return driver


async def _find(rule, entity, records):
    driver = _fake_driver(records)
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        return await rule.find_candidates(entity)


@pytest.mark.asyncio
async def test_authority_id_match_merges():
    rule = ExactAuthorityIdMatch()
    entity = Entity("Authority", "auth-1", {"authority_id": "auth-1", "name": "Min Fin"})
    rec = {"a": {"authority_id": "auth-2", "name": "Min Fin"}}
    cands = await _find(rule, entity, [rec])
    assert len(cands) == 1
    assert (await rule.resolve(entity, cands[0])).action == "merge"


def _authority(aid, name, **props):
    return {"authority_id": aid, "name": name, "country": "POL", **props}


@pytest.mark.asyncio
async def test_authority_name_country_merges_one_body():
    """Two spellings of a name only one body carries are asserted."""
    rule = ExactNameCountryMatchAuthority()
    entity = Entity("Authority", "auth-1", _authority(
        "auth-1", "Okręgowy Szpital Kolejowy w Katowicach – s.p.z.o.z.", nuts="PL22A"))
    rec = {"a": _authority("auth-2", "Okręgowy Szpital Kolejowy w Katowicach SPZOZ")}
    cands = await _find(rule, entity, [rec])
    assert len(cands) == 1
    decision = await rule.resolve(entity, cands[0])
    assert decision.action == "merge"
    assert decision.details["assert_reason"] == "unique_name"


@pytest.mark.asyncio
async def test_authority_name_country_proposes_a_generic_name():
    """"Ministry of Finance" is a ministry at every level: proposed."""
    rule = ExactNameCountryMatchAuthority()
    entity = Entity("Authority", "auth-1", {
        "authority_id": "auth-1", "name": "Ministry of Finance", "country": "FR"})
    rec = {"a": {"authority_id": "auth-2", "name": "Ministry of Finance", "country": "FR"}}
    cands = await _find(rule, entity, [rec])
    decision = await rule.resolve(entity, cands[0])
    assert decision.action == "flag"
    assert decision.details["propose_reason"] == "generic_name"


@pytest.mark.asyncio
async def test_authority_name_country_reads_every_node_with_the_name():
    """The gate sees the whole name group, this node included: a third
    node in another region makes the name more than one body."""
    rule = ExactNameCountryMatchAuthority()
    entity = Entity("Authority", "auth-1", _authority("auth-1", "Gmina Rogoźno"))
    recs = [{"a": _authority("auth-2", "Gmina  Rogoźno")},
            {"a": _authority("auth-3", "Gmina Rogóźno", nuts="PL616")},
            {"a": _authority("auth-4", "GMINA ROGOŹNO", nuts="PL418")}]
    cands = await _find(rule, entity, recs)
    assert len(cands[0].context["group"]) == 4
    decision = await rule.resolve(entity, cands[0])
    assert decision.action == "flag"
    assert decision.details["propose_reason"] == "name_shared_across_regions"
    assert decision.details["authorities_with_name"] == 4
