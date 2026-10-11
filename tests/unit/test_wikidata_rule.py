"""WikidataLink reconciles: one candidate when the edge should change, none
when it already says what the evidence says, and no change at all when the
mirror or Postgres cannot be asked."""
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.consolidator.rules.base import Entity
from src.consolidator.wikidata import links, mirror
from src.consolidator.wikidata.rule import WikidataLink

LOBBYIST = Entity("Lobbyist", "880143435725-46",
                  {"title": "Arnika", "disclosure_id": "880143435725-46"})


async def _find(entity, *, existing=None, found=None, rejected=False, mirror_error=None):
    items = (AsyncMock(side_effect=mirror_error) if mirror_error
             else AsyncMock(return_value=found or {}))
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=object())), \
            patch.object(links, "current", AsyncMock(return_value=existing)), \
            patch.object(mirror, "items_for", items), \
            patch("src.consolidator.audit.is_rejected", AsyncMock(return_value=rejected)):
        return await WikidataLink().find_candidates(entity)


@pytest.mark.asyncio
async def test_off_unless_enabled(monkeypatch):
    monkeypatch.setattr(settings, "wikidata_enabled", False)
    assert await WikidataLink().applies(LOBBYIST) is False
    monkeypatch.setattr(settings, "wikidata_enabled", True)
    assert await WikidataLink().applies(LOBBYIST) is True


@pytest.mark.asyncio
async def test_one_item_is_a_new_link():
    [cand] = await _find(LOBBYIST, found={"Q12345": {"P2657"}})
    assert cand.entity.id == "Q12345"
    assert cand.context["method"] == "exact:P2657"
    decision = await WikidataLink().resolve(LOBBYIST, cand)
    assert decision.action == "wikilink"
    assert decision.details["qid"] == "Q12345"
    assert decision.confidence == 1.0


@pytest.mark.asyncio
async def test_unchanged_link_writes_nothing():
    existing = links.Link(qid="Q12345", method="exact:P2657")
    assert await _find(LOBBYIST, existing=existing, found={"Q12345": {"P2657"}}) == []


@pytest.mark.asyncio
async def test_two_items_is_no_link_and_drops_an_old_one():
    existing = links.Link(qid="Q1", method="exact:P2657")
    [cand] = await _find(LOBBYIST, existing=existing,
                         found={"Q1": {"P2657"}, "Q2": {"P2657"}})
    decision = await WikidataLink().resolve(LOBBYIST, cand)
    assert decision.details == {"qid": None, "method": None,
                                "previous_qid": "Q1", "unlink": True}


@pytest.mark.asyncio
async def test_no_evidence_and_no_link_is_nothing():
    assert await _find(LOBBYIST) == []


@pytest.mark.asyncio
async def test_a_moved_link_replaces_the_old_one():
    existing = links.Link(qid="Q1", method="exact:P2657")
    [cand] = await _find(LOBBYIST, existing=existing, found={"Q2": {"P2657"}})
    assert cand.entity.id == "Q2"
    assert cand.context["previous_qid"] == "Q1"


@pytest.mark.asyncio
async def test_mirror_down_changes_nothing():
    existing = links.Link(qid="Q1", method="exact:P2657")
    assert await _find(LOBBYIST, existing=existing,
                       mirror_error=mirror.MirrorUnavailable("timeout")) == []


@pytest.mark.asyncio
async def test_a_rejected_item_is_never_linked():
    assert await _find(LOBBYIST, found={"Q12345": {"P2657"}}, rejected=True) == []


@pytest.mark.asyncio
async def test_a_rejected_item_already_linked_is_removed():
    existing = links.Link(qid="Q12345", method="exact:P2657")
    [cand] = await _find(LOBBYIST, existing=existing, found={"Q12345": {"P2657"}}, rejected=True)
    assert cand.context["unlink"] is True


@pytest.mark.asyncio
async def test_entity_without_identifiers_never_asks_the_mirror():
    items = AsyncMock()
    entity = Entity("Company", "g1", {"name": "Acme", "country": "DEU"})
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=object())), \
            patch.object(links, "current", AsyncMock(return_value=None)), \
            patch.object(mirror, "items_for", items):
        assert await WikidataLink().find_candidates(entity) == []
    items.assert_not_called()
