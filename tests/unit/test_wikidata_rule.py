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


# The keywords are the stubbed answers, each named at the call site.
async def _find(entity, *, existing=None, found=None,  # pylint: disable=too-many-arguments
                rejected=False, mirror_error=None, labelled=None, active=True):
    items = (AsyncMock(side_effect=mirror_error) if mirror_error
             else AsyncMock(return_value=found or {}))
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=object())), \
            patch.object(links, "current", AsyncMock(return_value=existing)), \
            patch.object(links, "is_active", AsyncMock(return_value=active)), \
            patch.object(mirror, "items_for", items), \
            patch.object(mirror, "country_item", AsyncMock(return_value="Q213")), \
            patch.object(mirror, "labelled", AsyncMock(return_value=labelled or [])), \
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
async def test_entity_without_identifiers_never_asks_for_items_by_number():
    items = AsyncMock()
    entity = Entity("Company", "g1", {"name": "Acme", "country": "DEU"})
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=object())), \
            patch.object(links, "current", AsyncMock(return_value=None)), \
            patch.object(links, "is_active", AsyncMock(return_value=False)), \
            patch.object(mirror, "items_for", items):
        assert await WikidataLink().find_candidates(entity) == []
    items.assert_not_called()


CHIESI = Entity("Company", "g2", {"name": "Chiesi farmaceutici", "country": "ITA"})


@pytest.mark.asyncio
async def test_no_register_match_falls_to_the_name():
    [cand] = await _find(CHIESI, labelled=[("Q3674566", "Chiesi Farmaceutici S.p.A."),
                                           ("Q113319607", "Biblioteca della Chiesi Farmaceutici")])
    assert cand.entity.id == "Q3674566"
    assert cand.context["method"] == "name"
    assert 0.92 <= cand.context["score"] <= 1.0


@pytest.mark.asyncio
async def test_a_name_match_is_not_rewritten_on_every_sweep():
    existing = links.Link(qid="Q3674566", method="name")
    assert await _find(CHIESI, existing=existing,
                       labelled=[("Q3674566", "Chiesi Farmaceutici S.p.A.")]) == []


@pytest.mark.asyncio
async def test_a_register_match_replaces_a_name_match():
    existing = links.Link(qid="Q1", method="name")
    entity = Entity("Company", "g2", {**CHIESI.properties, "lei": "815600B6A7E5DE41E541"})
    [cand] = await _find(entity, existing=existing, found={"Q3674566": {"P1278"}})
    assert cand.entity.id == "Q3674566"
    assert cand.context["method"] == "exact:P1278"


@pytest.mark.asyncio
async def test_ambiguous_numbers_never_fall_to_the_name():
    entity = Entity("Company", "g2", {**CHIESI.properties, "lei": "815600B6A7E5DE41E541"})
    labelled = AsyncMock(return_value=[("Q3674566", "Chiesi Farmaceutici")])
    with patch.object(mirror, "labelled", labelled):
        assert await _find(entity, found={"Q1": {"P1278"}, "Q2": {"P1278"}}) == []


@pytest.mark.asyncio
async def test_inactive_companies_get_no_name_match():
    assert await _find(CHIESI, active=False,
                       labelled=[("Q3674566", "Chiesi Farmaceutici S.p.A.")]) == []


@pytest.mark.asyncio
async def test_the_name_lane_switches_off_above_one(monkeypatch):
    monkeypatch.setattr(settings, "wikidata_fuzzy_threshold", 1.1)
    assert await _find(CHIESI, labelled=[("Q3674566", "Chiesi Farmaceutici")]) == []


@pytest.mark.asyncio
async def test_a_lobbyist_is_matched_on_its_title():
    entity = Entity("Lobbyist", "1-23", {"title": "Arnika - Citizens Support Centre",
                                          "detail_country_iso": "CZE", "disclosure_id": "x"})
    [cand] = await _find(entity, labelled=[("Q12016588", "Arnika - Citizens Support Centre")])
    assert cand.entity.id == "Q12016588"


@pytest.mark.asyncio
async def test_only_authorities_may_be_matched_to_a_place():
    hammaro = Entity("Authority", "a1", {"name": "Hammarö kommun", "country": "SWE"})
    for entity, places in ((CHIESI, False), (hammaro, True)):
        labelled = AsyncMock(return_value=[])
        with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=object())), \
                patch.object(links, "current", AsyncMock(return_value=None)), \
                patch.object(links, "is_active", AsyncMock(return_value=True)), \
                patch.object(mirror, "items_for", AsyncMock(return_value={})), \
                patch.object(mirror, "country_item", AsyncMock(return_value="Q34")), \
                patch.object(mirror, "labelled", labelled):
            await WikidataLink().find_candidates(entity)
        assert labelled.call_args.kwargs["places"] is places
