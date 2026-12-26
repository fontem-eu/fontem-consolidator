"""The HAS_WIKI writer and the mirror client, against stubs."""
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.consolidator import actions
from src.consolidator.rules.base import Decision
from src.consolidator.wikidata import links, mirror


def _driver():
    session = AsyncMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    return driver, session


@pytest.mark.asyncio
async def test_link_replaces_old_edges_and_never_writes_same_as():
    driver, session = _driver()
    out = await links.apply(driver, "neo4j", entity_type="Company", entity_id="g1",
                            qid="Q81230", method="exact:P1278", score=1.0)
    assert out == "wiki_link"
    cypher = session.run.call_args.args[0]
    assert "HAS_WIKI" in cypher
    assert "SAME_AS" not in cypher
    assert "DELETE old" in cypher
    assert "MERGE (w:WikidataItem {qid: $qid})" in cypher
    assert "(e:Company {gmr_id: $id})" in cypher


@pytest.mark.asyncio
async def test_unlink_only_deletes_the_edge():
    driver, session = _driver()
    out = await links.apply(driver, "neo4j", entity_type="Lobbyist",
                            entity_id="1-23", qid=None)
    assert out == "wiki_unlink"
    cypher = session.run.call_args.args[0]
    assert cypher.startswith("MATCH (e:Lobbyist {disclosure_id: $id})-[old:HAS_WIKI]->()")
    assert "MERGE" not in cypher


@pytest.mark.asyncio
async def test_only_linkable_labels_reach_cypher():
    driver, _ = _driver()
    with pytest.raises(ValueError):
        await links.apply(driver, "neo4j", entity_type="Contract) DETACH DELETE (x",
                          entity_id="x", qid="Q1")


@pytest.mark.asyncio
async def test_action_dispatches_wikilink_to_the_writer():
    decision = Decision(rule_name="wikidata_link", action="wikilink", source_id="g1",
                        target_id="Q1", confidence=1.0, entity_type="Company",
                        details={"qid": "Q1", "method": "exact:P1278"})
    with patch.object(links, "apply", AsyncMock(return_value="wiki_link")) as apply:
        assert await actions.execute(MagicMock(), "neo4j", decision=decision) == "wiki_link"
    apply.assert_awaited_once()
    assert apply.call_args.kwargs["qid"] == "Q1"


def test_qid_of_accepts_items_only():
    assert mirror.qid_of("http://www.wikidata.org/entity/Q81230") == "Q81230"
    assert mirror.qid_of("http://www.wikidata.org/entity/P31") is None
    assert mirror.qid_of("http://data.fontem.eu/id/Company/x") is None


@pytest.mark.asyncio
async def test_items_for_groups_properties_by_item(monkeypatch):
    bindings = [
        {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "p": {"value": "P1278"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "p": {"value": "P3608"}},
    ]
    select = AsyncMock(return_value=bindings)
    monkeypatch.setattr(mirror, "select", select)
    found = await mirror.items_for([("P1278", "X"), ("P3608", "DE1")])
    assert found == {"Q1": {"P1278", "P3608"}}
    query = select.call_args.args[0]
    branch = '{ ?item <http://www.wikidata.org/prop/direct/P1278> "X" . BIND("P1278" AS ?p) }'
    assert branch in query
    assert " UNION " in query
    assert "VALUES" not in query


@pytest.mark.asyncio
async def test_items_for_skips_the_mirror_when_there_is_nothing_to_ask(monkeypatch):
    select = AsyncMock()
    monkeypatch.setattr(mirror, "select", select)
    assert await mirror.items_for([]) == {}
    select.assert_not_called()


@pytest.mark.asyncio
async def test_select_turns_transport_errors_into_mirror_unavailable(monkeypatch):
    def _boom(request):
        raise httpx.ConnectError("refused", request=request)
    real = httpx.AsyncClient

    def _client(**kwargs):
        return real(transport=httpx.MockTransport(_boom), **kwargs)
    monkeypatch.setattr(mirror.httpx, "AsyncClient", _client)
    with pytest.raises(mirror.MirrorUnavailable):
        await mirror.select("SELECT * WHERE { ?s ?p ?o }")


def test_literal_escapes_quotes():
    assert mirror._literal('a"b\\c') == '"a\\"b\\\\c"'  # pylint: disable=protected-access


@pytest.mark.asyncio
async def test_select_returns_bindings(monkeypatch):
    body = {"head": {"vars": ["item"]}, "results": {"bindings": [
        {"item": {"type": "uri", "value": "http://www.wikidata.org/entity/Q1"}}]}}

    def _answer(request):
        assert request.headers["accept"] == "application/sparql-results+json"
        return httpx.Response(200, json=body)
    real = httpx.AsyncClient

    def _client(**kwargs):
        return real(transport=httpx.MockTransport(_answer), **kwargs)
    monkeypatch.setattr(mirror.httpx, "AsyncClient", _client)
    assert await mirror.select("SELECT ?item WHERE {}") == body["results"]["bindings"]


@pytest.mark.asyncio
async def test_current_reads_the_edge():
    driver, session = _driver()
    result = AsyncMock()
    result.single = AsyncMock(return_value={"qid": "Q9", "method": "exact:P2657"})
    session.run = AsyncMock(return_value=result)
    assert await links.current(driver, None, "Lobbyist", "1-23") == links.Link("Q9", "exact:P2657")
    result.single = AsyncMock(return_value=None)
    assert await links.current(driver, None, "Lobbyist", "1-23") is None


@pytest.mark.asyncio
async def test_labelled_leaves_places_out_for_companies(monkeypatch):
    select = AsyncMock(return_value=[])
    monkeypatch.setattr(mirror, "select", select)
    await mirror.labelled(["blumenthal"], "Q32", places=False)
    company_query = select.call_args.args[0]
    await mirror.labelled(["blumenthal"], "Q32", places=True)
    authority_query = select.call_args.args[0]
    assert "Q486972" in company_query
    assert "P1082" in company_query
    assert "Q486972" not in authority_query
    assert "P1082" not in authority_query
