"""GET /wikidata/{type}/{id} and the permanent rejection."""
from unittest.mock import AsyncMock, patch

from src.consolidator.wikidata import links


def test_get_link_404_without_one(client):
    c, _ = client
    with patch.object(links, "current", AsyncMock(return_value=None)):
        assert c.get("/wikidata/Company/g1").status_code == 404


def test_get_link(client):
    c, _ = client
    linked = AsyncMock(return_value=links.Link("Q1", "exact:P1278"))
    with patch.object(links, "current", linked):
        body = c.get("/wikidata/Company/g1").json()
    assert body == {"entity_type": "Company", "entity_id": "g1",
                    "qid": "Q1", "method": "exact:P1278"}


def test_reject_records_then_unlinks_the_same_item(client):
    c, _ = client
    record = AsyncMock(return_value="d1")
    apply = AsyncMock(return_value="wiki_unlink")
    with patch("src.consolidator.audit.record_review", record), \
            patch.object(links, "current", AsyncMock(return_value=links.Link("Q1", "exact"))), \
            patch.object(links, "apply", apply):
        r = c.post("/wikidata/Authority/a1/reject", json={"qid": "Q1", "reviewer": "bm"})
    assert r.status_code == 200
    assert r.json() == {"rejected": "Q1", "unlinked": True}
    assert record.call_args.kwargs["decision_type"] == "wikidata_rejected"
    assert apply.call_args.kwargs["qid"] is None


def test_reject_leaves_a_different_link_alone(client):
    c, _ = client
    apply = AsyncMock()
    with patch("src.consolidator.audit.record_review", AsyncMock(return_value="d1")), \
            patch.object(links, "current", AsyncMock(return_value=links.Link("Q2", "exact"))), \
            patch.object(links, "apply", apply):
        r = c.post("/wikidata/Authority/a1/reject", json={"qid": "Q1", "reviewer": "bm"})
    assert r.json() == {"rejected": "Q1", "unlinked": False}
    apply.assert_not_called()


def test_reject_validates_inputs(client):
    c, _ = client
    assert c.post("/wikidata/Contract/x/reject",
                  json={"qid": "Q1", "reviewer": "bm"}).status_code == 422
    assert c.post("/wikidata/Company/x/reject",
                  json={"qid": "nope", "reviewer": "bm"}).status_code == 422
