"""/cover-candidates: list proposed BASE -> TED duplicates, approve or decline them."""

from unittest.mock import AsyncMock, patch

from tests.unit.test_candidates_route import _stub_session

ROUTE = "src.api.routes.cover_candidates"
ROW = {
    "procedure": "7256/2025", "confidence": 0.97, "runner_up": 0.2,
    "detected_at": "2026-11-26T10:00:00+00:00",
    "ted": {"contract_key": "123456-2025", "title": "Lavandaria", "value_eur": 236343.29,
            "winners": ["CJR, LDA"]},
    "base": [{"contract_key": "base-pt:1", "title": "Lavandaria", "value_eur": 236343.29,
              "winners": ["Pessoa singular"]}],
}


def test_list_returns_one_row_per_procedure_pair(client):
    c, _ = client
    driver = _stub_session([[ROW]])
    with patch(f"{ROUTE}.get_driver", AsyncMock(return_value=driver)):
        r = c.get("/cover-candidates?limit=10")
    assert r.status_code == 200
    assert r.json() == [ROW]
    query = driver.session.return_value.__aenter__.return_value.run.call_args.args[0]
    assert "private_name" not in query


def test_approve_emits_covered_by_for_every_contract(client):
    c, _ = client
    driver = _stub_session([[{"base": "base-pt:1", "confidence": 0.97, "runner_up": 0.2},
                             {"base": "base-pt:2", "confidence": 0.97, "runner_up": 0.2}]])
    emit = AsyncMock(return_value=2)
    with patch(f"{ROUTE}.get_driver", AsyncMock(return_value=driver)), \
            patch(f"{ROUTE}.eventlog.emit_relationships_many", emit), \
            patch(f"{ROUTE}.audit.record_review", AsyncMock()):
        r = c.post("/cover-candidates/decide",
                   json={"ted_key": "123456-2025", "procedure_id": "7256/2025",
                         "decision": "approve", "reviewer": "r@x"})
    assert r.status_code == 200, r.text
    assert r.json() == {"outcome": "approved", "contracts": ["base-pt:1", "base-pt:2"],
                        "projected": True}
    rows = emit.call_args.args[0]
    assert [row["src_iri"].rsplit("/", 1)[-1] for row in rows] == ["base-pt:1", "base-pt:2"]


def test_decline_emits_nothing(client):
    c, _ = client
    driver = _stub_session([[{"base": "base-pt:1", "confidence": 0.6, "runner_up": 0.0}]])
    emit = AsyncMock()
    with patch(f"{ROUTE}.get_driver", AsyncMock(return_value=driver)), \
            patch(f"{ROUTE}.eventlog.emit_relationships_many", emit), \
            patch(f"{ROUTE}.audit.record_review", AsyncMock()):
        r = c.post("/cover-candidates/decide",
                   json={"ted_key": "123456-2025", "procedure_id": "1",
                         "decision": "decline", "reviewer": "r@x"})
    assert r.status_code == 200 and r.json()["outcome"] == "declined"
    emit.assert_not_called()


def test_an_unknown_pair_is_404(client):
    c, _ = client
    driver = _stub_session([[]])
    with patch(f"{ROUTE}.get_driver", AsyncMock(return_value=driver)):
        r = c.post("/cover-candidates/decide", json={"ted_key": "x", "procedure_id": "y",
                                                     "decision": "approve", "reviewer": "r"})
    assert r.status_code == 404


def test_an_approval_that_never_reached_the_event_log_says_so(client):
    c, _ = client
    driver = _stub_session([[{"base": "base-pt:1", "confidence": 0.97, "runner_up": 0.0}]])
    with patch(f"{ROUTE}.get_driver", AsyncMock(return_value=driver)), \
            patch(f"{ROUTE}.eventlog.emit_relationships_many", AsyncMock(return_value=0)), \
            patch(f"{ROUTE}.audit.record_review", AsyncMock()):
        r = c.post("/cover-candidates/decide",
                   json={"ted_key": "123456-2025", "procedure_id": "1",
                         "decision": "approve", "reviewer": "r"})
    assert r.json()["projected"] is False
