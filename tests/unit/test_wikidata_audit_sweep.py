"""The pieces of the Wikidata link that live outside wikidata/: the
permanent rejection lookup, and the sweeper rotating Lobbyist by title."""
from unittest.mock import patch

import pytest

from src.consolidator import audit, sweeper


@pytest.mark.asyncio
async def test_nothing_is_rejected_without_a_database(monkeypatch):
    monkeypatch.delenv("EVENTS_DATABASE_URL", raising=False)
    assert await audit.is_rejected(decision_type="wikidata_rejected", entity_type="Company",
                                   source_id="g1", target_id="Q1") is False


@pytest.mark.asyncio
async def test_a_failed_lookup_is_unavailable_not_false(monkeypatch):
    monkeypatch.setenv("EVENTS_DATABASE_URL", "postgresql://x")

    def _boom(_fn):
        raise ConnectionError("down")
    with patch.object(audit._store, "run", _boom):  # pylint: disable=protected-access
        with pytest.raises(audit.AuditUnavailable):
            await audit.is_rejected(decision_type="wikidata_rejected", entity_type="Company",
                                    source_id="g1", target_id="Q1")


@pytest.mark.asyncio
async def test_a_recorded_rejection_is_found(monkeypatch):
    monkeypatch.setenv("EVENTS_DATABASE_URL", "postgresql://x")
    seen = {}

    class _Cur:
        @staticmethod
        def fetchone():
            return (1,)

    class _Conn:
        @staticmethod
        def execute(sql, params):
            seen["sql"], seen["params"] = sql, params
            return _Cur()
    with patch.object(audit._store, "run", lambda fn: fn(_Conn())):  # pylint: disable=protected-access
        assert await audit.is_rejected(decision_type="wikidata_rejected", entity_type="Authority",
                                       source_id="a1", target_id="Q7") is True
    assert "origin = 'human'" in seen["sql"]
    assert seen["params"] == ("wikidata_rejected", "Authority", "a1", "Q7")


def test_sweeper_reads_lobbyists_by_title():
    # pylint: disable=protected-access
    assert sweeper._named("Lobbyist") == "n.title IS NOT NULL"
    assert sweeper._named("Company") == "n.name IS NOT NULL"


def test_wikidata_outcomes_are_recorded_and_classified():
    assert {"wiki_link", "wiki_unlink"} <= audit.RECORDED_OUTCOMES
    result = sweeper.engine.ConsolidationResult(
        run_id="r", entity_type="Lobbyist", entity_id="1-23",
        decisions=[{"outcome": "wiki_link"}], rules_fired=1)
    assert sweeper._classify(result) == "wikidata"  # pylint: disable=protected-access
    assert sweeper.engine._summarize(result.decisions) == "wikidata"  # pylint: disable=protected-access
