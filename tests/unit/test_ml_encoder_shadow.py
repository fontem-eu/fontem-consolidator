"""ml_company_match asks the pair encoder in shadow: the encoder's score and
what it would do are recorded beside what the trees did, and nothing the
rule decides changes. A dead or slow encoder costs one timeout a minute."""
import asyncio
import json
import math
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src.config import settings
from src.consolidator import audit
from src.consolidator.ml import encoder as ml_encoder
from src.consolidator.ml.encoder import EncoderClient
from src.consolidator.ml.pair_text import pair_text
from src.consolidator.ml.profile import Profile
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company import ml_match
from src.consolidator.rules.company.ml_match import MlCompanyMatch, encoder_would

LINES = {"context": {"candidate": 7.5, "auto": 7.9}, "name_only": {"candidate": 7.6, "auto": 8.0}}
URL = "http://encoder.test:8080"


def _answer(scores, model="company-match-encoder/1"):
    def handler(request: httpx.Request) -> httpx.Response:
        asked = json.loads(request.content)["pairs"]
        assert request.url.path == "/score"
        return httpx.Response(200, json={"model": model, "lines": LINES,
                                         "scores": scores[:len(asked)], "ms": 3.0})
    return handler


class Counting(httpx.MockTransport):
    def __init__(self, handler):
        self.calls = 0

        def counted(request):
            self.calls += 1
            return handler(request)
        super().__init__(counted)


class TestClient:
    def test_an_answer_is_an_opinion_in_the_order_asked(self):
        client = EncoderClient(URL, 1.0, transport=httpx.MockTransport(_answer([8.1, 2.0])))
        opinion = asyncio.run(client.opinion([("a", "b"), ("c", "d")]))
        assert opinion.model == "company-match-encoder/1"
        assert opinion.scores == [8.1, 2.0]
        assert opinion.lines == LINES
        assert opinion.ms >= 0

    @pytest.mark.parametrize("handler", [
        lambda r: httpx.Response(503, json={"error": "device busy"}),
        lambda r: httpx.Response(200, json={"model": "m", "lines": LINES, "scores": [1.0]}),
        lambda r: httpx.Response(200, text="not json"),
        lambda r: httpx.Response(200, json={"scores": [1.0, 2.0]}),
    ])
    def test_no_fitting_answer_is_no_opinion_and_a_pause(self, handler):
        transport = Counting(handler)
        client = EncoderClient(URL, 1.0, pause_s=60, transport=transport)
        assert asyncio.run(client.opinion([("a", "b"), ("c", "d")])) is None
        assert asyncio.run(client.opinion([("a", "b"), ("c", "d")])) is None
        assert transport.calls == 1

    def test_an_unreachable_encoder_is_no_opinion(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)
        client = EncoderClient(URL, 1.0, transport=httpx.MockTransport(refuse))
        assert asyncio.run(client.opinion([("a", "b")])) is None

    def test_nothing_to_ask_asks_nothing(self):
        transport = Counting(_answer([]))
        assert asyncio.run(EncoderClient(URL, 1.0, transport=transport).opinion([])) is None
        assert transport.calls == 0

    def test_configured_by_url_one_client_each(self, monkeypatch):
        monkeypatch.setattr(settings, "ml_encoder_url", "")
        assert ml_encoder.client() is None
        monkeypatch.setattr(settings, "ml_encoder_url", URL)
        assert ml_encoder.client() is ml_encoder.client()
        assert ml_encoder.client().url == URL


ME = Profile(name="Euroimmun Polska Sp. z o.o.", country="POL", member_ids=("me",),
             buyers={"b1": 2}, contracts=2, years={"2024": 2})
WITH = Profile(name='"EUROIMMNUN POLSKA" Sp. z o.o.', country="POL", member_ids=("t1",),
               buyers={"b1": 1}, contracts=1, years={"2025": 1})
WITHOUT = Profile(name="Euroimmun Polska", country="POL", member_ids=("t2",))


def _candidates():
    return [Candidate(Entity("Company", gid, {"gmr_id": gid, "name": p.name, "country": "POL"}),
                      {"ml_probability": 0.5, "ml_regime": "context"})
            for gid, p in (("t1", WITH), ("t2", WITHOUT))]


class TestAskEncoder:
    def test_each_candidate_gets_its_score_regime_and_lines(self):
        client = AsyncMock()
        client.opinion.return_value = ml_encoder.Opinion("company-match-encoder/1", [8.1, 7.0],
                                                         LINES, 4.0)
        candidates = _candidates()
        with patch.object(ml_encoder, "client", return_value=client):
            asyncio.run(ml_match.ask_encoder(ME, {"t1": WITH, "t2": WITHOUT}, candidates))
        client.opinion.assert_awaited_once_with([pair_text(ME, WITH), pair_text(ME, WITHOUT)])
        first, second = (c.context["encoder"] for c in candidates)
        assert first == {"model": "company-match-encoder/1", "score": 8.1, "regime": "context",
                         "lines": LINES["context"]}
        assert second["regime"] == "name_only"
        assert second["lines"] == LINES["name_only"]

    @pytest.mark.parametrize("client", [None, AsyncMock(opinion=AsyncMock(return_value=None))])
    def test_no_encoder_or_no_opinion_leaves_the_candidates_as_they_were(self, client):
        candidates = _candidates()
        with patch.object(ml_encoder, "client", return_value=client):
            asyncio.run(ml_match.ask_encoder(ME, {"t1": WITH, "t2": WITHOUT}, candidates))
        assert all("encoder" not in c.context for c in candidates)


def test_a_vetoed_pair_is_never_asked_about():
    me = Entity("Company", "me", {"gmr_id": "me", "name": ME.name, "country": "POL"})
    clean, conflicted, hard = _candidates() + [Candidate(
        Entity("Company", "t3", {"gmr_id": "t3", "name": "Euroimmun Polska", "country": "POL",
                                 "vat": "PL5250000009"}), {"ml_probability": 0.5})]
    conflicted.context["ml_cluster_conflict"] = "vat"
    me.properties["vat"] = "PL6481997718"
    assert not ml_match.vetoed(me, clean)
    assert ml_match.vetoed(me, conflicted)
    assert ml_match.vetoed(me, hard)


def _shadowed(score, a="Straumann Aktiebolag", b="Straumann AB", country="SWE",
              regime="context"):
    entity = Entity("Company", "A", {"name": a, "country": country})
    candidate = Candidate(Entity("Company", "B", {"name": b, "country": country}),
                          {"ml_probability": 0.01, "ml_regime": "context",
                           "encoder": {"model": "company-match-encoder/1", "score": score,
                                       "regime": regime, "lines": LINES[regime]}})
    return entity, candidate


class TestEncoderWould:
    @pytest.mark.parametrize("score, action", [(8.0, "merge"), (7.7, "flag"), (7.0, "noop")])
    def test_its_lines_decide(self, score, action):
        assert encoder_would(*_shadowed(score), None) == (action, None)

    def test_two_companies_by_name_are_proposed_not_asserted(self):
        entity, candidate = _shadowed(9.0, "Proplasma Sp. z o.o.", "Proplasma Sp. z o. o. Sp.k.",
                                      "POL")
        assert encoder_would(entity, candidate, None) == ("flag", "legal_forms_differ")

    def test_a_conflict_the_rule_skipped_stops_it_too(self):
        assert encoder_would(*_shadowed(9.0), "cluster_id_conflict") == ("noop", None)


@pytest.fixture(name="wide")
def _wide(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_pooling", True)
    monkeypatch.setattr(settings, "ml_match_wide", True)


@pytest.mark.usefixtures("wide")
class TestResolveInShadow:
    def test_the_trees_decide_and_the_encoder_is_recorded_beside_them(self):
        entity, candidate = _shadowed(8.0)
        record = AsyncMock()
        with patch.object(audit, "record_shadow", record):
            decision = asyncio.run(MlCompanyMatch().resolve(entity, candidate))
        assert decision.action == "noop"                       # the trees' call
        assert decision.details["encoder_would"] == "merge"
        assert decision.details["encoder_score"] == 8.0
        assert decision.details["encoder_model"] == "company-match-encoder/1"
        record.assert_awaited_once()
        row = record.await_args.kwargs
        assert (row["tree_action"], row["encoder_action"], row["regime"]) == ("noop", "merge",
                                                                              "context")
        assert row["source_id"] == "A"
        assert row["target_id"] == "B"
        assert row["skipped"] is None

    def test_when_neither_acts_nothing_is_recorded(self):
        record = AsyncMock()
        with patch.object(audit, "record_shadow", record):
            decision = asyncio.run(MlCompanyMatch().resolve(*_shadowed(1.0)))
        assert decision.details["encoder_would"] == "noop"
        record.assert_not_awaited()

    def test_without_an_opinion_the_decision_is_as_before(self):
        entity, candidate = _shadowed(8.0)
        del candidate.context["encoder"]
        record = AsyncMock()
        with patch.object(audit, "record_shadow", record):
            decision = asyncio.run(MlCompanyMatch().resolve(entity, candidate))
        assert "encoder_would" not in decision.details
        record.assert_not_awaited()


@pytest.fixture(name="decides")
def _decides(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_pooling", True)
    monkeypatch.setattr(settings, "ml_match_wide", True)
    monkeypatch.setattr(settings, "ml_encoder_decides", True)


def _tree_flag_probability() -> float:
    """A trees' probability between its candidate and automatic lines (context)."""
    th = ml_match._model().thresholds["context"]  # pylint: disable=protected-access
    return (th.candidate + th.auto) / 2


@pytest.mark.usefixtures("decides")
class TestEitherModelDecides:
    """Owner, 2026-12-22: assert if either model is past its automatic line,
    propose if either is past its candidate line."""

    @staticmethod
    def _decide(score, p=0.01, **names):
        entity, candidate = _shadowed(score, **names)
        candidate.context["ml_probability"] = p
        record = AsyncMock()
        with patch.object(audit, "record_shadow", record):
            decision = asyncio.run(MlCompanyMatch().resolve(entity, candidate))
        record.assert_not_awaited()          # the decision log holds both opinions now
        return decision

    def test_the_encoder_alone_past_its_automatic_line_asserts(self):
        decision = self._decide(8.0)
        assert decision.action == "merge"
        assert decision.details["decided_by"] == ["encoder"]
        assert decision.details["encoder_threshold"] == LINES["context"]["auto"]
        assert decision.confidence == pytest.approx(1 / (1 + math.exp(-8.0)))

    def test_the_encoder_alone_past_its_candidate_line_proposes(self):
        decision = self._decide(7.7)
        assert decision.action == "flag"
        assert decision.details["decided_by"] == ["encoder"]
        assert decision.details["encoder_threshold"] == LINES["context"]["candidate"]

    def test_the_trees_alone_still_propose(self):
        decision = self._decide(1.0, p=_tree_flag_probability())
        assert decision.action == "flag"
        assert decision.details["decided_by"] == ["trees"]
        assert decision.confidence == _tree_flag_probability()

    def test_both_past_their_candidate_lines_are_named(self):
        decision = self._decide(7.7, p=_tree_flag_probability())
        assert decision.action == "flag"
        assert decision.details["decided_by"] == ["trees", "encoder"]

    def test_neither_past_a_line_is_nothing(self):
        decision = self._decide(1.0)
        assert decision.action == "noop"
        assert decision.details["decided_by"] == []
        assert decision.confidence == 0.0

    def test_two_companies_by_name_are_proposed_whoever_is_sure(self):
        decision = self._decide(9.0, a="Proplasma Sp. z o.o.", b="Proplasma Sp. z o. o. Sp.k.",
                                country="POL")
        assert decision.action == "flag"
        assert decision.details["held_for_review"] == "legal_forms_differ"

    def test_an_identifier_conflict_stops_the_encoder_too(self):
        entity, candidate = _shadowed(9.0)
        candidate.context["ml_cluster_conflict"] = "vat"
        decision = asyncio.run(MlCompanyMatch().resolve(entity, candidate))
        assert decision.action == "noop"
        assert decision.details["skipped"] == "cluster_id_conflict"


class _Cursor:
    def __init__(self, row=None, rowcount=0):
        self._row, self.rowcount = row, rowcount

    def fetchone(self):
        return self._row


class _Conn:
    def __init__(self, table=None):
        self.table, self.executed = table, []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if "to_regclass" in sql:
            return _Cursor((self.table,))
        if "CREATE TABLE" in sql:
            self.table = "consolidation.encoder_shadow"
        return _Cursor(rowcount=2)


class _Store:
    def __init__(self, conn, fail=False):
        self.conn, self.fail = conn, fail

    @staticmethod
    def configured():
        return True

    def run(self, fn):
        if self.fail:
            raise RuntimeError("postgres is down")
        return fn(self.conn)


ROW = {"source_id": "A", "target_id": "B", "regime": "context", "tree_probability": 0.01,
       "tree_action": "noop", "encoder_model": "company-match-encoder/1", "encoder_score": 8.0,
       "encoder_action": "merge", "held": None, "skipped": None}


class TestShadowTable:
    def test_created_once_after_a_catalog_check_then_written(self, monkeypatch):
        conn = _Conn()
        monkeypatch.setattr(audit, "_store", _Store(conn))
        asyncio.run(audit.record_shadow(**ROW))
        asyncio.run(audit.record_shadow(**ROW))
        sqls = [sql for sql, _ in conn.executed]
        assert sum("CREATE TABLE" in s for s in sqls) == 1
        inserts = [p for s, p in conn.executed if s.lstrip().startswith("INSERT")]
        assert inserts == [ROW, ROW]

    @pytest.mark.parametrize("other_pod_made_it", [True, False])
    def test_a_creation_race_is_lost_quietly_only_if_the_table_exists(self, monkeypatch,
                                                                       other_pod_made_it):
        class Racing(_Conn):
            def execute(self, sql, params=None):
                if "CREATE TABLE" in sql:
                    if other_pod_made_it:
                        self.table = "consolidation.encoder_shadow"
                    raise RuntimeError("duplicate")
                return super().execute(sql, params)
        conn = Racing()
        monkeypatch.setattr(audit, "_store", _Store(conn))
        asyncio.run(audit.record_shadow(**ROW))     # logged, never raised
        inserted = any(s.lstrip().startswith("INSERT") for s, _ in conn.executed)
        assert inserted is other_pod_made_it

    def test_a_failure_is_logged_not_raised(self, monkeypatch):
        monkeypatch.setattr(audit, "_store", _Store(_Conn(), fail=True))
        asyncio.run(audit.record_shadow(**ROW))

    def test_nothing_is_written_without_the_events_database(self, monkeypatch):
        monkeypatch.delenv("EVENTS_DATABASE_URL", raising=False)
        monkeypatch.setattr(audit, "_store", audit._Store())  # pylint: disable=protected-access
        asyncio.run(audit.record_shadow(**ROW))

    def test_pruned_with_the_rule_decisions(self, monkeypatch):
        conn = _Conn(table="consolidation.encoder_shadow")
        monkeypatch.setattr(audit, "_store", _Store(conn))
        asyncio.run(audit.prune(30, batch=10))
        assert any("DELETE FROM consolidation.encoder_shadow" in s for s, _ in conn.executed)
