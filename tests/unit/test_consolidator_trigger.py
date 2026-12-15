"""Tests for ConsolidatorTrigger — the gmr-events consumer that
POSTs each input event to the consolidator dispatch endpoint.

Covers the cycle-prevention contract:
  - Upsert/Delete events are dispatched.
  - AssertSameAs / RetractSameAs / Begin/EndGraphReplace are skipped
    (the trigger MUST NOT re-dispatch the consolidator's own outputs).
  - 409 from the dispatch is treated as success.
  - Other 4xx/5xx raise so the EventConsumer's batch retry handles it.
"""
# import-outside-toplevel: ConsumerConfig / ConsolidatorTrigger /
# threading helpers are imported inside the fixture or test bodies
# so the env-var patches above and per-test monkeypatches activate
# before the consumer's __init__ reaches for them.
# redefined-outer-name: `trigger` is the pytest fixture name and
# is passed positionally to each test by pytest's intended pattern.
# unused-argument: handler stubs take `req` to match the httpx
# transport signature even when they don't read it.
# protected-access: the repeat tests stand in for the events connection.
# pylint: disable=import-outside-toplevel,redefined-outer-name,unused-argument,protected-access
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pytest


def _envelope(seq: int, event_type: str, **overrides):
    """Build a duck-typed envelope. ConsolidatorTrigger reads
    seq/event_type/iri/domain/payload/batch_id/producer."""
    base = {
        "seq": seq, "event_type": event_type, "iri": "x", "domain": "test",
        "payload": {"gmr_id": "abc"} if event_type.startswith("Upsert") else {},
        "batch_id": None, "producer": "test",
    }
    base.update(overrides)
    return type("E", (), base)()


@pytest.fixture
def trigger():
    """Construct the trigger with env stubbed; bypass EventConsumer's
    Postgres-touching __init__ pieces by passing a config directly."""
    with patch.dict(os.environ, {
        "CONSOLIDATOR_URL": "http://fontem-consolidator.test:8000",
        "EVENT_CONSUMER_NAME": "consolidator_trigger",
        "EVENTS_DATABASE_URL": "postgresql://stub",
    }):
        from fontem_events.consumer import ConsumerConfig
        from src.consolidator.trigger.consumer import ConsolidatorTrigger
        cfg = ConsumerConfig(
            name="consolidator_trigger",
            dsn="postgresql://stub",
            metrics_port=None,
        )
        yield ConsolidatorTrigger(cfg)


def _client_factory(handler):
    """Build a (constructor) callable that pretends to be httpx.Client
    but returns a real client with a mock transport. The trigger calls
    ``httpx.Client(timeout=...)``; our factory ignores that and returns
    a transport-stubbed client instead."""
    real_client_cls = httpx.Client

    def _ctor(*_args, **_kwargs):
        return real_client_cls(transport=httpx.MockTransport(handler))

    return _ctor


def test_input_types_dispatched(trigger):
    batch = [
        _envelope(10, "UpsertCompany"),
        _envelope(11, "UpsertFiling", payload={"gmr_id": "abc"}),
        _envelope(12, "DeleteCompany"),
    ]
    posted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append(str(req.url))
        return httpx.Response(200, json={"outcome": "consolidated"})

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        trigger.handle(batch)
    assert len(posted) == 3, posted
    assert all(url.endswith("/events/dispatch") for url in posted)


def test_consolidator_outputs_skipped_no_loop(trigger):
    """The cycle-break: if the consolidator emits AssertSameAs back
    into the log, the trigger must NOT POST it back to dispatch.
    Same for RetractSameAs and the Begin/End graph-replace markers."""
    batch = [
        _envelope(20, "AssertSameAs",   payload={"a_iri": "x", "b_iri": "y"}),
        _envelope(21, "RetractSameAs",  payload={"a_iri": "x", "b_iri": "y"}),
        _envelope(22, "BeginGraphReplace", payload={"graph_iri": "g"}),
        _envelope(23, "EndGraphReplace",   payload={"graph_iri": "g"}),
    ]
    posted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append(str(req.url))
        return httpx.Response(200)

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        trigger.handle(batch)
    assert not posted, (
        "trigger dispatched a consolidator-output event; loop is open"
    )


def test_409_is_treated_as_success(trigger):
    batch = [_envelope(30, "UpsertCompany")]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "already done"})

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        # No exception → batch consumed, offset advances.
        trigger.handle(batch)


def test_5xx_raises_for_retry(trigger):
    batch = [_envelope(40, "UpsertCompany")]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="db down")

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        with pytest.raises(httpx.HTTPStatusError):
            trigger.handle(batch)


def test_4xx_other_than_409_raises(trigger):
    """A 400 means the trigger sent malformed data — we want
    EventConsumer's batch retry → DLQ to surface it, not silently skip."""
    batch = [_envelope(50, "UpsertCompany")]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad payload")

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        with pytest.raises(httpx.HTTPStatusError):
            trigger.handle(batch)


def test_concurrent_dispatch_threadpool(trigger):
    """The bounded executor sends the whole batch through the
    pool. We don't pin call ORDER (it's parallel) — just that all
    events reach the dispatch endpoint."""
    import threading
    import time as _t
    trigger.concurrency = 4
    batch = [_envelope(60 + i, "UpsertCompany") for i in range(8)]
    seen_threads: set[str] = set()
    posted: list[int] = []
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.read()
        seq = json.loads(body).get("seq")
        # Hold the worker briefly so the executor actually has to
        # use multiple threads to drain the batch — without this
        # delay an instant-return mock can serialise everything
        # onto a single worker on under-loaded CI runners.
        _t.sleep(0.05)
        with lock:
            posted.append(seq)
            seen_threads.add(threading.current_thread().name)
        return httpx.Response(200, json={"outcome": "consolidated"})

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        trigger.handle(batch)
    assert sorted(posted) == sorted(60 + i for i in range(8))
    # With concurrency=4 and 8 events that each hold for 50ms we
    # expect at least 2 distinct worker threads. Single-CPU CI is
    # still timesharing, but the explicit sleep forces overlap so
    # the pool MUST spin up >1 worker.
    assert len(seen_threads) >= 2, (
        f"expected concurrent dispatch, all ran on {seen_threads}"
    )


def test_contract_events_are_not_dispatched(trigger):
    """The only contract rule ever translated titles; fontem-translator does
    that from the event log. Every contract event reaching the consolidator
    cost a dispatch and a run for nothing — millions during a TED rescan."""
    batch = [
        _envelope(30, "UpsertContract", payload={"ted_notice_id": "344226-2021"}),
        _envelope(31, "DeleteContract", payload={"ted_notice_id": "344226-2021"}),
    ]
    posted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append(str(req.url))
        return httpx.Response(200)

    with patch(
        "src.consolidator.trigger.consumer.httpx.Client",
        _client_factory(handler),
    ):
        trigger.handle(batch)
    assert not posted


# ── repeats ────────────────────────────────────────────────────────────


class _Offsets:
    """The trigger's events connection, as far as reading the sink's offset
    goes: how far it is, and whether the read had its own transaction."""

    def __init__(self, trigger, graph_seq):
        self.graph_seq = graph_seq
        self.transactions = 0
        trigger.config.upstream_consumer = "neo4j_sink"
        trigger._read_offset = lambda name: self.graph_seq if name == "neo4j_sink" else 0
        trigger._connect = lambda: self

    @contextmanager
    def transaction(self):
        yield
        self.transactions += 1


def _handled(trigger, batch, status=200) -> list[int]:
    """Run one batch; the seqs that were posted, in order."""
    posted: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seq = json.loads(req.content)["seq"]
        posted.append(seq)
        return httpx.Response(status(seq) if callable(status) else status, json={})

    with patch("src.consolidator.trigger.consumer.httpx.Client", _client_factory(handler)):
        try:
            trigger.handle(batch)
        except httpx.HTTPStatusError:
            pass
    return sorted(posted)


def test_an_entity_restated_by_a_rescan_is_consolidated_once(trigger):
    offsets = _Offsets(trigger, graph_seq=900)
    first = [_envelope(10, "UpsertCompany"), _envelope(11, "UpsertCompany"),
             _envelope(12, "UpsertFiling", payload={"gmr_id": "abc"}),
             _envelope(13, "UpsertCompany", payload={"gmr_id": "other"})]
    assert _handled(trigger, first) == [10, 13]
    assert _handled(trigger, [_envelope(500, "UpsertCompany")]) == []
    assert offsets.transactions == 2  # else the offset commit would nest in the read


def test_what_the_graph_got_after_the_run_is_consolidated_again(trigger):
    offsets = _Offsets(trigger, graph_seq=100)
    assert _handled(trigger, [_envelope(10, "UpsertCompany")]) == [10]
    offsets.graph_seq = 300
    assert _handled(trigger, [_envelope(100, "UpsertCompany")]) == []
    assert _handled(trigger, [_envelope(101, "UpsertCompany")]) == [101]


def test_a_company_and_an_authority_with_one_id_are_two_entities(trigger):
    _Offsets(trigger, graph_seq=900)
    batch = [_envelope(10, "UpsertCompany", payload={"gmr_id": "x"}),
             _envelope(11, "UpsertAuthority", payload={"authority_id": "x"})]
    assert _handled(trigger, batch) == [10, 11]


def test_a_failed_run_covers_nothing(trigger):
    _Offsets(trigger, graph_seq=900)
    batch = [_envelope(10, "UpsertCompany", payload={"gmr_id": "fine"}),
             _envelope(11, "UpsertCompany")]
    _handled(trigger, batch, status=lambda seq: 500 if seq == 11 else 200)
    assert _handled(trigger, batch) == [11]


def test_without_an_upstream_nothing_is_known_to_be_a_repeat(trigger):
    batch = [_envelope(10, "UpsertCompany"), _envelope(11, "UpsertCompany")]
    assert _handled(trigger, batch) == [10, 11]
    assert _handled(trigger, batch) == [10, 11]


def test_the_memory_is_bounded(trigger, monkeypatch):
    from src.consolidator.trigger import consumer
    monkeypatch.setattr(consumer, "_REMEMBERED", 2)
    _Offsets(trigger, graph_seq=900)
    for seq, gmr_id in enumerate(("a", "b", "a", "c"), start=10):
        _handled(trigger, [_envelope(seq, "UpsertCompany", payload={"gmr_id": gmr_id})])
    assert [entity_id for _, entity_id in trigger._seen_to] == ["a", "c"]


def test_a_notice_profile_alone_asks_for_no_run(trigger):
    """The rules match names and numbers; a profile is read when one asserts."""
    from src.consolidator.trigger.consumer import asks_for_a_run
    profile = {"gmr_id": "abc", "notice_postal_codes": ["31000"], "notice_cities": None}
    assert not asks_for_a_run(_envelope(1, "UpsertCompany", payload=profile))
    assert asks_for_a_run(_envelope(2, "UpsertCompany", payload={**profile, "name": "Trescal"}))
    assert asks_for_a_run(_envelope(3, "UpsertCompany", payload={"gmr_id": "abc"}))
    assert not asks_for_a_run(_envelope(4, "AssertSameAs"))
    posted = []

    def handler(req):
        posted.append(json.loads(req.content)["seq"])
        return httpx.Response(200)

    with patch("src.consolidator.trigger.consumer.httpx.Client", _client_factory(handler)), \
            patch.object(trigger, "_graph_holds", return_value=0):
        trigger.handle([_envelope(5, "UpsertCompany", payload=profile),
                        _envelope(6, "UpsertCompany", payload={**profile, "name": "Trescal"})])
    assert posted == [6]
