"""ConsolidatorTrigger — gmr-events EventConsumer that POSTs each
input event to the consolidator's ``/events/dispatch`` webhook.

Cycle prevention via ``INPUT_TYPES``: only Upsert*/Delete* events
are dispatched. The consolidator's own outputs (AssertSameAs,
RetractSameAs) and bracket markers (Begin/EndGraphReplace) advance
the offset without dispatch — the loop is broken by construction.

Concurrency: each batch is dispatched through a bounded thread
pool (``CONSOLIDATOR_TRIGGER_CONCURRENCY``, default 10). Order
doesn't matter inside a batch — each consolidate() runs against
its own entity in Neo4j and emits MERGE-based events, which are
idempotent. The whole batch's offset only commits once every
event in it has succeeded; if any one fails the batch retries
(individual successful events are no-ops on retry).

Repeats: consolidate() reads the entity from Neo4j, never from the
event, so one run covers every event the Neo4j sink had applied by
then. Later events for that entity, up to that point in the log, are
passed over. A rescan of TED re-states a company once per notice, and
the trigger falls days behind it (8.6M events on 2026-12-12); by the
time it gets to a company, the first run has already seen them all.
Remembered in memory: a restart only means doing some again.

Failure handling:
  * 2xx, 409                → success.
  * 5xx, network error      → raise; ``is_retryable`` classifies these
                              as the consolidator being unavailable, so
                              the offset holds and the batch replays
                              intact once it is back.
  * 4xx (other than 409/429) → raise; eventually DLQ'd via batch retry.

The retryable split matters more than it looks. Without it the base
class treats a repeated failure as poison and advances the offset past
it, and nothing re-emits a skipped event — a consolidator redeploy
would silently leave those entities un-consolidated for good.
virtuoso_sink lost 4,006 events to exactly that on 2026-09-06.

Per-event DLQ would require extending the EventConsumer base class
to commit per-event rather than per-batch. We accept batch-level
DLQ — payload-shape errors are rare and surface fast.
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import httpx
from fontem_event_schemas import EventEnvelope
from fontem_events.consumer import EventConsumer
from prometheus_client import Counter

logger = logging.getLogger(__name__)

# The consolidator only acts on entity events. Outputs from the
# consolidator (AssertSameAs / RetractSameAs) are intentionally
# excluded so the trigger doesn't re-dispatch its own writes.
# Control events (Begin/EndGraphReplace) carry no entity to
# consolidate.
INPUT_TYPES: frozenset[str] = frozenset({
    "UpsertCompany",
    "UpsertAuthority",
    "UpsertFiling",
    "DeleteCompany",
    "DeleteAuthority",
    "DeleteFiling",
})

# The entity an event asks to consolidate: its label and the payload field
# that holds its id, as src/api/routes/dispatch.py maps them.
_ENTITY: dict[str, tuple[str, str]] = {
    "UpsertCompany": ("Company", "gmr_id"),
    "UpsertFiling": ("Company", "gmr_id"),
    "UpsertAuthority": ("Authority", "authority_id"),
}

# What tender notices say of a record (event-schemas 0.42.0, fontem-api
# load_ted_company_profiles). No rule finds a candidate by it: the rules
# match names and numbers, and place_check reads the places when a rule
# asserts. An UpsertCompany that carries nothing else asks for no run; the
# first backfill sends about a million of them.
_PROFILE_ONLY: frozenset[str] = frozenset({
    "gmr_id", "notice_postal_codes", "notice_cities", "notice_nuts", "notice_websites",
    "notice_email_domains", "notice_size", "notice_listed", "notice_natural_person",
    "notice_owner_countries",
})

PROFILES = Counter(
    "consolidator_trigger_profile_only_total",
    "UpsertCompany events that only state a notice profile, passed over",
)

# Entities remembered as consolidated, the longest unseen forgotten first.
# About 200 bytes each.
_REMEMBERED = 1_000_000

REPEATS = Counter(
    "consolidator_trigger_repeats_total",
    "Events passed over: their entity was consolidated after the graph had them",
)


def asks_for_a_run(ev: EventEnvelope) -> bool:
    """An input event that can change what the rules find."""
    if ev.event_type not in INPUT_TYPES:
        return False
    keys = set(ev.payload or ())
    if ev.event_type == "UpsertCompany" and keys - {"gmr_id"} and keys <= _PROFILE_ONLY:
        PROFILES.inc()
        return False
    return True


def _entity(ev: EventEnvelope) -> tuple[str, str] | None:
    label, field = _ENTITY.get(ev.event_type, (None, None))
    entity_id = ev.payload.get(field) if field else None
    return (label, str(entity_id)) if entity_id else None


class ConsolidatorTrigger(EventConsumer):
    """Walks ``events.entity_events`` and triggers consolidation
    via a bounded HTTP fan-out per batch."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.consolidator_url = os.environ["CONSOLIDATOR_URL"].rstrip("/")
        self.timeout = float(
            os.environ.get("CONSOLIDATOR_HTTP_TIMEOUT", "60")
        )
        self.concurrency = max(1, int(
            os.environ.get("CONSOLIDATOR_TRIGGER_CONCURRENCY", "10")
        ))
        # entity -> the last seq the graph held when it was consolidated
        self._seen_to: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._seen_lock = threading.Lock()

    def is_retryable(self, exc: Exception) -> bool:
        """Is this the consolidator being unavailable, not a bad event?

        EventConsumer skips an event that fails max_attempts times in a
        row. Right for a malformed payload, wrong for a redeploy: the
        event log is the only copy and nothing re-emits a skipped
        event, so those entities would never be consolidated.

        A 4xx other than 429 is the consolidator rejecting THIS event,
        which is the poison case the skip exists for.
        """
        if isinstance(exc, (httpx.TransportError, httpx.StreamError)):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            return code == 429 or 500 <= code < 600
        return False

    def _graph_holds(self) -> int:
        """The seq up to which the Neo4j sink has applied the log; 0 when no
        upstream consumer is configured, and then nothing is a repeat."""
        if not self.config.upstream_consumer:
            return 0
        # A transaction of its own, or the batch's offset commit would nest
        # in the one this read leaves open. (no-member: pylint loses psycopg's
        # Connection on its way through the base class.)
        with self._connect().transaction():  # pylint: disable=no-member
            return self._read_offset(self.config.upstream_consumer)

    def _without_repeats(self, events: list[EventEnvelope],
                         graph_seq: int) -> list[EventEnvelope]:
        """The events whose entity still needs a run: the first per entity,
        unless an earlier run already covered it."""
        out, asked = [], set()
        for ev in events:
            entity = _entity(ev)
            if entity is None or ev.seq > graph_seq:
                out.append(ev)
            elif entity in asked or self._covered(entity, ev.seq):
                REPEATS.inc()
            else:
                out.append(ev)
                asked.add(entity)
        return out

    def _covered(self, entity: tuple[str, str], seq: int) -> bool:
        with self._seen_lock:
            if self._seen_to.get(entity, 0) < seq:
                return False
            self._seen_to.move_to_end(entity)
            return True

    def _remember(self, ev: EventEnvelope, graph_seq: int) -> None:
        entity = _entity(ev)
        if entity is None or ev.seq > graph_seq:
            return
        with self._seen_lock:
            self._seen_to[entity] = graph_seq
            self._seen_to.move_to_end(entity)
            while len(self._seen_to) > _REMEMBERED:
                self._seen_to.popitem(last=False)

    def handle(self, batch: list[EventEnvelope]) -> None:
        # Filter early — we don't want to spend executor slots on
        # events the trigger will skip.
        to_dispatch = [ev for ev in batch if asks_for_a_run(ev)]
        skipped = len(batch) - len(to_dispatch)
        if not to_dispatch:
            if skipped:
                logger.debug(
                    "batch: skipped=%d (nothing that asks for a run)", skipped,
                )
            return
        graph_seq = self._graph_holds()
        asked = len(to_dispatch)
        to_dispatch = self._without_repeats(to_dispatch, graph_seq)

        # One httpx.Client per worker so connection pools don't
        # serialise between threads. The Client itself is thread-safe
        # for concurrent requests, but a single shared pool of size
        # ~10 against the same target is fine — keep it simple.
        # Limits set just under the worker count to leave headroom.
        limits = httpx.Limits(
            max_connections=self.concurrency,
            max_keepalive_connections=self.concurrency,
        )
        with httpx.Client(timeout=self.timeout, limits=limits) as client:
            with ThreadPoolExecutor(
                max_workers=self.concurrency,
                thread_name_prefix="trigger",
            ) as pool:
                # list() forces all futures to surface their results
                # (and raise on first failure).
                results = list(pool.map(
                    lambda ev: self._dispatch(client, ev, graph_seq),
                    to_dispatch,
                ))
        logger.debug(
            "batch: dispatched=%d repeats=%d skipped=%d (concurrency=%d)",
            len(results), asked - len(to_dispatch), skipped, self.concurrency,
        )

    def _dispatch(
        self, client: httpx.Client, ev: EventEnvelope, graph_seq: int = 0,
    ) -> None:
        body = {
            "seq": ev.seq,
            "event_type": ev.event_type,
            "iri": ev.iri,
            "domain": ev.domain,
            "payload": ev.payload,
            "batch_id": str(ev.batch_id) if ev.batch_id else None,
            "producer": ev.producer,
        }
        url = f"{self.consolidator_url}/events/dispatch"
        r = client.post(url, json=body)
        # 409 means "already done" — idempotent success.
        if r.status_code == 409:
            logger.info(
                "dispatch seq=%s type=%s → 409 (treated as success)",
                ev.seq, ev.event_type,
            )
            self._remember(ev, graph_seq)
            return
        r.raise_for_status()
        self._remember(ev, graph_seq)
        logger.info(
            "dispatch seq=%s type=%s → %s",
            ev.seq, ev.event_type, r.status_code,
        )
