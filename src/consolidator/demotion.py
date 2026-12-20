"""Turn assertions a fixed rule would only propose back into proposals.

The mechanics the per-rule demote commands share (demote_company_authority,
demote_fuzzy_names). For each batch of pairs:

  1. RetractSameAs is emitted for the batch (one transaction). The neo4j
     sink deletes the :SAME_AS -- and, as for every retraction, writes a
     :NOT_SAME_AS and drops the settled candidate.
  2. Once the sink has applied the batch (the :SAME_AS gone, its
     :NOT_SAME_AS there), the :NOT_SAME_AS the demotion caused is lifted:
     only edges carrying its reviewer tag, between the pairs it demoted.
     A demotion is not a correction; nobody ruled these pairs different.
  3. The pair is proposed again, through actions.execute with a "flag"
     decision -- the consolidator's own proposal path -- so it waits in
     the review queue.

A batch whose events did not land, or that the sink did not apply in
time, stops the run with nothing lifted; a re-run picks it up (a pair
still carrying its :SAME_AS is found by the command's scan again).

A run can be told to stop by a wall-clock time (`until`), checked between
batches, and to pause between batches (`pause`), so a long demotion can
run in daytime windows at a pace prod bears. A run killed mid-batch
(eviction, node reboot) can leave pairs the sink retracted but nobody
lifted and proposed; stranded_blocks / repair_stranded find and finish
those, by the demotion's reviewer tag.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from loguru import logger

from src.consolidator import actions, eventlog
from src.consolidator.rules.base import Decision


@dataclass(frozen=True)
class Demotion:
    """What one demote command retracts and re-proposes, and as whom."""

    rule: str
    reviewer: str
    reason: str
    source_label: str = "Company"
    target_label: str = "Company"

    def _match(self) -> str:
        return actions.match_pair(
            self.source_label, self.target_label, "p.source_id", "p.target_id",
        )

    def applied_query(self) -> str:
        """How far the sink has got with a batch. Read only; the edge is
        bound to a variable because test_merge_no_self_loops polices
        :SAME_AS writes by text."""
        return f"""
UNWIND $pairs AS p
{self._match()}
RETURN sum(CASE WHEN EXISTS {{ (a)-[s:SAME_AS]-(b) }} THEN 1 ELSE 0 END) AS standing,
       sum(CASE WHEN EXISTS {{ (a)-[:NOT_SAME_AS {{reviewer: $reviewer}}]-(b) }}
                THEN 1 ELSE 0 END) AS blocked
"""

    def unblock_query(self) -> str:
        return f"""
UNWIND $pairs AS p
{self._match()}
MATCH (a)-[n:NOT_SAME_AS {{reviewer: $reviewer}}]-(b)
DELETE n
RETURN count(n) AS lifted
"""


def _keys(pairs: list[dict]) -> list[dict]:
    return [{"source_id": p["source_id"], "target_id": p["target_id"]} for p in pairs]


def retract_rows(spec: Demotion, pairs: list[dict]) -> list[dict]:
    """The RetractSameAs rows for a batch, source -> target."""
    return [{
        "a_iri": actions.entity_iri(spec.source_label, p["source_id"]),
        "b_iri": actions.entity_iri(spec.target_label, p["target_id"]),
        "reason": spec.reason, "reviewer": spec.reviewer, "retracted_method": spec.rule,
        "domain": spec.source_label.lower(),
    } for p in pairs]


async def _wait_applied(session, spec: Demotion, pairs: list[dict], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = await session.run(
            spec.applied_query(), pairs=_keys(pairs), reviewer=spec.reviewer,
        )
        rec = await result.single()
        if rec and rec["standing"] == 0 and rec["blocked"] == len(pairs):
            return True
        await asyncio.sleep(2)
    return False


async def _repropose(driver, database: str, spec: Demotion, pairs: list[dict]) -> None:
    target_type = None if spec.target_label == spec.source_label else spec.target_label
    for p in pairs:
        await actions.execute(driver, database, decision=Decision(
            rule_name=spec.rule, action="flag", source_id=p["source_id"],
            target_id=p["target_id"], confidence=p["confidence"],
            entity_type=spec.source_label, target_type=target_type,
            details={"demoted": True, **(p.get("details") or {})},
        ))


@dataclass(frozen=True)
class Pace:
    """How fast a demotion may go: pairs per batch, seconds to rest
    between batches, and the wall-clock time (epoch seconds) after which
    no new batch starts."""

    batch: int = 200
    pause: float = 0.0
    until: float | None = None


# The pairs, the spec and the batching are each the caller's; bundling
# them would only rename the arguments.
async def demote(  # pylint: disable=too-many-arguments
    driver, database: str, spec: Demotion, pairs: list[dict], *, batch: int,
    timeout_s: float = 300, pace: Pace | None = None,
) -> tuple[int, bool]:
    """Batch by batch: retract, wait for the sink, lift the block, propose.
    Each pair: source_id, target_id, the confidence to propose it at and
    optional proposal details. Stops at the first batch that did not
    land, or before a batch that would start after `pace.until`.
    (pairs demoted, complete)."""
    pace = pace or Pace(batch=batch)
    done = 0
    async with driver.session(database=database) as session:
        for start in range(0, len(pairs), pace.batch):
            if pace.until is not None and time.time() >= pace.until:
                logger.info("demote: window closed at {d}/{t}; the rest waits for the next run",
                            d=done, t=len(pairs))
                return done, False
            if start and pace.pause:
                await asyncio.sleep(pace.pause)
            chunk = pairs[start:start + pace.batch]
            sent = await eventlog.emit_retract_same_as_many(retract_rows(spec, chunk))
            if sent != len(chunk):
                logger.error("demote: {s}/{n} RetractSameAs landed; stopping", s=sent, n=len(chunk))
                return done, False
            if not await _wait_applied(session, spec, chunk, timeout_s):
                logger.error("demote: the sink did not apply the batch within {t}s; stopping "
                             "(re-run once it has: lifted blocks are idempotent)", t=timeout_s)
                return done, False
            # Consumed before proposing: an auto-commit query is only
            # done once its result is, and the proposals run in other
            # sessions. Unconsumed, they raced the delete, met the block
            # still standing and wrote nothing -- 1,832 of 20,299 fuzzy
            # and 48 of 4,332 Company<->Authority demotions on shared
            # (2026-11-23) were left with neither assertion nor proposal.
            result = await session.run(
                spec.unblock_query(), pairs=_keys(chunk), reviewer=spec.reviewer)
            await result.consume()
            await _repropose(driver, database, spec, chunk)
            done += len(chunk)
            logger.info("demote: {d}/{t} pairs back in review", d=done, t=len(pairs))
    return done, True


async def restore(  # pylint: disable=too-many-arguments
    driver, database: str, spec: Demotion, pairs: list[dict], *, confidence: float,
    reason: str, batch: int = 200,
) -> tuple[int, int]:
    """Assert again pairs a demotion took back by mistake, through
    actions.execute with a "merge" decision: the rules' own assertion path,
    so the place and one-company guards still apply, and a pair they refuse
    stays a proposal that says why. Each batch's AssertSameAs events are
    written, then marked, as a run's are (engine._flush_pending_events);
    a batch whose events did not all land stops the run, marking nothing.
    (asserted, left as proposals)."""
    target_type = None if spec.target_label == spec.source_label else spec.target_label
    asserted = proposed = 0
    for start in range(0, len(pairs), batch):
        pending: list[dict] = []
        for p in pairs[start:start + batch]:
            outcome = await actions.execute(driver, database, collect=pending, decision=Decision(
                rule_name=spec.rule, action="merge", source_id=p["source_id"],
                target_id=p["target_id"], confidence=confidence,
                entity_type=spec.source_label, target_type=target_type,
                details={"restored": reason}))
            if outcome != "auto_assert":
                proposed += 1
        if not pending:
            continue
        sent = await eventlog.emit_assert_same_as_many(pending)
        if sent != len(pending):
            logger.error("restore: {s}/{n} AssertSameAs landed; stopping", s=sent, n=len(pending))
            return asserted, proposed
        await actions.mark_asserted(driver, database, pending)
        asserted += len(pending)
        logger.info("restore: {a} asserted again, {p} left as proposals, of {t}",
                    a=asserted, p=proposed, t=len(pairs))
    return asserted, proposed


def stranded_query(spec: Demotion) -> str:
    """Pairs a demotion's retraction reached but its lift did not: the
    sink wrote the :NOT_SAME_AS with the demotion's reviewer tag and the
    run died before lifting it. Read only."""
    return f"""
MATCH (a:{spec.source_label})-[n:NOT_SAME_AS {{reviewer: $reviewer}}]->(b:{spec.target_label})
RETURN a.{actions.key_property(spec.source_label)} AS source_id,
       b.{actions.key_property(spec.target_label)} AS target_id,
       a {{.name, .name_clean, .country, .lei, .vat, .cik, .registered_as}} AS a,
       b {{.name, .name_clean, .country, .lei, .vat, .cik, .registered_as}} AS b
"""


async def repair_stranded(driver, database: str, spec: Demotion, propose) -> int:
    """Lift and propose the pairs stranded_query finds. `propose(a, b)`
    gives (confidence, details) for a pair's node properties. The block
    is only lifted once no :SAME_AS stands (the sink has applied it).
    Returns the pairs repaired."""
    async with driver.session(database=database) as session:
        result = await session.run(stranded_query(spec), reviewer=spec.reviewer)
        rows = [dict(r) async for r in result]
        if not rows:
            return 0
        pairs = []
        for r in rows:
            confidence, details = propose(r["a"], r["b"])
            pairs.append({"source_id": r["source_id"], "target_id": r["target_id"],
                          "confidence": confidence, "details": details})
        if not await _wait_applied(session, spec, pairs, 300):
            logger.error("demote: {n} stranded pairs still carry :SAME_AS; not lifting",
                         n=len(pairs))
            return 0
        result = await session.run(spec.unblock_query(), pairs=_keys(pairs),
                                   reviewer=spec.reviewer)
        await result.consume()
    await _repropose(driver, database, spec, pairs)
    logger.info("demote: {n} pairs an interrupted run left blocked are back in review",
                n=len(pairs))
    return len(pairs)
