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


# The pairs, the spec and the batching are each the caller's; bundling
# them would only rename the arguments.
async def demote(  # pylint: disable=too-many-arguments
    driver, database: str, spec: Demotion, pairs: list[dict], *, batch: int,
    timeout_s: float = 300,
) -> tuple[int, bool]:
    """Batch by batch: retract, wait for the sink, lift the block, propose.
    Each pair: source_id, target_id, the confidence to propose it at and
    optional proposal details. Stops at the first batch that did not
    land. (pairs demoted, complete)."""
    done = 0
    async with driver.session(database=database) as session:
        for start in range(0, len(pairs), batch):
            chunk = pairs[start:start + batch]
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
