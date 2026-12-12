"""The review queue for register contracts (Portugal's BASE, France's DECP)
the cover matcher proposes as TED duplicates; "BASE" below is either.

``(base)-[:COVERED_BY_CANDIDATE {status}]->(ted)`` is written per BASE
contract by ``src.consolidator.cover``; a reviewer decides per BASE
*procedure* (all its contracts proposed for one TED procedure), because
that is the unit the matcher compares and the lots of one procedure stand
or fall together.

- **approve**: the proposals are marked approved and COVERED_BY is emitted
  for each contract (``UpsertRelationship``, predicate ``coveredBy``). The
  Neo4j sink writes the edge and keeps ``covered = true``.
- **decline**: the proposals are marked declined -- kept, so the matcher
  never proposes the pair again -- and ``covered`` is recomputed: it stays
  true only while the contract has a COVERED_BY or another pending proposal.
"""

from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

from src.config import settings
from src.consolidator import audit, eventlog
from src.consolidator.cover.decide import Decision
from src.consolidator.cover.registers import of_contract
from src.consolidator.cover.write import relationship_rows
from src.consolidator.neo4j.client import get_driver

router = APIRouter()

_PARTIES = "[(k)-[:AWARDED_TO]->(w:Company) | w.name]"
_LIST = f"""
MATCH (b:Contract)-[r:COVERED_BY_CANDIDATE]->(t:Contract)
WHERE coalesce(r.status, 'pending') = $status {{cursor}}
WITH t, r.procedure_id AS procedure, collect(b) AS bases, max(r.confidence) AS confidence,
     max(r.runner_up) AS runner_up, max(r.detected_at) AS detected_at
ORDER BY detected_at DESC, procedure
LIMIT $limit
RETURN procedure, confidence, runner_up, detected_at,
       t {{.contract_key, .title, .value_eur, .publication_date, .cpv, .procedure_type,
          .tenders_received, .ted_publication_number,
          winners: [(t)-[:AWARDED_TO]->(w:Company) | w.name]}} AS ted,
       [k IN bases | k {{.contract_key, .source, .source_id, .title, .value_eur, .signed_date,
                       .publication_date, .cpv, .procedure_type_raw, .base_price_eur,
                       winners: {_PARTIES}}}] AS base
"""

_SET_STATUS = """
MATCH (b:Contract)-[r:COVERED_BY_CANDIDATE]->(t:Contract {contract_key: $ted})
WHERE r.procedure_id = $procedure AND coalesce(r.status, 'pending') = 'pending'
SET r.status = $status, r.decided_at = $now, r.reviewer = $reviewer, r.note = $note
WITH b, r
SET b.covered = EXISTS { (b)-[:COVERED_BY]->() }
             OR EXISTS { (b)-[c:COVERED_BY_CANDIDATE]->() WHERE c.status = 'pending' }
             OR $status = 'approved'
RETURN b.contract_key AS base, r.confidence AS confidence, r.runner_up AS runner_up
"""


def _iso(value):
    return value.iso_format() if hasattr(value, "iso_format") else value


@router.get("/cover-candidates")
async def list_cover_candidates(
    response: Response,
    status: Annotated[str, Query(pattern="^(pending|declined|approved)$")] = "pending",
    limit: Annotated[int, Query(le=200)] = 50,
    cursor: Annotated[str | None, Query()] = None,
):
    """Proposed BASE -> TED duplicates, one row per (BASE procedure, TED procedure)."""
    driver = await get_driver()
    params: dict = {"status": status, "limit": limit}
    where = ""
    if cursor:
        where = "AND r.detected_at < $cursor"
        params["cursor"] = cursor
    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(_LIST.replace("{cursor}", where), **params)
        rows = [dict(r) async for r in result]
    out = [{**r, "detected_at": _iso(r["detected_at"])} for r in rows]
    if len(out) == limit and out[-1]["detected_at"]:
        response.headers["X-Next-Cursor"] = str(out[-1]["detected_at"])
    return out


class CoverDecision(BaseModel):
    """The pair travels in the body: a BASE procedure id may contain "/"."""

    ted_key: str
    procedure_id: str
    decision: Literal["approve", "decline"]
    reviewer: str
    note: str | None = None


@router.post(
    "/cover-candidates/decide",
    responses={404: {"description": "No pending proposal for this TED and BASE procedure."}},
)
async def decide_cover(body: CoverDecision):
    ted_key, procedure_id = body.ted_key, body.procedure_id
    status = "approved" if body.decision == "approve" else "declined"
    now = datetime.now(timezone.utc).isoformat()
    driver = await get_driver()
    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(_SET_STATUS, ted=ted_key, procedure=procedure_id,
                                   status=status, now=now, reviewer=body.reviewer,
                                   note=body.note)
        settled = [dict(r) async for r in result]
    if not settled:
        raise HTTPException(status_code=404, detail="no pending proposal for this pair")
    emitted = 0
    if status == "approved":
        decisions = [Decision("assert", r["base"], ted_key, procedure_id,
                              float(r["confidence"] or 0.0), float(r["runner_up"] or 0.0))
                     for r in settled]
        emitted = await eventlog.emit_relationships_many(relationship_rows(decisions))
    await audit.record_review(
        decision_type="manual_cover_" + status,
        rule_name=of_contract(settled[0]["base"]).method,
        entity_type="Contract", source_id=procedure_id, target_id=ted_key,
        reviewer=body.reviewer, review_note=body.note,
        confidence=max(float(r["confidence"] or 0.0) for r in settled),
    )
    return {"outcome": status, "contracts": [r["base"] for r in settled],
            # an approval whose COVERED_BY never reached the event log is not
            # published; the caller is told rather than reassured
            "projected": status != "approved" or emitted == len(settled)}
