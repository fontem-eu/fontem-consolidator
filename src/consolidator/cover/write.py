"""Writing a buyer's cover decisions.

An assertion is an ``UpsertRelationship`` event (predicate ``coveredBy``):
the Neo4j sink writes ``(base)-[:COVERED_BY]->(ted)`` and stamps the BASE
contract ``covered = true``, which every aggregate reads to count the pair
once; the Virtuoso sink projects ``fontem:coveredBy``. A proposal is the
consolidator's own workflow record, written to Neo4j directly as
:SAME_AS_CANDIDATE is: ``(base)-[:COVERED_BY_CANDIDATE {status: pending}]->(ted)``.
A pending proposal also stamps ``covered``: the model's proposals are mostly
true duplicates, so counting them twice while they wait for review is the
larger error. Declining one clears the stamp (api/routes/cover_candidates.py).
"""

from __future__ import annotations

from datetime import datetime, timezone

from neo4j import AsyncDriver

from src.config import settings
from src.consolidator import eventlog
from src.consolidator.cover.decide import Decision
from src.consolidator.cover.registers import of_contract

PREDICATE = "http://data.fontem.eu/ontology#coveredBy"
IRI = "http://data.fontem.eu/id/ContractEntity/{}"

_PROPOSE = """
UNWIND $rows AS r
MATCH (b:Contract {contract_key: r.base})
MATCH (t:Contract {contract_key: r.ted})
MERGE (b)-[c:COVERED_BY_CANDIDATE]->(t)
ON CREATE SET c.status = 'pending', c.detected_at = $now
SET c.confidence = r.score, c.runner_up = r.runner_up, c.method = r.method,
    c.procedure_id = r.procedure, c.updated_at = $now
WITH b, c WHERE c.status = 'pending'
SET b.covered = true
"""


def relationship_rows(decisions: list[Decision]) -> list[dict]:
    return [{
        "src_iri": IRI.format(d.base_key), "dst_iri": IRI.format(d.ted_key),
        "predicate": PREDICATE, "domain": "consolidation",
        "properties": {"confidence": round(d.score, 6), "method": of_contract(d.base_key).method,
                       "procedure_id": d.procedure},
    } for d in decisions if d.action == "assert"]


async def write(driver: AsyncDriver, decisions: list[Decision]) -> dict[str, int]:
    """Emit the assertions, then write the proposals. Returns what landed."""
    rows = relationship_rows(decisions)
    emitted = await eventlog.emit_relationships_many(rows)
    proposals = [{"base": d.base_key, "ted": d.ted_key, "score": d.score,
                  "runner_up": d.runner_up, "procedure": d.procedure,
                  "method": of_contract(d.base_key).method}
                 for d in decisions if d.action == "propose"]
    if proposals:
        async with driver.session(database=settings.neo4j_database) as session:
            await session.run(_PROPOSE, rows=proposals,
                              now=datetime.now(timezone.utc).isoformat())
    return {"asserted": emitted, "assert_failed": len(rows) - emitted,
            "proposed": len(proposals)}
