"""The ``HAS_WIKI`` edge: an entity's link to the Wikidata item it is.

    (Company|Authority|Lobbyist)-[:HAS_WIKI {method, score, linked_at}]->
        (:WikidataItem {qid})

Deliberately not ``SAME_AS``. The read path closes identity over
``SAME_AS``, so a Wikidata item linked from three subsidiaries would merge
them into one entity. Here many entities may point at one item and nothing
merges because of it.

One link per entity. Written straight to Neo4j, like the consolidator's
candidates: no event, no sink. A rebuild of Neo4j from the event log drops
the links until the sweeper draws them again.
"""
from __future__ import annotations

from dataclasses import dataclass

from neo4j import AsyncDriver

from src.consolidator.entities import id_key_for

#: Entity labels that can carry a link. Interpolated into Cypher, so the
#: label is checked against this set before it is.
LINKABLE = frozenset({"Company", "Authority", "Lobbyist"})


@dataclass(frozen=True)
class Link:
    qid: str
    method: str


def _label(entity_type: str) -> str:
    if entity_type not in LINKABLE:
        raise ValueError(f"{entity_type!r} cannot carry a Wikidata link")
    return entity_type


async def current(driver: AsyncDriver, database: str | None,
                  entity_type: str, entity_id: str) -> Link | None:
    """The entity's link today, or None."""
    label = _label(entity_type)
    key = id_key_for(label)
    async with driver.session(database=database) as session:
        result = await session.run(
            f"MATCH (e:{label} {{{key}: $id}})-[r:HAS_WIKI]->(w:WikidataItem) "
            "RETURN w.qid AS qid, r.method AS method LIMIT 1",
            id=entity_id,
        )
        record = await result.single()
    if record is None:
        return None
    return Link(qid=record["qid"], method=record["method"])


# The columns of the edge, each named at the call site.
async def apply(  # pylint: disable=too-many-arguments
    driver: AsyncDriver, database: str | None, *,
    entity_type: str, entity_id: str,
    qid: str | None, method: str | None = None, score: float = 0.0,
) -> str:
    """Make ``qid`` the entity's only link, or remove its link when None.

    Returns the outcome the engine records: ``wiki_link`` or
    ``wiki_unlink``. Old edges are removed first, so a concurrent second
    evaluation that left two behind is repaired by the next one.
    """
    label = _label(entity_type)
    key = id_key_for(label)
    async with driver.session(database=database) as session:
        if qid is None:
            await session.run(
                f"MATCH (e:{label} {{{key}: $id}})-[old:HAS_WIKI]->() DELETE old",
                id=entity_id,
            )
            return "wiki_unlink"
        await session.run(
            f"MATCH (e:{label} {{{key}: $id}}) "
            "OPTIONAL MATCH (e)-[old:HAS_WIKI]->() "
            "DELETE old "
            "WITH DISTINCT e "
            "MERGE (w:WikidataItem {qid: $qid}) "
            "MERGE (e)-[r:HAS_WIKI]->(w) "
            "SET r.method = $method, r.score = $score, r.linked_at = datetime()",
            id=entity_id, qid=qid, method=method, score=score,
        )
    return "wiki_link"


async def is_active(driver: AsyncDriver, database: str | None,
                    entity_type: str, entity_id: str) -> bool:
    """Whether the name lane should look for this entity at all.

    Authorities and lobbyists always. A company only when it won a contract
    or filed something (a grant, a lobbying declaration): the ~5M register-
    only companies get exact matching alone, because nobody reads their
    pages and their names are where a name match goes wrong most.
    """
    if entity_type != "Company":
        return entity_type in LINKABLE
    async with driver.session(database=database) as session:
        result = await session.run(
            "MATCH (c:Company {gmr_id: $id}) "
            "RETURN EXISTS { (c)<-[:AWARDED_TO]-() } "
            "    OR EXISTS { (c)<-[:FILED_BY]-() } AS active",
            id=entity_id,
        )
        record = await result.single()
    return bool(record and record["active"])
