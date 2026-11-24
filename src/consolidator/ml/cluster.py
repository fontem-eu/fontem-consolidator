"""A company as its SAME_AS cluster: pooled spellings, identifiers and contracts.

Rules score one node against one node. Once two nodes are asserted the same,
each carries part of the company's record -- one spelling, a few contracts, an
identifier the other lacks -- and every later decision about either should see
all of it. load_cluster_profiles reads a node's cluster and pools it:

- members: the node and the :Company nodes reachable over :SAME_AS (both
  directions) within MAX_HOPS, at most MAX_MEMBERS, breadth first
  (apoc.path.subgraphNodes: node-unique, so a dense cluster costs its size,
  not its paths);
- names: every distinct spelling the members carry, the node's own first;
- contracts: the most recent `max_contracts` of the members' union, each once;
- identifiers: canonical LEI / CIK / VAT / register numbers of every member.

cluster_conflict is find_conflict over two clusters: two companies whose
records name different LEIs are different companies even when the LEIs sit on
other members than the two nodes compared -- SAME_AS is transitive, so
asserting the pair would join both clusters.

The same read serves the dataset builders and the rule.
"""

from __future__ import annotations

from neo4j import AsyncDriver

from src.consolidator import identifiers
from src.consolidator.ml.profile import Profile, from_contracts

MAX_HOPS = 3
MAX_MEMBERS = 50

_STRONG = (("lei", identifiers.canon_lei), ("cik", identifiers.canon_cik),
           ("vat", identifiers.canon_vat))
_WEAK = (("registered_as", identifiers.canon_registration_number),)

_QUERY = """
UNWIND $ids AS id
MATCH (c:Company {gmr_id: id})
CALL apoc.path.subgraphNodes(c, {relationshipFilter: 'SAME_AS', labelFilter: '+Company',
                                 maxLevel: $max_hops, limit: $max_members})
YIELD node
WITH id, c, collect(node) AS found
WITH id, c, [c] + [m IN found WHERE m <> c] AS members
CALL (members) {
  UNWIND members AS m
  MATCH (m)<-[:AWARDED_TO]-(k:Contract)
  WITH DISTINCT k ORDER BY k.publication_date DESC LIMIT $max_contracts
  OPTIONAL MATCH (a:Authority)-[:AWARDED]->(k)
  WITH k, head(collect(a)) AS a
  RETURN collect({
    buyer: a.authority_id,
    buyer_contracts: CASE WHEN a IS NULL THEN null ELSE COUNT { (a)-[:AWARDED]->() } END,
    nuts: k.nuts, cpv: k.cpv, year: left(k.publication_date, 4), value: k.value_eur
  }) AS contracts
}
RETURN id, c.country AS country, contracts,
       [m IN members | m {.gmr_id, .name, .lei, .vat, .cik, .registered_as}] AS members
"""


def member_identifiers(members: list[dict]) -> dict[str, list[str]]:
    """Canonical identifiers of every member, by type."""
    out: dict[str, set[str]] = {}
    for prop, canon in _STRONG + _WEAK:
        values = {v for v in (canon(m.get(prop)) for m in members) if v}
        if values:
            out[prop] = values
    return {k: sorted(v) for k, v in out.items()}


def pooled(country: str | None, members: list[dict], contracts: list[dict]) -> Profile:
    """One Profile for a cluster: members[0] is the node itself."""
    names: list[str] = []
    for m in members:
        if m.get("name") and m["name"] not in names:
            names.append(m["name"])
    base = from_contracts(members[0].get("name") or "", country, contracts)
    return Profile(
        name=base.name, country=country, buyers=base.buyers, buyer_contracts=base.buyer_contracts,
        nuts=base.nuts, cpv=base.cpv, years=base.years, value_median=base.value_median,
        contracts=base.contracts, names=tuple(names), members=len(members),
        identifiers=member_identifiers(members),
        member_ids=tuple(m["gmr_id"] for m in members if m.get("gmr_id")),
    )


async def load_cluster_profiles(  # pylint: disable=too-many-arguments
    driver: AsyncDriver, database: str | None, ids: list[str], *, max_contracts: int,
    max_hops: int = MAX_HOPS, max_members: int = MAX_MEMBERS,
) -> dict[str, Profile]:
    """Pooled cluster profiles by gmr_id, in one read. Unknown ids are absent."""
    if not ids:
        return {}
    kwargs = {"database": database} if database else {}
    async with driver.session(**kwargs) as session:
        result = await session.run(_QUERY, ids=list(ids), max_contracts=max_contracts,
                                   max_hops=max_hops, max_members=max_members)
        rows = [record async for record in result]
    return {row["id"]: pooled(row["country"], [dict(m) for m in row["members"]],
                              list(row["contracts"])) for row in rows}


def cluster_conflict(a: Profile, b: Profile) -> tuple[str, list[str], list[str]] | None:
    """(property, a's values, b's values) when the two clusters' identifiers of
    one type share nothing; None otherwise. Tiers as find_conflict: a strong
    identifier both clusters share settles the pair, so a register number is
    only consulted when no LEI / CIK / VAT agreed."""
    agreed = False
    for prop, _ in _STRONG:
        x, y = set(a.identifiers.get(prop, ())), set(b.identifiers.get(prop, ()))
        if x and y:
            if not x & y:
                return prop, sorted(x), sorted(y)
            agreed = True
    if agreed:
        return None
    for prop, _ in _WEAK:
        x, y = set(a.identifiers.get(prop, ())), set(b.identifiers.get(prop, ()))
        if x and y and not x & y:
            return prop, sorted(x), sorted(y)
    return None
