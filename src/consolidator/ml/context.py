"""A company in full: its SAME_AS cluster with everything the graph knows about it.

Model v4 reads companies through this one query -- the dataset builders and
the rule alike -- so every feature is computed from the same facts:

- the cluster (as ml/cluster.py: :SAME_AS between companies, 3 hops, 50 members);
- its contracts, most recent first: buyer, place, CPV, year, value, title,
  procedure, number of tenders received, framework / EU-funded / single-bidder
  flags, and the other companies awarded the same contract (partners --
  consortium members, framework co-winners);
- the tenders it bid on without winning (:BID_ON);
- what the registers say: seat region (NUTS-2/3 from :LOCATED_IN), postal
  codes, cities, legal-form codes, Wikidata items, stock listings, identifiers.

TED suppliers carry no postal code and a country-level :LOCATED_IN; GLEIF
records carry a NUTS-3 seat, postal code and city. Where a side lacks a fact
the feature is missing (NaN), never zero.
"""

from __future__ import annotations

from neo4j import AsyncDriver

from src.consolidator.ml.cluster import MAX_HOPS, MAX_MEMBERS, member_identifiers
from src.consolidator.ml.profile import Profile, from_contracts

# Other winners read per contract: a 200-winner framework says no more than 10.
MAX_PARTNERS = 10
MAX_BIDS = 200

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
  WITH DISTINCT k, members ORDER BY k.publication_date DESC LIMIT $max_contracts
  OPTIONAL MATCH (a:Authority)-[:AWARDED]->(k)
  WITH k, members, head(collect(a)) AS a
  RETURN collect({
    key: k.contract_key, buyer: a.authority_id,
    buyer_contracts: CASE WHEN a IS NULL THEN null ELSE COUNT { (a)-[:AWARDED]->() } END,
    nuts: k.nuts, cpv: k.cpv, year: left(k.publication_date, 4), value: k.value_eur,
    title: k.title, procedure: k.procedure_type, tenders: k.tenders_received,
    framework: k.is_framework, eu: k.eu_funded, single: k.is_single_bidder,
    partners: [(k)-[:AWARDED_TO]->(p:Company) WHERE NOT p IN members | p.gmr_id][..$max_partners]
  }) AS contracts
}
CALL (members) {
  UNWIND members AS m
  OPTIONAL MATCH (m)-[:BID_ON]->(b:Contract)
  WITH b LIMIT $max_bids
  RETURN collect(DISTINCT b.contract_key) AS bids
}
CALL (members) {
  UNWIND members AS m
  OPTIONAL MATCH (m)-[:LOCATED_IN]->(n:NUTSRegion) WHERE size(n.code) >= 4
  OPTIONAL MATCH (m)-[:HAS_WIKI]->(w:WikidataItem)
  OPTIONAL MATCH (m)-[:LISTED_AS]->(l:Listing)
  RETURN collect(DISTINCT n.code) AS seats, collect(DISTINCT w.qid) AS wiki,
         collect(DISTINCT l.isin) AS listings
}
RETURN id, c.country AS country, contracts, bids, seats, wiki, listings,
       [m IN members | m {.gmr_id, .name, .lei, .vat, .cik, .registered_as, .legal_form,
                          .postal_code, .hq_postal_code, .city, .hq_city}] AS members
"""


def _distinct(values) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(v).strip() for v in values if v and str(v).strip()))


def wide_profile(country: str | None, members: list[dict], contracts: list[dict],
                 extra: dict) -> Profile:
    """One Profile for a cluster read by the wide query. members[0] is the node."""
    base = from_contracts(members[0].get("name") or "", country, contracts)
    names = _distinct(m.get("name") for m in members)
    return Profile(**{
        **base.__dict__,
        "names": names, "members": len(members),
        "identifiers": member_identifiers(members),
        "member_ids": tuple(m["gmr_id"] for m in members if m.get("gmr_id")),
        "tenders": tuple(dict.fromkeys(base.tenders + _distinct(extra.get("bids") or ()))),
        "seats": _distinct(extra.get("seats") or ()),
        "postal_codes": _distinct(p for m in members
                                  for p in (m.get("postal_code"), m.get("hq_postal_code"))),
        "cities": _distinct(c for m in members for c in (m.get("city"), m.get("hq_city"))),
        "legal_form_codes": _distinct(m.get("legal_form") for m in members),
        "wiki": _distinct(extra.get("wiki") or ()),
        "listings": _distinct(extra.get("listings") or ()),
    })


async def load_wide_rows(  # pylint: disable=too-many-arguments
    driver: AsyncDriver, database: str | None, ids: list[str], *, max_contracts: int,
    max_hops: int = MAX_HOPS, max_members: int = MAX_MEMBERS,
) -> dict[str, tuple[str | None, list[dict], list[dict], dict]]:
    """(country, members, contract rows, register extras) by gmr_id, in one read."""
    if not ids:
        return {}
    kwargs = {"database": database} if database else {}
    async with driver.session(**kwargs) as session:
        result = await session.run(
            _QUERY, ids=list(ids), max_contracts=max_contracts, max_hops=max_hops,
            max_members=max_members, max_partners=MAX_PARTNERS, max_bids=MAX_BIDS)
        rows = [record async for record in result]
    return {row["id"]: (row["country"], [dict(m) for m in row["members"]],
                        [dict(c) for c in row["contracts"]],
                        {k: list(row[k]) for k in ("bids", "seats", "wiki", "listings")})
            for row in rows}


async def load_wide_profiles(  # pylint: disable=too-many-arguments
    driver: AsyncDriver, database: str | None, ids: list[str], *, max_contracts: int,
    max_hops: int = MAX_HOPS, max_members: int = MAX_MEMBERS,
) -> dict[str, Profile]:
    """Wide cluster profiles by gmr_id, in one read. Unknown ids are absent."""
    loaded = await load_wide_rows(driver, database, ids, max_contracts=max_contracts,
                                  max_hops=max_hops, max_members=max_members)
    return {i: wide_profile(*row) for i, row in loaded.items()}
