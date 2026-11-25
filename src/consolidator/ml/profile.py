"""What the company-match model knows about one company: its name and its contracts.

A Profile is built from two places and must mean the same thing in both:

- training (ml/build_base_pt.py): one spelling of one Portuguese tax number
  in the BASE contract register, with the contracts filed under it;
- serving (load_profiles below): one :Company node in Neo4j, with the
  :Contract nodes AWARDED_TO it.

The context fields, side by side:

  field            BASE (training)                 Neo4j (serving)
  buyers           buyer tax numbers               buyer Authority.authority_id
  buyer_contracts  contracts each buyer signed     each buyer's AWARDED degree
  nuts             buyer NUTS-3 code               Contract.nuts (place of performance)
  cpv              contract CPV codes              Contract.cpv
  years            contract signature year         Contract.publication_date year
  value_median     log10 median contract price     log10 median Contract.value_eur

Counterparty ids never meet across sources: every pair compares two
profiles from the same source, so a tax number and a UUID never meet.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field

from neo4j import AsyncDriver

MAX_TITLES = 30
# The wide-context fields (model v4): serialised only when set, so v1/v2
# rows keep their shape.
_WIDE = ("titles", "procedures", "tenders_median", "framework_share", "eu_share",
         "single_bidder_share", "value_min", "value_max", "partners", "tenders", "seats",
         "postal_codes", "cities", "legal_form_codes", "wiki", "listings")


@dataclass(frozen=True)
class Profile:  # pylint: disable=too-many-instance-attributes
    name: str
    country: str | None = None
    buyers: dict[str, int] = field(default_factory=dict)
    buyer_contracts: dict[str, int] = field(default_factory=dict)
    nuts: dict[str, int] = field(default_factory=dict)
    cpv: dict[str, int] = field(default_factory=dict)
    years: dict[str, int] = field(default_factory=dict)
    value_median: float | None = None
    contracts: int = 0
    # A SAME_AS cluster read as one company (load_cluster_profiles): every
    # spelling its members carry, how many members, and their identifiers
    # (canonical, by type). A single node is a cluster of one.
    names: tuple[str, ...] = ()
    members: int = 1
    identifiers: dict[str, list[str]] = field(default_factory=dict)
    member_ids: tuple[str, ...] = ()
    # Wide context (model v4, ml/context.py): what the company sells and how
    # it wins (contract titles, procedures, competition, frameworks, EU funds,
    # prices), who it wins with (partners: other winners of its contracts),
    # which tenders it took part in, and where the register puts it.
    titles: tuple[str, ...] = ()
    procedures: dict[str, int] = field(default_factory=dict)
    tenders_median: float | None = None
    framework_share: float | None = None
    eu_share: float | None = None
    single_bidder_share: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    partners: dict[str, int] = field(default_factory=dict)
    tenders: tuple[str, ...] = ()
    seats: tuple[str, ...] = ()
    postal_codes: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()
    legal_form_codes: tuple[str, ...] = ()
    wiki: tuple[str, ...] = ()
    listings: tuple[str, ...] = ()

    @property
    def has_context(self) -> bool:
        """Does this company have any contracts to compare?"""
        return self.contracts > 0

    @property
    def spellings(self) -> tuple[str, ...]:
        """Every name this company is known by; the node's own first."""
        return self.names or (self.name,)

    def to_json(self) -> dict:
        out = {
            "name": self.name, "country": self.country, "buyers": self.buyers,
            "buyer_contracts": self.buyer_contracts, "nuts": self.nuts, "cpv": self.cpv,
            "years": self.years, "value_median": self.value_median, "contracts": self.contracts,
        }
        if self.names or self.members != 1 or self.identifiers:
            out.update(names=list(self.names), members=self.members, identifiers=self.identifiers,
                       member_ids=list(self.member_ids))
        for key in _WIDE:
            value = getattr(self, key)
            if value not in (None, (), {}):
                out[key] = list(value) if isinstance(value, tuple) else value
        return out

    @classmethod
    def from_json(cls, data: dict) -> Profile:
        return cls(
            name=data["name"], country=data.get("country"),
            buyers=data.get("buyers") or {}, buyer_contracts=data.get("buyer_contracts") or {},
            nuts=data.get("nuts") or {}, cpv=data.get("cpv") or {}, years=data.get("years") or {},
            value_median=data.get("value_median"), contracts=data.get("contracts") or 0,
            names=tuple(data.get("names") or ()), members=data.get("members") or 1,
            identifiers=data.get("identifiers") or {},
            member_ids=tuple(data.get("member_ids") or ()),
            **{k: (tuple(data[k]) if isinstance(data[k], list) else data[k])
               for k in _WIDE if data.get(k) not in (None, [], {})},
        )

    def without_context(self) -> Profile:
        """The same company as a source without contracts (GLEIF) would show it:
        names, register facts and identifiers stay, contracts go."""
        return Profile(name=self.name, country=self.country, names=self.names,
                       members=self.members, identifiers=self.identifiers,
                       member_ids=self.member_ids, seats=self.seats,
                       postal_codes=self.postal_codes, cities=self.cities,
                       legal_form_codes=self.legal_form_codes, wiki=self.wiki,
                       listings=self.listings)


def from_contracts(name: str, country: str | None, contracts: list[dict]) -> Profile:
    """Aggregate contract rows into a Profile.

    Each row: buyer, buyer_contracts, nuts, cpv, year, value. Any may be
    None; a row with a buyer but nothing else still counts as a contract.
    """
    def present(key: str) -> list:
        return [row[key] for row in contracts if row.get(key)]

    buyers = Counter(present("buyer"))
    buyer_contracts = {row["buyer"]: int(row["buyer_contracts"]) for row in contracts
                       if row.get("buyer") and row.get("buyer_contracts")}
    nuts = Counter(str(v) for v in present("nuts"))
    cpv = Counter(str(v)[:8] for v in present("cpv"))
    years = Counter(str(v)[:4] for v in present("year"))
    values = [math.log10(v) for v in present("value") if isinstance(v, (int, float)) and v > 0]
    tenders = [float(v) for v in present("tenders") if isinstance(v, (int, float))]
    partners = Counter(p for row in contracts for p in (row.get("partners") or ()) if p)
    return Profile(
        name=name, country=country, buyers=dict(buyers), buyer_contracts=buyer_contracts,
        nuts=dict(nuts), cpv=dict(cpv), years=dict(years),
        value_median=statistics.median(values) if values else None,
        contracts=len(contracts),
        titles=tuple(str(t) for t in present("title"))[:MAX_TITLES],
        procedures=dict(Counter(str(v) for v in present("procedure"))),
        tenders_median=statistics.median(tenders) if tenders else None,
        framework_share=_share(contracts, "framework"), eu_share=_share(contracts, "eu"),
        single_bidder_share=_share(contracts, "single"),
        value_min=min(values) if values else None, value_max=max(values) if values else None,
        partners=dict(partners),
        tenders=tuple(dict.fromkeys(str(v) for v in present("key"))),
    )


def _share(contracts: list[dict], key: str) -> float | None:
    """The share of contracts with a true flag, among those that state it."""
    stated = [bool(row[key]) for row in contracts if row.get(key) is not None]
    return sum(stated) / len(stated) if stated else None


# The most recent contracts only: a supplier with 30,000 awards would
# otherwise cost the sweep a 30,000-row read per candidate, and recent
# contracts describe a company at least as well as old ones.
_PROFILE_QUERY = """
UNWIND $ids AS id
MATCH (c:Company {gmr_id: id})
CALL (c) {
  MATCH (c)<-[:AWARDED_TO]-(k:Contract)
  WITH k ORDER BY k.publication_date DESC LIMIT $max_contracts
  OPTIONAL MATCH (a:Authority)-[:AWARDED]->(k)
  WITH k, head(collect(a)) AS a
  RETURN collect({
    buyer: a.authority_id,
    buyer_contracts: CASE WHEN a IS NULL THEN null ELSE COUNT { (a)-[:AWARDED]->() } END,
    nuts: k.nuts, cpv: k.cpv, year: left(k.publication_date, 4), value: k.value_eur
  }) AS contracts
}
RETURN c.gmr_id AS id, c.name AS name, c.country AS country, contracts
"""


async def load_contract_rows(
    driver: AsyncDriver, database: str | None, ids: list[str], *, max_contracts: int,
) -> dict[str, tuple[str, str | None, list[dict]]]:
    """(name, country, contract rows) per :Company gmr_id, in one read."""
    if not ids:
        return {}
    kwargs = {"database": database} if database else {}
    async with driver.session(**kwargs) as session:
        result = await session.run(_PROFILE_QUERY, ids=list(ids), max_contracts=max_contracts)
        rows = [record async for record in result]
    return {row["id"]: (row["name"] or "", row["country"], list(row["contracts"])) for row in rows}


async def load_profiles(
    driver: AsyncDriver, database: str | None, ids: list[str], *, max_contracts: int,
) -> dict[str, Profile]:
    """Profiles for :Company nodes by gmr_id, in one read. Unknown ids are absent."""
    loaded = await load_contract_rows(driver, database, ids, max_contracts=max_contracts)
    return {i: from_contracts(name, country, rows) for i, (name, country, rows) in loaded.items()}
