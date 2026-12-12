"""Reading one buyer's TED and register procedures from Neo4j, and its cover state.

A buyer is a number: a NIF in Portugal, a SIREN in France.

Portugal: its TED contracts hang off every authority carrying that NIF (and
the NIF-less authorities joined to one by a legacy :SAME_AS edge); its BASE
contracts off the authority the loader matched or created for the NIF.

France: its DECP contracts are the ones whose key starts with the SIREN. TED
holds a buyer under many numbers (each establishment's SIRET, or the number
of the platform it publishes on), so its TED contracts are those of the
authorities that hold one of the DECP contracts or a number of the SIREN,
and of the authorities joined to either by :SAME_AS.

``TED_RETURN`` is the projection the offline dataset (ml/dump_cover_ted.py)
reads too, so training and run time see the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from neo4j import READ_ACCESS, AsyncDriver, Query

from src.config import settings
from src.consolidator.cover.procedures import BaseContract, BaseProcedure, TedProcedure
from src.consolidator.cover.registers import BASE_PT, Register

# The reads run over a whole buyer or a whole register: prod's 90 s cap on a
# transaction is for interactive queries.
_TIMEOUT_S = 600

# The TED queries traverse :SAME_AS and never write it: they run in READ_ACCESS
# sessions only (tests/unit/test_cover_graph.py), and the edge is named so
# the no-SAME_AS-writes guard (test_merge_no_self_loops) keeps its meaning.
TED_RETURN = """
OPTIONAL MATCH (a)-[link:SAME_AS]-(s:Authority) WHERE s.national_id IS NOT NULL
WITH a, k, collect(DISTINCT s.national_id) AS same_as_nifs
OPTIONAL MATCH (k)-[:AWARDED_TO]->(c:Company)
WITH a, k, same_as_nifs,
     collect(c {.gmr_id, .name, .vat, .registered_as, .lei, .country, .entity_kind}) AS winners
OPTIONAL MATCH (n:Notice)-[:NOTICE_OF]->(k)
WITH a, k, same_as_nifs, winners,
     collect(n {.notice_kind, .notice_type, .publication_date, .title, .tender_reference,
                .estimated_value_eur, .value_eur, .winner_names, .tenders_received}) AS notices
RETURN k.contract_key AS key, k.ted_publication_number AS pub, k.title AS title,
       k.value_eur AS value, k.current_value AS current_value, k.award_value AS award_value,
       k.value_payable_eur AS payable, k.estimated_value_eur AS estimated,
       k.value_quality_flag AS value_flag,
       k.publication_date AS date, k.canonical_publication_date AS canonical_date,
       k.history_dates AS history_dates, k.history_kinds AS history_kinds,
       k.cpv AS cpv, k.nuts AS nuts, k.procedure_type AS procedure,
       k.tenders_received AS tenders, k.is_framework AS framework, k.notice_kind AS kind,
       k.award_criterion_type AS criterion, k.is_price_only AS price_only,
       a.national_id AS buyer_nif, same_as_nifs, a.name AS buyer, a.authority_id AS buyer_id,
       winners, notices
"""

_TED_BY_NIF = """
MATCH (b:Authority) WHERE b.national_id = $number AND b.country = 'PRT'
OPTIONAL MATCH (b)-[link:SAME_AS]-(n:Authority) WHERE n.national_id IS NULL
WITH collect(DISTINCT b) + collect(DISTINCT n) AS buyers
UNWIND buyers AS a
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.is_current = true AND k.source IS NULL
""" + TED_RETURN

_TED_BY_SIREN = """
CALL () {
  MATCH (k:Contract) WHERE k.contract_key STARTS WITH $prefix
  MATCH (a:Authority)-[:AWARDED]->(k) RETURN a
  UNION
  MATCH (a:Authority) WHERE a.national_id STARTS WITH $number AND a.country = 'FRA' RETURN a
}
WITH collect(DISTINCT a) AS own
UNWIND own AS o
OPTIONAL MATCH (o)-[link:SAME_AS*1..2]-(n:Authority) WHERE n.country = 'FRA'
WITH own, collect(DISTINCT n) AS joined
UNWIND own + [n IN joined WHERE NOT n IN own] AS a
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.is_current = true AND k.source IS NULL
  AND k.publication_date >= '2018-01'
""" + TED_RETURN

_PARTY = ".name, .vat, .registered_as, .country, .entity_kind"
_CONTRACT_DETAIL = f"""
OPTIONAL MATCH (k)-[:AWARDED_TO]->(w:Company)
WITH k, collect(DISTINCT w {{{_PARTY}}}) AS winners
OPTIONAL MATCH (d:Company)-[:BID_ON]->(k)
WITH k, winners, collect(DISTINCT d {{{_PARTY}}}) AS bidders
OPTIONAL MATCH (k)-[:COVERED_BY]->(t:Contract)
WITH k, winners, bidders, collect(t.contract_key) AS covered_by
OPTIONAL MATCH (k)-[c:COVERED_BY_CANDIDATE]->(u:Contract)
RETURN k {{.*}} AS k, winners, bidders, covered_by,
       collect(CASE WHEN u IS NULL THEN NULL
               ELSE {{ted: u.contract_key, status: coalesce(c.status, 'pending')}} END) AS proposed
"""
_BASE_BY_NIF = """
MATCH (a:Authority) WHERE a.national_id = $number AND a.country = 'PRT'
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.source = $source
""" + _CONTRACT_DETAIL
_DECP_BY_SIREN = """
MATCH (k:Contract) WHERE k.contract_key STARTS WITH $prefix
""" + _CONTRACT_DETAIL

_BUYERS_BY_NIF = """
MATCH (a:Authority)-[:AWARDED]->(k:Contract)
WHERE a.country = 'PRT' AND a.national_id IS NOT NULL AND k.source = $source
RETURN DISTINCT a.national_id AS number ORDER BY number
"""
# A DECP id starts with its buyer's SIRET.
_BUYERS_BY_SIREN = """
MATCH (k:Contract) WHERE k.contract_key STARTS WITH $source + ':'
RETURN DISTINCT left(k.source_id, 9) AS number ORDER BY number
"""


@dataclass(frozen=True)
class _Reads:
    """One register's queries: its buyers, a buyer's TED and register contracts."""
    buyers: str
    ted: str
    register: str


_READS = {"base-pt": _Reads(_BUYERS_BY_NIF, _TED_BY_NIF, _BASE_BY_NIF),
          "decp-fr": _Reads(_BUYERS_BY_SIREN, _TED_BY_SIREN, _DECP_BY_SIREN)}


@dataclass
class CoverState:
    """What is already settled for a buyer's BASE contracts."""

    covered_by: dict[str, set[str]] = field(default_factory=dict)  # base key -> TED keys
    proposed: dict[tuple[str, str], str] = field(default_factory=dict)  # (base, ted) -> status


@dataclass
class Buyer:
    number: str
    teds: list[TedProcedure]
    bases: list[BaseProcedure]
    state: CoverState


async def _rows(driver: AsyncDriver, query: str, **params) -> list[dict]:
    async with driver.session(database=settings.neo4j_database,
                              default_access_mode=READ_ACCESS) as session:
        result = await session.run(Query(query, timeout=_TIMEOUT_S), **params)
        return [dict(r) async for r in result]


async def buyers(driver: AsyncDriver, register: Register = BASE_PT) -> list[str]:
    """Every buyer with a contract in the register (one read-only query per run)."""
    rows = await _rows(driver, _READS[register.source].buyers, source=register.source)
    return [r["number"] for r in rows if register.number(r["number"])]


async def read_buyer(driver: AsyncDriver, number: str, register: Register = BASE_PT) -> Buyer:
    """One buyer's procedures on both sides, and what is settled between them."""
    reads = _READS[register.source]
    params = {"number": number, "source": register.source,
              "prefix": f"{register.source}:{number}"}
    ted_rows = await _rows(driver, reads.ted, **params)
    base_rows = await _rows(driver, reads.register, **params)
    seen: dict[str, TedProcedure] = {}
    for row in ted_rows:
        seen.setdefault(str(row["key"]), TedProcedure.of(row, register.number))
    procs: dict[str, BaseProcedure] = {}
    state = CoverState()
    for row in base_rows:
        props = dict(row["k"])
        contract = BaseContract.of({**props, "winners": row["winners"], "bidders": row["bidders"]})
        pid = props.get("source_procedure_id") or contract.key
        procs.setdefault(pid, BaseProcedure(pid, number)).contracts.append(contract)
        if row["covered_by"]:
            state.covered_by[contract.key] = set(row["covered_by"])
        for p in row["proposed"]:
            if p:
                state.proposed[(contract.key, p["ted"])] = p["status"]
    return Buyer(number, list(seen.values()), list(procs.values()), state)
