"""Reading one buyer's TED and BASE procedures from Neo4j, and its cover state.

A buyer is a Portuguese NIF. Its TED contracts hang off every authority
carrying that NIF (and the NIF-less authorities joined to one by a legacy
:SAME_AS edge); its BASE contracts off the authority the loader matched or
created for the NIF. ``TED_RETURN`` is the projection the offline dataset
(ml/dump_cover_ted.py) reads too, so training and run time see the same
fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from neo4j import READ_ACCESS, AsyncDriver

from src.config import settings
from src.consolidator.cover.procedures import BaseContract, BaseProcedure, TedProcedure

SOURCE = "base-pt"

# Both queries traverse :SAME_AS and never write it: they run in READ_ACCESS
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
MATCH (b:Authority) WHERE b.national_id = $nif AND b.country = 'PRT'
OPTIONAL MATCH (b)-[link:SAME_AS]-(n:Authority) WHERE n.national_id IS NULL
WITH collect(DISTINCT b) + collect(DISTINCT n) AS buyers
UNWIND buyers AS a
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.is_current = true AND k.source IS NULL
""" + TED_RETURN

_PARTY = ".name, .private_name, .vat, .registered_as, .country, .entity_kind"
_BASE_BY_NIF = f"""
MATCH (a:Authority) WHERE a.national_id = $nif AND a.country = 'PRT'
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.source = $source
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

_BUYERS = f"""
MATCH (a:Authority)-[:AWARDED]->(k:Contract)
WHERE a.country = 'PRT' AND a.national_id IS NOT NULL AND k.source = '{SOURCE}'
RETURN DISTINCT a.national_id AS nif ORDER BY nif
"""


@dataclass
class CoverState:
    """What is already settled for a buyer's BASE contracts."""

    covered_by: dict[str, set[str]] = field(default_factory=dict)  # base key -> TED keys
    proposed: dict[tuple[str, str], str] = field(default_factory=dict)  # (base, ted) -> status


@dataclass
class Buyer:
    nif: str
    teds: list[TedProcedure]
    bases: list[BaseProcedure]
    state: CoverState


async def buyers(driver: AsyncDriver) -> list[str]:
    """Every NIF with a BASE contract (one query per run, read-only)."""
    async with driver.session(database=settings.neo4j_database,
                              default_access_mode=READ_ACCESS) as session:
        result = await session.run(_BUYERS)
        return [r["nif"] async for r in result]


async def read_buyer(driver: AsyncDriver, nif: str) -> Buyer:
    async with driver.session(database=settings.neo4j_database,
                              default_access_mode=READ_ACCESS) as session:
        ted_rows = [dict(r) async for r in await session.run(_TED_BY_NIF, nif=nif)]
        base_rows = [dict(r) async for r in await session.run(_BASE_BY_NIF, nif=nif, source=SOURCE)]
    seen: dict[str, TedProcedure] = {}
    for row in ted_rows:
        seen.setdefault(str(row["key"]), TedProcedure.of(row))
    procs: dict[str, BaseProcedure] = {}
    state = CoverState()
    for row in base_rows:
        props = dict(row["k"])
        contract = BaseContract.of({**props, "winners": row["winners"], "bidders": row["bidders"]})
        pid = props.get("source_procedure_id") or contract.key
        procs.setdefault(pid, BaseProcedure(pid, nif)).contracts.append(contract)
        if row["covered_by"]:
            state.covered_by[contract.key] = set(row["covered_by"])
        for p in row["proposed"]:
            if p:
                state.proposed[(contract.key, p["ted"])] = p["status"]
    return Buyer(nif, list(seen.values()), list(procs.values()), state)
