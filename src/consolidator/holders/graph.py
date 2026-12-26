"""Shareholder records and their candidate pools, read from the graph.

A record is a :Company fontem-api minted for a company an owners' table
names, with its ``owns`` edge (``source_dataset`` fr-info-financiere) to the
issuer; the edge carries its stakes (JSON) and the groups the table counts it
in. Its pool, loose on purpose (the model decides, not the pool):

- around the issuer, across its SAME_AS twins (the links this lane drew aside):
  the companies and funds that
  OWN it, are DIRECTOR_OF it or that it is SUBSIDIARY_OF (hop 1), the same
  around those (hop 2), and the SAME_AS twins of all of them;
- by name: the full-text indexes ``search_company`` (15) and ``search_fund`` (5).

Never in a pool: the issuer and its twins, the issuer's subsidiaries (shares
they hold in it are its own), and other records (two names alone are not one
company).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from neo4j import READ_ACCESS, AsyncDriver, Query

from src.config import settings
from src.consolidator.holders.features import BRACKETS, Candidate, Record, plain

DATASET = "fr-info-financiere"
#: The method of the SAME_AS links this lane draws. Its reads leave them out: a link it drew
#: would otherwise add a twin to the company it linked, and change that company's features
#: (and so the lane's next decision) on the strength of the lane's own guess.
LANE_METHOD = "ml_shareholder_match"
TEXT_COMPANY, TEXT_FUND = 15, 5
#: At most this many hop-1 neighbours are walked again for hop 2.
HOP2_FROM = 500
#: Seconds a read may take (prod ends any transaction at 90).
TIMEOUT = 80

RECORDS = """
MATCH (h:Company)-[o:OWNS]->(i:Company) WHERE o.source_dataset = $dataset
RETURN h.gmr_id AS gmr_id, h.name AS name, h.aliases AS aliases, i.gmr_id AS issuer,
       i.name AS issuer_name, o.stakes AS stakes, o.groups AS groups
ORDER BY issuer, gmr_id
"""
CLUSTER = """
MATCH (c:Company {gmr_id: $id})
CALL apoc.path.subgraphNodes(c, {relationshipFilter: 'SAME_AS', maxLevel: 2, limit: 50}) YIELD node
RETURN collect(DISTINCT node.gmr_id) AS cluster,
       [(s:Company)-[:SUBSIDIARY_OF]->(c) | s.gmr_id] AS children
"""
_NODE = ("CALL (id) { MATCH (x:Company {gmr_id: id}) RETURN x "
         "UNION MATCH (x:InvestmentFund {gmr_id: id}) RETURN x }")
HOP = f"""
UNWIND $ids AS id
{_NODE}
CALL (x) {{
  MATCH (n)-[o:OWNS]->(x) WHERE (n:Company OR n:InvestmentFund)
    AND coalesce(o.source_dataset, '') <> $dataset RETURN n, 'owns' AS rel
  UNION MATCH (n:Company)-[:DIRECTOR_OF]->(x) RETURN n, 'director' AS rel
  UNION MATCH (x)-[:SUBSIDIARY_OF]->(n:Company) RETURN n, 'parent' AS rel
}}
RETURN DISTINCT n.gmr_id AS gmr_id, rel
"""
TWINS = f"""
UNWIND $ids AS id
{_NODE}
MATCH (x)-[same:SAME_AS]-(t) WHERE (t:Company OR t:InvestmentFund)
  AND coalesce(same.method, '') <> $lane
RETURN id, collect(DISTINCT t.gmr_id) AS twins
"""
TEXT = """
CALL db.index.fulltext.queryNodes($index, $text) YIELD node, score
RETURN node.gmr_id AS gmr_id, score LIMIT $limit
"""
FACTS = f"""
UNWIND $ids AS id
{_NODE.replace("x", "n")}
OPTIONAL MATCH (n)-[same:SAME_AS]-(t) WHERE coalesce(same.method, '') <> $lane
WITH n, id, count(DISTINCT t) AS twins
RETURN id, 'InvestmentFund' IN labels(n) AS fund, n.name AS name, n.aliases AS aliases,
       n.country AS country, n.lei AS lei, n.registered_as AS register,
       n.entity_creation_date AS created, n.active AS active, twins,
       COUNT {{ (n)-[:OWNS]->() }} AS owns_out, COUNT {{ (n)<-[:OWNS]-() }} AS owns_in,
       EXISTS {{ (n)-[o:OWNS]->() WHERE o.source_dataset = $dataset }} AS record
"""
_STOP = frozenset({"m", "mme", "sa", "sas", "se", "de", "du", "la", "le", "et", "des", "the",
                   "of", "and", "d", "l", "s", "a"})


def lucene(name: str) -> str:
    """A name as a full-text query: its words, those in brackets too, fuzzy past four letters."""
    words = [w for w in re.sub(r"[^\w]+", " ", BRACKETS.sub(" ", plain(name))).split()
             if len(w) > 1 and w not in _STOP]
    return " ".join(f"{w}~1" if len(w) > 4 else w for w in words[:6])


async def _rows(driver: AsyncDriver, query: str, **params) -> list[dict]:
    async with driver.session(database=settings.neo4j_database,
                              default_access_mode=READ_ACCESS) as session:
        result = await session.run(Query(query, timeout=TIMEOUT), **params)
        return [record.data() async for record in result]


async def records(driver: AsyncDriver, issuer: str | None = None) -> list[dict]:
    """Every record (or one issuer's), as a dict: names, issuer, stakes, groups."""
    out = []
    for r in await _rows(driver, RECORDS, dataset=DATASET):
        if issuer and r["issuer"] != issuer:
            continue
        names = [*(a for a in (r["aliases"] or []) if a != r["name"]), r["name"]]
        out.append({"gmr_id": r["gmr_id"], "issuer": r["issuer"], "issuer_name": r["issuer_name"],
                    "names": names, "stakes": json.loads(r["stakes"] or "[]"),
                    "groups": list(r["groups"] or [])})
    return out


async def _hop(driver: AsyncDriver, ids: list[str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = defaultdict(set)
    for r in await _rows(driver, HOP, ids=ids, dataset=DATASET):
        found[r["gmr_id"]].add(r["rel"])
    return found


async def neighbourhood(driver: AsyncDriver, issuer: str) -> tuple[dict[str, dict], set[str]]:
    """({gmr_id: {"hop", "rels"}} around an issuer, the ids never to propose)."""
    rows = await _rows(driver, CLUSTER, id=issuer)
    row = rows[0] if rows else None
    cluster = set(row["cluster"]) if row else {issuer}
    barred = cluster | set(row["children"] if row else ())
    one = await _hop(driver, sorted(cluster))
    two = await _hop(driver, sorted(one)[:HOP2_FROM]) if one else {}
    hood = {g: {"hop": 1, "rels": sorted(v)} for g, v in one.items()}
    for g, v in two.items():
        hood.setdefault(g, {"hop": 2, "rels": sorted(v)})
    if hood:
        for r in await _rows(driver, TWINS, ids=sorted(hood), lane=LANE_METHOD):
            for twin in r["twins"]:
                hood.setdefault(twin, {"hop": hood[r["id"]]["hop"],
                                       "rels": hood[r["id"]]["rels"] + ["twin"]})
    return {g: v for g, v in hood.items() if g not in barred}, barred


async def by_name(driver: AsyncDriver, name: str, barred: set[str]) -> dict[str, float]:
    """{gmr_id: full-text score} of the companies and funds found by a name."""
    query, out = lucene(name), {}
    if not query:
        return out
    for index, limit in (("search_company", TEXT_COMPANY), ("search_fund", TEXT_FUND)):
        for r in await _rows(driver, TEXT, index=index, text=query, limit=limit):
            if r["gmr_id"] not in barred:
                out[r["gmr_id"]] = max(out.get(r["gmr_id"], 0.0), r["score"])
    return out


async def pools(driver: AsyncDriver, recs: list[dict]) -> list[dict]:
    """Each record with its candidates ("cands": {gmr_id: facts}), as ml/holder_dossiers
    and ml/train_holders read them."""
    hoods: dict[str, tuple[dict, set]] = {}
    for rec in recs:
        if rec["issuer"] not in hoods:
            hoods[rec["issuer"]] = await neighbourhood(driver, rec["issuer"])
        hood, barred = hoods[rec["issuer"]]
        cands = {g: dict(v) for g, v in hood.items() if g != rec.get("gmr_id")}
        for g, score in (await by_name(driver, rec["names"][-1], barred)).items():
            if g != rec.get("gmr_id"):
                cands.setdefault(g, {"hop": None, "rels": []})["ft"] = score
        rec["cands"] = cands
    ids = sorted({g for rec in recs for g in rec["cands"]})
    facts = {}
    for i in range(0, len(ids), 1000):
        for r in await _rows(driver, FACTS, ids=ids[i:i + 1000], dataset=DATASET,
                             lane=LANE_METHOD):
            if not r["record"]:
                facts[r["id"]] = {k: r[k] for k in ("fund", "name", "aliases", "country", "lei",
                                                    "register", "created", "active", "twins",
                                                    "owns_out", "owns_in")}
    for rec in recs:
        rec["cands"] = {g: {**v, **facts[g]} for g, v in rec["cands"].items() if g in facts}
    return recs


def to_record(d: dict) -> Record:
    """A pool's dict as the features read it (the run-time reader's and pool.jsonl's alike)."""
    cands = []
    for gmr_id, c in d["cands"].items():
        fund = c["fund"] if "fund" in c else "InvestmentFund" in (c.get("labels") or [])
        created = str(c["created"])[:10] if c.get("created") else None
        cands.append(Candidate(
            gmr_id=gmr_id, name=c.get("name"),
            aliases=tuple(a for a in c.get("aliases") or [] if a), fund=bool(fund),
            country=c.get("country"), lei=c.get("lei"), register=c.get("register", c.get("reg")),
            created=created, active=c.get("active"), owns_out=int(c.get("owns_out") or 0),
            owns_in=int(c.get("owns_in") or 0), twins=int(c.get("twins") or 0), hop=c.get("hop"),
            rels=tuple(c.get("rels") or ()), text=c.get("ft")))
    return Record(gmr_id=d.get("gmr_id") or d.get("key", ""), issuer=d["issuer"],
                  names=tuple(d["names"]), stakes=tuple(d.get("stakes") or ()),
                  groups=tuple(d.get("groups") or ()), issuer_name=d.get("issuer_name"),
                  candidates=tuple(cands))
