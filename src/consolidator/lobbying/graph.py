"""Registrants of the EU Transparency Register and their candidate pools, read from the graph.

A registrant is a :Disclosure:Lobbyist (system eu-lobbying) the register publishes: the
name it registered under, its head office's country, town and postcode, its website, its
legal form as typed, its category ("Companies & groups", "Non-governmental
organisations"...). fontem-api mints a :Company record for each one
(``record_id``) and files the register entry under it; this lane links that record to
the company it is (SAME_AS), or leaves it alone.

Its pool, loose on purpose (the model decides, not the pool):

- by name: companies whose cleaned name (``name_clean``, apoc.text.clean) is the
  registrant's, in any country;
- by text: the ``search_company`` full-text index, the best of the registrant's country
  (a company of another country is never asserted: decide.py);
- by Wikidata: companies linked to the Wikidata item the registrant is linked to;
- the company the register entry is filed under today, if it is not the record.

Never in a pool: other registrants' records (two names alone are not one company).
"""

from __future__ import annotations

import re
import uuid
from collections import defaultdict

from neo4j import READ_ACCESS, AsyncDriver, Query

from src.config import settings
from src.consolidator.holders.features import BRACKETS, plain

DATASET = "eu-lobbying"
#: The method of the SAME_AS links this lane draws; its reads leave them out.
LANE_METHOD = "ml_registrant_match"
#: fontem-api src/etl/gmr_id.py: GMR_NAMESPACE and from_ftm.
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
#: Persons: the register's self-employed individuals get no record (owner, 2026-12-25:
#: people are not identified).
PERSONS = "Self-employed individuals"
#: Full-text hits kept, of so many read before the country filter.
TEXT_COUNTRY, TEXT_WIDE = 10, 200
TIMEOUT = 80


def record_id(tr_id: str) -> str:
    """The gmr_id fontem-api mints for a registrant's record."""
    return str(uuid.uuid5(_NAMESPACE, f"ftm:{DATASET}:registrant:{tr_id}"))


RECORDS = """
MATCH (l:Lobbyist) WHERE l.system = 'eu-lobbying' AND l.detail_category <> $persons
  AND l.detail_deregistered_at IS NULL
OPTIONAL MATCH (l)-[:FILED_BY]->(f:Company)
OPTIONAL MATCH (l)-[w:HAS_WIKI]->(q:WikidataItem)
RETURN l.disclosure_id AS tr_id, l.detail_name AS name, l.detail_name_latin AS name_latin,
       l.detail_acronym AS acronym, l.detail_country_iso AS country, l.detail_city AS city,
       l.detail_postcode AS postcode, l.detail_website AS website,
       l.detail_entity_form AS form, l.detail_category AS category,
       l.detail_registration_date AS registered, f.gmr_id AS filed_to,
       q.qid AS qid, w.method AS qid_method
ORDER BY tr_id
"""
BY_NAME = """
UNWIND $names AS name
MATCH (c:Company) USING INDEX c:Company(name_clean)
WHERE c.name_clean = apoc.text.clean(name)
RETURN DISTINCT c.gmr_id AS gmr_id LIMIT 60
"""
TEXT = """
CALL db.index.fulltext.queryNodes('search_company', $text, {limit: $limit}) YIELD node, score
WITH node, score WHERE $country IS NULL OR node.country = $country
RETURN node.gmr_id AS gmr_id, score LIMIT $keep
"""
BY_WIKI = """
MATCH (q:WikidataItem {qid: $qid})<-[w:HAS_WIKI]-(c:Company)
RETURN c.gmr_id AS gmr_id, w.method AS method LIMIT 20
"""
FACTS = """
UNWIND $ids AS id
MATCH (n:Company {gmr_id: id})
OPTIONAL MATCH (n)-[same:SAME_AS]-(t) WHERE coalesce(same.method, '') <> $lane
WITH n, id, count(DISTINCT t) AS twins
OPTIONAL MATCH (n)-[w:HAS_WIKI]->(q:WikidataItem)
WITH n, id, twins, collect(q.qid + '|' + coalesce(w.method, '')) AS wiki
RETURN id, n.name AS name, n.aliases AS aliases, n.country AS country, n.city AS city,
       n.postal_code AS postcode, n.hq_city AS hq_city, n.hq_postal_code AS hq_postcode,
       n.hq_country AS hq_country, n.notice_cities AS notice_cities,
       n.notice_postal_codes AS notice_postcodes, n.notice_websites AS websites,
       n.lei AS lei, n.vat AS vat, n.registered_as AS register, n.cik AS cik,
       n.legal_form AS legal_form, n.entity_kind AS kind, n.active AS active,
       toString(n.entity_creation_date) AS created, twins, wiki,
       COUNT { (n)<-[:AWARDED_TO]-() } AS contracts,
       COUNT { (n)<-[:FILED_BY]-(d:Disclosure) WHERE d.system <> 'eu-lobbying' } AS filings,
       COUNT { (n)<-[:SUBSIDIARY_OF]-() } AS children,
       COUNT { (n)-[:SUBSIDIARY_OF]->() } AS parents,
       [(n)<-[:FILED_BY]-(l:Lobbyist) | l.disclosure_id] AS lobbyists
"""
_STOP = frozenset({"de", "du", "la", "le", "et", "des", "the", "of", "and", "d", "l", "s", "a",
                   "der", "die", "das", "und", "fur", "von", "e", "v", "ev", "y", "el", "en"})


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


async def records(driver: AsyncDriver, only: set[str] | None = None) -> list[dict]:
    """Every registrant that is not a person and still registered (or those of ``only``)."""
    out: dict[str, dict] = {}
    for r in await _rows(driver, RECORDS, persons=PERSONS):
        if only and r["tr_id"] not in only:
            continue
        rec = out.setdefault(r["tr_id"], {**r, "record": record_id(r["tr_id"]), "wiki": []})
        if r["qid"]:
            rec["wiki"].append(f"{r['qid']}|{r['qid_method'] or ''}")
    for rec in out.values():
        del rec["qid"], rec["qid_method"]
        rec["wiki"] = sorted(set(rec["wiki"]))
        # The entry is filed under its own record once fontem-api has minted it.
        rec["minted"] = rec["filed_to"] == rec["record"]
        if rec["minted"]:
            rec["filed_to"] = None
    return list(out.values())


async def _by_name(driver: AsyncDriver, rec: dict, found: dict) -> None:
    names = [n for n in (rec["name"], rec.get("name_latin")) if n]
    for r in await _rows(driver, BY_NAME, names=names):
        found[r["gmr_id"]]["exact"] = True


async def _by_text(driver: AsyncDriver, rec: dict, found: dict) -> None:
    query = lucene(rec["name"])
    if not query or not rec.get("country"):
        return
    for r in await _rows(driver, TEXT, text=query, country=rec["country"], keep=TEXT_COUNTRY,
                         limit=TEXT_WIDE):
        found[r["gmr_id"]]["ft"] = max(found[r["gmr_id"]].get("ft", 0.0), r["score"])


async def _by_wiki(driver: AsyncDriver, rec: dict, found: dict) -> None:
    for item in rec.get("wiki") or []:
        for r in await _rows(driver, BY_WIKI, qid=item.split("|")[0]):
            found[r["gmr_id"]]["via_wiki"] = r["method"] or ""


async def pool(driver: AsyncDriver, rec: dict) -> dict[str, dict]:
    """{gmr_id: how it was found} for one registrant."""
    found: dict[str, dict] = defaultdict(dict)
    await _by_name(driver, rec, found)
    await _by_text(driver, rec, found)
    await _by_wiki(driver, rec, found)
    if rec.get("filed_to"):
        found[rec["filed_to"]]["filed"] = True
    found.pop(rec["record"], None)
    return dict(found)


async def facts(driver: AsyncDriver, ids: list[str]) -> dict[str, dict]:
    """What the graph says of each candidate, other registrants' records left out."""
    out = {}
    for i in range(0, len(ids), 500):
        for r in await _rows(driver, FACTS, ids=ids[i:i + 500], lane=LANE_METHOD):
            gid = r.pop("id")
            if gid not in {record_id(t) for t in r["lobbyists"]}:
                out[gid] = r
    return out
