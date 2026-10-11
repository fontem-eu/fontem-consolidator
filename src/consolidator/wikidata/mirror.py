"""Read-only lookups against the Wikidata mirror in prod Virtuoso.

The mirror is public reference data that exists only in prod, so every
environment reads it there (settings.wikidata_sparql_url). Nothing here
writes. Both copies of an item answer — the bulk load and the live-updated
graph — so results are de-duplicated by QID.
"""
from __future__ import annotations

import httpx

from src.config import settings

# RDF namespaces, not endpoints: Wikidata mints its IRIs with http://, and
# an https:// spelling would match nothing in the store.
WDT = "http://www.wikidata.org/prop/direct/"  # NOSONAR
ENTITY = "http://www.wikidata.org/entity/"  # NOSONAR

#: More items than this for one entity's identifiers is not a match, it
#: is a data problem; the cap only bounds the response.
MAX_ROWS = 50


class MirrorUnavailable(RuntimeError):
    """The mirror did not answer. Callers change nothing on this."""


def _literal(value: str) -> str:
    """A SPARQL string literal. Callers pass register numbers, which
    never need escaping; this is the backstop, not the validation."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def qid_of(iri: str) -> str | None:
    """``Q81230`` from its entity IRI; None for anything else."""
    if not iri.startswith(ENTITY):
        return None
    qid = iri[len(ENTITY):]
    return qid if qid.startswith("Q") and qid[1:].isdigit() else None


async def select(query: str) -> list[dict]:
    """Run a SELECT and return its bindings."""
    try:
        async with httpx.AsyncClient(timeout=settings.wikidata_timeout_s) as client:
            resp = await client.post(
                settings.wikidata_sparql_url,
                data={"query": query},
                headers={"Accept": "application/sparql-results+json"},
            )
            resp.raise_for_status()
            return resp.json()["results"]["bindings"]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise MirrorUnavailable(f"{type(exc).__name__}: {exc}") from exc


async def items_for(pairs: list[tuple[str, str]]) -> dict[str, set[str]]:
    """QID -> the properties that named it, for every item holding any of
    the given (property, value) pairs."""
    if not pairs:
        return {}
    # One UNION branch per pair, each with a constant property and value,
    # so Virtuoso answers every branch from its (P, O) index. The same
    # lookup written as VALUES (?p ?v) over a variable property took
    # 0.3-0.6 s and timed out under the sweeper's concurrency; this takes
    # ~30 ms (measured on prod, 2026-10-11).
    branches = " UNION ".join(
        f"{{ ?item <{WDT}{p}> {_literal(v)} . BIND({_literal(p)} AS ?p) }}"
        for p, v in pairs
    )
    query = f"SELECT DISTINCT ?item ?p WHERE {{ {branches} }} LIMIT {MAX_ROWS}"
    found: dict[str, set[str]] = {}
    for row in await select(query):
        qid = qid_of(row["item"]["value"])
        if qid:
            found.setdefault(qid, set()).add(row["p"]["value"])
    return found


LABEL = "http://www.w3.org/2000/01/rdf-schema#label"  # NOSONAR

#: Item classes a public body or a company is never: buildings and people.
#: Without this a "Mairie de X" matched the town-hall building rather than
#: the municipal administration in 12 of 27 wrong authority links
#: (calibration, 2026-10-11).
NOT_AN_ORGANISATION = (
    "Q13226383",  # facility
    "Q41176",     # building
    "Q543654",    # town hall
    "Q811979",    # architectural structure
    "Q5",         # human
)

#: Settlements, which an authority may be (a municipality is its town's
#: item) and a company or a lobby group never is. On shared, the first
#: single-word company matched by name, "BLUMENTHAL" (LUX), was linked to
#: Blumenthal, a village in Luxembourg (2026-10-11).
A_PLACE = (
    "Q486972",   # human settlement
    "Q532",      # village
    "Q3957",     # town
    "Q515",      # city
    "Q1549591",  # big city
    "Q5084",     # hamlet
    "Q3257686",  # locality
)

_countries: dict[str, str | None] = {}


async def country_item(alpha3: str | None) -> str | None:
    """The Wikidata item of a country, by its ISO alpha-3 code (P298)."""
    if not alpha3 or not alpha3.isalpha() or len(alpha3) != 3:
        return None
    code = alpha3.upper()
    if code not in _countries:
        rows = await select(
            f"SELECT ?c WHERE {{ ?c <{WDT}P298> {_literal(code)} }} LIMIT 1")
        _countries[code] = qid_of(rows[0]["c"]["value"]) if rows else None
    return _countries[code]


async def labelled(words: list[str], country: str, *,
                   places: bool = True) -> list[tuple[str, str]]:
    """(qid, label) for items in ``country`` whose label holds every word.

    Full-text on rdfs:label. Aliases were measured too and dropped: the
    UNION over skos:altLabel timed out on nearly every query.

    ``places=False`` also leaves out settlements and anything with a
    population (P1082) — for companies and lobby groups, which are never
    a place.
    """
    expr = " AND ".join(_literal(w.lower()) for w in words)
    blocked = NOT_AN_ORGANISATION if places else NOT_AN_ORGANISATION + A_PLACE
    classes = " ".join(f"<{ENTITY}{q}>" for q in blocked)
    no_population = "" if places else f"FILTER NOT EXISTS {{ ?i <{WDT}P1082> ?pop }} "
    query = (
        f"SELECT DISTINCT ?i ?l WHERE {{ ?i <{LABEL}> ?l . "
        f"?l bif:contains '{expr}' . ?i <{WDT}P17> <{ENTITY}{country}> "
        f"FILTER NOT EXISTS {{ ?i <{WDT}P31> ?t . VALUES ?t {{ {classes} }} }} "
        f"{no_population}}} LIMIT 200"
    )
    out = []
    for row in await select(query):
        qid = qid_of(row["i"]["value"])
        if qid:
            out.append((qid, row["l"]["value"]))
    return out
