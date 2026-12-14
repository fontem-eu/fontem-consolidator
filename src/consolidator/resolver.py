"""Entity-identification service: given attributes, find the entity.

Each ETL used to reinvent matching, with different bugs (sanctions
matched on bare 3-letter acronym names; lobbying had a NULL-bypassing
country guard that disabled itself; CDP would mutate properties on a
fuzzy hit). This module centralises that logic and resolves in tiers
of decreasing confidence:

    Tier 1  (lei)             LEI                         confidence 1.00
    Tier 2  (vat / cik)       canonicalised hard ID       confidence 0.99
    Tier 3  (name_country)    apoc.text.clean(name) +     confidence 0.95
                              ISO country agreement
    Tier 4  (fuzzy)           full-text candidates,       confidence < 0.95
                              NEVER auto-matched — returned for review

Every tier carries the same country guard rules: country must agree
once normalised, no NULL-bypass.

Tiers 3 and 4 never return a record whose own official number says it is
another company than the one asked for (conflict.find_conflict). And a name
alone is not an identity: the same name in the same country was another
company in 1 of 20 cases where the record had an LEI and both numbers could
be compared (prod, 2026-12-14). A loader that writes onto what it finds
should act on the first two tiers only, make its own record otherwise, and
leave the linking to the rules, whose :SAME_AS can be taken back.

Several records in tiers 1-3 are one match when :SAME_AS joins them all:
they are one entity, held once per source that names it. The answer is
then the best identified of them. Until 2026-12 such twins read as
"ambiguous", and the TED loader answered that by minting another record:
the better a company was covered, the more often it was duplicated.
Records that nothing joins stay ambiguous.

Callers receive `ResolveResult.match` (one row, ready to act on) OR
`ResolveResult.candidates` (a review list) OR `hint == "no_match"`.
The same plumbing the consolidator uses to record decisions
(the decision log, audit.py) is intentionally NOT used here — this is
read-only lookup, not graph mutation. ETLs decide whether to write.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from neo4j import AsyncDriver

from src.consolidator.identifiers import canon_cik, canon_lei, canon_vat
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.conflict import find_conflict


# ─────────────────────────────────────────────────────────────────────
# Country normalisation. The graph stores Company.country as ISO-3
# ("DEU", "FRA"), Lobbyist.country was full-name ("GERMANY"),
# SanctionedEntity.nationality is ISO-2 ("IR"). Resolver inputs accept
# any of these forms and normalise to ISO-3 once on entry.
# ─────────────────────────────────────────────────────────────────────

_ISO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP",
    "FI": "FIN", "FR": "FRA", "GB": "GBR", "GR": "GRC", "HR": "HRV",
    "HU": "HUN", "IE": "IRL", "IT": "ITA", "LT": "LTU", "LU": "LUX",
    "LV": "LVA", "MT": "MLT", "NL": "NLD", "PL": "POL", "PT": "PRT",
    "RO": "ROU", "SE": "SWE", "SI": "SVN", "SK": "SVK",
    "NO": "NOR", "CH": "CHE", "IS": "ISL", "LI": "LIE",
    "US": "USA", "UK": "GBR", "CA": "CAN", "AU": "AUS", "JP": "JPN",
    "CN": "CHN", "IN": "IND", "BR": "BRA", "RU": "RUS", "TR": "TUR",
    "UA": "UKR", "KP": "PRK", "IR": "IRN", "SY": "SYR", "BY": "BLR",
    "LY": "LBY", "MM": "MMR", "IQ": "IRQ", "CD": "COD", "AF": "AFG",
    "UG": "UGA", "CF": "CAF",
}

_FULL_NAME_TO_ISO3 = {
    "AUSTRIA": "AUT", "BELGIUM": "BEL", "BULGARIA": "BGR",
    "CYPRUS": "CYP", "CZECH REPUBLIC": "CZE", "CZECHIA": "CZE",
    "DENMARK": "DNK", "ESTONIA": "EST", "FINLAND": "FIN",
    "FRANCE": "FRA", "GERMANY": "DEU", "GREECE": "GRC",
    "CROATIA": "HRV", "HUNGARY": "HUN", "IRELAND": "IRL",
    "ITALY": "ITA", "LATVIA": "LVA", "LITHUANIA": "LTU",
    "LUXEMBOURG": "LUX", "MALTA": "MLT", "NETHERLANDS": "NLD",
    "POLAND": "POL", "PORTUGAL": "PRT", "ROMANIA": "ROU",
    "SLOVAKIA": "SVK", "SLOVENIA": "SVN", "SPAIN": "ESP",
    "SWEDEN": "SWE",
    "NORWAY": "NOR", "SWITZERLAND": "CHE", "ICELAND": "ISL",
    "LIECHTENSTEIN": "LIE", "UNITED KINGDOM": "GBR",
    "UNITED STATES": "USA", "UNITED STATES OF AMERICA": "USA",
    "CANADA": "CAN", "AUSTRALIA": "AUS", "JAPAN": "JPN",
    "CHINA": "CHN", "INDIA": "IND", "BRAZIL": "BRA",
    "RUSSIA": "RUS", "TURKEY": "TUR", "UKRAINE": "UKR",
    "NORTH KOREA": "PRK", "IRAN": "IRN", "SYRIA": "SYR",
    "BELARUS": "BLR", "LIBYA": "LBY", "MYANMAR": "MMR",
    "IRAQ": "IRQ", "AFGHANISTAN": "AFG", "UGANDA": "UGA",
    "CENTRAL AFRICAN REPUBLIC": "CAF",
}


# Set of known ISO-3 codes — derived from the mapping values, so we
# only have one source of truth. Adding a country here means adding
# its ISO-2 / full-name entries above; pure ISO-3 strings that aren't
# in this set are rejected (no silent passthrough of invalid codes).
_KNOWN_ISO3 = frozenset(_ISO2_TO_ISO3.values()) | frozenset(_FULL_NAME_TO_ISO3.values())


def normalize_country(raw: str | None) -> str | None:
    """Return ISO-3 country code, or None if input is empty/unknown.

    Accepts ISO-3 (`"DEU"`), ISO-2 (`"DE"`), or full English name
    (`"Germany"`/`"GERMANY"`). Returns None when the input is empty or
    can't be mapped to a known country — callers MUST treat None as
    "do not match" rather than wildcarding (the original lobbying bug
    was wildcarding NULL).
    """
    if not raw:
        return None
    s = raw.strip().upper()
    if not s:
        return None
    if len(s) == 3 and s.isalpha() and s in _KNOWN_ISO3:
        return s
    if len(s) == 2 and s in _ISO2_TO_ISO3:
        return _ISO2_TO_ISO3[s]
    return _FULL_NAME_TO_ISO3.get(s)


# ─────────────────────────────────────────────────────────────────────
# Result shape
# ─────────────────────────────────────────────────────────────────────

ResolveTier = Literal[
    "lei", "vat", "cik", "registered_as", "name_country", "fuzzy",
]
ResolveHint = Literal["matched", "ambiguous", "no_match"]


@dataclass
class ResolveMatch:  # pylint: disable=too-many-instance-attributes  # the wire form
    """A single entity matched by the resolver, tagged with the tier
    that produced it and a confidence score."""

    gmr_id: str
    name: str
    country: str | None
    lei: str | None
    tier: ResolveTier
    confidence: float
    # How many records the match stands for: more than one when an identity
    # class holds the entity several times. A caller that publishes a match
    # without review (EU sanctions) takes single records only.
    records: int = 1
    # The record has an official number (LEI, VAT, CIK, register). One
    # without is a name that some notice gave: a loader that has no number
    # either may add to it; to an identified one it would be a guess.
    identified: bool = False


@dataclass
class ResolveResult:
    """Resolver output: at most one confident match, possibly a list of
    candidates for review, and the normalised country the lookup used."""

    hint: ResolveHint
    match: ResolveMatch | None = None
    candidates: list[ResolveMatch] = field(default_factory=list)
    # Always echo the normalised country back so callers can see
    # what the resolver actually matched against.
    normalised_country: str | None = None


# ─────────────────────────────────────────────────────────────────────
# Cypher
# ─────────────────────────────────────────────────────────────────────

# How many holders a tier reads. The largest group seen under one name and
# country in prod is 82 (2026-12-12). Past the probe nothing shows that the
# holders are one entity, and the tier stays ambiguous.
HOLDER_PROBE = 200
_PROBE = " LIMIT $probe"
#: The tiers that find a record by an official number, and those numbers.
_HARD_TIERS = frozenset({"lei", "vat", "cik", "registered_as"})
_IDENTITY = ("lei", "vat", "cik", "registered_as")
#: What a company found by name is checked against (_contradicts).
_NUMBERS = ", c.vat AS vat, c.cik AS cik, c.registered_as AS registered_as"

_BY_LEI = (
    "MATCH (c:Company {lei: $lei}) "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei" + _PROBE
)

# The VAT and registered_as tiers are shared with the fiscal-number
# lookup (src.consolidator.fiscal_id), which asks the same questions
# but with a limit of its own: the MATCH/RETURN is one string per tier and
# only the LIMIT differs.
# Suffix shared by the fiscal-id lookups; Sonar S1192 wants it named once.
_LIMIT_SUFFIX = " LIMIT $limit"

_VAT_TIER = (
    "MATCH (c:Company {vat: $vat}) "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei"
)
_BY_VAT = _VAT_TIER + _PROBE

_BY_CIK = (
    "MATCH (c:Company {cik: $cik}) "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei" + _PROBE
)

# National business-register ID (GLEIF RegistrationAuthorityEntityID),
# always country-scoped: the registry number is unique only within its
# jurisdiction, so a bare match would collide across countries. Forward-
# prep — the TED matcher does not yet forward national IDs.
_REGISTERED_AS_TIER = (
    "MATCH (c:Company {registered_as: $registered_as, country: $country}) "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei"
)
_BY_REGISTERED_AS = _REGISTERED_AS_TIER + _PROBE

# Authority's national id: the eForms buyer legal id (TED
# nationalRegistrationNumber), stored as published -- prefixed VAT or
# bare number -- so the fiscal-number lookup asks for both spellings at
# once. Country-scoped like registered_as; served by the composite
# index authority_national_id_country. Fiscal-id lookup only: the
# resolver's Authority path is name-based.
_AUTHORITY_NATIONAL_ID_TIER = (
    "MATCH (a:Authority) "
    "WHERE a.national_id IN $ids AND a.country = $country "
    "RETURN a.authority_id AS gmr_id, a.name AS name, "
    "       a.country AS country, NULL AS lei"
)

# Tier 3: cleaned-name + country agreement. apoc.text.clean
# lowercases and strips punctuation/whitespace. We compare against the materialised
# ``name_clean`` property (sink-written) so the index on
# ``name_clean`` answers in O(log N) instead of forcing a full scan.
_BY_NAME_COUNTRY_COMPANY = (
    "MATCH (c:Company) "
    "WHERE c.name_clean = apoc.text.clean($name) "
    "  AND coalesce(c.country, '') = $country "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei" + _NUMBERS + _PROBE
)

_BY_NAME_COUNTRY_AUTHORITY = (
    "MATCH (a:Authority) "
    "WHERE a.name_clean = apoc.text.clean($name) "
    "  AND coalesce(a.country, '') = $country "
    "RETURN a.authority_id AS gmr_id, a.name AS name, "
    "       a.country AS country, NULL AS lei" + _PROBE
)


def _class_members(label: str, key: str) -> str:
    """Which of the records ``$ids`` share an identity class with the first,
    best identified first.

    :SAME_AS is asserted identity and transitive (a proposal is a
    :SAME_AS_CANDIDATE), so the class is everything reachable over it,
    within the label. subgraphNodes visits a node once: a dense class costs
    its size, not its paths. One larger than ``$max_class`` comes back
    short, which reads as "not one entity"."""
    return (
        f"MATCH (first:{label} {{{key}: $ids[0]}}) "
        "CALL apoc.path.subgraphNodes(first, {relationshipFilter: 'SAME_AS', "
        f"     labelFilter: '+{label}', limit: $max_class}}) YIELD node "
        f"WITH node WHERE node.{key} IN $ids "
        f"RETURN node.{key} AS gmr_id "
        "ORDER BY node.lei IS NULL, node.registered_as IS NULL, node.vat IS NULL, "
        f"        node.cik IS NULL, node.national_id IS NULL, node.{key}"
    )


_CLASS_MEMBERS = {
    "Company": _class_members("Company", "gmr_id"),
    "Authority": _class_members("Authority", "authority_id"),
}
# The largest class seen in prod has 449 members.
MAX_CLASS = 2000

# Tier 4: full-text candidates. Same hardened guards we put in the
# ETL stopgaps — score floor 4.0, country agreement enforced. We
# return up to 5 for the review queue.
_FUZZY_COMPANY = (
    "CALL db.index.fulltext.queryNodes('company_name_ft', $clean_name) "
    "  YIELD node AS c, score "
    "WHERE score > 4.0 AND coalesce(c.country, '') = $country "
    "RETURN c.gmr_id AS gmr_id, c.name AS name, c.country AS country, "
    "       c.lei AS lei, score" + _NUMBERS + " "
    "ORDER BY score DESC LIMIT 5"
)

_FUZZY_AUTHORITY = (
    "CALL db.index.fulltext.queryNodes('authority_name_ft', $clean_name) "
    "  YIELD node AS a, score "
    "WHERE score > 4.0 AND coalesce(a.country, '') = $country "
    "RETURN a.authority_id AS gmr_id, a.name AS name, "
    "       a.country AS country, NULL AS lei, score "
    "ORDER BY score DESC LIMIT 5"
)

_LUCENE_SPECIAL = "+-&|!(){}[]^\"~*?:\\/"

MIN_NAME_LEN = 6


def _clean_for_fulltext(name: str) -> str:
    """Replace Lucene special chars with spaces; collapse to single spaces."""
    out = []
    for ch in name:
        out.append(" " if ch in _LUCENE_SPECIAL else ch)
    return " ".join("".join(out).split())


# ─────────────────────────────────────────────────────────────────────
# resolve() — the entry point ETLs call instead of writing their own
# match cypher.
# ─────────────────────────────────────────────────────────────────────


async def resolve(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches,too-many-return-statements
    driver: AsyncDriver,
    database: str,
    *,
    entity_type: Literal["Company", "Authority"],
    name: str | None = None,
    country: str | None = None,
    lei: str | None = None,
    vat: str | None = None,
    cik: str | None = None,
    registered_as: str | None = None,
) -> ResolveResult:
    """Find the entity that matches the given attributes.

    Resolution proceeds tier-by-tier; the FIRST tier with a single
    confident match returns immediately. Multiple candidates that are not
    one identity class collapse the result to ambiguous (the caller decides
    whether to review or to widen attributes). No tier ever writes to the
    graph — this is a read-only lookup.
    """
    iso_country = normalize_country(country)

    async with driver.session(database=database) as session:
        # Tier 1: LEI (Company only)
        if entity_type == "Company":
            canonical_lei = canon_lei(lei)
            if canonical_lei is not None:
                hit = await _try_tier(session, entity_type, _BY_LEI, "lei", 1.0,
                                      lei=canonical_lei)
                if hit is not None:
                    hit.normalised_country = iso_country
                    return hit

        # Tier 2: hard IDs (Company only). VAT first, then CIK.
        if entity_type == "Company":
            canonical_vat = canon_vat(vat)
            if canonical_vat is not None:
                hit = await _try_tier(session, entity_type, _BY_VAT, "vat", 0.99,
                                      vat=canonical_vat)
                if hit is not None:
                    hit.normalised_country = iso_country
                    return hit
            canonical_cik = canon_cik(cik)
            if canonical_cik is not None:
                hit = await _try_tier(session, entity_type, _BY_CIK, "cik", 0.99,
                                      cik=canonical_cik)
                if hit is not None:
                    hit.normalised_country = iso_country
                    return hit

            # Tier 2c: national business-register ID, country-scoped.
            # Unlike VAT (country-prefixed) and CIK (US-global), the
            # registry number is unique only within its jurisdiction, so
            # it is matched only when an agreeing country is supplied —
            # no country, no tier. Confidence 0.98: a hard ID, one notch
            # below VAT/CIK for its jurisdiction-scoped namespace.
            canonical_reg = (registered_as or "").strip() or None
            if canonical_reg is not None and iso_country is not None:
                hit = await _try_tier(
                    session, entity_type, _BY_REGISTERED_AS, "registered_as", 0.98,
                    registered_as=canonical_reg, country=iso_country,
                )
                if hit is not None:
                    hit.normalised_country = iso_country
                    return hit

        # Tier 3 + 4 require name + country.
        if not name or iso_country is None or len(name) < MIN_NAME_LEN:
            return ResolveResult(hint="no_match", normalised_country=iso_country)

        # Tier 3: cleaned-name + country
        query_t3 = (
            _BY_NAME_COUNTRY_COMPANY if entity_type == "Company"
            else _BY_NAME_COUNTRY_AUTHORITY
        )
        asked = {"lei": lei, "vat": vat, "cik": cik, "registered_as": registered_as,
                 "country": iso_country}
        hit = await _try_tier(session, entity_type, query_t3, "name_country", 0.95,
                              asked=asked, name=name, country=iso_country)
        if hit is not None:
            hit.normalised_country = iso_country
            return hit

        # Tier 4: fuzzy candidates — never auto-matched
        clean_name = _clean_for_fulltext(name)
        if len(clean_name) < MIN_NAME_LEN:
            return ResolveResult(hint="no_match", normalised_country=iso_country)
        query_t4 = (
            _FUZZY_COMPANY if entity_type == "Company" else _FUZZY_AUTHORITY
        )
        try:
            result = await session.run(
                query_t4, clean_name=clean_name, country=iso_country,
            )
            rows = [row for row in [dict(record) async for record in result]
                    if not _contradicts(asked, row)]
        except Exception:  # pylint: disable=broad-exception-caught
            # Fulltext index may not exist in ephemeral test DBs.
            rows = []

        if not rows:
            return ResolveResult(hint="no_match", normalised_country=iso_country)
        candidates = [
            ResolveMatch(
                gmr_id=r["gmr_id"], name=r["name"], country=r.get("country"),
                lei=r.get("lei"), tier="fuzzy",
                confidence=min(0.94, float(r["score"]) / 10.0),
            )
            for r in rows
        ]
        return ResolveResult(
            hint="ambiguous" if len(candidates) > 1 else "ambiguous",
            candidates=candidates,
            normalised_country=iso_country,
        )


async def _run_match(session, query: str, **params):
    result = await session.run(query, **params)
    return [dict(record) async for record in result]


def _contradicts(asked: dict, row: dict) -> bool:
    """The record's own official number says it is another company than the
    one asked for: "Amarante Académie" with VAT FR32831133772 is not the
    Amarante of register number 788678720."""
    return find_conflict(Entity("Company", "", asked),
                         Candidate(Entity("Company", "", row), {})) is not None


async def _try_tier(  # pylint: disable=too-many-arguments
    session, entity_type: str, query: str, tier: ResolveTier, confidence: float,
    *, asked: dict | None = None, **params,
) -> ResolveResult | None:
    """One tier's answer. Several holders are one match when a single
    identity class contains them all. Given what was ``asked``, records
    whose numbers contradict it are passed over."""
    rows = await _run_match(session, query, probe=HOLDER_PROBE + 1, **params)
    if asked is not None:
        rows = [row for row in rows if not _contradicts(asked, row)]
    hit = _resolve_rows(rows, tier, confidence)
    if hit is None or hit.match is not None:
        return hit
    if len(rows) <= HOLDER_PROBE:
        ids = [c.gmr_id for c in hit.candidates]
        members = await _run_match(
            session, _CLASS_MEMBERS[entity_type], ids=ids, max_class=MAX_CLASS)
        if len(members) == len(ids):
            match = next(c for c in hit.candidates if c.gmr_id == members[0]["gmr_id"])
            match.records = len(ids)
            return ResolveResult(hint="matched", match=match)
    # Two show the ambiguity; callers never got more.
    hit.candidates = hit.candidates[:2]
    return hit


# ─────────────────────────────────────────────────────────────────────
# Hard-identifier lookups shared with GET /fiscal-id. Same Cypher as
# the tiers above; every holder is returned (up to HOLDER_LIMIT) because
# a duplicate cluster -- three "Visualforma" nodes on one NIF -- is
# exactly what that endpoint exists to show.
# ─────────────────────────────────────────────────────────────────────

HOLDER_LIMIT = 10


async def lookup_by_vat(
    session, vat: str, *, limit: int = HOLDER_LIMIT,
) -> list[dict]:
    """Every Company holding this canonical VAT (the VAT tier's query)."""
    return await _run_match(
        session, _VAT_TIER + _LIMIT_SUFFIX, vat=vat, limit=limit,
    )


async def lookup_by_registered_as(
    session, registered_as: str, country: str, *, limit: int = HOLDER_LIMIT,
) -> list[dict]:
    """Every Company registered under this number in this ISO-3 country
    (the registered_as tier's query; a bare number is never matched
    without a country)."""
    return await _run_match(
        session, _REGISTERED_AS_TIER + _LIMIT_SUFFIX,
        registered_as=registered_as, country=country, limit=limit,
    )


async def lookup_authority_by_national_id(
    session, ids: list[str], country: str, *, limit: int = HOLDER_LIMIT,
) -> list[dict]:
    """Every Authority whose national_id is any of `ids` in this ISO-3
    country. Rows carry authority_id under the `gmr_id` key, as the
    resolver's own Authority queries do."""
    return await _run_match(
        session, _AUTHORITY_NATIONAL_ID_TIER + _LIMIT_SUFFIX,
        ids=ids, country=country, limit=limit,
    )


def _resolve_rows(
    rows: list[dict], tier: ResolveTier, confidence: float,
) -> ResolveResult | None:
    """Convert hard-ID match rows to a ResolveResult.

    Zero rows → None (continue to next tier).
    One row  → matched.
    >1 rows  → ambiguous, unless :SAME_AS joins them (see _try_tier).
    """
    if not rows:
        return None
    matches = [
        ResolveMatch(
            gmr_id=r["gmr_id"], name=r["name"], country=r.get("country"),
            lei=r.get("lei"), tier=tier, confidence=confidence,
            identified=tier in _HARD_TIERS or any(r.get(k) for k in _IDENTITY),
        )
        for r in rows
    ]
    if len(matches) == 1:
        return ResolveResult(hint="matched", match=matches[0])
    return ResolveResult(hint="ambiguous", candidates=matches)
