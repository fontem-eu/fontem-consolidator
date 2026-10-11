"""Our identifiers, as the Wikidata properties that hold the same number.

Pure: an entity's properties in, ``(property, value)`` pairs out, each value
spelled the way the mirror stores it (sampled 2026-10-11). Nothing here is
fuzzy. A pair is the same register number or it is not asked about.

Measured on prod before this was written (gitops
docs/roadmap/wikidata-enrichment.md): the Transparency Register id links
60% of lobbyists, SIREN and IČO ~70% of French and Czech authorities, and
registry numbers, LEI and VAT ~110k companies.
"""
from __future__ import annotations

import re

from src.consolidator import identifiers

LEI = "P1278"
VAT = "P3608"
OPENCORPORATES = "P1320"
SIREN = "P1616"
ICO = "P4156"
COMPANIES_HOUSE = "P2622"
KVK = "P3220"
BE_ENTERPRISE = "P3376"
EU_TRANSPARENCY_REGISTER = "P2657"

_NON_DIGIT = re.compile(r"\D")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")
# "35291788333-26": the register's own spelling, which Wikidata keeps.
_TRANSPARENCY_ID = re.compile(r"^\d{6,15}-\d{2}$")
# Companies House: 8 characters, a two-letter prefix for Scotland,
# Northern Ireland, LLPs and the rest ("SC123456", "RC000798").
_COMPANIES_HOUSE = re.compile(r"^[A-Z]{0,2}\d{1,8}$")
# What an OpenCorporates company number may hold; anything else is not
# asked rather than escaped.
_OPENCORPORATES_NUMBER = re.compile(r"^[A-Za-z0-9.\-]{2,40}$")

Pair = tuple[str, str]


def _digits(raw: object) -> str:
    return _NON_DIGIT.sub("", str(raw or ""))


def national_register(country: str | None, raw: object) -> list[Pair]:
    """A bare register number, in the register its country keeps.

    Only the registers Wikidata holds at scale for EU bodies and firms.
    The length checks are the guard: a number of the wrong length for the
    country's register is some other identifier, and is not asked.
    """
    d = _digits(raw)
    if not d:
        return []
    if country == "FRA" and len(d) in (9, 14):
        # SIREN, or a SIRET whose first nine digits are the SIREN.
        return [(SIREN, d[:9])]
    if country == "CZE" and len(d) <= 8:
        return [(ICO, d.zfill(8))]
    if country == "NLD" and len(d) in (8, 12):
        return [(KVK, d[:8])]
    if country == "BEL" and len(d) in (9, 10):
        return [(BE_ENTERPRISE, d.zfill(10))]
    return []


def _companies_house(country: str | None, raw: object) -> list[Pair]:
    """The mirror holds both "00402498" and "16180": ask for both."""
    if country != "GBR":
        return []
    s = _NON_ALNUM.sub("", str(raw or "")).upper()
    if not _COMPANIES_HOUSE.match(s):
        return []
    forms = {s}
    if s.isdigit():
        forms |= {s.zfill(8), s.lstrip("0") or "0"}
    return [(COMPANIES_HOUSE, f) for f in sorted(forms)]


def _from_vat(vat: str) -> list[Pair]:
    """A well-formed VAT, and the register number some VATs carry."""
    pairs: list[Pair] = [(VAT, vat)]
    prefix, number = vat[:2], vat[2:]
    if prefix == "FR":
        pairs.append((SIREN, number[-9:]))      # 2-character key + SIREN
    elif prefix == "CZ" and len(number) == 8:
        pairs.append((ICO, number))
    elif prefix == "BE":
        pairs.append((BE_ENTERPRISE, number.zfill(10)))
    return pairs


def fiscal(country: str | None, raw: object) -> list[Pair]:
    """Whatever a VAT-or-national-number field holds.

    TED writes the buyer's and the supplier's ``cbc:CompanyID`` here as
    published: sometimes a prefixed VAT, often a bare national number.
    """
    if not raw:
        return []
    canonical = identifiers.canon_vat(str(raw))
    if canonical:
        return _from_vat(canonical)
    pairs: list[Pair] = []
    bare = identifiers.normalise_id(str(raw))
    for form in identifiers.vat_forms(country or "", bare):
        pairs.extend(_from_vat(form))
    pairs.extend(national_register(country, raw))
    pairs.extend(_companies_house(country, raw))
    return pairs


def _opencorporates(jurisdiction: object, number: object) -> list[Pair]:
    """``fr/552081317``: OpenCorporates' jurisdiction code, lower case,
    with an underscore where GLEIF writes a hyphen (``US-DE`` → ``us_de``)."""
    j = str(jurisdiction or "").strip().lower().replace("-", "_")
    n = str(number or "").strip()
    if not j or not _OPENCORPORATES_NUMBER.match(n):
        return []
    return [(OPENCORPORATES, f"{j}/{n}")]


def company(props: dict) -> list[Pair]:
    country = props.get("country")
    pairs: list[Pair] = []
    lei = identifiers.canon_lei(props.get("lei"))
    if lei:
        pairs.append((LEI, lei))
    pairs += fiscal(country, props.get("vat"))
    registered = props.get("registered_as")
    if registered:
        pairs += _opencorporates(props.get("jurisdiction"), registered)
        pairs += national_register(country, registered)
        pairs += _companies_house(country, registered)
    return pairs


def authority(props: dict) -> list[Pair]:
    return fiscal(props.get("country"), props.get("national_id"))


def lobbyist(props: dict) -> list[Pair]:
    tr_id = str(props.get("disclosure_id") or "").strip()
    return [(EU_TRANSPARENCY_REGISTER, tr_id)] if _TRANSPARENCY_ID.match(tr_id) else []


_BY_TYPE = {"Company": company, "Authority": authority, "Lobbyist": lobbyist}


def pairs_for(entity_type: str, props: dict) -> list[Pair]:
    """Every (property, value) worth asking the mirror about, once each."""
    build = _BY_TYPE.get(entity_type)
    if build is None:
        return []
    return list(dict.fromkeys(build(props)))
