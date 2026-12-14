"""Canonical forms for hard identifiers.

Each `canon_*` function returns a canonical string if the raw value matches
the expected format for that identifier type, or `None` otherwise. Conflict
detection compares canonicals, so malformed values (TED notice IDs stuffed
into the `vat` field, whitespace-padded IDs, wrong-length numbers) are
treated as "unknown" rather than disagreement.

The originals are never rewritten on the node — this module only affects
comparison.
"""

from __future__ import annotations

import re

# Country-specific VAT patterns. Lowercase keys, uppercase regex content.
# Patterns are intentionally strict — when in doubt, return None so the
# conflict rule falls back to "no disagreement" rather than a false positive.
_VAT_BY_COUNTRY = {
    "AT": re.compile(r"^ATU\d{8}$"),
    "BE": re.compile(r"^BE0?\d{9,10}$"),
    "BG": re.compile(r"^BG\d{9,10}$"),
    "CY": re.compile(r"^CY\d{8}[A-Z]$"),
    "CZ": re.compile(r"^CZ\d{8,10}$"),
    "DE": re.compile(r"^DE\d{9}$"),
    "DK": re.compile(r"^DK\d{8}$"),
    "EE": re.compile(r"^EE\d{9}$"),
    "EL": re.compile(r"^EL\d{9}$"),      # Greece (VIES prefix)
    "GR": re.compile(r"^GR\d{9}$"),
    "ES": re.compile(r"^ES[A-Z0-9]\d{7}[A-Z0-9]$"),
    "FI": re.compile(r"^FI\d{8}$"),
    "FR": re.compile(r"^FR[A-Z0-9]{2}\d{9}$"),
    "GB": re.compile(r"^GB(\d{9}|\d{12}|GD\d{3}|HA\d{3})$"),
    "HR": re.compile(r"^HR\d{11}$"),
    "HU": re.compile(r"^HU\d{8}$"),
    "IE": re.compile(r"^IE\d[A-Z0-9\+\*]\d{5}[A-Z]{1,2}$"),
    "IT": re.compile(r"^IT\d{11}$"),
    "LT": re.compile(r"^LT(\d{9}|\d{12})$"),
    "LU": re.compile(r"^LU\d{8}$"),
    "LV": re.compile(r"^LV\d{11}$"),
    "MT": re.compile(r"^MT\d{8}$"),
    "NL": re.compile(r"^NL\d{9}B\d{2}$"),
    "PL": re.compile(r"^PL\d{10}$"),
    "PT": re.compile(r"^PT\d{9}$"),
    "RO": re.compile(r"^RO\d{2,10}$"),
    "SE": re.compile(r"^SE\d{12}$"),
    "SI": re.compile(r"^SI\d{8}$"),
    "SK": re.compile(r"^SK\d{10}$"),
}

# French SIRET — 14 digits. Commonly written into `vat` for French entities.
_SIRET_RE = re.compile(r"^\d{14}$")

# TED notice-like identifiers the ETL sometimes writes into `vat` by mistake.
_TED_NOTICE_RE = re.compile(r"^\d+-\d+-\d+-\d+$")

_LEI_RE = re.compile(r"^[A-Z0-9]{20}$")


def _strip_punct(raw: str) -> str:
    """Remove whitespace, dots, hyphens. Keep alphanumerics only."""
    return re.sub(r"[\s.\-/]", "", raw).upper()


def canon_lei(raw: str | None) -> str | None:
    """LEI is a 20-char alphanumeric. Reject anything that doesn't match."""
    if not raw:
        return None
    s = raw.strip().upper()
    return s if _LEI_RE.match(s) else None


def canon_cik(raw: str | None) -> str | None:
    """CIK is a number. Strip leading zeros so '0000123' and '123' match."""
    if not raw:
        return None
    s = raw.strip().lstrip("0") or "0"
    return s if s.isdigit() else None


def canon_vat(raw: str | None) -> str | None:
    """Canonical VAT: strip punctuation, match against EU country patterns.

    A value that looks like a TED notice or a standalone 14-digit SIRET is
    NOT a VAT — return None so the conflict check doesn't fire on it.
    """
    if not raw:
        return None
    s = _strip_punct(raw)
    if not s:
        return None
    for rx in _VAT_BY_COUNTRY.values():
        if rx.match(s):
            return s
    return None


def canon_siret(raw: str | None) -> str | None:
    """SIRET is a 14-digit number (French establishment)."""
    if not raw:
        return None
    s = _strip_punct(raw)
    return s if _SIRET_RE.match(s) else None


def canon_registration_number(raw: str | None) -> str | None:
    """Canonical national registration number (Handelsregister, GSTIN,
    charity number, CVR, KRS, ...).

    There is no cross-country format to validate against, so this only
    normalises for comparison: upper-case and drop everything that isn't
    alphanumeric, so "HRB 117457" and "hrb-117457" compare equal. Values
    are only ever compared WITHIN a country, where the registry format is
    consistent, and only as a weak signal (see rules/conflict.py).

    Returns None for values too short to be discriminating — a 1-2 char
    "number" is more likely a placeholder than a real registration.
    """
    if not raw:
        return None
    s = re.sub(r"[^A-Za-z0-9]", "", str(raw)).upper()
    return s if len(s) >= 3 else None


# ── A VAT number that IS a register number ────────────────────────────

#: Countries whose VAT number is, by an official source, the company's
#: register number with the country prefix in front. In these a VAT on one
#: record and a register number on another can be compared, and two that
#: disagree are two companies: prod's fuzzy rule asserted "MOOZ!, SIA"
#: (register 50003578531) and "SIA "MOOZ!"" (VAT LV40003272411) one firm
#: on 2026-11-23 because nothing compared the two.
#:
#: Each entry: (the VAT's national part when it is a legal person's
#: register number, how the register number reads in the register).
#: Both are compared after the transformation the source states.
#:
#: - LV: LV + the 11-digit registration number (VID, "Reģistrācijas numurs
#:   vai personas kods ar prefiksu LV"). Register numbers start with 4 or
#:   5, VID's own numbers for bodies outside the register with 9; a
#:   natural person's personal code starts with 0-3 and is not a register
#:   number.
#: - BE: BE + the 10-digit enterprise number (KBO/BCE), dots dropped; the
#:   finance ministry activates the enterprise number as the VAT number.
#: - FI: FI + the Business ID without its hyphen (vero.fi).
#: - SE: SE + the 10-digit organisationsnummer + "01" (Skatteverket).
#: - FR: FR + a 2-character key + the 9-digit SIREN (BOFiP); a SIRET is
#:   the SIREN plus the 5-digit establishment number.
#: - CZ: CZ + the 8-digit IČO for a legal person (Act 280/2009 §130); 9-10
#:   digits are a natural person's birth number.
#: - PT: the commercial-register number is the 9-digit NIPC (Registo
#:   Comercial art. 8(1)(a)); legal persons' NIPCs start with 5-9.
#:
#: Left out on purpose: DK (a VAT may be a group's or an SE number, so a
#: mismatch proves nothing), RO / HR / BG / IT (the VAT matches a number
#: the register also holds -- CUI, OIB, EIK, codice fiscale -- but not the
#: register's own number, or not always), and every country whose VAT
#: number is issued separately (EE, LT, NL, DE, AT, PL, SK, SI, HU, EL,
#: ES, LU, IE, MT, CY). A VAT group's number legitimately differs from a
#: member's register number; that costs a proposal, never a false merge.
_LV_REGISTER = re.compile(r"^([4-9]\d{10})$")
_BE_ENTERPRISE = re.compile(r"^([01]\d{9})$")
_EIGHT_DIGITS = re.compile(r"^(\d{8})$")  # FI Business ID, CZ IČO
_PT_NIPC = re.compile(r"^([5-9]\d{8})$")
_VAT_REGISTER_PART: dict[str, re.Pattern] = {
    "LV": _LV_REGISTER,
    "BE": _BE_ENTERPRISE,
    "FI": _EIGHT_DIGITS,
    "SE": re.compile(r"^(\d{10})01$"),
    "FR": re.compile(r"^[A-Z0-9]{2}(\d{9})$"),
    "CZ": _EIGHT_DIGITS,
    "PT": _PT_NIPC,
}
_REGISTER_NUMBER: dict[str, re.Pattern] = {
    "LV": _LV_REGISTER,
    "BE": _BE_ENTERPRISE,
    "FI": _EIGHT_DIGITS,
    "SE": re.compile(r"^(\d{10})$"),
    # A SIREN, or a SIRET whose first 9 digits are one.
    "FR": re.compile(r"^(\d{9})(?:\d{5})?$"),
    "CZ": _EIGHT_DIGITS,
    "PT": _PT_NIPC,
}


def register_number_in_vat(raw_vat: str | None) -> tuple[str, str] | None:
    """(VAT prefix, register number) when a well-formed VAT is, by a
    documented rule, a legal person's register number; None for every
    other country, a natural person's VAT, or a malformed one. Belgium's
    were 9 digits until 2005 and still circulate: the leading 0 is put
    back."""
    parts = split_vat(raw_vat)
    if parts is None:
        return None
    prefix, national = parts
    if prefix == "BE" and len(national) == 9:
        national = "0" + national
    rx = _VAT_REGISTER_PART.get(prefix)
    match = rx.match(national) if rx else None
    return (prefix, match.group(1)) if match else None


def register_number_as_in_vat(prefix: str, raw: str | None) -> str | None:
    """A registered_as value read as the register number a `prefix` VAT
    embeds: hyphens, dots and spaces dropped, a Belgian 9-digit form
    padded to 10. None when it does not have that register's shape."""
    rx = _REGISTER_NUMBER.get(prefix)
    if rx is None or not raw:
        return None
    s = re.sub(r"[^A-Za-z0-9]", "", str(raw)).upper()
    if prefix == "BE" and len(s) == 9 and s.isdigit():
        s = "0" + s
    match = rx.match(s)
    return match.group(1) if match else None


# ── A register number that names one legal person nationwide ──────────

#: Countries whose company register number is ONE numbering space for
#: every legal person: whichever register or court issued it, a number
#: names one legal person, so two records with the same number in the
#: same country are that person (rules/company/register_number.py). Each
#: pattern is the number's own shape after normalise_id; a value without
#: it is some other identifier (a tax or statistical number) and is not
#: matched. Sources (gitops#782):
#:
#: - LVA, BEL, FIN, SWE, PRT: as in _REGISTER_NUMBER above.
#: - FRA: the 9-digit SIREN (INSEE's one directory of legal units).
#: - CZE: the 8-digit IČO, assigned once per person by the basic registers
#:   (Act 111/2009); SVK: the 8-digit IČO from the Statistical Office.
#: - EST: the 8-digit registry code, one space for the e-Business Register
#:   and the state register of state and local-government bodies.
#: - POL: the KRS number, zero-padded to 10 digits. GLEIF's Polish sole
#:   traders (CEIDG) carry their NIP as the "register number", and NIP
#:   and REGON are spaces of their own: only the KRS shape is matched.
#:
#: Left out until measured: DEU and AUT (numbers per court: "HRB 12345"
#: exists at many), CYP (HE/ΗΕ spellings), DNK, NOR, NLD and the rest;
#: there two records match only when they also name the same register.
_NATIONAL_REGISTER_NUMBER: dict[str, re.Pattern] = {
    "LVA": _LV_REGISTER,
    "EST": _EIGHT_DIGITS,
    "CZE": _EIGHT_DIGITS,
    "SVK": _EIGHT_DIGITS,
    "POL": re.compile(r"^(0000\d{6})$"),
    "BEL": _BE_ENTERPRISE,
    "FIN": _EIGHT_DIGITS,
    "SWE": re.compile(r"^(\d{10})$"),
    "FRA": re.compile(r"^(\d{9})$"),
    "PRT": _PT_NIPC,
}

#: GLEIF's placeholder registration authorities ("not available", "other
#: / not listed"): a number under them names no register.
PLACEHOLDER_REGISTERS = frozenset({"RA888888", "RA999999"})


def national_register_number(iso3: str | None, raw: str | None) -> str | None:
    """`raw` read as `iso3`'s nationwide register number; None when the
    country has no such numbering space or `raw` does not have its shape."""
    rx = _NATIONAL_REGISTER_NUMBER.get((iso3 or "").upper())
    if rx is None or not raw:
        return None
    s = normalise_id(raw)
    if iso3.upper() == "BEL" and len(s) == 9 and s.isdigit():
        s = "0" + s
    match = rx.match(s)
    return match.group(1) if match else None


def _display_forms(iso3: str, number: str) -> list[str]:
    """How registers print a nationwide number: Finland's Business ID with
    its hyphen, Sweden's organisationsnummer with one, Belgium's enterprise
    number dotted or without its leading 0, France's SIREN in threes."""
    if iso3 == "FIN":
        return [f"{number[:7]}-{number[7:]}"]
    if iso3 == "SWE":
        return [f"{number[:6]}-{number[6:]}"]
    if iso3 == "BEL":
        return [f"{number[:4]}.{number[4:7]}.{number[7:]}", number[1:]]
    if iso3 == "FRA":
        return [f"{number[:3]} {number[3:6]} {number[6:]}"]
    return []


def registered_as_forms(raw: str | None, iso3: str | None = None) -> list[str]:
    """The spellings a register number is looked up under: as stored, as
    normalise_id reads it, and, for a country's nationwide number, as its
    register prints it. The (registered_as, country) index matches exact
    strings, so any other spelling is simply not found."""
    forms: list[str] = []
    candidates = [(raw or "").strip(), normalise_id(raw)]
    national = national_register_number(iso3, raw)
    if national is not None:
        candidates += [national, *_display_forms(iso3.upper(), national)]
    for form in candidates:
        if form and form not in forms:
            forms.append(form)
    return forms


def _fr_vat_key(siren: str) -> str:
    """The 2-digit key of a French VAT number (BOFiP: (12 + 3 × (SIREN
    mod 97)) mod 97)."""
    return f"{(12 + 3 * (int(siren) % 97)) % 97:02d}"


def vats_embedding_register(iso3: str | None, number: str | None) -> list[str]:
    """The VAT number(s) a national register number IS in its country
    (identifiers._VAT_REGISTER_PART): "LV" + 40003272411, "SE" + orgnr +
    "01", "FR" + key + SIREN. Empty where the VAT is issued separately."""
    national = national_register_number(iso3, number)
    if national is None:
        return []
    vats = []
    for prefix in vat_prefixes(iso3):
        if prefix not in _VAT_REGISTER_PART:
            continue
        if prefix == "SE":
            body = national + "01"
        elif prefix == "FR":
            body = _fr_vat_key(national) + national
        else:
            body = national
        canonical = canon_vat(prefix + body)
        if canonical is not None and register_number_in_vat(canonical) == (prefix, national):
            vats.append(canonical)
    return vats


def looks_like_ted_notice(raw: str | None) -> bool:
    """True when the value has the TED publication-notice shape (`1234-5-6-1`)."""
    return bool(raw and _TED_NOTICE_RE.match(raw.strip()))


# ── Fiscal-number lookups (GET /fiscal-id, data-backlog C3) ───────────

# VIES prefix per ISO-3 country: the EU-27, the EEA (NO/IS/LI), GB and
# CH. Greece files as EL on VIES while GLEIF-sourced values carry GR, so
# EL expands to both when a VAT form is built (_VAT_PREFIX_ALIASES).
# Only the EU prefixes have a pattern in _VAT_BY_COUNTRY: CH/NO/IS/LI
# get a prefix but canon_vat rejects the result, so a fiscal-id lookup
# for those countries runs on the registry number alone.
ISO3_TO_VAT_PREFIX: dict[str, str] = {
    "AUT": "AT", "BEL": "BE", "BGR": "BG", "CYP": "CY", "CZE": "CZ",
    "DEU": "DE", "DNK": "DK", "EST": "EE", "GRC": "EL", "ESP": "ES",
    "FIN": "FI", "FRA": "FR", "HRV": "HR", "HUN": "HU", "IRL": "IE",
    "ITA": "IT", "LTU": "LT", "LUX": "LU", "LVA": "LV", "MLT": "MT",
    "NLD": "NL", "POL": "PL", "PRT": "PT", "ROU": "RO", "SWE": "SE",
    "SVN": "SI", "SVK": "SK",
    "GBR": "GB", "CHE": "CH", "NOR": "NO", "ISL": "IS", "LIE": "LI",
}

_VAT_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {"EL": ("EL", "GR")}


def normalise_id(raw: str | None) -> str:
    """An identifier as it is compared: whitespace, dots, hyphens and
    slashes removed, upper-cased. Empty when nothing is left."""
    return _strip_punct(raw) if raw else ""


def known_vat_prefixes() -> tuple[str, ...]:
    """Every prefix canon_vat has a pattern for, EL and GR both."""
    return tuple(_VAT_BY_COUNTRY)


def vat_prefixes(iso3: str | None) -> tuple[str, ...]:
    """The VIES prefix(es) a country's VAT carries; empty when unknown."""
    primary = ISO3_TO_VAT_PREFIX.get((iso3 or "").upper())
    if primary is None:
        return ()
    return _VAT_PREFIX_ALIASES.get(primary, (primary,))


def split_vat(raw: str | None) -> tuple[str, str] | None:
    """(prefix, national part) of a well-formed VAT, else None. The
    national part is what registers and eForms `cbc:CompanyID` carry
    bare, so it is what registered_as / national_id are matched on."""
    canonical = canon_vat(raw)
    if canonical is None:
        return None
    return canonical[:2], canonical[2:]


def vat_forms(iso3: str, number: str) -> list[str]:
    """The canonical VAT strings a bare number takes in a country, VIES
    spelling first. Empty when no prefix makes a well-formed VAT of it."""
    forms = []
    for prefix in vat_prefixes(iso3):
        canonical = canon_vat(prefix + number)
        if canonical is not None and canonical not in forms:
            forms.append(canonical)
    return forms
