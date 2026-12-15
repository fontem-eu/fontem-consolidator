"""Are two company records far apart?

A supplier that gives no number in its tender notices is a record of its
name, and a rule that links it to a registered company by the name alone
cannot tell the firm from a namesake. Where they are is the evidence the
notices hold: since 2026-12-15 a record carries every place TED's notices
give it (notice_postal_codes, notice_cities: fontem-api
load_ted_company_profiles), and a register states its seat (postal_code,
city).

Two records are far apart when they have no town in common and no postcode
area: the first two digits of a postcode, read only where the digits are
the country's count (a 5-digit German or French code, a 4-digit Belgian
one). Places are compared as sets, because a firm's branches give their own
addresses: Trescal is in Rungis by its register and in Toulouse by its
notices. Measured on 110,638 firms of 2022-2026 TED notices that gave their
number (prod, 2026-12-15): one notice of a firm is far from all its other
notices for 1.1% of firms (Germany 3.2%: branches), and one notice of a
firm is far from all notices of a namesake with another number in 58% of
3,782 pairs (France, Belgium, Czechia, Finland, Latvia, Portugal, Sweden).

Unknown is not far: a record with no place, or no place in a form this
reads (Irish, Maltese and British postcodes, Luxembourg's), is never far.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Mapping

#: The digits in a country's postcodes (alpha-3). Portugal's 1234-567 is
#: seven; Poland's 12-345 five. A code with another count is not read.
DIGITS: dict[str, int] = {
    **dict.fromkeys(("DEU", "FRA", "ITA", "ESP", "FIN", "EST", "HRV", "GRC", "SWE", "CZE",
                     "SVK", "LTU", "POL", "TUR", "SRB", "MNE", "BIH", "UKR"), 5),
    **dict.fromkeys(("AUT", "BEL", "BGR", "DNK", "HUN", "LVA", "SVN", "CYP", "NOR", "CHE",
                     "LIE", "NLD", "MKD", "ALB"), 4),
    "ROU": 6, "PRT": 7, "ISL": 3,
}
#: alpha-2 of the countries above, for hq_country (GLEIF states it so).
_ALPHA2 = {
    "DEU": "DE", "FRA": "FR", "ITA": "IT", "ESP": "ES", "FIN": "FI", "EST": "EE", "HRV": "HR",
    "GRC": "GR", "SWE": "SE", "CZE": "CZ", "SVK": "SK", "LTU": "LT", "POL": "PL", "TUR": "TR",
    "SRB": "RS", "MNE": "ME", "BIH": "BA", "UKR": "UA", "AUT": "AT", "BEL": "BE", "BGR": "BG",
    "DNK": "DK", "HUN": "HU", "LVA": "LV", "SVN": "SI", "CYP": "CY", "NOR": "NO", "CHE": "CH",
    "LIE": "LI", "NLD": "NL", "MKD": "MK", "ALB": "AL", "ROU": "RO", "PRT": "PT", "ISL": "IS",
}
_PREFIX = re.compile(r"^[A-Z]{1,2}\s*-\s*(?=\d)")
#: What notices add to a town's name: CEDEX, a city's district.
_NOT_A_TOWN = re.compile(r"\b(?:cedex|cdx|(?:er|e|eme|ieme)?\s*arrondissement)\b")
_SAINT = re.compile(r"\bst(e?)\b")
#: Areas one city spills over: Paris and its départements (prod, 2026-12-15:
#: 'Atexo Conseil' in Paris 75 and Puteaux 92 read as far apart).
_ONE_AREA = {"FRA": {"75": "IDF", "77": "IDF", "78": "IDF", "91": "IDF", "92": "IDF", "93": "IDF",
                     "94": "IDF", "95": "IDF"}}


def area(country: str | None, code: str | None) -> str | None:
    """The postcode's area, or None when it is not a postcode of the country."""
    want = DIGITS.get(country or "")
    if not want or not code:
        return None
    digits = re.sub(r"\D", "", _PREFIX.sub("", str(code).upper().strip()))
    if len(digits) != want or not digits.strip("0"):
        return None
    return _ONE_AREA.get(country or "", {}).get(digits[:2], digits[:2])


def town(name: str | None) -> str | None:
    """A town's name as compared: case, accents, digits, spaces and hyphens,
    CEDEX and a district number aside, "St" as "Saint". "La Celle-St-Cloud"
    and "la cellesaintcloud" are one town, so are "Paris" and "Paris 3e
    Arrondissement"."""
    folded = unicodedata.normalize("NFKD", (name or "").casefold())
    letters = "".join(c if c.isalpha() else " " for c in folded if not unicodedata.combining(c))
    words = _SAINT.sub(r"saint\1", _NOT_A_TOWN.sub(" ", letters))
    return "".join(words.split()) or None


@dataclass(frozen=True)
class Places:
    """A record's postcode areas and towns."""

    areas: frozenset[str] = frozenset()
    towns: frozenset[str] = frozenset()

    def __or__(self, other: "Places") -> "Places":
        return Places(self.areas | other.areas, self.towns | other.towns)


def _seat(props: Mapping, country: str) -> tuple[list, list]:
    """The register's seat: its legal address, and its headquarters when in the country."""
    codes, towns = [props.get("postal_code")], [props.get("city")]
    if props.get("hq_country") in (None, "", country, _ALPHA2.get(country)):
        codes.append(props.get("hq_postal_code"))
        towns.append(props.get("hq_city"))
    return codes, towns


def of(props: Mapping, country: str | None = None) -> Places:
    """Where a record is, in ``country`` (its own by default): its seat and
    every place its notices give it."""
    country = country or props.get("country") or ""
    if props.get("country") not in (None, "", country):
        return Places()
    codes, towns = _seat(props, country)
    codes += list(props.get("notice_postal_codes") or ())
    towns += list(props.get("notice_cities") or ())
    return Places(frozenset(filter(None, (area(country, c) for c in codes))),
                  frozenset(filter(None, map(town, towns))))


def of_all(members: Iterable[Mapping], country: str | None) -> Places:
    """Where any of these records is, in ``country``."""
    out = Places()
    for props in members:
        out = out | of(props, country)
    return out


def far_apart(a: Places, b: Places) -> bool:
    """No town in common, and postcode areas on both sides with none in common."""
    if a.towns & b.towns:
        return False
    return bool(a.areas and b.areas and not a.areas & b.areas)
