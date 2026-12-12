"""A TED procedure and a register's procedure, as the cover matcher reads them.

A TED ``:Contract`` is a procedure: one node per procedure, its value the
total awarded. BASE publishes one record per contract (a lot, usually), all
of one procedure sharing ``source_procedure_id``. The matcher compares a TED
procedure with a BASE procedure, so the BASE side is the group. France's
DECP is read the same way (its loader groups the lots, the register names no
procedure); "BASE" below stands for either register.

Both are built from plain dicts whose keys are the graph's property names
(the BASE ones are the loader's ``UpsertContract`` payload fields, which the
sink writes unchanged), so the offline dataset builder and the run-time read
produce the same objects.
"""

from __future__ import annotations

import datetime as dt
import html
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

from src.consolidator.ml.text import fold

_DIGITS = re.compile(r"\D")
# The lots a (folded) title names: "lot n 7", "lots 3 et 4", "lote 2".
_LOT = re.compile(r"\blot(?:e|es|s)?\s+(?:n\s+|no\s+)?0*(\d{1,3})\b")
_LOT_TAIL = re.compile(r"\blot(?:e|es|s)?\b.*$")
_YEAR = re.compile(r"\b(20[0-3]\d)\b")
# A reference number in a title: "5010033938", "CP 12/2023", "P.026/2024".
_REFERENCE = re.compile(r"\d+(?:[./-]\d+)*")
_TITLE_STOP = frozenset({
    "para", "com", "sem", "dos", "das", "nos", "nas", "pela", "pelo", "uma", "entre", "sobre",
    "contrato", "lote", "lotes", "servicos", "servico", "prestacao", "aquisicao", "fornecimento",
    "empreitada", "concurso", "publico", "procedimento", "acordo", "quadro", "ajuste", "direto",
    # French
    "pour", "avec", "sans", "des", "les", "aux", "sur", "dans", "par", "une", "leurs",
    "lot", "lots", "marche", "marches", "accord", "cadre", "travaux", "prestation", "prestations",
    "services", "service", "fourniture", "fournitures", "mise", "oeuvre",
})
_CALL_OFF_PT = "ao abrigo de acordo"
_CALL_OFF_FR = "subsequent"
_DIRECT_PT = ("ajuste direto", "consulta previa", "consulta prévia")


def supplier_number(vat: object = None, registered_as: object = None,
                    country: object = None) -> str | None:
    """A supplier's number as one comparable string: "PT" + the 9-digit NIF
    for a Portuguese one (from the VAT or, in Portugal, the register number),
    "FR" + the SIREN for a French one (from a SIREN, a SIRET, or the VAT that
    holds it), the VAT uppercased without spaces otherwise."""
    raw = re.sub(r"\s", "", str(vat or "")).upper()
    digits = _DIGITS.sub("", raw)
    if raw.startswith("PT") and len(digits) == 9:
        return "PT" + digits
    if raw.startswith("FR") and len(raw) == 13 and raw[4:].isdigit():
        return "FR" + raw[4:]
    reg = _DIGITS.sub("", str(registered_as or ""))
    if country in ("FRA", "FR"):
        number = next((n for n in (reg, digits) if len(n) in (9, 14)), None)
        if number:
            return "FR" + number[:9]
    if raw:
        return raw
    if len(reg) == 9 and country in (None, "PRT", "PT"):
        return "PT" + reg
    return None


def nif(raw: object) -> str | None:
    """A Portuguese buyer's NIF: nine digits."""
    digits = _DIGITS.sub("", str(raw or ""))
    return digits if len(digits) == 9 else None


def siren(raw: object) -> str | None:
    """A French buyer's SIREN, from a SIREN, a SIRET or a French VAT; also
    from a SIRET that lost its last digit (TED holds Paris as 2175000160001).
    Only one that passes the check digit: TED buyers also carry their
    platform's own numbers."""
    text = re.sub(r"[\s.\-/]", "", str(raw or "")).upper()
    if len(text) == 13 and text.startswith("FR"):
        text = text[4:]
    if not text.isdigit() or len(text) not in (9, 13, 14):
        return None
    digits = text[:9]
    total = 0
    for i, digit in enumerate(reversed(digits)):
        n = int(digit) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return digits if total % 10 == 0 and digits != "0" * 9 else None


def day(raw: object) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(raw)[:10]) if raw else None
    except ValueError:
        return None


def money(raw: object) -> float | None:
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


@dataclass(frozen=True)
class Party:
    name: str
    vat: str | None = None
    person: bool = False

    @cached_property
    def folded(self) -> str:
        return fold(html.unescape(self.name))

    @staticmethod
    def of(row: dict) -> "Party":
        """A winner or bidder row: graph ``Company`` fields, or the offline
        builder's (``name``, ``vat``, ``person``)."""
        person = bool(row.get("person")) or row.get("entity_kind") == "NATURAL_PERSON"
        name = row.get("name") or ""
        vat = supplier_number(row.get("vat"), row.get("registered_as"), row.get("country"))
        return Party(str(name), vat, person)


@dataclass(frozen=True)
class Title:
    text: str

    @cached_property
    def folded(self) -> str:
        return fold(html.unescape(self.text))

    @cached_property
    def words(self) -> frozenset[str]:
        return frozenset(w for w in self.folded.split()
                         if len(w) >= 3 and w not in _TITLE_STOP and not w.isdigit())

    @cached_property
    def char3(self) -> frozenset[str]:
        t = self.folded
        return frozenset(t[i:i + 3] for i in range(len(t) - 2))

    @cached_property
    def lots(self) -> frozenset[str]:
        """The lot numbers the title names."""
        return frozenset(_LOT.findall(self.folded))

    @cached_property
    def years(self) -> frozenset[str]:
        """The years the title names."""
        return frozenset(_YEAR.findall(self.folded))

    @cached_property
    def root(self) -> str:
        """The procurement's own title: what comes before "lot ...", when
        that says something."""
        root = _LOT_TAIL.sub("", self.folded).rstrip()
        return root if len(root) >= 12 else self.folded

    @cached_property
    def references(self) -> frozenset[str]:
        """Numbers of 3+ digits, with their separators ("12/2023"), minus
        bare years: a year is in half of all titles and ties nothing."""
        refs = set()
        for m in _REFERENCE.finditer(self.text or ""):
            ref = m.group(0)
            digits = _DIGITS.sub("", ref)
            year = ref.isdigit() and len(ref) == 4 and 1990 <= int(ref) <= 2035
            if len(digits) >= 3 and not year:
                refs.add(ref)
        return frozenset(refs)


@dataclass(frozen=True)
class BaseContract:  # pylint: disable=too-many-instance-attributes
    key: str
    value: float | None
    signed: dt.date | None
    published: dt.date | None
    decided: dt.date | None
    title: Title
    cpv: str | None
    nuts: str | None
    procedure: str | None
    raw_procedure: str | None
    contract_type: str | None
    tenders: int | None
    framework: bool
    base_price: float | None
    effective: float | None
    winners: tuple[Party, ...]
    bidders: tuple[Party, ...]

    @property
    def date(self) -> dt.date | None:
        """When it happened: signed, else published on the portal."""
        return self.signed or self.published

    @property
    def direct(self) -> bool:
        """Awarded without a call for competition."""
        raw = (self.raw_procedure or "").lower()
        return self.procedure == "neg-wo-call" or any(d in raw for d in _DIRECT_PT)

    @property
    def call_off(self) -> bool:
        """An order under a framework agreement: BASE says it in the
        procedure, DECP in the contract's nature ("marché subséquent")."""
        return ((self.raw_procedure or "").lower().startswith(_CALL_OFF_PT)
                or _CALL_OFF_FR in fold(self.contract_type or ""))

    @staticmethod
    def of(row: dict) -> "BaseContract":
        parties = row.get("parties") or []
        winners = row.get("winners")
        bidders = row.get("bidders")
        if winners is None:
            winners = [p for p in parties if p.get("role") == "winner"]
            bidders = [p for p in parties if p.get("role") != "winner"]
        return BaseContract(
            key=str(row["contract_key"]), value=money(row.get("value_eur")),
            signed=day(row.get("signed_date")), published=day(row.get("publication_date")),
            decided=day(row.get("decision_date")), title=Title(row.get("title") or ""),
            cpv=(row.get("cpv") or None), nuts=(row.get("nuts") or None),
            procedure=row.get("procedure_type"), raw_procedure=row.get("procedure_type_raw"),
            contract_type=row.get("contract_type"), tenders=row.get("tenders_received"),
            framework=bool(row.get("is_framework")),
            base_price=money(row.get("base_price_eur")),
            effective=money(row.get("effective_price_eur")),
            winners=tuple(Party.of(w) for w in winners),
            bidders=tuple(Party.of(b) for b in bidders or []))


@dataclass
class BaseProcedure:
    """The BASE contracts of one procedure (one buyer)."""

    proc_id: str
    buyer_nif: str
    contracts: list[BaseContract] = field(default_factory=list)

    @cached_property
    def value(self) -> float | None:
        values = [c.value for c in self.contracts if c.value]
        return sum(values) if values else None

    @cached_property
    def base_price(self) -> float | None:
        """The procedure's base price: every lot restates it, so the largest."""
        prices = [c.base_price for c in self.contracts if c.base_price]
        return max(prices) if prices else None

    @cached_property
    def effective(self) -> float | None:
        values = [c.effective for c in self.contracts if c.effective]
        return sum(values) if values else None

    @cached_property
    def dates(self) -> list[dt.date]:
        return sorted(d for d in (c.date for c in self.contracts) if d)

    @cached_property
    def titles(self) -> tuple[Title, ...]:
        seen: dict[str, Title] = {}
        for c in self.contracts:
            seen.setdefault(c.title.folded, c.title)
        return tuple(seen.values())

    @cached_property
    def winners(self) -> tuple[Party, ...]:
        return _distinct(p for c in self.contracts for p in c.winners)

    @cached_property
    def bidders(self) -> tuple[Party, ...]:
        return _distinct(p for c in self.contracts for p in c.bidders)

    @cached_property
    def procedure(self) -> str | None:
        return next((c.procedure for c in self.contracts if c.procedure), None)

    @cached_property
    def raw_procedure(self) -> str:
        return next((c.raw_procedure for c in self.contracts if c.raw_procedure), "") or ""

    @cached_property
    def tenders(self) -> int | None:
        counts = [c.tenders for c in self.contracts if c.tenders]
        return max(counts) if counts else None


@dataclass
class TedProcedure:  # pylint: disable=too-many-instance-attributes
    key: str
    buyer_nifs: frozenset[str]
    buyer_name: str
    date: dt.date | None           # the first award notice (else the first notice)
    last_date: dt.date | None      # the latest notice
    value: float | None
    estimated: float | None
    payable: float | None
    cpv: str | None
    nuts: str | None
    procedure: str | None
    tenders: int | None
    framework: bool | None
    titles: tuple[Title, ...]
    winners: tuple[Party, ...]
    modification_only: bool

    @staticmethod
    def of(row: dict, number: Callable[[object], str | None] = nif) -> "TedProcedure":
        """``number`` reads the buyer's number in its country (nif, siren)."""
        raw_nifs = [row.get("buyer_nif"), *(row.get("same_as_nifs") or [])]
        nifs = {number(n) for n in raw_nifs} - {None}
        kinds = row.get("history_kinds") or []
        first, last = _notice_dates(row)
        return TedProcedure(
            key=str(row["key"]), buyer_nifs=frozenset(nifs),
            buyer_name=str(row.get("buyer") or ""), date=first, last_date=last,
            value=money(row.get("value")), estimated=money(row.get("estimated")),
            payable=money(row.get("payable")), cpv=row.get("cpv") or None,
            nuts=row.get("nuts") or None,
            procedure=row.get("procedure"), tenders=row.get("tenders"),
            framework=row.get("framework"), titles=_ted_titles(row),
            winners=_distinct(Party.of(w) for w in row.get("winners") or []),
            modification_only=bool(kinds) and "award" not in kinds)


def _notice_dates(row: dict) -> tuple[dt.date | None, dt.date | None]:
    """(the first award notice, else the first notice; the latest notice)."""
    kinds = row.get("history_kinds") or []
    dates = [day(d) for d in row.get("history_dates") or []]
    known = [d for d in dates if d]
    if not known:
        return day(row.get("date")), day(row.get("date"))
    awards = [d for d, k in zip(dates, kinds) if d and k == "award"]
    return min(awards or known), max(known)


def _ted_titles(row: dict) -> tuple[Title, ...]:
    """The contract's title and every notice's, once each (by folded text)."""
    seen: dict[str, Title] = {}
    for text in [row.get("title"), *(n.get("title") for n in row.get("notices") or [])]:
        if text:
            seen.setdefault(fold(text), Title(text))
    return tuple(seen.values())


def _distinct(parties) -> tuple[Party, ...]:
    seen: dict[tuple, Party] = {}
    for p in parties:
        seen.setdefault((p.vat or "", p.folded), p)
    return tuple(seen.values())
