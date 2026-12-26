"""Which company in the graph a shareholder record is: the pair's features.

A record is a company an owners' table of a listed company's annual report
names (fontem-api ``src/infofin/holders.py``): its names as printed, the issuer
it holds, its stakes by date and the groups the table counts it in. Its
candidates are the companies and funds around the issuer (those the graph says
own it, sit on its board or are its parent, and those around them) and those
found by its name (``holders.graph``).

The features describe the pair (the names, legal forms against the country,
the tie to the issuer, dates, what the candidate is) and its competition (how
many candidates of the pool carry a name as alike, and where this one ranks):
"SOFINA" with one candidate of that name is not "SOFINA" with three. Missing
on either side is NaN.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

NAN = float("nan")

FEATURES = (
    # names
    "n_set", "n_sort", "n_partial", "n_exact", "n_acronym", "n_jaccard", "n_cover_holder",
    "n_cover_candidate", "n_first_word", "n_words", "n_alias", "n_extra_holder",
    "n_extra_candidate",
    # competition
    "c_alike", "c_rank", "c_gap", "c_pool",
    # tie to the issuer
    "t_hop1", "t_hop2", "t_owns", "t_director", "t_parent", "t_twin", "t_text",
    # the candidate
    "k_fund", "k_lei", "k_register", "k_country", "k_france", "k_active", "k_owns_out",
    "k_owns_in", "k_twins", "k_minted",
    # forms, countries, dates
    "f_french", "f_foreign", "f_clash", "f_form_clash", "f_funds", "f_generic", "d_created",
    # the record
    "r_pct", "r_stakes", "r_group", "r_family",
)

_FORMS = re.compile(
    r"\b(?:sa|sas|sasu|sarl|sca|scs|se|sci|sc|snc|eurl|nv|bv|ag|gmbh|kg|ltd|limited|llc|llp|lp|"
    r"inc|corp|corporation|plc|spa|srl|ab|asa|oy|oyj|societe anonyme|co)\b")
_FRENCH = re.compile(r"\b(?:sas|sasu|sarl|sca|scs|sci|snc|eurl|selarl|societe civile|fcpr|fcpi|"
                     r"fcpe|fpci|societe par actions simplifiee)\b")
_FOREIGN = re.compile(r"\b(?:gmbh|ltd|limited|llc|llp|lp|inc|corp|corporation|plc|bv|nv|ag|spa|"
                      r"srl|ab|asa|oy|oyj|kg|kgaa|pte|pty)\b")
_FAMILY = re.compile(r"\bfamil|\bconcert\b")
#: Legal forms by family: a name with one of a family is not one with another ("Marathon Asset
#: Management LLP" is not "... L.P."). French companies change among sa, sas and se, keeping
#: their number: one family.
_FORM_FAMILIES = {
    **dict.fromkeys(("sa", "sas", "sasu", "se", "sca"), "fr_company"),
    **dict.fromkeys(("sarl", "eurl"), "sarl"), **dict.fromkeys(("ltd", "limited", "plc"), "ltd"),
    "llp": "llp", "lp": "lp", "llc": "llc", **dict.fromkeys(("inc", "corp", "corporation"), "inc"),
    "gmbh": "gmbh", "ag": "ag", "bv": "bv", "nv": "nv", "spa": "spa", "srl": "srl",
    "sci": "sci", "snc": "snc", "scs": "scs"}
#: A holder named as funds: "Fonds X", "FCPR Y", "funds managed by Z".
_FUNDS = re.compile(r"^(?:funds?|fip)\b|\b(?:fonds|fcp\w*|fpci|sicav)\b|\bgere?e?s? par\b|"
                    r"\bmanaged by\b")
#: Words two names may differ by without naming two companies.
_SMALL = frozenset("de du des la le les l d et and of the".split())
#: Words that alone name no one company.
_GENERIC = frozenset("""company companies compagnie societe societes holding holdings groupe group
    fonds fund funds investissement investissements investment investments invest participations
    participation capital financiere finance finances partners management gestion asset assets
    international france europe global industrie industries services immobiliere developpement
    associes associates actionnaires shareholders autres others divers public de du des la le les
    l d et and of the""".split())


def plain(text: str | None) -> str:
    """Small letters, no accents, no punctuation, single spaces; dots between letters dropped."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", text.replace(".", "")).split())


#: What a name says in brackets.
BRACKETS = re.compile(r"\([^)]*\)")


def core(name: str | None) -> str:
    """A name without its brackets and legal forms."""
    return " ".join(_FORMS.sub(" ", plain(BRACKETS.sub(" ", name or ""))).split())


def initials(name: str | None) -> str:
    """The first letters of a name's words of three letters or more, small words aside
    ("Caisse Nationale des Caisses d'Epargne" is "cnce")."""
    return "".join(w[0] for w in core(name).split() if len(w) > 2 and w not in _SMALL)


@dataclass(frozen=True)
class Candidate:  # pylint: disable=too-many-instance-attributes
    """A company or fund of a record's pool, as the graph holds it."""

    gmr_id: str
    name: str | None
    aliases: tuple[str, ...] = ()
    fund: bool = False
    country: str | None = None
    lei: str | None = None
    register: str | None = None
    created: str | None = None
    active: bool | None = None
    owns_out: int = 0
    owns_in: int = 0
    twins: int = 0
    hop: int | None = None
    rels: tuple[str, ...] = ()
    text: float | None = None

    def names(self) -> list[str]:
        """Its name and up to ten aliases."""
        return [n for n in (self.name, *self.aliases[:10]) if n]


@dataclass(frozen=True)
class Record:
    """A shareholder record: its names (the latest last), issuer, stakes and groups."""

    gmr_id: str
    issuer: str
    names: tuple[str, ...]
    stakes: tuple[dict, ...] = ()
    groups: tuple[str, ...] = ()
    issuer_name: str | None = None
    candidates: tuple[Candidate, ...] = field(default=())


@dataclass(frozen=True)
class _Names:  # pylint: disable=too-many-instance-attributes
    """How alike two lists of names are, at best."""

    set: float = 0.0
    sort: float = 0.0
    partial: float = 0.0
    exact: bool = False
    acronym: bool = False
    jaccard: float = 0.0
    cover_holder: float = 0.0
    cover_candidate: float = 0.0
    first_word: bool = False
    alias: bool = False
    extra_holder: int = 0
    extra_candidate: int = 0


def _pair(a_name: str, b_name: str, alias: bool) -> _Names | None:
    """How alike two names are; None if either is empty once its forms are aside."""
    a, b = core(a_name), core(b_name)
    if not a or not b:
        return None
    wa, wb = set(a.split()), set(b.split())
    joined_a, joined_b = a.replace(" ", ""), b.replace(" ", "")
    exact = joined_a == joined_b
    acronym = (joined_a == initials(b_name) and len(a) >= 2) or \
        (joined_b == initials(a_name) and len(b) >= 2)
    return _Names(
        fuzz.token_set_ratio(a, b) / 100, fuzz.token_sort_ratio(a, b) / 100,
        fuzz.partial_ratio(a, b) / 100, exact, acronym, len(wa & wb) / len(wa | wb),
        len(wa & wb) / len(wa), len(wa & wb) / len(wb), a.split()[0] == b.split()[0],
        alias and (exact or acronym),
        0 if exact else sum(w not in joined_b for w in wa - wb - _SMALL),
        0 if exact else sum(w not in joined_a for w in wb - wa - _SMALL))


def _rank(n: _Names) -> tuple:
    return n.exact, n.acronym, n.set, n.sort


def _compare(ours: list[str], theirs: list[str]) -> _Names:
    """The most alike pair of a holder's names and a candidate's (its name, then aliases)."""
    best = _Names()
    for a_name in ours:
        for i, b_name in enumerate(theirs):
            found = _pair(a_name, b_name, i > 0)
            if found is not None and _rank(found) > _rank(best):
                best = found
    return best


def forms(name: str | None, french: bool = True) -> set[str]:
    """The families of the legal forms a name carries; ``french`` False: of a company of
    another country, whose SA and SE are not one family ("Allianz SE" is no "Allianz SA")."""
    found = [w for w in plain(BRACKETS.sub(" ", name or "")).split() if w in _FORM_FAMILIES]
    return {_FORM_FAMILIES[w] if french else w for w in found}


def generic(names: list[str]) -> bool:
    """Whether no name of a record has a word of its own ("Company", "Holding SA")."""
    return all(not set(core(n).split()) - _GENERIC for n in names)


#: Words of the trade a holder's name may add to its company's ("Groupe Rallye" is Rallye SA);
#: a place or any other word names another company ("Allianz France SA" is not Allianz SE).
_TRADE = frozenset("""company companies compagnie societe societes groupe group fonds fund funds
    investissement investissements investment investments invest participations participation
    capital financiere finance finances partners management gestion asset assets services associes
    associates scr""".split()) | _SMALL
#: ... and "holding": the holder's name may say it of its company, but a candidate that
#: says it and the holder not may be the holder's parent ("CRH Europe Holding BV").
_HOLDING = frozenset({"holding", "holdings"})


def more_specific(names: list[str], c: Candidate) -> set[str]:
    """The words of the holder's names, trade words and "holding" aside, that none of the
    candidate's names has, not even run together."""
    ours = set().union(*(set(core(n).split()) for n in names))
    theirs = set().union(*(set(core(n).split()) for n in c.names()))
    joined = "".join(core(n).replace(" ", "") for n in c.names())
    return {w for w in ours - theirs - _TRADE - _HOLDING if w not in joined}


def less_specific(names: list[str], c: Candidate) -> set[str]:
    """The words of the candidate's name, trade words aside, that none of the holder's names
    has: "Legendre Holding 19" for "Holding 19", "CRH Europe Holding BV" for "CRH EUROPE BV".
    Its aliases are not asked: a former name is not another company."""
    ours = set().union(*(set(core(n).split()) for n in names))
    joined = "".join(core(n).replace(" ", "") for n in names)
    return {w for w in set(core(c.name).split()) - ours - _TRADE if w not in joined}


#: A place in a holder's brackets says which of a group's companies holds:
#: "BlackRock (Royaume-Uni)", "Kingdom Hotels (Europe) LLC". None: a region.
_PLACES = {
    "etats unis": "USA", "usa": "USA", "us": "USA", "united states": "USA",
    "royaume uni": "GBR", "uk": "GBR", "united kingdom": "GBR", "suisse": "CHE",
    "switzerland": "CHE", "luxembourg": "LUX", "monaco": "MCO", "australie": "AUS",
    "australia": "AUS", "allemagne": "DEU", "germany": "DEU", "belgique": "BEL",
    "belgium": "BEL", "pays bas": "NLD", "netherlands": "NLD", "irlande": "IRL",
    "ireland": "IRL", "canada": "CAN", "japon": "JPN", "japan": "JPN", "france": "FRA",
    "maroc": "MAR", "espagne": "ESP", "spain": "ESP", "italie": "ITA", "italy": "ITA",
    "europe": None, "asie": None, "asia": None}
#: A fund's part in a master-feeder pair, in brackets: "(Master)".
_PART = frozenset({"master", "feeder"})


def bracketed(names: list[str]) -> list[str]:
    """What a holder's names say in brackets, folded."""
    return [plain(b) for n in names for b in re.findall(r"\(([^)]*)\)", n or "")]


def bracket_clash(names: list[str], c: Candidate) -> bool:
    """A place or a fund's part the holder's brackets give that the candidate does not
    bear: another country, or the word absent from its names."""
    theirs = " ".join(plain(n) for n in c.names())
    for said in bracketed(names):
        if said in _PART and said not in theirs.split():
            return True
        if said in _PLACES:
            country = _PLACES[said]
            if country and c.country:
                if c.country != country:
                    return True
            elif said not in theirs:
                return True
    return False


#: Countries whose companies never bear the form "SA" ("Allianz SA" is no German Allianz).
_NO_SA = frozenset({"DEU", "AUT", "GBR", "IRL", "USA", "NLD", "SWE", "DNK", "NOR", "FIN", "JPN",
                    "CAN", "AUS", "NZL", "SGP", "HKG", "IND", "ISR"})


def sa_abroad(names: list[str], c: Candidate) -> bool:
    """A holder named "SA" and a candidate of a country with no such form."""
    return c.country in _NO_SA and any(
        "sa" in plain(BRACKETS.sub(" ", n)).split() for n in names)


def form_clash(names: list[str], c: Candidate) -> bool:
    """A legal form of the holder's and one of the candidate's, never of one family."""
    french = c.country in (None, "FRA")
    ours = set().union(*(forms(n, french) for n in names))
    theirs = set().union(*(forms(n, french) for n in c.names()))
    return bool(ours and theirs and not ours & theirs)


def _year(value: str | None) -> float:
    if not value or not re.match(r"\d{4}", str(value)):
        return NAN
    return float(str(value)[:4])


def _flag(value: bool | None) -> float:
    return NAN if value is None else float(value)


def _minted(c: Candidate) -> bool:
    """A record another source minted from a name only (an AMF holder): no country, no number."""
    return not (c.country or c.lei or c.register)


@dataclass(frozen=True)
class _Holder:  # pylint: disable=too-many-instance-attributes
    """What a record says of itself, once: its names' words, forms, dates and size."""

    names: list[str]
    french: bool
    foreign: bool
    funds: bool
    bare: bool
    first: float
    pct: float
    words: float


def _holder(record: Record) -> _Holder:
    names = list(record.names)
    holder = plain(" ".join(names))
    return _Holder(
        names, bool(_FRENCH.search(holder)), bool(_FOREIGN.search(holder)),
        any(_FUNDS.search(plain(n)) for n in names), generic(names),
        min((_year(s.get("as_of")) for s in record.stakes), default=NAN),
        max((s.get("pct_capital") or s.get("pct_votes") or 0.0 for s in record.stakes),
            default=NAN),
        float(len(core(names[-1]).split())))


def _candidate(c: Candidate, h: _Holder) -> list[float]:
    """The tie, the candidate, forms, countries and dates, in FEATURES' order."""
    country = c.country or None
    clash = (h.french and country not in (None, "FRA")) or (h.foreign and country == "FRA") \
        or sa_abroad(h.names, c)
    return [
        float(c.hop == 1), float(c.hop == 2), float("owns" in c.rels),
        float("director" in c.rels), float("parent" in c.rels), float("twin" in c.rels),
        NAN if c.text is None else c.text,
        float(c.fund), float(bool(c.lei)), float(bool(c.register)), float(bool(country)),
        NAN if country is None else float(country == "FRA"), _flag(c.active),
        math.log1p(c.owns_out), math.log1p(c.owns_in), float(c.twins), float(_minted(c)),
        float(h.french), float(h.foreign), float(clash), float(form_clash(h.names, c)),
        float(h.funds), float(h.bare), h.first - _year(c.created),
    ]


def features(record: Record) -> dict[str, list[float]]:
    """{candidate gmr_id: its features, in FEATURES' order}."""
    h = _holder(record)
    compared = {c.gmr_id: _compare(h.names, c.names()) for c in record.candidates}
    likeness = {g: n.set + 0.5 * n.exact + 0.5 * n.acronym for g, n in compared.items()}
    ranked = sorted(likeness.values(), reverse=True)
    family = float(any(_FAMILY.search(plain(g)) for g in record.groups))
    out = {}
    for c in record.candidates:
        n, me = compared[c.gmr_id], likeness[c.gmr_id]
        others = [v for g, v in likeness.items() if g != c.gmr_id]
        out[c.gmr_id] = [
            n.set, n.sort, n.partial, float(n.exact), float(n.acronym), n.jaccard,
            n.cover_holder, n.cover_candidate, float(n.first_word), h.words, float(n.alias),
            float(n.extra_holder), float(n.extra_candidate),
            float(sum(v >= me - 0.02 for v in others)), float(ranked.index(me)),
            me - max(others, default=0.0), float(len(record.candidates)),
            *_candidate(c, h),
            h.pct, float(len(record.stakes)), float(bool(record.groups)), family,
        ]
    return out


#: Candidates a record is decided among: those a labelling case shows.
SHORTLIST = 6


def prescore(record: Record, c: Candidate) -> float:
    """A cheap order of a pool: the names' likeness, plus a tie to the issuer."""
    n = _compare(list(record.names), c.names())
    likeness = max(n.set, 0.95 if n.exact or n.acronym else 0.0)
    return likeness + {1: 0.15, 2: 0.05}.get(c.hop, 0.0)


def shortlist(record: Record, size: int = SHORTLIST) -> list[Candidate]:
    """The candidates a record is decided among (and a labelling case shows)."""
    return sorted(record.candidates, key=lambda c: (-prescore(record, c), c.gmr_id))[:size]
