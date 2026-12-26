"""Which company in the graph a registrant of the EU Transparency Register is: the pair's features.

A registrant (``graph.RECORDS``) states the name it registered under, its head office's
country, town and postcode, its website, its legal form as typed and its category. Its
candidates are the companies found by its name, by full text and through the Wikidata
item it is linked to (``graph.pool``).

The features describe the pair (the names; where each is; the website; Wikidata; what
the candidate is and what the registrant is) and its competition (how many candidates
of the pool carry a name as alike, and where this one ranks). Missing on either side is
NaN.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from rapidfuzz import fuzz

from src.consolidator import places
from src.consolidator.holders.features import BRACKETS, plain

NAN = float("nan")

FEATURES = (
    # names
    "n_exact", "n_set", "n_sort", "n_partial", "n_jaccard", "n_cover_registrant",
    "n_cover_candidate", "n_acronym", "n_alias", "n_extra_registrant", "n_extra_candidate",
    "n_first_word", "n_words", "n_generic", "n_registrant_acronym",
    # competition
    "c_alike", "c_rank", "c_gap", "c_pool", "c_exact",
    # places
    "p_country", "p_postcode", "p_town", "p_area", "p_far", "p_known",
    # website, Wikidata
    "w_site", "q_same", "q_exact", "q_other",
    # the candidate
    "k_lei", "k_register", "k_vat", "k_minted", "k_active", "k_twins", "k_contracts",
    "k_filings", "k_children", "k_parents", "k_association", "k_company_form",
    # the registrant
    "r_company", "r_association", "r_ngo", "r_academic", "r_public", "r_consultancy",
    "r_think_tank", "r_form_company", "r_form_association",
    # forms, dates
    "f_clash", "d_created",
)

#: Legal forms across the register's countries, as words once a name is plain().
_LONG_FORMS = re.compile(
    r"\b(?:aktiengesellschaft|gesellschaft mit beschrankter haftung|societe anonyme|"
    r"societe par actions simplifiee|sociedad anonima|sociedad limitada|societa per azioni|"
    r"societa a responsabilita limitata|besloten vennootschap|naamloze vennootschap|"
    r"limited liability company|public limited company|incorporated|company limited|"
    r"eingetragener verein|kommanditgesellschaft|osakeyhtio|aktiebolag|aksjeselskap|"
    r"anpartsselskab|aktieselskab)\b")
_FORMS = re.compile(
    r"\b(?:sa|sas|sasu|sarl|sca|se|sci|snc|eurl|nv|bv|bvba|cvba|vzw|asbl|aisbl|ivzw|scrl|srl|"
    r"spa|ag|gmbh|ggmbh|mbh|kg|kgaa|ohg|ev|e v|eg|ug|ltd|limited|llc|llp|lp|inc|corp|"
    r"corporation|plc|ab|publ|asa|as|oy|oyj|aps|a s|sl|slu|s l|s a|spzoo|sp z o o|z o o|kft|zrt|"
    r"nyrt|doo|d o o|sro|s r o|as|a s|ou|uab|sia|ad|ead|ood|sae|ike|epe|cic|cio|co)\b")
_FAMILIES = {
    **dict.fromkeys(("gmbh", "ggmbh", "mbh"), "gmbh"), "ag": "ag", "kg": "kg", "kgaa": "kg",
    **dict.fromkeys(("ev", "e v"), "ev"), **dict.fromkeys(("ltd", "limited", "plc"), "ltd"),
    "inc": "inc", **dict.fromkeys(("corp", "corporation"), "corp"), "llc": "llc", "llp": "llp",
    "lp": "lp", "bv": "bv", "nv": "nv", "spa": "spa", "srl": "srl",
    **dict.fromkeys(("asbl", "aisbl", "vzw", "ivzw"), "asbl"),
    **dict.fromkeys(("sa", "sas", "sasu", "se", "sca"), "fr_company"),
    **dict.fromkeys(("sarl", "eurl"), "sarl"), "oy": "oy", "oyj": "oyj",
    "as": "as", "asa": "asa", "ab": "ab", "aps": "aps", "sro": "sro", "s r o": "sro",
    "kft": "kft", "zrt": "zrt", "nyrt": "nyrt", "doo": "doo", "d o o": "doo",
    "spzoo": "spzoo", "sp z o o": "spzoo", "sl": "sl", "slu": "sl", "lda": "lda",
}
_SMALL = frozenset("de du des la le les l d et and of the der die das und fur von".split())
#: Words that alone name no one organisation.
_GENERIC = frozenset("""company companies group groupe holding holdings international europe
    european eu association associations federation union institute institut society council
    foundation stiftung fondation verband bundesverband national services management
    consulting partners global network""".split())
_ASSOCIATION = re.compile(
    r"\b(?:association|associazione|asociacion|associacao|vereniging|verein|verband|"
    r"bundesverband|federation|federacion|federazione|foundation|fondation|fundacion|"
    r"fondazione|stiftung|stichting|union|council|chamber|kammer|camera|institute|institut|"
    r"society|asbl|aisbl|vzw|ev|e v|ngo|network|alliance|confederation|syndicat|forum)\b")
_COMPANY_FORM = re.compile(
    r"\b(?:gmbh|ag|sa|sas|nv|bv|ltd|limited|plc|inc|corp|corporation|llc|spa|srl|ab|oy|oyj|"
    r"aps|as|kft|zrt|sro|se|kg|sl)\b")
_CATEGORIES = {
    "Companies & groups": "r_company",
    "Trade and business associations": "r_association",
    "Trade unions and professional associations": "r_association",
    "Non-governmental organisations, platforms and networks and similar": "r_ngo",
    "Academic institutions": "r_academic",
    "Other organisations, public or mixed entities": "r_public",
    "Associations and networks of public authorities": "r_public",
    "Entities, offices or networks established by third countries": "r_public",
    "Organisations representing churches and religious communities": "r_ngo",
    "Professional consultancies": "r_consultancy",
    "Law firms": "r_consultancy",
    "Think tanks and research institutions": "r_think_tank",
}


def core(name: str | None) -> str:
    """A name without its brackets and legal forms (spelt out too), plain."""
    text = _LONG_FORMS.sub(" ", plain(BRACKETS.sub(" ", name or "")))
    return " ".join(_FORMS.sub(" ", text).split())


def initials(name: str | None) -> str:
    """The first letters of a name's words of three letters or more, small words aside."""
    return "".join(w[0] for w in core(name).split() if len(w) > 2 and w not in _SMALL)


_ASSOCIATION_FORM = re.compile(
    r"\b(?:ev|e v|eingetragener verein|verein|association|associazione|asociacion|associacao|"
    r"vereniging|stichting|stiftung|foundation|fondation|fundacion|fondazione|asbl|aisbl|vzw|"
    r"ivzw|ngo|non profit|nonprofit|charity|gemeinnutzig\w*)\b")
#: Legal forms of companies, against which an association's is another family.
_COMPANY_FAMILIES = frozenset({"gmbh", "ag", "kg", "ltd", "inc", "corp", "llc", "bv", "nv",
                               "spa", "srl", "fr_company", "sarl", "oy", "oyj", "as", "asa",
                               "ab", "aps", "sro", "kft", "zrt", "nyrt", "doo", "spzoo", "sl",
                               "lda"})


def families(name: str | None) -> set[str]:
    """The families of the legal forms a name (or a typed form) carries: "association"
    for an association's or a foundation's ("e.V.", "Verein", "ASBL", "Stiftung")."""
    text = plain(BRACKETS.sub(" ", name or ""))
    found = {fam for form, fam in _FAMILIES.items() if re.search(rf"\b{form}\b", text)}
    if _ASSOCIATION_FORM.search(text):
        found = (found - {"ev", "asbl"}) | {"association"}
    return found


def form_clash(ours: set[str], theirs: set[str]) -> bool:
    """Two families of legal forms: none in common, or a KG on one side only ("GmbH &
    Co. KG" is not the GmbH), or an association against a company."""
    if not ours or not theirs:
        return False
    if ("kg" in ours) != ("kg" in theirs):
        return True
    if ("association" in ours) != ("association" in theirs) and \
            (ours | theirs) & _COMPANY_FAMILIES:
        return True
    return not ours & theirs


def domain(url: str | None) -> str | None:
    """A website's host without www.; None when there is none."""
    if not url:
        return None
    text = url.strip().lower()
    host = urlsplit(text if "//" in text else f"//{text}").hostname or ""
    host = host.removeprefix("www.")
    return host or None


@dataclass(frozen=True)
class Candidate:  # pylint: disable=too-many-instance-attributes
    """A company of a registrant's pool, as the graph holds it."""

    gmr_id: str
    name: str | None
    aliases: tuple[str, ...] = ()
    country: str | None = None
    props: dict = field(default_factory=dict, hash=False, compare=False)
    exact: bool = False
    text: float | None = None
    via_wiki: str | None = None

    def names(self) -> list[str]:
        """Its name and up to ten aliases."""
        return [n for n in (self.name, *self.aliases[:10]) if n]


@dataclass(frozen=True)
class Record:  # pylint: disable=too-many-instance-attributes
    """A registrant: what the register says of it, and its pool."""

    tr_id: str
    gmr_id: str
    names: tuple[str, ...]
    acronym: str | None = None
    country: str | None = None
    city: str | None = None
    postcode: str | None = None
    website: str | None = None
    form: str | None = None
    category: str | None = None
    registered: str | None = None
    wiki: tuple[str, ...] = ()
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class Names:  # pylint: disable=too-many-instance-attributes
    """How alike two lists of names are, at best."""

    set: float = 0.0
    sort: float = 0.0
    partial: float = 0.0
    exact: bool = False
    acronym: bool = False
    jaccard: float = 0.0
    cover_registrant: float = 0.0
    cover_candidate: float = 0.0
    first_word: bool = False
    alias: bool = False
    extra_registrant: int = 0
    extra_candidate: int = 0


def _pair(a_name: str, b_name: str, alias: bool) -> Names | None:
    a, b = core(a_name), core(b_name)
    if not a or not b:
        return None
    wa, wb = set(a.split()), set(b.split())
    joined_a, joined_b = a.replace(" ", ""), b.replace(" ", "")
    exact = joined_a == joined_b
    acronym = (joined_a == initials(b_name) and len(joined_a) >= 3) or \
        (joined_b == initials(a_name) and len(joined_b) >= 3)
    return Names(
        fuzz.token_set_ratio(a, b) / 100, fuzz.token_sort_ratio(a, b) / 100,
        fuzz.partial_ratio(a, b) / 100, exact, acronym, len(wa & wb) / len(wa | wb),
        len(wa & wb) / len(wa), len(wa & wb) / len(wb), a.split()[0] == b.split()[0],
        alias and (exact or acronym),
        0 if exact else sum(w not in joined_b for w in wa - wb - _SMALL),
        0 if exact else sum(w not in joined_a for w in wb - wa - _SMALL))


def _rank(n: Names) -> tuple:
    return n.exact, n.acronym, n.set, n.sort


def compare(ours: list[str], theirs: list[str]) -> Names:
    """The most alike pair of a registrant's names and a candidate's (name, then aliases)."""
    best = Names()
    for a_name in ours:
        for i, b_name in enumerate(theirs):
            found = _pair(a_name, b_name, i > 0)
            if found is not None and _rank(found) > _rank(best):
                best = found
    return best


def bracket_clash(names: list[str], c: Candidate) -> bool:
    """A word in the candidate's brackets that none of the registrant's names bears: a part
    of the organisation ("... (WBVR Wageningen Bioveterinary Research)", "... — KOF Swiss
    Economic Institute)")."""
    ours = {w for n in names for w in plain(n).split()}
    inside = re.findall(r"\(([^)]*)\)", c.name or "")
    return any(set(core(text).split()) - ours - _SMALL for text in inside)


def _flag(value: bool | None) -> float:
    return NAN if value is None else float(value)


def _log(value) -> float:
    return math.log1p(value) if isinstance(value, (int, float)) else NAN


def _year(value: str | None) -> float:
    try:
        return float(str(value)[:4])
    except ValueError:
        return NAN


def postcode(code: str | None) -> str:
    """A postcode as compared: letters and digits, a country prefix ("D-", "FR-") aside;
    empty when too short to tell places apart."""
    text = re.sub(r"^[A-Z]{1,2}\s*-\s*(?=\d)", "", str(code or "").upper().strip())
    text = re.sub(r"[^0-9A-Z]", "", text)
    return text if len(text) >= 4 else ""


def _codes(props: dict) -> set[str]:
    """The postcodes a candidate states (its seat, headquarters, notices)."""
    found = [props.get("postcode"), props.get("hq_postcode"),
             *(props.get("notice_postcodes") or ())]
    return {c for c in map(postcode, found) if c}


def _towns(props: dict) -> set[str]:
    found = [props.get("city"), props.get("hq_city"), *(props.get("notice_cities") or ())]
    return {t for t in map(places.town, found) if t}


def minted(props: dict) -> bool:
    """A record with no number: a name another source minted."""
    return not any(props.get(k) for k in ("lei", "vat", "register", "cik"))


@dataclass(frozen=True)
class _Registrant:  # pylint: disable=too-many-instance-attributes
    names: list[str]
    acronym: str
    place: places.Places
    town: str | None
    code: str
    site: str | None
    qids: dict[str, str]
    forms: set[str]


def _registrant(record: Record) -> _Registrant:
    props = {"country": record.country, "city": record.city, "postal_code": record.postcode}
    names = list(record.names)
    qids = {}
    for item in record.wiki:
        qid, _, method = item.partition("|")
        qids[qid] = method
    return _Registrant(names, core(record.acronym).replace(" ", ""), places.of(props),
                       places.town(record.city), postcode(record.postcode),
                       domain(record.website), qids,
                       families(record.form) | families(record.names[0]))


def _wiki(props: dict) -> dict[str, str]:
    out = {}
    for item in props.get("wiki") or ():
        qid, _, method = item.partition("|")
        out[qid] = method
    return out


def _names_part(c: Candidate, r: _Registrant, record: Record) -> list[float]:
    names = compare(r.names, c.names())
    own = core(record.names[0]).split()
    return [
        float(names.exact), names.set, names.sort, names.partial, names.jaccard,
        names.cover_registrant, names.cover_candidate, float(names.acronym), float(names.alias),
        float(names.extra_registrant), float(names.extra_candidate), float(names.first_word),
        float(len(own)), float(not set(own) - _GENERIC),
        float(len(r.acronym) >= 3 and any(core(n).replace(" ", "") == r.acronym
                                          for n in c.names())),
    ]


def _known(value: bool, *sides) -> float:
    """``value`` when every side is known, NaN otherwise."""
    return float(value) if all(sides) else NAN


def _places_part(c: Candidate, r: _Registrant, record: Record) -> list[float]:
    p = c.props
    there = places.of(p, record.country) if record.country else places.Places()
    codes, towns = _codes(p), _towns(p)
    return [
        _known(c.country == record.country, c.country, record.country),
        _known(r.code in codes, r.code, codes),
        _known(r.town in towns, r.town, towns),
        _known(bool(r.place.areas & there.areas), r.place.areas, there.areas),
        float(places.far_apart(r.place, there)), float(bool(there.areas or there.towns)),
    ]


def _wiki_part(c: Candidate, r: _Registrant) -> list[float]:
    sites = {domain(s) for s in c.props.get("websites") or ()} - {None}
    theirs = _wiki(c.props)
    shared = set(r.qids) & set(theirs)
    return [
        _known(r.site in sites, r.site, sites),
        float(bool(shared)),
        float(any(r.qids[q].startswith("exact") and theirs[q].startswith("exact")
                  for q in shared)),
        float(bool(r.qids and theirs and not shared)),
    ]


def _candidate_part(c: Candidate) -> list[float]:
    p = c.props
    plain_name = plain(c.name)
    return [
        float(bool(p.get("lei"))), float(bool(p.get("register"))), float(bool(p.get("vat"))),
        float(minted(p)), _flag(p.get("active")), _log(p.get("twins")), _log(p.get("contracts")),
        _log(p.get("filings")), _log(p.get("children")), _log(p.get("parents")),
        float(bool(_ASSOCIATION.search(plain_name))), float(bool(_COMPANY_FORM.search(plain_name))),
    ]


def _registrant_part(c: Candidate, r: _Registrant, record: Record) -> list[float]:
    category = _CATEGORIES.get(record.category or "")
    created, registered = _year(c.props.get("created")), _year(record.registered)
    return [
        *(float(category == k) for k in ("r_company", "r_association", "r_ngo", "r_academic",
                                         "r_public", "r_consultancy", "r_think_tank")),
        float(bool(_COMPANY_FORM.search(plain(record.form)))),
        float(bool(_ASSOCIATION.search(plain(record.form)))),
        float(form_clash(r.forms, families(c.name))),
        created - registered if not math.isnan(created) and not math.isnan(registered) else NAN,
    ]


def _candidate(c: Candidate, r: _Registrant, record: Record) -> list[float]:
    # competition (NaN here) is filled in by features()
    return [*_names_part(c, r, record), NAN, NAN, NAN, NAN, NAN,
            *_places_part(c, r, record), *_wiki_part(c, r), *_candidate_part(c),
            *_registrant_part(c, r, record)]


_C = FEATURES.index("c_alike")


def features(record: Record) -> dict[str, list[float]]:
    """{gmr_id: features} for each candidate of a registrant's pool."""
    r = _registrant(record)
    rows = {c.gmr_id: _candidate(c, r, record) for c in record.candidates}
    sets = {g: x[FEATURES.index("n_set")] for g, x in rows.items()}
    exact = sum(x[0] > 0.5 for x in rows.values())
    ranked = sorted(sets.values(), reverse=True)
    for g, x in rows.items():
        mine = sets[g]
        others = [v for h, v in sets.items() if h != g]
        x[_C] = float(sum(v >= mine for v in others))
        x[_C + 1] = float(ranked.index(mine))
        x[_C + 2] = mine - max(others) if others else 1.0
        x[_C + 3] = float(len(rows))
        x[_C + 4] = float(exact)
    return rows


SHORTLIST = 6


def prescore(record: Record, c: Candidate, x: list[float]) -> float:
    """How a candidate ranks for the shortlist a labeller sees and the model scores."""
    del record
    return (x[0] * 2 + x[FEATURES.index("n_set")] + x[FEATURES.index("n_sort")]
            + float(x[FEATURES.index("p_country")] > 0.5) * 0.3
            + float(x[FEATURES.index("p_town")] > 0.5) * 0.3
            + float(x[FEATURES.index("p_postcode")] > 0.5) * 0.3
            + float(x[FEATURES.index("q_same")] > 0.5) * 0.5
            + (0.2 if c.exact else 0.0))


def shortlist(record: Record, size: int = SHORTLIST) -> list[Candidate]:
    """The candidates worth a look, best first."""
    x = features(record)
    by_id = {c.gmr_id: c for c in record.candidates}
    order = sorted(x, key=lambda g: prescore(record, by_id[g], x[g]), reverse=True)
    return [by_id[g] for g in order[:size]]


def to_record(d: dict) -> Record:
    """A pool's dict (graph.records + graph.pool + graph.facts) as the features read it."""
    cands = []
    for gmr_id, c in d["cands"].items():
        cands.append(Candidate(
            gmr_id=gmr_id, name=c.get("name"),
            aliases=tuple(a for a in c.get("aliases") or [] if a), country=c.get("country"),
            props=c, exact=bool(c.get("exact")), text=c.get("ft"), via_wiki=c.get("via_wiki")))
    names = tuple(n for n in (d["name"], d.get("name_latin")) if n)
    return Record(tr_id=d["tr_id"], gmr_id=d["record"], names=names, acronym=d.get("acronym"),
                  country=d.get("country"), city=d.get("city"), postcode=d.get("postcode"),
                  website=d.get("website"), form=d.get("form"), category=d.get("category"),
                  registered=d.get("registered"), wiki=tuple(d.get("wiki") or ()),
                  candidates=tuple(cands))
