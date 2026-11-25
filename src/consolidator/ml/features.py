"""Pair features for the company-match model.

The training code (ml/) and the ml_company_match rule both call
pair_features(); nothing else computes a feature. A feature computed one way
offline and another way in production is how a model scores well in its
evaluation and badly in the graph, so there is one implementation.

Three groups:
- name: string similarities on the folded name and on its core (legal forms
  and stopwords removed), token overlap, the number guard the fuzzy rule uses;
- legal form: which legal forms each name states, and whether they disagree
  ("Galp Energia, SGPS, S.A." / "Galp Energia, S.A." are a holding and its
  operating company, and their cores are identical);
- context: who each company contracts with, where, in what sectors, when and
  at what prices. NaN when either side has no contracts: the model learns
  missing-context behaviour from rows that lack it, and the rule calibrates a
  separate threshold for those pairs.
"""

from __future__ import annotations

import math

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from src.consolidator.joint_bids import looks_like_consortium
from src.consolidator.ml.profile import Profile
from src.consolidator.ml.text import fold
from src.consolidator.rules.company.fuzzy import _numbers_agree

NAN = float("nan")

# Legal forms, as folded token sequences -> one canonical code. Matched only
# in the last four tokens or as the first token (UAB, SIA, ООО prefix the
# name), so "as" or "sa" inside a name is not mistaken for a legal form.
_FORMS: dict[tuple[str, ...], str] = {
    **{(t,): c for t, c in {
        "lda": "lda", "limitada": "lda", "ltda": "lda", "unipessoal": "unip",
        "sgps": "sgps", "sad": "sad", "crl": "crl", "ipss": "ipss", "eirl": "eirl", "ace": "ace",
        "sa": "sa", "sau": "sa", "sl": "sl", "slu": "sl", "srl": "srl", "spa": "spa",
        "sas": "sas", "sasu": "sas", "sarl": "sarl", "eurl": "eurl", "snc": "snc",
        "gmbh": "gmbh", "mbh": "gmbh", "ag": "ag", "aktiengesellschaft": "ag", "kg": "kg",
        "kgaa": "kgaa", "ug": "ug", "ev": "ev", "bv": "bv", "nv": "nv", "ltd": "ltd",
        "limited": "ltd", "plc": "plc", "llp": "llp", "llc": "llc", "inc": "inc", "ab": "ab",
        "oy": "oy", "oyj": "oy", "as": "as", "asa": "asa", "aps": "aps", "kft": "kft",
        "zrt": "zrt", "nyrt": "nyrt", "sro": "sro", "doo": "doo", "dd": "dd", "uab": "uab",
        "sia": "sia", "ou": "ou", "osauhing": "ou", "se": "se", "ehf": "ehf", "ute": "ute",
        "еоод": "eood", "оод": "ood", "еад": "ead", "ад": "ad", "тов": "tov", "ооо": "ooo",
        "ae": "ae", "αε": "ae", "επε": "epe", "ικε": "ike", "epe": "epe", "ike": "ike",
    }.items()},
    ("s", "a"): "sa", ("s", "l"): "sl", ("s", "r", "l"): "srl", ("s", "p", "a"): "spa",
    ("s", "a", "s"): "sas", ("s", "r", "o"): "sro", ("d", "o", "o"): "doo",
    ("sp", "z", "o", "o"): "spzoo", ("spz", "o", "o"): "spzoo", ("b", "v"): "bv",
    ("n", "v"): "nv", ("a", "s"): "as", ("e", "v"): "ev", ("c", "r", "l"): "crl",
    ("l", "da"): "lda", ("α", "ε"): "ae", ("ε", "π", "ε"): "epe", ("ι", "κ", "ε"): "ike",
    ("s", "l", "u"): "sl", ("s", "a", "u"): "sa", ("s", "a", "r", "l"): "sarl",
    ("s", "a", "s", "u"): "sas", ("sp", "k"): "spk", ("sp", "j"): "spj", ("e", "k"): "ek",
    ("ek",): "ek", ("ohg",): "ohg", ("gbr",): "gbr", ("ry",): "ry", ("vzw",): "vzw",
    ("asbl",): "asbl", ("bvba",): "bvba", ("sprl",): "sprl", ("cvba",): "cvba",
    # Long forms, as fuzzy.py's _LEGAL_SUFFIX lists them (folded).
    ("sociedade", "anonima"): "sa", ("sociedad", "anonima"): "sa", ("societe", "anonyme"): "sa",
    ("sociedade", "por", "quotas"): "lda", ("sociedad", "limitada"): "sl",
    ("sociedad", "de", "responsabilidad", "limitada"): "sl",
    ("sociedad", "responsabilidad", "limitada"): "sl",
    ("spolka", "akcyjna"): "sa", ("spolka", "komandytowa"): "spk", ("spolka", "jawna"): "spj",
    ("spolka", "z", "ograniczona", "odpowiedzialnoscia"): "spzoo",
    ("societa", "per", "azioni"): "spa", ("societa", "a", "responsabilita", "limitata"): "srl",
    ("societe", "a", "responsabilite", "limitee"): "sarl",
    ("societe", "par", "actions", "simplifiee"): "sas",
    ("besloten", "vennootschap"): "bv", ("naamloze", "vennootschap"): "nv",
    ("gesellschaft", "mit", "beschrankter", "haftung"): "gmbh",
    ("akciju", "sabiedriba"): "as", ("sabiedriba", "ar", "ierobezotu", "atbildibu"): "sia",
    ("uzdaroji", "akcine", "bendrove"): "uab", ("akcine", "bendrove"): "ab",
    ("viesoji", "istaiga"): "vsi", ("akciova", "spolecnost"): "as",
    ("spolecnost", "s", "rucenim", "omezenym"): "sro",
    ("spolocnost", "s", "rucenim", "obmedzenym"): "sro",
    ("korlatolt", "felelossegu", "tarsasag"): "kft",
    ("zartkoruen", "mukodo", "reszvenytarsasag"): "zrt",
    ("nyilvanosan", "mukodo", "reszvenytarsasag"): "nyrt",
    ("societate", "cu", "raspundere", "limitata"): "srl",
    ("drustvo", "s", "ogranicenom", "odgovornoscu"): "doo", ("akcionarsko", "drustvo"): "dd",
    ("товариство", "з", "обмеженою", "відповідальністю"): "tov",
    ("общество", "с", "ограниченной", "ответственностью"): "ooo",
    ("дружество", "с", "ограничена", "отговорност"): "ood",
    ("еднолично", "дружество", "с", "ограничена", "отговорност"): "eood",
}
_MAX_FORM_LEN = max(len(k) for k in _FORMS)
_STOP = frozenset({
    "de", "da", "do", "das", "dos", "e", "o", "a", "os", "as", "em", "para", "of", "the",
    "and", "und", "der", "die", "des", "du", "la", "le", "les", "el", "los", "di", "del",
    "della", "van", "von", "het", "en", "y", "i", "et", "for", "fur",
})

NAME_FEATURES = [
    "n_ratio", "n_partial", "n_tsort", "n_tset", "n_wratio", "n_jw", "c_ratio", "c_tset",
    "c_jw", "tok_jac", "tok_diff", "first_eq", "last_eq", "contains", "num_conflict",
    "core_len_min",
]
FORM_FEATURES = ["lf_conflict", "lf_diff", "lf_holding"]
CONTEXT_FEATURES = [
    "ctx_both", "cp_jac", "cp_cos", "cp_shared", "cp_adamic", "nuts_jac", "nuts_cos",
    "nuts_top_eq", "nuts2_jac", "cpv_cos", "cpv3_cos", "cpv_top_eq", "year_jac", "value_gap",
]
FEATURES = NAME_FEATURES + FORM_FEATURES + CONTEXT_FEATURES


def parse(name: str) -> tuple[str, list[str], frozenset[str]]:
    """(folded name, core tokens, legal forms) of a company name."""
    folded = fold(name)
    tokens = folded.split()
    forms: set[str] = set()
    legal = [False] * len(tokens)
    i = 0
    while i < len(tokens):
        for size in range(min(_MAX_FORM_LEN, len(tokens) - i), 0, -1):
            code = _FORMS.get(tuple(tokens[i:i + size]))
            # A form ends the name or prefixes it; anywhere else it is a word.
            if code and (i + size >= len(tokens) - 3 or i == 0) and len(tokens) > size:
                forms.add(code)
                for j in range(i, i + size):
                    legal[j] = True
                i += size - 1
                break
        i += 1
    core = [t for t, is_form in zip(tokens, legal) if not is_form and t not in _STOP]
    return folded, core, frozenset(forms)


def same_name(name_a: str, name_b: str) -> bool:
    """The case the model does not decide: two names that fold to one string."""
    return fold(name_a) == fold(name_b)


def token_set(name_a: str, name_b: str) -> float:
    """The model's domain gate: it was trained and calibrated on pairs at >= 80."""
    return fuzz.token_set_ratio(fold(name_a), fold(name_b))


def _jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return NAN
    return len(sa & sb) / len(sa | sb)


def _cosine(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return NAN
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b)


def _top(counts: dict[str, int]) -> str | None:
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else None


def _top_eq(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return NAN
    return float(_top(a) == _top(b))


def _rollup(counts: dict[str, int], width: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, n in counts.items():
        out[key[:width]] = out.get(key[:width], 0) + n
    return out


def _name_features(name_a: str, name_b: str) -> list[float]:
    na, ta, fa = parse(name_a)
    nb, tb, fb = parse(name_b)
    ca, cb = " ".join(ta), " ".join(tb)
    sa, sb = set(ta), set(tb)
    return [
        fuzz.ratio(na, nb), fuzz.partial_ratio(na, nb), fuzz.token_sort_ratio(na, nb),
        fuzz.token_set_ratio(na, nb), fuzz.WRatio(na, nb), JaroWinkler.similarity(na, nb) * 100,
        fuzz.ratio(ca, cb), fuzz.token_set_ratio(ca, cb), JaroWinkler.similarity(ca, cb) * 100,
        len(sa & sb) / (len(sa | sb) or 1), float(len(sa ^ sb)),
        float(bool(ta and tb) and ta[0] == tb[0]), float(bool(ta and tb) and ta[-1] == tb[-1]),
        float(bool(ca and cb) and (ca in cb or cb in ca)),
        float(not _numbers_agree(name_a, name_b)), float(min(len(ca), len(cb))),
        float(bool(fa and fb) and fa != fb), float(len(fa ^ fb)),
        float(("sgps" in fa) != ("sgps" in fb) or ("sad" in fa) != ("sad" in fb)),
    ]


def _context_features(a: Profile, b: Profile) -> list[float]:
    if not (a.has_context and b.has_context):
        return [0.0] + [NAN] * (len(CONTEXT_FEATURES) - 1)
    shared = a.buyers.keys() & b.buyers.keys()
    # Adamic-Adar: a buyer both share counts for more the fewer contracts it
    # signs overall -- sharing a ministry says little, sharing a parish a lot.
    degree = {**b.buyer_contracts, **a.buyer_contracts}
    adamic = (sum(1 / math.log(1 + max(degree.get(k, 1), 1)) for k in shared)
              if a.buyers and b.buyers else NAN)
    cpv_a, cpv_b = _rollup(a.cpv, 2), _rollup(b.cpv, 2)
    gap = (abs(a.value_median - b.value_median)
           if a.value_median is not None and b.value_median is not None else NAN)
    return [
        1.0,
        _jaccard(a.buyers, b.buyers), _cosine(a.buyers, b.buyers),
        float(len(shared)) if a.buyers and b.buyers else NAN, adamic,
        _jaccard(a.nuts, b.nuts), _cosine(a.nuts, b.nuts), _top_eq(a.nuts, b.nuts),
        _jaccard(_rollup(a.nuts, 4), _rollup(b.nuts, 4)),
        _cosine(cpv_a, cpv_b), _cosine(_rollup(a.cpv, 3), _rollup(b.cpv, 3)), _top_eq(cpv_a, cpv_b),
        _jaccard(a.years, b.years), gap,
    ]


def pair_features(a: Profile, b: Profile) -> list[float]:
    """The model's input for one pair, in FEATURES order."""
    return _name_features(a.name, b.name) + _context_features(a, b)


# ── Cluster-aware features (model v2) ─────────────────────────────────────────
# A pooled Profile (ml/cluster.py) carries every spelling of its SAME_AS
# cluster. The name features are computed on the closest pair of spellings --
# the one a reviewer would compare -- and four features say how much pooling
# there is, so the model can weigh a 30-member cluster's contracts differently
# from a lone node's.
CLUSTER_FEATURES = ["members_min", "members_max", "names_min", "names_max"]
FEATURES_V2 = NAME_FEATURES + FORM_FEATURES + CONTEXT_FEATURES + CLUSTER_FEATURES
# More spellings than this add nothing but cost: keep the node's own first.
MAX_SPELLINGS = 8


def best_names(a: Profile, b: Profile) -> tuple[str, str]:
    """The closest pair of spellings across two companies: highest token-set
    ratio, then highest plain ratio."""
    pairs = ((x, y) for x in a.spellings[:MAX_SPELLINGS] for y in b.spellings[:MAX_SPELLINGS])
    return max(pairs, key=lambda p: (fuzz.token_set_ratio(fold(p[0]), fold(p[1])),
                                     fuzz.ratio(fold(p[0]), fold(p[1]))))


def compared_names(a: Profile, b: Profile, closest: bool) -> tuple[str, str]:
    """The two spellings a pair is judged on: the closest across both
    clusters, or each node's own."""
    return best_names(a, b) if closest else (a.name, b.name)


def in_domain_v2(a: Profile, b: Profile, min_token_set: float, closest: bool = True) -> bool:
    """v2's domain on the compared spellings: similar (token-set >= the bar the
    negatives were drawn at) but not the same name (the same-name case)."""
    x, y = compared_names(a, b, closest)
    return not same_name(x, y) and token_set(x, y) >= min_token_set


def pair_features_v2(a: Profile, b: Profile, closest: bool = True) -> list[float]:
    """The v2 model's input for one pair of (possibly pooled) companies."""
    x, y = compared_names(a, b, closest)
    sizes = sorted((a.members, b.members))
    names = sorted((len(a.spellings), len(b.spellings)))
    return (_name_features(x, y) + _context_features(a, b)
            + [math.log1p(sizes[0]), math.log1p(sizes[1]),
               math.log1p(names[0]), math.log1p(names[1])])


# ── Both comparisons (study, model v3 candidate) ──────────────────────────────
# The node's own spelling AND the closest spelling across both clusters, side
# by side: the model learns how far to trust a close match to SOME spelling of
# a cluster, rather than being made to trust it (closest only) or never see it
# (own only).
CLOSEST_FEATURES = ["best_" + f for f in NAME_FEATURES + FORM_FEATURES]
FEATURES_V3 = FEATURES_V2 + CLOSEST_FEATURES


def pair_features_v3(a: Profile, b: Profile) -> list[float]:
    """v2's features on each node's own spelling, plus the name and legal-form
    features of the closest pair of spellings across both clusters."""
    x, y = best_names(a, b)
    return pair_features_v2(a, b, closest=False) + _name_features(x, y)


# ── Wide context (model v4) ───────────────────────────────────────────────────
# Everything ml/context.py reads that can reach a scored pair, as pair
# features. Missing on either side is NaN, so the trees learn "unknown" apart
# from "different".
#
# Register facts on BOTH sides (seat, postal code, city, legal-form code,
# listing) are not features: only GLEIF carries them, two GLEIF records hold
# two LEIs, and an identifier conflict is vetoed before the model scores. In
# the training data they appear only on identifier-labelled negatives, where
# they would teach "both sides registered -> different" -- how those rows were
# sampled, not whether two companies match. The same goes for counting a
# pair's identifiers. One-sided register facts stay: a GLEIF seat among the
# other side's contract places, and Wikidata.
WIDE_FEATURES = [
    # names: acronyms, words glued together, length; how many sides name a
    # joint bid (a consortium is not its members) or a branch (a branch is
    # its company)
    "initials_match", "glued_ratio", "len_ratio", "joint_sides", "branch_sides",
    # registers: a seat where the other side works, Wikidata
    "seat_in_places", "wiki_same", "wiki_conflict",
    # contracts: what they sell, how they win, at what price, when
    "title_char3_jac", "title_word_jac", "title_word_cos", "proc_cos", "tenders_gap",
    "framework_gap", "eu_gap", "single_gap", "value_overlap", "contracts_min",
    "contracts_max", "first_year_gap", "last_year_gap",
    # network: partners, the same contract, the same tenders
    "partner_jac", "partner_shared", "co_awarded", "tender_shared",
]
FEATURES_V4 = FEATURES_V2 + WIDE_FEATURES
_TITLE_STOP = frozenset({"para", "with", "from", "pour", "dans", "von", "und", "fur",
                         "della", "delle", "degli", "sobre", "contrato", "contract", "lote",
                         "servicos", "services", "servicios", "supply", "fornecimento",
                         "dienstleistungen", "lieferung", "marche", "travaux", "works"})


# A branch or establishment of a legal person, in the languages the
# registers write (folded): it is the same legal entity as its company.
_BRANCH_WORDS = frozenset("""
branch oddzial sucursal succursale zweigniederlassung niederlassung zweigstelle filiale
filial filiaal bijkantoor pobocka slozka slozky zlozka zlozky fioktelep fioktelepe fiokja
filialas sivuliike toimipiste podruznica sucursala rappresentanza klon υποκαταστημα
""".split())


def _joint(name: str) -> bool:
    return looks_like_consortium({"name": name})


def _branch(name: str) -> bool:
    return bool(_BRANCH_WORDS.intersection(fold(name).split()))


def _initials(tokens: list[str]) -> str:
    return "".join(t[0] for t in tokens if t)


def _initials_match(a: str, b: str) -> float:
    """One name is the initials of the other's core: "CGD" / "Caixa Geral de Depósitos"."""
    (fa, ta, _), (fb, tb, _) = parse(a), parse(b)
    compact_a, compact_b = fa.replace(" ", ""), fb.replace(" ", "")
    hit = ((len(tb) >= 2 and _initials(tb) == compact_a)
           or (len(ta) >= 2 and _initials(ta) == compact_b))
    return float(hit)


def _set_flag(x, y, *, conflict: bool = False) -> float:
    """Shared (1) or not (0); with conflict=True, disjoint (1) or not (0). NaN
    unless both sides hold the fact."""
    sx, sy = set(x), set(y)
    if not sx or not sy:
        return NAN
    shared = bool(sx & sy)
    return float(not shared) if conflict else float(shared)


def _seat_in_places(a: Profile, b: Profile) -> float:
    """A registered seat among the other side's contract places (NUTS-3, then -2)."""
    best, seen = NAN, False
    for seats, places in ((a.seats, b.nuts), (b.seats, a.nuts)):
        if not seats or not places:
            continue
        seen = True
        if any(s in places for s in seats):
            return 1.0
        if any(p[:4] == s[:4] for s in seats for p in places):
            best = 0.5
    if not seen:
        return NAN
    return 0.0 if math.isnan(best) else best


def _title_words(titles: tuple[str, ...]) -> dict[str, int]:
    words: dict[str, int] = {}
    for title in titles:
        for word in fold(title).split():
            if len(word) >= 4 and word not in _TITLE_STOP and not word.isdigit():
                words[word] = words.get(word, 0) + 1
    return words


def _char3(titles: tuple[str, ...]) -> set[str]:
    text = " ".join(fold(t) for t in titles)
    return {text[i:i + 3] for i in range(len(text) - 2)}


def _gap(x: float | None, y: float | None) -> float:
    return NAN if x is None or y is None else abs(x - y)


def _value_overlap(a: Profile, b: Profile) -> float:
    if None in (a.value_min, a.value_max, b.value_min, b.value_max):
        return NAN
    inter = min(a.value_max, b.value_max) - max(a.value_min, b.value_min)
    union = max(a.value_max, b.value_max) - min(a.value_min, b.value_min)
    return 1.0 if union <= 0 else max(inter, 0.0) / union


def _years(p: Profile) -> tuple[int, int] | None:
    ys = [int(y) for y in p.years if str(y).isdigit()]
    return (min(ys), max(ys)) if ys else None


def _log_tenders(p: Profile) -> float | None:
    return None if p.tenders_median is None else math.log1p(p.tenders_median)


def _what_they_sell(a: Profile, b: Profile) -> list[float]:
    """Contract titles (characters, words) and procedures."""
    wa, wb = _title_words(a.titles), _title_words(b.titles)
    both_titled = bool(a.titles and b.titles)
    ca, cb = (_char3(a.titles), _char3(b.titles)) if both_titled else (set(), set())
    return [_jaccard(ca, cb) if ca and cb else NAN,
            _jaccard(wa, wb) if wa and wb else NAN,
            _cosine(wa, wb), _cosine(a.procedures, b.procedures)]


def _how_they_win(a: Profile, b: Profile) -> list[float]:
    """Competition, frameworks, EU funds, single bids, prices, size and years."""
    ya, yb = _years(a), _years(b)
    years = [abs(ya[0] - yb[0]), abs(ya[1] - yb[1])] if ya and yb else [NAN, NAN]
    return [_gap(_log_tenders(a), _log_tenders(b)),
            _gap(a.framework_share, b.framework_share), _gap(a.eu_share, b.eu_share),
            _gap(a.single_bidder_share, b.single_bidder_share), _value_overlap(a, b),
            math.log1p(min(a.contracts, b.contracts)), math.log1p(max(a.contracts, b.contracts)),
            *years]


def _who_with(a: Profile, b: Profile) -> list[float]:
    """Partners in common, a contract won together, tenders in common."""
    both_contracts = a.has_context and b.has_context
    co = (any(m in a.partners for m in b.member_ids) or any(m in b.partners for m in a.member_ids))
    return [_jaccard(a.partners, b.partners) if a.partners and b.partners else NAN,
            float(len(a.partners.keys() & b.partners.keys())) if both_contracts else NAN,
            float(co) if both_contracts else NAN,
            float(len(set(a.tenders) & set(b.tenders))) if a.tenders and b.tenders else NAN]


def _wide_context(a: Profile, b: Profile) -> list[float]:
    return _what_they_sell(a, b) + _how_they_win(a, b) + _who_with(a, b)


def pair_features_v4(a: Profile, b: Profile) -> list[float]:
    """v2's features (own spellings, pooled contracts) plus the wide context."""
    x, y = a.name, b.name
    gx, gy = fold(x).replace(" ", ""), fold(y).replace(" ", "")
    register = [_seat_in_places(a, b), _set_flag(a.wiki, b.wiki),
                _set_flag(a.wiki, b.wiki, conflict=True)]
    names = [_initials_match(x, y), float(fuzz.ratio(gx, gy)),
             min(len(gx), len(gy)) / max(len(gx), len(gy), 1),
             float(_joint(x) + _joint(y)), float(_branch(x) + _branch(y))]
    return pair_features_v2(a, b, closest=False) + names + register + _wide_context(a, b)
