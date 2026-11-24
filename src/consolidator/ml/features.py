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
import re
import unicodedata

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from src.consolidator.ml.profile import Profile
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
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
# Letters NFKD does not decompose: "Spółka" must fold to "spolka" like "Spolka".
_UNDECOMPOSED = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe", "ħ": "h",
                               "ı": "i", "þ": "th", "ð": "d"})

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


def fold(text: str) -> str:
    """Casefold, strip accents (any script), punctuation to single spaces."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    bare = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_WORD.sub(" ", bare.casefold().translate(_UNDECOMPOSED)).strip()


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
