"""Which BASE procedures a TED procedure might be, and the pair's features.

One buyer at a time: every TED procedure of the buyer against the BASE
procedures the buyer signed around it. A pair is a candidate when something
ties it (a value in the band, a winner, a title) and only the best
``MAX_CANDIDATES`` per TED procedure are kept. The features describe the
pair (value, dates, winners, titles, classification) and its competition
(how many other candidates each side has, and where the pair ranks among
them): with one buyer signing hundreds of similar contracts a year, the
best of several near-misses is the evidence. Missing on either side is NaN.
"""

from __future__ import annotations

import bisect
import datetime as dt
import functools
import math
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from src.consolidator.cover.procedures import BaseProcedure, Party, TedProcedure, Title

NAN = float("nan")
WINDOW_BEFORE = dt.timedelta(days=540)  # a contract signed up to this long before the TED award
WINDOW_AFTER = dt.timedelta(days=120)   # ... or this long after it
VALUE_BAND = 0.35                       # |log value ratio| that counts as "near" (about ±40%)
NAME_MATCH = 85.0                       # rapidfuzz token-set ratio, folded names
MAX_CANDIDATES = 12
MAX_TITLES = 20                         # titles of one BASE procedure compared (lots repeat)

FEATURES = (
    # value
    "v_sum", "v_sum_signed", "v_best", "v_winners", "v_base", "v_base_signed", "v_est",
    "v_payable", "v_effective", "v_exact", "log_value",
    # dates (days, TED minus BASE)
    "d_last", "d_first", "d_published", "d_decided", "d_ted_last", "d_spread",
    # winners
    "w_vat", "w_vat_conflict", "w_vat_bidder", "w_name", "w_cover_ted", "w_cover_base",
    "w_name_bidder", "n_winners_ted", "n_winners_base", "w_person",
    # titles
    "t_char3", "t_word", "t_ref_shared", "t_ref_conflict", "t_contain",
    # classification
    "cpv_prefix", "nuts_prefix", "proc_same", "base_direct", "base_call_off",
    "ted_framework", "base_framework", "tenders_gap", "n_contracts", "ted_modification_only",
    # competition
    "n_cands_ted", "value_rank_ted", "title_rank_ted", "value_gap_next",
    "n_cands_base", "value_rank_base", "buyer_ted_count",
)

#: What a model trained after Portugal's reads besides: the title's parts
#: (one lot or another, one year or another, word for word or not), and
#: whether another procedure on either side fits it better. ``FEATURES`` is
#: the first model's and does not grow; each model names its own.
FEATURES_V2 = FEATURES + (
    "t_exact", "t_root_exact", "t_lot_same", "t_lot_conflict", "t_year_conflict",
    "w_missing", "title_gap_ted", "title_gap_base", "title_rank_base", "date_gap_twin", "v_vat",
)
#: One side with VAT, the other without: France's 20, 10 and 5.5%, Portugal's
#: 23, 13 and 6%. Two amounts this far apart to one part in a thousand are it.
_VAT_LOGS = tuple(math.log(1 + rate) for rate in (0.20, 0.10, 0.055, 0.23, 0.13, 0.06))
#: Titles this much alike (char-3 Jaccard) name one thing as well as each other.
_TITLE_TIE = 0.05


@dataclass
class Pair:
    ted: TedProcedure
    base: BaseProcedure
    hint: float
    x: dict[str, float] = field(default_factory=dict)

    def vector(self, names: tuple[str, ...] = FEATURES) -> list[float]:
        """The features ``names``, in order."""
        return [self.x.get(f, NAN) for f in names]


def _log_ratio(a: float | None, b: float | None) -> float:
    return math.log(a / b) if a and b else NAN


def _abs(v: float) -> float:
    return NAN if math.isnan(v) else abs(v)


def _days(a: dt.date | None, b: dt.date | None) -> float:
    return float((a - b).days) if a and b else NAN


@functools.lru_cache(maxsize=1 << 18)
def _alike(a: str, b: str) -> float:
    """A buyer's suppliers meet again in pair after pair: 2,000 TED
    procedures against 17,000 of the register's, for the City of Paris."""
    return fuzz.token_set_ratio(a, b)


def _name(a: Party, b: Party) -> float:
    if not a.folded or not b.folded:
        return 0.0
    return _alike(a.folded, b.folded)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else NAN


def _prefix(a: str | None, b: str | None) -> float:
    if not a or not b:
        return NAN
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return float(n)


def _max(values, default: float = NAN) -> float:
    best = default
    for v in values:
        if not math.isnan(v) and (math.isnan(best) or v > best):
            best = v
    return best


def _titles(base: BaseProcedure) -> tuple[Title, ...]:
    return base.titles[:MAX_TITLES]


def _winner_match(ted: TedProcedure, base: BaseProcedure) -> tuple[bool, float]:
    """(a VAT in common, best winner-name similarity)."""
    ted_vats = {w.vat for w in ted.winners if w.vat}
    vat = bool(ted_vats & {w.vat for w in base.winners if w.vat})
    best = max((_name(a, b) for a in ted.winners for b in base.winners), default=0.0)
    return vat, best


def _hint(ted: TedProcedure, base: BaseProcedure) -> float | None:
    """A cheap score that decides candidacy; None when nothing ties the pair."""
    tied = False
    hint = 0.0
    near = min((_abs(_log_ratio(v, ted.value)) for v in
                (base.value, base.base_price, *(c.value for c in base.contracts)) if v),
               default=NAN) if ted.value else NAN
    if not math.isnan(near) and near <= VALUE_BAND:
        tied = True
        hint += 2.0 * (1.0 - near / VALUE_BAND)
    vat, name = _winner_match(ted, base)
    if vat or name >= NAME_MATCH:
        tied = True
        hint += 2.0 if vat else 1.5 * name / 100.0
    words = _max(_jaccard(a.words, b.words) for a in ted.titles for b in _titles(base))
    refs = any(a.references & b.references for a in ted.titles for b in _titles(base))
    if refs or (not math.isnan(words) and words >= 0.25):
        tied = True
    hint += 2.0 * (0.0 if math.isnan(words) else words) + (1.5 if refs else 0.0)
    if not tied:
        return None
    if ted.date and base.dates:
        gap = min(abs((ted.date - d).days) for d in base.dates)
        hint += 0.5 * (1.0 - min(gap, WINDOW_BEFORE.days) / WINDOW_BEFORE.days)
    return hint


def candidates(teds: list[TedProcedure], bases: list[BaseProcedure]) -> list[Pair]:
    """The candidate pairs of one buyer, features filled in."""
    index = sorted({(d, i) for i, b in enumerate(bases) for d in b.dates})
    dates = [d for d, _ in index]
    pairs: list[Pair] = []
    for ted in teds:
        if not ted.date:
            continue
        lo = bisect.bisect_left(dates, ted.date - WINDOW_BEFORE)
        hi = bisect.bisect_right(dates, ted.date + WINDOW_AFTER)
        scored = []
        for i in {i for _, i in index[lo:hi]}:
            hint = _hint(ted, bases[i])
            if hint is not None:
                scored.append((hint, i))
        scored.sort(key=lambda s: (-s[0], bases[s[1]].proc_id))
        pairs.extend(Pair(ted, bases[i], hint) for hint, i in scored[:MAX_CANDIDATES])
    for pair in pairs:
        pair.x = pair_features(pair.ted, pair.base)
    _competition(pairs, teds)
    return pairs


def pair_features(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    x: dict[str, float] = {}
    x.update(_value(ted, base))
    x.update(_dates(ted, base))
    x.update(_winners(ted, base))
    x.update(_text(ted, base))
    x.update(_title_parts(ted, base))
    x.update(_classification(ted, base))
    return x


def _value(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    tv = ted.value
    matched = [c.value for c in base.contracts if c.value and any(
        (w.vat and w.vat in {t.vat for t in ted.winners if t.vat}) or
        any(_name(w, t) >= NAME_MATCH for t in ted.winners) for w in c.winners)]
    exact = NAN
    if tv and base.value:
        exact = float(abs(base.value - tv) < 1.0 or any(
            c.value and abs(c.value - tv) < 1.0 for c in base.contracts))
    return {
        "v_sum": _abs(_log_ratio(base.value, tv)),
        "v_sum_signed": _log_ratio(base.value, tv),
        "v_best": min((abs(_log_ratio(c.value, tv)) for c in base.contracts if c.value and tv),
                      default=NAN),
        "v_winners": _abs(_log_ratio(sum(matched), tv)) if matched else NAN,
        "v_base": _abs(_log_ratio(tv, base.base_price)),
        "v_base_signed": _log_ratio(tv, base.base_price),
        "v_est": _abs(_log_ratio(ted.estimated, base.base_price)),
        "v_payable": _abs(_log_ratio(base.value, ted.payable)),
        "v_effective": _abs(_log_ratio(base.effective, tv)),
        "v_exact": exact,
        "v_vat": _vat_apart(base, tv),
        "log_value": _magnitude(tv or base.value),
    }


def _vat_apart(base: BaseProcedure, ted_value: float | None) -> float:
    """1 when the TED value is the total, or one lot, with or without VAT."""
    ratios = [abs(_log_ratio(v, ted_value))
              for v in (base.value, *(c.value for c in base.contracts)) if v and ted_value]
    if not ratios:
        return NAN
    return float(any(abs(r - vat) < 0.001 for r in ratios for vat in _VAT_LOGS))


def _magnitude(value: float | None) -> float:
    return math.log10(value) if value else NAN


def _dates(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    first, last = (base.dates[0], base.dates[-1]) if base.dates else (None, None)
    published = min((c.published for c in base.contracts if c.published), default=None)
    decided = min((c.decided for c in base.contracts if c.decided), default=None)
    return {
        "d_last": _days(ted.date, last), "d_first": _days(ted.date, first),
        "d_published": _days(ted.date, published), "d_decided": _days(ted.date, decided),
        "d_ted_last": _days(ted.last_date, last),
        "d_spread": _days(last, first),
    }


def _winners(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    ted_vats = {w.vat for w in ted.winners if w.vat}
    base_vats = {w.vat for w in base.winners if w.vat}
    bidder_vats = {b.vat for b in base.bidders if b.vat} - base_vats
    vat = NAN if not ted_vats or not base_vats else len(ted_vats & base_vats) / len(ted_vats)
    conflict = NAN if not ted_vats or not base_vats else float(not ted_vats & base_vats)

    def covered(side, other) -> float:
        if not side or not other:
            return NAN
        return sum(any(_name(a, b) >= NAME_MATCH for b in other) for a in side) / len(side)

    names = [_name(a, b) for a in ted.winners for b in base.winners]
    bidder_names = [_name(a, b) for a in ted.winners for b in base.bidders]
    return {
        "w_vat": vat, "w_vat_conflict": conflict,
        "w_vat_bidder": NAN if not ted_vats else float(bool(ted_vats & bidder_vats)),
        "w_name": max(names) / 100.0 if names else NAN,
        "w_cover_ted": covered(ted.winners, base.winners),
        "w_cover_base": covered(base.winners, ted.winners),
        "w_name_bidder": max(bidder_names) / 100.0 if bidder_names else NAN,
        "n_winners_ted": float(len(ted.winners)), "n_winners_base": float(len(base.winners)),
        "w_person": float(any(w.person for w in base.winners)),
    }


def _text(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    titles = _titles(base)
    ted_refs = frozenset().union(*(t.references for t in ted.titles)) if ted.titles else frozenset()
    base_refs = frozenset().union(*(t.references for t in titles)) if titles else frozenset()
    contain = 0.0
    for a in ted.titles:
        for b in titles:
            short, long_ = sorted((a.folded, b.folded), key=len)
            if len(short) >= 20 and short in long_:
                contain = 1.0
    return {
        "t_char3": _max(_jaccard(a.char3, b.char3) for a in ted.titles for b in titles),
        "t_word": _max(_jaccard(a.words, b.words) for a in ted.titles for b in titles),
        "t_ref_shared": float(len(ted_refs & base_refs)),
        "t_ref_conflict": NAN if not ted_refs or not base_refs else float(not ted_refs & base_refs),
        "t_contain": contain if ted.titles and titles else NAN,
    }


def _title_parts(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    """Word for word, and which lot and year each side's titles name."""
    titles = _titles(base)
    if not ted.titles or not titles:
        return {"w_missing": float(not base.winners)}
    ours, theirs = {t.folded for t in ted.titles}, {t.folded for t in titles}
    roots = {t.root for t in ted.titles} & {t.root for t in titles}

    def named(part: str) -> tuple[frozenset, frozenset]:
        return (frozenset().union(*(getattr(t, part) for t in ted.titles)),
                frozenset().union(*(getattr(t, part) for t in titles)))

    lots, years = named("lots"), named("years")
    return {
        "t_exact": float(bool(ours & theirs)), "t_root_exact": float(bool(roots)),
        "t_lot_same": float(bool(lots[0] & lots[1])) if all(lots) else NAN,
        "t_lot_conflict": float(not lots[0] & lots[1]) if all(lots) else NAN,
        "t_year_conflict": float(not years[0] & years[1]) if all(years) else NAN,
        "w_missing": float(not base.winners),
    }


def _classification(ted: TedProcedure, base: BaseProcedure) -> dict[str, float]:
    proc_same = NAN
    if ted.procedure and base.procedure:
        proc_same = float(ted.procedure == base.procedure)
    tenders_gap = NAN
    if ted.tenders and base.tenders:
        tenders_gap = abs(math.log1p(ted.tenders) - math.log1p(base.tenders))
    return {
        "cpv_prefix": _max(_prefix(ted.cpv, c.cpv) for c in base.contracts),
        "nuts_prefix": _max(_prefix(ted.nuts, c.nuts) for c in base.contracts),
        "proc_same": proc_same,
        "base_direct": float(any(c.direct for c in base.contracts)),
        "base_call_off": float(any(c.call_off for c in base.contracts)),
        "ted_framework": NAN if ted.framework is None else float(bool(ted.framework)),
        "base_framework": float(any(c.framework for c in base.contracts)),
        "tenders_gap": tenders_gap,
        "n_contracts": float(len(base.contracts)),
        "ted_modification_only": float(ted.modification_only),
    }


def _value_key(pair: Pair) -> float:
    """How near the pair's value is (the better of sum and best lot); 99 unknown."""
    near = [v for v in (pair.x["v_sum"], pair.x["v_best"]) if not math.isnan(v)]
    return min(near) if near else 99.0


def _competition(pairs: list[Pair], teds: list[TedProcedure]) -> None:
    by_ted: dict[str, list[Pair]] = {}
    by_base: dict[str, list[Pair]] = {}
    for p in pairs:
        by_ted.setdefault(p.ted.key, []).append(p)
        by_base.setdefault(p.base.proc_id, []).append(p)
    dated = sorted(t.date for t in teds if t.date)
    for group in by_ted.values():
        _rank_ted_side(group, dated)
        _title_gaps(group, "title_gap_ted")
        _twins(group)
    for group in by_base.values():
        _title_gaps(group, "title_gap_base")
        titles = sorted(-_nz(p.x["t_char3"]) for p in group)
        for p in group:
            p.x["title_rank_base"] = float(titles.index(-_nz(p.x["t_char3"])))
        values = sorted(_value_key(p) for p in group)
        for p in group:
            v = _value_key(p)
            p.x["n_cands_base"] = float(len(group))
            p.x["value_rank_base"] = float(values.index(v)) if v < 99 else NAN


def _title_gaps(group: list[Pair], name: str) -> None:
    """How much better this pair's titles agree than the best other pair's of
    the same procedure; NaN when there is no other."""
    alike = sorted((_nz(p.x["t_char3"]) for p in group), reverse=True)
    for p in group:
        own = _nz(p.x["t_char3"])
        others = alike[1] if len(alike) > 1 and own == alike[0] else alike[0]
        p.x[name] = own - others if len(group) > 1 else NAN


def _twins(group: list[Pair]) -> None:
    """A TED procedure's candidates under one title (a contract let again
    every year): how many days nearer to the notice this one is than the
    nearest other; negative when another is nearer, NaN without one."""
    for p in group:
        own = _abs(p.x["d_last"])
        twins = [_abs(o.x["d_last"]) for o in group if o is not p
                 and abs(_nz(o.x["t_char3"]) - _nz(p.x["t_char3"])) <= _TITLE_TIE
                 and _nz(p.x["t_char3"]) > 0.5]
        twins = [d for d in twins if not math.isnan(d)]
        p.x["date_gap_twin"] = min(twins) - own if twins and not math.isnan(own) else NAN


def _rank_ted_side(group: list[Pair], dated: list[dt.date]) -> None:
    """One TED procedure's candidates against each other, and how busy its buyer is."""
    values = sorted(_value_key(p) for p in group)
    titles = sorted(-_nz(p.x["t_char3"]) for p in group)
    for p in group:
        v = _value_key(p)
        p.x["n_cands_ted"] = float(len(group))
        p.x["value_rank_ted"] = float(values.index(v)) if v < 99 else NAN
        p.x["title_rank_ted"] = float(titles.index(-_nz(p.x["t_char3"])))
        best_other = min((_value_key(o) for o in group if o is not p), default=99.0)
        p.x["value_gap_next"] = best_other - v if v < 99 and best_other < 99 else NAN
        p.x["buyer_ted_count"] = _within_a_year(dated, p.ted.date)


def _within_a_year(dated: list[dt.date], when: dt.date | None) -> float:
    if not when:
        return NAN
    lo = bisect.bisect_left(dated, when - dt.timedelta(days=365))
    hi = bisect.bisect_right(dated, when + dt.timedelta(days=365))
    return float(hi - lo)


def _nz(v: float) -> float:
    return 0.0 if math.isnan(v) else v
