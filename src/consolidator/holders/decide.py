"""What the holder lane does with a record's scored shortlist.

``auto`` and ``candidate`` come from the model file (ml/train_holders.py): the
lowest score at which the rule asserts no link the labelled cases call wrong,
a *likely* "different" counted as wrong (the owner's bar, 2026-12-25: 0.1% of
false links at most). A record's candidates are its shortlist
(features.shortlist), the ones a labelling case shows.

Only a candidate **tied to the issuer** (it owns it, sits on its board or is its
parent, or is one hop from those, per the graph) is ever asserted: a name and the
company the name is printed in (the owner's rule), never a name alone. One found
by its name alone is proposed (SAME_AS_CANDIDATE). On the held-out labelled
cases of 2026-12-26, tied and plain: 622 links asserted, none wrong; by name
alone, 1 wrong in 138 ("COMEX", a food exporter, for COMEX S.A.).

Never asserted, whatever the score (vetoes):
- a French legal form ("SAS", "SARL", "SCA"...) against a candidate of a known
  other country, a foreign one ("GmbH", "Ltd", "Inc"...) against France, "SA"
  against a country whose companies never bear it ("Allianz SA", a German one);
- legal forms of two families ("LLP" against "L.P.", "Ltd" against "SE");
- a candidate created after the year of the holder's latest stake;
- a record another source minted from a name only (no country, no number: an
  AMF holder) with no tie to the issuer;
- a holder named as funds ("Fonds X", "FCPR Y", "funds managed by Z") against a
  candidate that is not a fund: a manager is not its funds;
- a holder whose names have no word of their own ("Company", "Holding SA");
- a candidate found by its name alone that bears the holder's only through an
  alias: "State Street Bank International GmbH", also named "State Street";
- a word, trade words aside, on one side only: "Allianz France SA" is not
  "Allianz", "Legendre Holding 19" not "Holding 19", "CRH Europe Holding BV"
  not "CRH EUROPE BV" (its parent, maybe);
- a place or a fund's part in the holder's brackets the candidate does not
  bear: "Kingdom Hotels (Europe) LLC", "BlueBay Value Recovery (Master) Fund";
- a holder named as its issuer: its own shares, or an issuer link that is wrong
  ("GROUPE VISIODENT" in the table of VISIODENT, filed under its holding).

Nor is anything asserted for a record when:
- two tied candidates over ``auto`` are not one company held twice (one name,
  legal forms aside, no two countries, no two families of legal forms:
  "Barclays Global Investors Ltd" and "... AG" are two);
- a **lookalike** stands beside the chosen one: another candidate whose words
  are as alike (within RUNNER_UP) and that the model gives LOOKALIKE_ODDS at least
  ("Crédit Mutuel Equity" beside "Crédit Mutuel Equity SCR");
- the holder is named without a legal form and BRAND differently named
  companies of its pool bear all its words: a group's name ("Crédit Suisse",
  "Amundi", "Crédit Agricole") does not say which of its companies holds.

Each candidate over ``candidate`` that is not asserted is proposed.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.consolidator.holders.features import (
    FEATURES, Candidate, Record, bracket_clash, core, forms, less_specific, more_specific)

ASSERT, PROPOSE = "assert", "propose"
_AT = {name: i for i, name in enumerate(FEATURES)}
#: A candidate created more than this many years after the latest stake cannot be the holder.
CREATED_AFTER = 0.0
#: A lookalike's names are at least this alike as the chosen one's, less this.
RUNNER_UP = 0.05


@dataclass(frozen=True)
class Bars:
    """The model's thresholds: assert at ``auto``, propose at ``candidate``."""

    auto: float
    candidate: float


@dataclass(frozen=True)
class Decision:
    """A candidate the lane links a record to, and how."""

    gmr_id: str
    action: str
    score: float


def last_year(record: Record) -> float:
    """The year of the record's latest stake, NaN if none."""
    years = [float(str(s["as_of"])[:4]) for s in record.stakes if s.get("as_of")]
    return max(years) if years else float("nan")


def _on(x: list[float], feature: str) -> bool:
    """A 0/1 feature set (NaN is not)."""
    return x[_AT[feature]] > 0.5


def vetoed(record: Record, candidate: Candidate, x: list[float]) -> str | None:
    """Why a candidate is never asserted, or None."""
    checks = (
        ("form_country", _on(x, "f_clash")),
        ("form_family", _on(x, "f_form_clash")),
        ("created_after", bool(candidate.created) and
         last_year(record) - float(candidate.created[:4]) < -CREATED_AFTER),
        ("minted_untied", _on(x, "k_minted") and candidate.hop is None),
        ("funds_not_fund", _on(x, "f_funds") and not candidate.fund),
        ("generic_name", _on(x, "f_generic")),
        ("alias_untied", _on(x, "n_alias") and candidate.hop is None),
        ("holder_more_specific", bool(more_specific(list(record.names), candidate))),
        ("bracket", bracket_clash(list(record.names), candidate)),
        ("candidate_more_specific", bool(less_specific(list(record.names), candidate))),
        ("issuer_name", bool(record.issuer_name) and
         any(core(n) == core(record.issuer_name) for n in record.names)),
    )
    return next((why for why, holds in checks if holds), None)


def _one_company(chosen: list[Candidate]) -> bool:
    """One company held twice: one name, legal forms aside, no two countries and no
    two families of legal forms ("Barclays Global Investors Ltd" and "... AG" are two)."""
    names = {core(c.name) for c in chosen}
    countries = {c.country for c in chosen if c.country}
    families = [forms(c.name) for c in chosen if forms(c.name)]
    apart = any(not a & b for i, a in enumerate(families) for b in families[i + 1:])
    return len(names) == 1 and len(countries) <= 1 and not apart


def brand(record: Record, x: dict[str, list[float]]) -> bool:
    """A holder named without a legal form whose words BRAND differently named companies of
    its pool bear: a group's name ("Crédit Suisse": Credit Suisse AG, Credit Suisse
    International, Credit Suisse (Luxembourg) SA...; "Amundi"; "Crédit Agricole"). The
    name does not say which of the group's companies holds."""
    if any(forms(n) for n in record.names):
        return False
    family = {core(c.name) for c in record.candidates
              if x[c.gmr_id][_AT["n_cover_holder"]] > WHOLE}
    return len(family) >= BRAND


#: The model's odds a lookalike needs to count.
LOOKALIKE_ODDS = 0.3
#: Differently named companies of a pool that bear all of a form-less name's words: a group.
BRAND = 6
#: A share of the holder's words over this is all of them.
WHOLE = 0.999


def lookalikes(chosen: list[Candidate], short: list[Candidate], x: dict[str, list[float]],
               scores: dict[str, float]) -> list[Candidate]:
    """The shortlist's candidates whose words are about as alike as a chosen one's, that the
    model gives LOOKALIKE_ODDS at least, and that are not it held twice."""
    out = []
    for c in chosen:
        least = x[c.gmr_id][_AT["n_set"]] - RUNNER_UP
        out += [d for d in short if d not in chosen and x[d.gmr_id][_AT["n_set"]] >= least
                and scores[d.gmr_id] >= LOOKALIKE_ODDS and not _one_company([c, d])]
    return out


def _asserted(record: Record, over: list[Candidate], short: list[Candidate],
              x: dict[str, list[float]], scores: dict[str, float]) -> list[Candidate]:
    """Of the candidates over ``auto`` and not vetoed, those to assert."""
    chosen = [c for c in over if c.hop is not None]
    if not _one_company(chosen) or lookalikes(chosen, short, x, scores) or brand(record, x):
        return []
    return chosen


def decide(record: Record, short: list[Candidate], scores: dict[str, float],
           x: dict[str, list[float]], bars: Bars) -> list[Decision]:
    """The links of one record: asserted, proposed, or none."""
    over = [c for c in short
            if scores[c.gmr_id] >= bars.auto and not vetoed(record, c, x[c.gmr_id])]
    chosen = _asserted(record, over, short, x, scores)
    out = []
    for c in short:
        s = scores[c.gmr_id]
        if c in chosen:
            out.append(Decision(c.gmr_id, ASSERT, s))
        elif s >= bars.candidate:
            out.append(Decision(c.gmr_id, PROPOSE, s))
    return out
