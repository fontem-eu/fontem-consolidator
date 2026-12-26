"""What the lobbying lane does with a registrant's scored shortlist.

``auto`` and ``candidate`` come from the model file (ml/train_lobbying.py): the lowest
score at which the lane asserts no link the labelled cases call wrong, a *likely*
"different" counted as wrong (the owner's bar, 2026-12-25: 0.1% of false links at most).
A registrant's candidates are its shortlist (features.shortlist), the ones a labelling
case shows.

Never asserted, whatever the score (vetoes); proposed instead when over ``candidate``:
- a candidate of another country than the registrant's head office: a branch abroad
  ("Yamaha Motor Europe N.V." and its French establishment), a namesake, or the group
  of a subsidiary that registered;
- a name with no word of its own ("European Association", "Consulting Services");
- legal forms of two families on the two sides ("GmbH" against "AG", an association's
  against a company's: "Umweltdachverband" typed as a Verein is not "Umweltdachverband
  GmbH"; a KG on one side only: "Brunata-Metrona GmbH" is not "... GmbH & Co. KG");
- a word of its own on one side only, an acronym aside: "Adobe Systems Benelux bvba" is
  not Adobe Inc., "ETH Zürich" not "ETH Zürich (... KOF Swiss Economic Institute)";
- both sides placed, no town or postcode in common ("ResMed" of San Diego against
  ResMed Corp. of Roseville), or postcodes on both sides and none in common ("Cavendish
  Consulting" of London EC4N against an inactive namesake of London WC2H);
- a part of an organisation in the candidate's brackets the registrant's name does not
  bear: "Stichting Wageningen Research (WBVR Wageningen Bioveterinary Research)";
- a record with no number and no legal form for a registrant whose name has one: a
  tender notice's brand ("Circle K" for Circle K AS);
- a record with no number and no place (a tender notice's name): the name alone
  ("STORENGY" may be Storengy France, the subsidiary);
- a registrant name with no legal form that many differently named companies of its pool
  bear: a group's brand ("EnBW", "TÜV SÜD"); the name does not say which of the group's
  companies registered;
- a candidate whose names are less alike than another's of the pool the model gives fair
  odds, that is not it held twice ("Remitly" between Remitly Global, Inc. and
  Remitly, Inc.).

Nor is anything asserted for a registrant when the candidates over ``auto`` are not one
organisation held twice (one name, legal forms aside, one country, no two families of
legal forms).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.consolidator.lobbying.features import (FEATURES, Candidate, Record, bracket_clash,
                                                core, families, form_clash)
from src.consolidator.rules.conflict import vat_register_conflict

ASSERT, PROPOSE = "assert", "propose"
_AT = {name: i for i, name in enumerate(FEATURES)}
#: A lookalike's names are at least this alike as the chosen one's, less this.
RUNNER_UP = 0.05
#: The model's odds a lookalike needs to count.
LOOKALIKE_ODDS = 0.3
#: Differently named candidates that bear all of a form-less name's words: a brand.
BRAND = 4
WHOLE = 0.999


@dataclass(frozen=True)
class Bars:
    """The model's thresholds: assert at ``auto``, propose at ``candidate``."""

    auto: float
    candidate: float


@dataclass(frozen=True)
class Decision:
    """A candidate the lane links a registrant's record to, and how."""

    gmr_id: str
    action: str
    score: float


def _on(x: list[float], feature: str) -> bool:
    """A 0/1 feature set (NaN is not)."""
    return x[_AT[feature]] > 0.5


def _off(x: list[float], feature: str) -> bool:
    """A 0/1 feature known to be 0 (NaN is not)."""
    return x[_AT[feature]] < 0.5


def elsewhere(x: list[float]) -> bool:
    """Both sides say where they are, and no town or postcode is in common."""
    return _on(x, "p_known") and _off(x, "p_town") and not _on(x, "p_postcode")


def bare_brand(record: Record, candidate: Candidate, x: list[float]) -> bool:
    """A record with no number and no legal form, for a registrant whose name has one: a
    tender notice's brand ("Circle K" for Circle K AS), which may be any of its companies."""
    return _on(x, "k_minted") and not families(candidate.name) and \
        any(families(n) for n in record.names)


def vetoed(record: Record, candidate: Candidate, x: list[float]) -> str | None:
    """Why a candidate is never asserted, or None."""
    checks = (
        ("bare_brand", bare_brand(record, candidate, x)),
        ("bracket", bracket_clash(list(record.names), candidate)),
        ("another_country", _off(x, "p_country")),
        ("generic_name", _on(x, "n_generic")),
        ("form_family", _on(x, "f_clash")),
        ("registrant_more_specific", x[_AT["n_extra_registrant"]] > 0 and _off(x, "n_acronym")),
        ("candidate_more_specific", x[_AT["n_extra_candidate"]] > 0 and _off(x, "n_acronym")),
        ("elsewhere", elsewhere(x)),
        ("unplaced_name", _on(x, "k_minted") and _off(x, "p_known")),
        ("postcode_differs", _off(x, "p_postcode")),
    )
    return next((why for why, holds in checks if holds), None)


def _numbers(chosen: list[Candidate], key: str) -> set[str]:
    return {str(c.props.get(key)).replace(" ", "").upper() for c in chosen if c.props.get(key)}


def _numbers_disagree(chosen: list[Candidate]) -> bool:
    """Two LEIs, register numbers or VATs, or a VAT that is another one's register number
    ("Insta Advance Oy" with Insta Group's VAT)."""
    if any(len(_numbers(chosen, key)) > 1 for key in ("lei", "register", "vat")):
        return True
    as_rule = [{"vat": c.props.get("vat"), "registered_as": c.props.get("register"),
                "country": c.country} for c in chosen]
    pairs = [(a, b) for i, a in enumerate(as_rule) for b in as_rule[i + 1:]]
    return any(vat_register_conflict(*pair) or vat_register_conflict(*pair[::-1])
               for pair in pairs)


def one_organisation(chosen: list[Candidate]) -> bool:
    """One organisation held twice: one name, legal forms aside, no two countries, no
    two families of legal forms, and no two LEIs or register numbers ("TEREGA" at Pau
    twice, numbers 1955 and 2012: two companies)."""
    names = {core(c.name) for c in chosen}
    countries = {c.country for c in chosen if c.country}
    fams = [families(c.name) for c in chosen if families(c.name)]
    apart = any(form_clash(a, b) for i, a in enumerate(fams) for b in fams[i + 1:])
    return len(names) == 1 and len(countries) <= 1 and not apart \
        and not _numbers_disagree(chosen)


def brand(record: Record, x: dict[str, list[float]]) -> bool:
    """A registrant named without a legal form whose words many differently named
    candidates bear: a group's brand."""
    if any(families(n) for n in record.names) or families(record.form):
        return False
    family = {core(c.name) for c in record.candidates
              if c.gmr_id in x and x[c.gmr_id][_AT["n_cover_registrant"]] > WHOLE}
    return len(family) >= BRAND


def lookalikes(chosen: list[Candidate], short: list[Candidate], x: dict[str, list[float]],
               scores: dict[str, float]) -> list[Candidate]:
    """The shortlist's candidates about as alike as a chosen one, that the model gives
    LOOKALIKE_ODDS at least, and that are not it held twice."""
    out = []
    for c in chosen:
        least = x[c.gmr_id][_AT["n_set"]] - RUNNER_UP
        out += [d for d in short if d not in chosen and x[d.gmr_id][_AT["n_set"]] >= least
                and scores[d.gmr_id] >= LOOKALIKE_ODDS and not one_organisation([c, d])]
    return out


def _asserted(record: Record, over: list[Candidate], short: list[Candidate],
              x: dict[str, list[float]], scores: dict[str, float]) -> list[Candidate]:
    """Of the candidates over ``auto`` and not vetoed, those to assert."""
    if not over or not one_organisation(over) or brand(record, x) \
            or lookalikes(over, short, x, scores):
        return []
    return over


def decide(record: Record, short: list[Candidate], scores: dict[str, float],
           x: dict[str, list[float]], bars: Bars) -> list[Decision]:
    """The links of one registrant's record: asserted, proposed, or none."""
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
