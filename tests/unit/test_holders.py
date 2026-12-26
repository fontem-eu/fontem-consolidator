"""The shareholder lane: a record of an owners' table, its pool, the pair features,
the vetoes and the decision. Names are real holders and candidates of the labelled
cases of 2026-12-25 (ml/holder_labelling_brief.md)."""

import json
import math
from pathlib import Path

import pytest

from src.consolidator.holders import decide as deciding
from src.consolidator.holders.features import (
    FEATURES, Candidate, Record, features, form_clash, generic, shortlist)
from src.consolidator.holders import graph
from src.consolidator.holders.graph import lucene, to_record
from src.consolidator.holders.write import RULE, rule_decision
from src.consolidator.ml import model as ml_model

_FIXTURES = Path(__file__).with_name("fixtures")
MODEL = ml_model.DEFAULT_PATH.with_name("shareholder_match_v1.json")
AT = {name: i for i, name in enumerate(FEATURES)}
BARS = deciding.Bars(auto=0.9, candidate=0.8)


def record(name, *candidates, stakes=("2013-12-31",), groups=()):
    return Record(gmr_id="r", issuer="i", names=(name,),
                  stakes=tuple({"as_of": day, "pct_capital": 5.0} for day in stakes),
                  groups=tuple(groups), candidates=tuple(candidates))


def test_a_name_legal_form_aside_and_an_acronym_are_the_same_name():
    agache = Candidate("a", "FINANCIERE AGACHE")
    cnce = Candidate("c", "Caisse Nationale des Caisses d'Epargne")
    x = features(record("Financière Agache SA", agache))["a"]
    assert x[AT["n_exact"]] == 1.0
    assert x[AT["n_extra_holder"]] == 0.0
    assert features(record("CNCE", cnce))["c"][AT["n_acronym"]] == 1.0


def test_a_subsidiarys_extra_words_are_counted():
    africa = Candidate("p", "PRUDENTIAL AFRICA HOLDINGS LIMITED", country="GBR")
    x = features(record("Prudential plc", africa))["p"]
    assert x[AT["n_set"]] == 1.0  # every word of the holder's is in it...
    assert x[AT["n_extra_candidate"]] == 2.0  # ...and two of its own


def test_competition_counts_the_candidates_named_alike():
    sofinas = [Candidate("b", "SOFINA", country="BEL"), Candidate("f", "SOFINA SAS", country="FRA"),
               Candidate("x", "Sofinnova")]
    x = features(record("SOFINA", *sofinas))
    assert x["b"][AT["c_alike"]] == 1.0
    assert x["b"][AT["c_pool"]] == 3.0


def test_legal_forms_of_two_families_clash_and_french_forms_do_not():
    assert form_clash(["Marathon Asset Management, LLP"],
                      Candidate("m", "MARATHON ASSET MANAGEMENT, L.P."))
    assert not form_clash(["Rallye SA"], Candidate("r", "RALLYE SAS"))
    assert not form_clash(["Seventure"], Candidate("s", "SEVENTURE PARTNERS SA"))


def test_a_name_with_no_word_of_its_own_is_generic():
    assert generic(["Company"])
    assert generic(["Holding SA"])
    assert not generic(["Holding Tivoly"])


@pytest.mark.parametrize("name, candidate, why", [
    ("Marathon Asset Management, LLP",
     Candidate("c", "MARATHON ASSET MANAGEMENT, L.P.", country="USA"), "form_family"),
    ("Copernic SAS", Candidate("c", "COPERNIC", country="BEL"), "form_country"),
    ("Alken Asset Management", Candidate("c", "ALKEN ASSET MANAGEMENT", created="2014-03-01"),
     "created_after"),
    ("Xeos SA", Candidate("c", "Xeos"), "minted_untied"),
    ("Fonds Andera Partners", Candidate("c", "Andera Partners", country="FRA"), "funds_not_fund"),
    ("BPIfrance Investissement (FCPR Innobio)", Candidate("c", "Bpifrance Investissement", hop=1),
     "funds_not_fund"),
    ("Company", Candidate("c", "MFS Company", hop=1), "generic_name"),
])
def test_a_vetoed_candidate_is_never_asserted(name, candidate, why):
    rec = record(name, candidate)
    x = features(rec)
    assert deciding.vetoed(rec, candidate, x["c"]) == why
    decided = deciding.decide(rec, [candidate], {"c": 1.0}, x, BARS)
    assert [d.action for d in decided] == [deciding.PROPOSE]


def test_one_company_held_twice_is_asserted_twice_and_two_lookalikes_are_proposed():
    twice = [Candidate("a", "Amiral Gestion", country="FRA", hop=1),
             Candidate("b", "AMIRAL GESTION", country="FRA", hop=1, rels=("owns", "twin"))]
    rec = record("Amiral Gestion", *twice)
    x = features(rec)
    both = deciding.decide(rec, twice, {"a": 0.99, "b": 0.99}, x, BARS)
    assert {d.action for d in both} == {deciding.ASSERT}
    untied = [twice[0], Candidate("u", "AMIRAL GESTION", country="FRA")]
    rec = record("Amiral Gestion", *untied)
    decided = deciding.decide(rec, untied, {"a": 0.99, "u": 0.99}, features(rec), BARS)
    assert {(d.gmr_id, d.action) for d in decided} == {("a", deciding.ASSERT),
                                                      ("u", deciding.PROPOSE)}
    apart = [Candidate("a", "SOFINA", country="BEL", hop=1), Candidate("b", "SOFINA", country="FRA",
                                                                       hop=1)]
    rec = record("SOFINA", *apart)
    decided = deciding.decide(rec, apart, {"a": 0.99, "b": 0.99}, features(rec), BARS)
    assert {d.action for d in decided} == {deciding.PROPOSE}


def test_below_candidate_nothing_is_said():
    c = Candidate("c", "Seventure Partners", country="FRA", hop=1)
    rec = record("Seventure", c)
    assert not deciding.decide(rec, [c], {"c": 0.5}, features(rec), BARS)


def test_the_shortlist_puts_the_issuers_ties_first_among_names_alike():
    tied = Candidate("t", "Seventure Partners", hop=1)
    far = Candidate("f", "Seventure Partners", country="FRA")
    other = Candidate("o", "DeVenture AB", country="SWE")
    assert [c.gmr_id for c in shortlist(record("Seventure", other, far, tied), 2)] == ["t", "f"]


def test_a_pool_line_reads_as_a_record():
    line = {"issuer": "i", "key": "k", "names": ["Seventure (Ex. SPEF Venture)"],
            "stakes": [{"as_of": "2007-04-30", "pct_capital": 9.2}], "groups": [],
            "cands": {"a": {"hop": 1, "rels": ["owns"], "labels": ["Company"],
                            "name": "SEVENTURE PARTNERS", "country": "FRA",
                            "lei": "969500QU8W6R425NED65", "reg": "327205258",
                            "created": "1983-03-01", "owns_out": 10, "owns_in": 0, "twins": 0}}}
    rec = to_record(line)
    (c,) = rec.candidates
    assert (c.register, c.hop, c.rels, c.fund, c.created) == (
        "327205258", 1, ("owns",), False, "1983-03-01")
    assert len(features(rec)["a"]) == len(FEATURES)


def test_a_name_becomes_a_full_text_query():
    # words in brackets are searched too, as the pools the model was trained on were
    assert lucene("M. Financière Agache SA (holding)") == "financiere~1 agache~1 holding~1"


def test_an_assertion_goes_the_engines_way_and_a_proposal_is_a_flag():
    asserted = rule_decision("r", deciding.Decision("c", deciding.ASSERT, 0.99), fund=True)
    assert (asserted.action, asserted.details, asserted.target_type, asserted.rule_name) == (
        "merge", {"force_auto_merge": True}, "InvestmentFund", RULE)
    proposed = rule_decision("r", deciding.Decision("c", deciding.PROPOSE, 0.9), fund=False)
    assert (proposed.action, proposed.target_type) == ("flag", None)


def test_the_shipped_model_reproduces_scikit_learn():
    shipped = ml_model.load(MODEL)
    golden = json.loads((_FIXTURES / "shareholder_match_v1_golden.json").read_text())
    assert golden["model"] == MODEL.name
    assert shipped.features == FEATURES
    rows = golden["rows"]
    assert len(rows) >= 100
    assert any(v is None for row in rows for v in row["x"])
    for row in rows:
        x = [math.nan if v is None else v for v in row["x"]]
        assert shipped.probability(x) == pytest.approx(row["p"], abs=1e-9)
    th = shipped.thresholds["holder"]
    assert 0.5 < th.candidate <= th.auto < 1.0


@pytest.mark.parametrize("name, candidate, why", [
    ("Allianz France SA", Candidate("c", "Allianz", hop=1), "holder_more_specific"),
    ("Kingdom Hotels (Europe) LLC", Candidate("c", "Kingdom Hotels LLC", hop=1), "bracket"),
    ("BlackRock (Royaume-Uni)", Candidate("c", "BlackRock Inc", country="USA", hop=1), "bracket"),
    ("The BlueBay Value Recovery (Master) Fund",
     Candidate("c", "The BlueBay Value Recovery Fund Limited", fund=True, hop=1), "bracket"),
    ("Holding 19", Candidate("c", "Legendre Holding 19", hop=1), "candidate_more_specific"),
    ("CRH EUROPE BV", Candidate("c", "CRH Europe Holding BV", hop=1), "candidate_more_specific"),
    ("Allianz SA", Candidate("c", "Allianz SE", country="DEU", hop=1), "form_country"),
])
def test_a_more_specific_name_on_either_side_is_another_company(name, candidate, why):
    rec = record(name, candidate)
    assert deciding.vetoed(rec, candidate, features(rec)["c"]) == why


def test_a_trade_word_or_a_former_name_does_not_make_another_company():
    rallye = Candidate("r", "Rallye SA", country="FRA", hop=1)
    seventure = Candidate("s", "SEVENTURE PARTNERS", country="FRA", hop=1)
    for name, c in (("Groupe Rallye", rallye), ("Seventure (Ex. SPEF Venture)", seventure)):
        rec = record(name, c)
        assert deciding.vetoed(rec, c, features(rec)[c.gmr_id]) is None


def test_a_name_found_by_name_alone_is_only_proposed():
    c = Candidate("c", "COMEX", country="FRA", register="123456789")
    rec = record("COMEX S.A.", c)
    decided = deciding.decide(rec, [c], {"c": 0.999}, features(rec), BARS)
    assert [d.action for d in decided] == [deciding.PROPOSE]


def test_two_legal_forms_of_two_families_are_two_companies():
    both = [Candidate("l", "Barclays Global Investors Ltd", hop=1),
            Candidate("a", "Barclays Global Investors AG", hop=1)]
    rec = record("Barclays Global Investors Holding SA", *both)
    decided = deciding.decide(rec, both, {"l": 0.99, "a": 0.99}, features(rec), BARS)
    assert {d.action for d in decided} == {deciding.PROPOSE}


def test_a_groups_name_without_a_legal_form_is_only_proposed():
    group = [Candidate("a", "Amundi SA", hop=1), Candidate("b", "Amundi Asset Management"),
             Candidate("c", "Amundi Actions France"), Candidate("d", "Amundi Funds"),
             Candidate("e", "Amundi Immobilier"), Candidate("f", "Amundi Japan")]
    rec = record("Amundi", *group)
    x = features(rec)
    assert deciding.brand(rec, x)
    decided = deciding.decide(rec, group[:1], {"a": 0.999}, x, BARS)
    assert [d.action for d in decided] == [deciding.PROPOSE]


def test_a_holder_named_as_its_issuer_is_never_asserted():
    c = Candidate("c", "Groupe Visiodent", hop=1)
    rec = Record(gmr_id="r", issuer="i", names=("GROUPE VISIODENT",),
                 stakes=({"as_of": "2013-12-31"},), issuer_name="GROUPE VISIODENT",
                 candidates=(c,))
    assert deciding.vetoed(rec, c, features(rec)["c"]) == "issuer_name"


def test_a_lookalike_the_model_gives_some_odds_holds_the_assertion_back():
    group = [Candidate("a", "Amundi SA", hop=1), Candidate("g", "Amundi Group", hop=1)]
    rec = record("Amundi (Crédit Agricole AM / Société Générale AM)", *group)
    decided = deciding.decide(rec, group, {"a": 0.999, "g": 0.44}, features(rec), BARS)
    assert {(d.gmr_id, d.action) for d in decided} == {("a", deciding.PROPOSE)}


def test_the_lanes_own_links_are_left_out_of_what_it_reads():
    assert RULE == graph.LANE_METHOD
    for query in (graph.TWINS, graph.FACTS):
        assert "same.method" in query
        assert "$lane" in query
