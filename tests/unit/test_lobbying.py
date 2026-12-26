"""The lobbying lane: EU Transparency Register registrants linked to the companies they are.

The cases are the ones the labelled rounds of 2026-12-26 turned up (ml/
lobbying_labelling_brief.md): what the features read, and what the decision never
asserts whatever the model says.
"""
# pylint: disable=missing-function-docstring
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from src.consolidator.lobbying import decide as deciding
from src.consolidator.lobbying.features import (FEATURES, Candidate, Record, bracket_clash, core,
                                                domain, families, features, form_clash,
                                                postcode, shortlist, to_record)
from src.consolidator.lobbying.graph import LANE_METHOD, lucene, record_id
from src.consolidator.lobbying.write import rule_decision
from src.consolidator.ml import model as ml_model

AT = {name: i for i, name in enumerate(FEATURES)}
MODEL = ml_model.DEFAULT_PATH.with_name("registrant_match_v1.json")
MANIFEST = Path(__file__).parents[2] / "ml" / "releases" / "registrant-match-v1.json"
GOLDEN = Path(__file__).parent / "fixtures" / "registrant_match_v1_golden.json"
BARS = deciding.Bars(auto=0.99, candidate=0.9)


def _cand(gmr_id: str, name: str, country: str = "DEU", **props) -> Candidate:
    return Candidate(gmr_id=gmr_id, name=name, country=country,
                     props={"name": name, "country": country, **props})


def _record(name: str, *cands: Candidate, country: str = "DEU",  # pylint: disable=too-many-arguments
            city: str = "Hamburg",
            code: str = "20097", form: str | None = None, acronym: str | None = None,
            category: str = "Companies & groups") -> Record:
    return Record(tr_id="1-1", gmr_id=record_id("1-1"), names=(name,), acronym=acronym,
                  country=country, city=city, postcode=code, form=form, category=category,
                  candidates=cands)


def test_the_record_id_is_fontem_apis():
    """fontem-api src/etl/load_eu_lobbying.py registrant_id mints the same id."""
    assert record_id("763743132433-49") == "84ee98a1-87b9-58f5-b993-9c133101553e"


def test_legal_forms_are_aside_spelt_out_too():
    assert core("Siemens Aktiengesellschaft") == core("SIEMENS AG") == "siemens"
    assert core("Bundesverband X e.V.") == core("BUNDESVERBAND X EV")
    assert core("Vodafone GmbH (Düsseldorf)") == "vodafone"


def test_forms_of_two_families_clash():
    assert form_clash(families("Brunata-Metrona GmbH"), families("Brunata-Metrona GmbH & Co. KG"))
    assert form_clash(families("Verein"), families("Umweltdachverband GmbH"))
    assert form_clash(families("Oriola Oyj"), families("Oriola Oy"))
    assert form_clash(families("ResMed Inc."), families("ResMed Corp."))
    assert not form_clash(families("VTG GmbH"), families("VTG GMBH"))
    assert not form_clash(families("Association"), families("European X Association AISBL"))
    assert not form_clash(set(), families("X GmbH"))


def test_postcodes_and_websites_compare_as_written_once_cleaned():
    assert postcode("D-40549") == "40549"
    assert postcode("EC4N 6AF") == "EC4N6AF"
    assert postcode("123") == ""
    assert domain("https://www.Example.org/en/") == "example.org"
    assert domain("example.org") == "example.org"
    assert domain(None) is None


def test_a_part_in_the_candidates_brackets_clashes():
    wbvr = _cand("a", "Stichting Wageningen Research (WBVR Wageningen Bioveterinary Research)")
    assert bracket_clash(["Stichting Wageningen Research"], wbvr)
    assert not bracket_clash(["Vodafone GmbH Düsseldorf"], _cand("b", "Vodafone GmbH (Düsseldorf)"))


def test_a_name_and_a_postcode_in_common_read_as_such():
    same = _cand("a", "VTG GMBH", city="HAMBURG", postcode="20097", lei="X")
    namesake = _cand("b", "VTG GmbH", city="Haar", postcode="85540")
    x = features(_record("VTG GmbH", same, namesake))
    assert (x["a"][AT["n_exact"]], x["a"][AT["p_postcode"]], x["a"][AT["p_town"]]) == (1, 1, 1)
    assert (x["b"][AT["p_postcode"]], x["b"][AT["p_town"]]) == (0, 0)
    assert x["a"][AT["c_exact"]] == 2


def test_a_candidate_with_no_place_leaves_its_place_unknown_never_0():
    x = features(_record("VTG GmbH", _cand("c", "VTG GmbH")))["c"]
    assert math.isnan(x[AT["p_town"]])
    assert x[AT["p_known"]] == 0


def test_an_acronym_never_stands_for_the_registrants_name():
    """"Adobe Systems Benelux bvba" (acronym "Adobe") is not Adobe Inc.: the acronym is a
    feature of its own, and the registrant's words beyond the candidate's veto it."""
    adobe = _cand("a", "ADOBE INC.", country="USA", city="San Jose", postcode="95110")
    record = _record("Adobe Systems Benelux bvba", adobe, country="USA", city="San Jose",
                     code="95110", acronym="Adobe")
    x = features(record)["a"]
    assert x[AT["n_exact"]] == 0
    assert x[AT["n_registrant_acronym"]] == 1
    assert deciding.vetoed(record, adobe, x) == "registrant_more_specific"


def _decided(record: Record, scores: dict[str, float]) -> dict[str, str]:
    short = shortlist(record)
    x = features(record)
    return {d.gmr_id: d.action for d in deciding.decide(record, short, scores, x, BARS)}


def test_one_company_at_the_registrants_postcode_is_asserted():
    vtg = _cand("a", "VTG GMBH", city="HAMBURG", postcode="20097", lei="L1")
    assert _decided(_record("VTG GmbH", vtg), {"a": 0.999}) == {"a": deciding.ASSERT}


def test_another_country_a_name_alone_and_another_postcode_are_only_proposed():
    abroad = _cand("a", "VTG GmbH", country="AUT", city="Wien", postcode="1010")
    unplaced = _cand("b", "VTG GmbH")
    moved = _cand("c", "VTG GmbH", city="Hamburg", postcode="20457", lei="L2")
    record = _record("VTG GmbH", abroad, unplaced, moved)
    x = features(record)
    assert deciding.vetoed(record, abroad, x["a"]) == "another_country"
    assert deciding.vetoed(record, unplaced, x["b"]) == "unplaced_name"
    assert deciding.vetoed(record, moved, x["c"]) == "postcode_differs"
    assert set(_decided(record, {"a": 0.999, "b": 0.999, "c": 0.999}).values()) == {
        deciding.PROPOSE}


def test_two_records_with_two_numbers_are_two_companies():
    """"TEREGA" at Pau twice, numbers of 1955 and 2012: nothing is asserted."""
    one = _cand("a", "TEREGA", country="FRA", city="PAU", postcode="64000", register="1")
    two = _cand("b", "TEREGA", country="FRA", city="PAU", postcode="64000", register="2")
    record = _record("Teréga", one, two, country="FRA", city="Pau", code="64000")
    assert deciding.ASSERT not in _decided(record, {"a": 0.999, "b": 0.999}).values()
    assert deciding.one_organisation([one, _cand("c", "TEREGA", country="FRA")])


def test_a_vat_that_is_another_companys_register_number_is_another_company():
    numbered = _cand("a", "Insta Advance Oy", country="FIN", register="1234567-1")
    mixed = _cand("b", "Insta Advance Oy", country="FIN", vat="FI01540885")
    assert not deciding.one_organisation([numbered, mixed])


def test_a_brand_without_a_legal_form_is_not_one_of_its_companies():
    family = [_cand(str(i), f"EnBW {w}", city="Stuttgart", postcode="70173", lei=f"L{i}")
              for i, w in enumerate(("AG", "Energie GmbH", "Netze GmbH", "Kommunale Beteiligungen",
                                     "Ostwürttemberg DonauRies AG"))]
    record = _record("EnBW", *family, city="Stuttgart", code="70173")
    assert deciding.brand(record, features(record))


def test_a_dump_line_reads_as_a_record():
    line = {"tr_id": "9-9", "record": record_id("9-9"), "name": "X GmbH", "name_latin": None,
            "acronym": "XG", "country": "DEU", "city": "Bonn", "postcode": "53113",
            "website": "x.de", "form": "GmbH", "category": "Companies & groups",
            "registered": "2020-01-01", "wiki": ["Q1|exact:P2657"],
            "cands": {"c1": {"name": "X GMBH", "country": "DEU", "exact": True,
                             "wiki": ["Q1|name"]}}}
    record = to_record(line)
    assert record.names == ("X GmbH",)
    assert record.candidates[0].exact
    assert features(record)["c1"][AT["q_same"]] == 1


def test_a_name_as_a_full_text_query():
    assert lucene("Bundesverband der Deutschen Industrie e.V.") == \
        "bundesverband~1 deutschen~1 industrie~1"


def test_the_shipped_model_reproduces_scikit_learn():
    shipped = ml_model.load(MODEL)
    golden = json.loads(GOLDEN.read_text())
    assert golden["model"] == MODEL.name
    assert shipped.features == FEATURES
    rows = golden["rows"]
    assert len(rows) >= 100
    assert any(v is None for row in rows for v in row["x"])
    for row in rows:
        x = [math.nan if v is None else v for v in row["x"]]
        assert shipped.probability(x) == pytest.approx(row["p"], abs=1e-9)
    th = shipped.thresholds["registrant"]
    assert 0.5 < th.candidate <= th.auto < 1.0


def test_the_shipped_model_is_the_released_one_trained_on_the_released_datasets():
    files = {f["file"]: f for f in json.loads(MANIFEST.read_text())["files"]}
    assert files[MODEL.name]["sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    trained = json.loads(MODEL.read_text())["training"]["datasets"]
    assert {d["file"] for d in trained} == {"lobbying-pool-v1.jsonl.gz",
                                           "lobbying-cases-v1.jsonl.gz",
                                           "lobbying-labels-v1.jsonl.gz"}
    for dataset in trained:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]


def test_the_lanes_decisions_go_through_the_engine():
    asserted = rule_decision("r", deciding.Decision("c", deciding.ASSERT, 0.99))
    assert (asserted.action, asserted.details, asserted.rule_name) == (
        "merge", {"force_auto_merge": True}, LANE_METHOD)
    proposed = rule_decision("r", deciding.Decision("c", deciding.PROPOSE, 0.97))
    assert (proposed.action, proposed.details) == ("flag", {"rule": LANE_METHOD})
