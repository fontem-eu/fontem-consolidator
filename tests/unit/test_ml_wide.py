"""The wide context (model v4): profile fields and the pair features built on them.

A missing fact on either side must read as NaN -- "unknown" -- never as 0,
which the trees would take for "different". The cases: a GLEIF record with a
NUTS-3 seat against a TED supplier working there, an acronym against the
name it abbreviates, a consortium partner that is the other side itself.
"""

import math

import pytest

from src.consolidator.ml.context import wide_profile
from src.consolidator.ml.features import (FEATURES_V2, FEATURES_V4, WIDE_FEATURES,
                                          pair_features_v2, pair_features_v4)
from src.consolidator.ml.profile import Profile, from_contracts

ROWS = [
    {"key": "k1", "buyer": "b1", "nuts": "IE053", "cpv": "24000000", "year": "2025",
     "value": 20000.0, "title": "Supply of AdBlue to depots", "procedure": "open", "tenders": 3,
     "framework": True, "eu": False, "single": False, "partners": ["p1"]},
    {"key": "k2", "buyer": "b1", "nuts": "IE053", "cpv": "24000000", "year": "2023",
     "value": 80000.0, "title": "AdBlue deliveries, lot 2", "procedure": "open", "tenders": 1,
     "framework": False, "eu": None, "single": True, "partners": []},
]


def _x(a: Profile, b: Profile) -> dict[str, float]:
    return dict(zip(FEATURES_V4, pair_features_v4(a, b)))


def _nan(v: float) -> bool:
    return isinstance(v, float) and math.isnan(v)


def test_contracts_give_titles_procedures_prices_partners_and_tenders():
    p = from_contracts("Euroblue Ltd", "IRL", ROWS)
    assert p.titles == ("Supply of AdBlue to depots", "AdBlue deliveries, lot 2")
    assert p.procedures == {"open": 2}
    assert p.tenders_median == 2.0
    assert p.framework_share == 0.5
    assert p.single_bidder_share == 0.5
    assert p.eu_share == 0.0  # one contract states it, the other does not
    assert p.value_min == pytest.approx(math.log10(20000.0))
    assert p.value_max == pytest.approx(math.log10(80000.0))
    assert p.partners == {"p1": 1}
    assert p.tenders == ("k1", "k2")


def test_the_wide_fields_round_trip_and_stay_out_of_older_rows():
    p = wide_profile("IRL", [{"gmr_id": "a", "name": "Euroblue Ltd", "postal_code": "T12 T266",
                              "city": "Cork", "legal_form": "MNQ7"}], ROWS,
                     {"bids": ["k9"], "seats": ["IE053"], "wiki": ["Q1"], "listings": []})
    assert Profile.from_json(p.to_json()) == p
    assert p.tenders == ("k1", "k2", "k9")  # won, then lost
    assert set(Profile("x").to_json()) == {"name", "country", "buyers", "buyer_contracts", "nuts",
                                           "cpv", "years", "value_median", "contracts"}


def test_without_context_keeps_the_register_and_drops_the_contracts():
    p = wide_profile("IRL", [{"gmr_id": "a", "name": "Euroblue Ltd", "postal_code": "T12 T266"}],
                     ROWS, {"seats": ["IE053"], "wiki": ["Q1"]})
    bare = p.without_context()
    assert not bare.has_context
    assert not bare.titles
    assert not bare.partners
    assert not bare.tenders
    assert bare.tenders_median is None
    assert bare.seats == ("IE053",)
    assert bare.postal_codes == ("T12 T266",)
    assert bare.wiki == ("Q1",)


def test_v4_extends_v2_column_for_column():
    a = from_contracts("Euroblue Ltd", "IRL", ROWS)
    b = from_contracts("EUROBLUE LIMITED", "IRL", ROWS[:1])
    x = pair_features_v4(a, b)
    assert FEATURES_V4 == FEATURES_V2 + WIDE_FEATURES
    assert len(x) == len(FEATURES_V4)
    v2 = pair_features_v2(a, b, closest=False)
    assert all((_nan(u) and _nan(v)) or u == v for u, v in zip(x, v2))


def test_a_side_without_a_fact_is_unknown_not_different():
    x = _x(from_contracts("Euroblue Ltd", "IRL", ROWS), Profile("Euroblue Limited", "IRL"))
    for name in ("seat_in_places", "wiki_same", "wiki_conflict",
                 "title_word_cos", "title_char3_jac", "tenders_gap", "value_overlap",
                 "partner_jac", "co_awarded", "tender_shared", "first_year_gap"):
        assert _nan(x[name]), name


def test_the_same_trade_reads_as_the_same_trade():
    a = from_contracts("Euroblue Ltd", "IRL", ROWS)
    same = from_contracts("Euroblue Limited", "IRL", [{**ROWS[0], "key": "k5", "partners": []}])
    other = from_contracts("Euroblue Cleaning Ltd", "IRL",
                           [{**ROWS[0], "key": "k6", "title": "Office cleaning services",
                             "partners": []}])
    assert _x(a, same)["title_word_cos"] > 0.5 > _x(a, other)["title_word_cos"]
    assert _x(a, same)["title_char3_jac"] > _x(a, other)["title_char3_jac"]


def test_a_registered_seat_where_the_other_side_works():
    gleif = wide_profile("IRL", [{"gmr_id": "g", "name": "Euroblue Limited",
                                  "postal_code": "T12 T266", "city": "Cork"}], [],
                         {"seats": ["IE053"], "wiki": ["Q1"]})
    ted = from_contracts("Euroblue Ltd", "IRL", ROWS)  # works in IE053
    assert _x(gleif, ted)["seat_in_places"] == 1.0


def test_wikidata_agrees_or_conflicts():
    a = wide_profile("IRL", [{"gmr_id": "g", "name": "Euroblue Limited"}], [], {"wiki": ["Q1"]})
    b = wide_profile("IRL", [{"gmr_id": "h", "name": "Euroblue Ltd"}], [], {"wiki": ["Q2"]})
    assert _x(a, b)["wiki_same"] == 0.0
    assert _x(a, b)["wiki_conflict"] == 1.0
    assert _x(a, a)["wiki_same"] == 1.0
    assert _x(a, a)["wiki_conflict"] == 0.0


def test_register_facts_on_both_sides_are_not_features():
    """Only GLEIF holds them, and two GLEIF records hold two LEIs -- vetoed
    before scoring; as features they would only learn how negatives were drawn."""
    for name in ("seat_eq", "postal_eq", "city_eq", "lf_code_eq", "listing_same", "ids_min"):
        assert name not in FEATURES_V4


def test_a_seat_in_the_same_region_counts_half():
    gleif = wide_profile("IRL", [{"gmr_id": "g", "name": "Euroblue Limited"}], [],
                         {"seats": ["IE051"]})
    assert _x(gleif, from_contracts("Euroblue Ltd", "IRL", ROWS))["seat_in_places"] == 0.5


def test_an_acronym_matches_the_name_it_abbreviates():
    x = _x(Profile("CGD", "PRT"), Profile("Caixa Geral de Depósitos, S.A.", "PRT"))
    assert x["initials_match"] == 1.0
    other = _x(Profile("CGT", "PRT"), Profile("Caixa Geral de Depósitos", "PRT"))
    assert other["initials_match"] == 0.0


def test_partners_shared_tenders_and_co_awards():
    a = Profile(**{**from_contracts("Euroblue Ltd", "IRL", ROWS).__dict__, "member_ids": ("a",)})
    rows_b = [{**ROWS[0], "key": "k1", "partners": ["p1", "a"]}]
    b = Profile(**{**from_contracts("Euroblue Ltd JV", "IRL", rows_b).__dict__,
                   "member_ids": ("b",)})
    x = _x(a, b)
    assert x["co_awarded"] == 1.0  # b won a contract together with a: a consortium
    assert x["tender_shared"] == 1.0
    assert x["partner_shared"] == 1.0


@pytest.mark.parametrize("a,b,joint,branch", [
    ("Konsorcjum Farmacol S.A. i Farmacol DS", "Farmacol S.A.", 1.0, 0.0),
    ("RTI Proger S.p.A. - Trentino Progetti", "Proger S.p.A.", 1.0, 0.0),
    ("Euroimmun Polska Sp. z o.o. Oddział Wrocław", "Euroimmun Polska Sp. z o.o.", 0.0, 1.0),
    ("Siemens Healthcare, S.L.U. Sucursal en España", "Siemens Healthcare SL", 0.0, 1.0),
    ("SHIMADZU HmbH organizační složka", "Shimadzu Handels GmbH", 0.0, 1.0),
    ("Euroblue Ltd", "Euroblue Limited", 0.0, 0.0),
])
def test_joint_bids_and_branches_are_counted_per_side(a, b, joint, branch):
    x = _x(Profile(a, "POL"), Profile(b, "POL"))
    assert (x["joint_sides"], x["branch_sides"]) == (joint, branch)
