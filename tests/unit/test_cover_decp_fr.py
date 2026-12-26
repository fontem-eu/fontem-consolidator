"""The cover matcher on France's DECP: SIRENs, lots that come as several
groups, and the reads keyed by SIREN."""

import asyncio
import math

import pytest

from src.consolidator.cover import graph
from src.consolidator.cover.decide import Decision, choose, lots_of_one_award
from src.consolidator.cover.features import candidates
from src.consolidator.cover.procedures import (BaseContract, BaseProcedure, TedProcedure,
                                               siren, supplier_number)
from src.consolidator.cover.registers import BASE_PT, DECP_FR, of_contract
from src.consolidator.cover.write import relationship_rows
from tests.unit.test_candidates_route import _stub_session

PARIS = "217500016"
TITLE = "Réfection des chaussées du boulevard périphérique"


@pytest.mark.parametrize("raw,number", [
    ("21750001600019", PARIS), ("217 500 016 00019", PARIS), (PARIS, PARIS),
    ("FR62217500016", PARIS), ("2175000160001", PARIS),     # TED lost the last digit
    ("57038", None), ("778151945", None), (None, None), ("000000000", None)])
def test_a_french_buyers_siren(raw, number):
    assert siren(raw) == number


def test_a_french_suppliers_number_is_its_siren_however_it_is_written():
    assert {supplier_number(None, "329338883", "FRA"), supplier_number("FR70329338883"),
            supplier_number(None, "329 338 883 00031", "FRA"), supplier_number("FR329338883"),
            supplier_number("32933888300031", None, "FRA")} == {"FR329338883"}
    assert supplier_number("DE129314192", None, "DEU") == "DE129314192"


def _ted(**over):
    row = {"key": "t1", "buyer_nif": "21750001600019", "same_as_nifs": [],
           "buyer": "Ville de Paris",
           "history_dates": ["2024-06-01"], "history_kinds": ["award"], "value": 900_000.0,
           "cpv": "45233141", "title": TITLE, "notices": [], "framework": False,
           "winners": [{"name": "COLAS", "country": "FRA"}, {"name": "Eurovia", "country": "FRA"}]}
    return TedProcedure.of({**row, **over}, DECP_FR.number)


def _lot(n, winner="Colas France", signed="2024-04-15", **over):
    return BaseContract.of({
        "contract_key": f"decp-fr:{PARIS}00019L{n}_45", "value_eur": 300_000.0,
        "signed_date": signed, "title": f"{TITLE} - Lot {n}", "cpv": "45233141",
        "procedure_type_raw": "Appel d'offres ouvert", "contract_type": "Travaux",
        "winners": [{"name": winner, "country": "FRA"}], **over})


def _proc(pid, *lots):
    return BaseProcedure(pid, PARIS, list(lots))


def test_a_lot_under_the_ted_title_is_a_candidate():
    ted = _ted()
    assert ted.buyer_nifs == {PARIS}
    pairs = candidates([ted], [_proc("p", _lot(1), _lot(2, "Eurovia"))])
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.x["t_contain"] == 1.0
    assert pair.x["w_cover_ted"] == 1.0
    assert pair.x["base_call_off"] == 0.0
    order = _proc("q", _lot(1, contract_type="Travaux (marché subséquent)"))
    assert candidates([ted], [order])[0].x["base_call_off"] == 1.0


def _pairs(ted, *procs):
    return {p.base.proc_id: p.x for p in candidates([ted], list(procs))}


def test_a_notice_for_one_lot_is_told_from_the_others():
    lot_8 = _ted(title=f"{TITLE} - Lot 8")
    x = _pairs(lot_8, _proc("8", _lot(8)), _proc("6", _lot(6)))
    assert (x["8"]["t_lot_same"], x["8"]["t_lot_conflict"], x["8"]["t_exact"]) == (1.0, 0.0, 1.0)
    assert (x["6"]["t_lot_same"], x["6"]["t_lot_conflict"], x["6"]["t_exact"]) == (0.0, 1.0, 0.0)
    assert x["6"]["t_root_exact"] == 1.0
    assert x["8"]["title_gap_ted"] > 0 > x["6"]["title_gap_ted"]
    whole = _pairs(_ted(), _proc("8", _lot(8)))["8"]
    assert math.isnan(whole["t_lot_conflict"])
    assert math.isnan(whole["title_gap_ted"])


def test_the_same_contract_a_year_earlier_is_the_farther_twin():
    title = {"title": TITLE}
    x = _pairs(_ted(), _proc("now", _lot(1, **title)),
               _proc("before", _lot(1, signed="2023-05-01", **title)))
    assert x["now"]["date_gap_twin"] > 300
    assert x["before"]["date_gap_twin"] < -300
    named = _pairs(_ted(title=f"{TITLE} 2024"), _proc("p", _lot(1, title=f"{TITLE} 2023")))["p"]
    assert named["t_year_conflict"] == 1.0


def test_a_price_with_and_without_vat():
    assert _pairs(_ted(value=250_000.0), _proc("p", _lot(1)))["p"]["v_vat"] == 1.0
    assert _pairs(_ted(value=260_000.0), _proc("p", _lot(1)))["p"]["v_vat"] == 0.0
    assert math.isnan(_pairs(_ted(value=None), _proc("p", _lot(1)))["p"]["v_vat"])


def test_another_notice_that_fits_the_contract_better():
    mine, other = _ted(title=f"{TITLE} - Lot 1"), _ted(key="t2", title=f"{TITLE} - Lot 2")
    by_ted = {p.ted.key: p.x for p in candidates([mine, other], [_proc("p", _lot(1))])}
    assert by_ted["t1"]["title_rank_base"] == 0.0
    assert by_ted["t2"]["title_rank_base"] == 1.0
    assert by_ted["t1"]["title_gap_base"] > 0 > by_ted["t2"]["title_gap_base"]


def test_each_model_reads_its_own_features():
    assert DECP_FR.features[:len(BASE_PT.features)] == BASE_PT.features
    pair = candidates([_ted()], [_proc("p", _lot(1, winners=[]))])[0]
    assert len(pair.vector()) == len(BASE_PT.features)
    assert dict(zip(DECP_FR.features, pair.vector(DECP_FR.features)))["w_missing"] == 1.0


def test_when_two_groups_are_lots_of_one_award():
    a = _proc("a", _lot(1))
    assert lots_of_one_award(a, _proc("b", _lot(2, "Eurovia", "2024-05-02")))
    assert lots_of_one_award(a, _proc("b", _lot(2)))                       # one firm, two lots
    assert not lots_of_one_award(a, _proc("b", _lot(1)))                   # the same lot twice
    assert not lots_of_one_award(a, _proc("b", _lot(2, "Eurovia", "2025-04-15")))
    assert not lots_of_one_award(a, _proc("b", _lot(2, signed=None)))


def test_lots_of_one_award_are_asserted_together_and_two_years_are_not():
    scored = [("a", "t1", 0.97), ("b", "t1", 0.96), ("b", "t2", 0.1)]
    assert choose(scored, 0.9, 0.5, lambda a, b: True) == {
        ("a", "t1"): ("assert", 0.0), ("b", "t1"): ("assert", 0.1)}
    assert {v[0] for v in choose(scored, 0.9, 0.5, lambda a, b: False).values()} == {"propose"}


def test_an_edge_says_which_model_decided_it():
    rows = relationship_rows([Decision("assert", key, "t1", "p", 0.99, 0.0)
                              for key in ("decp-fr:1", "base-pt:1")])
    assert [r["properties"]["method"] for r in rows] == [DECP_FR.method, BASE_PT.method]
    assert of_contract("123-2024") is BASE_PT


def test_a_french_buyer_is_read_by_its_siren():
    ted = {"key": "t1", "buyer_nif": "57038", "same_as_nifs": [], "buyer": "Ville",
           "title": TITLE, "notices": [], "winners": []}
    contract = {"contract_key": f"decp-fr:{PARIS}1", "source_procedure_id": "p", "title": TITLE,
                "signed_date": "2024-04-15"}
    driver = _stub_session([[ted], [{"k": contract, "winners": [], "bidders": [],
                                     "covered_by": [], "proposed": []}]])
    buyer = asyncio.run(graph.read_buyer(driver, PARIS, DECP_FR))
    assert [t.key for t in buyer.teds] == ["t1"]
    assert buyer.bases[0].proc_id == "p"
    session = driver.session.return_value.__aenter__.return_value
    for call in session.run.call_args_list:
        assert call.kwargs["prefix"] == f"decp-fr:{PARIS}"
        assert call.kwargs["number"] == PARIS


def test_buyers_are_the_numbers_that_pass_the_registers_check():
    driver = _stub_session([[{"number": PARIS}, {"number": "330 763 7"}]])
    assert asyncio.run(graph.buyers(driver, DECP_FR)) == [PARIS]
