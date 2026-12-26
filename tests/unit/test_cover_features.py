"""cover: a TED procedure against the BASE procedures its buyer signed around it."""

import math

from src.consolidator.cover.features import FEATURES, MAX_CANDIDATES, candidates
from src.consolidator.cover.procedures import (BaseContract, BaseProcedure, Party, TedProcedure,
                                               Title, supplier_number)

BUYER = "509574513"
WINNER = "PT500326517"


def _ted(**over):
    row = {
        "key": "123456-2025", "buyer_nif": BUYER, "same_as_nifs": [], "buyer": "A. R. M., SA",
        "history_dates": ["2025-07-01"], "history_kinds": ["award"], "value": 236343.29,
        "estimated": 250000.0, "payable": 236343.29, "cpv": "98310000", "nuts": "PT300",
        "procedure": "open", "tenders": 2, "framework": False,
        "title": "Prestação de Serviços de Exploração da Lavandaria (CP 12/2025)",
        "notices": [{"title": "Prestação de Serviços de Exploração da Lavandaria (CP 12/2025)"}],
        "winners": [{"name": "CJR, LDA", "vat": WINNER, "registered_as": None, "country": "PRT"}],
    }
    row.update(over)
    return TedProcedure.of(row)


def _contract(key="base-pt:1", **over):
    row = {
        "contract_key": key, "source_procedure_id": "7256/2025", "value_eur": 236343.29,
        "signed_date": "2025-06-05", "publication_date": "2025-06-09",
        "decision_date": "2025-05-20",
        "title": "Prestação de Serviços de Exploração da Lavandaria - CP 12/2025",
        "cpv": "98310000", "nuts": "PT300", "procedure_type": "open",
        "procedure_type_raw": "Concurso público", "tenders_received": 2, "is_framework": False,
        "base_price_eur": 250000.0,
        "parties": [{"role": "winner", "name": "CJR, Lda", "vat": WINNER},
                    {"role": "named_tenderer", "name": "Mendes Gomes & Companhia, Lda.",
                     "vat": "PT511005083"}],
    }
    row.update(over)
    return BaseContract.of(row)


def _proc(pid, *contracts):
    return BaseProcedure(pid, BUYER, list(contracts) or [_contract()])


def test_vat_forms_compare_equal():
    assert supplier_number("PT 500 326 517") == supplier_number(None, "500326517", "PRT") == WINNER
    assert supplier_number("esb12345678") == "ESB12345678"
    assert supplier_number(None, "500326517", "ESP") is None
    assert supplier_number() is None


def test_a_natural_person_is_compared_by_name():
    p = Party.of({"name": "Mónica Gonçalves", "entity_kind": "NATURAL_PERSON"})
    assert p.person
    assert p.folded == "monica goncalves"


def test_title_references_skip_bare_years():
    t = Title("Aquisição 2025 - CP 12/2025, ref. 5010033938, prazo 30/8")
    assert t.references == {"12/2025", "5010033938", "30/8"}


def test_the_ted_date_is_the_first_award_notice():
    t = _ted(history_dates=["2025-03-01", "2025-07-01", "2026-01-10"],
             history_kinds=["award", "award", "modification"])
    assert str(t.date) == "2025-03-01"
    assert str(t.last_date) == "2026-01-10"
    assert not t.modification_only
    assert _ted(history_kinds=["modification"]).modification_only


def test_the_same_procurement_scores_as_one():
    pairs = candidates([_ted()], [_proc("7256/2025")])
    assert len(pairs) == 1
    pair = pairs[0]
    x = pair.x
    assert len(pair.vector()) == len(FEATURES)
    assert x["v_exact"] == 1.0
    assert x["v_sum"] == 0.0
    assert x["w_vat"] == 1.0
    assert x["w_vat_conflict"] == 0.0
    assert x["t_ref_shared"] == 1.0
    assert x["cpv_prefix"] == 8.0
    assert x["d_last"] == 26.0
    assert x["proc_same"] == 1.0
    assert x["n_cands_ted"] == 1.0
    assert x["value_rank_ted"] == 0.0
    assert math.isnan(x["value_gap_next"])


def test_lots_add_up_and_the_winners_lot_is_found():
    lots = [_contract("base-pt:1", value_eur=100000.0),
            _contract("base-pt:2", value_eur=136343.29,
                      parties=[{"role": "winner", "name": "Outra, SA", "vat": "PT501510184"}])]
    pairs = candidates([_ted()], [_proc("7256/2025", *lots)])
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.x["v_sum"] < 1e-9
    assert pair.x["n_contracts"] == 2.0
    assert abs(pair.x["v_winners"] - abs(math.log(100000.0 / 236343.29))) < 1e-9
    assert pair.x["w_cover_base"] == 0.5


def test_nothing_in_common_is_not_a_candidate():
    other = _contract(value_eur=9000.0, base_price_eur=None, title="Reparação de viaturas",
                      parties=[{"role": "winner", "name": "Auto Reparadora, Lda",
                                "vat": "PT501510184"}])
    assert not candidates([_ted()], [_proc("1/2025", other)])


def test_outside_the_window_is_not_a_candidate():
    late = _contract(signed_date="2027-01-01", publication_date="2027-01-02")
    assert not candidates([_ted()], [_proc("1/2027", late)])


def test_competition_ranks_the_nearest_value_first():
    near = _proc("1/2025", _contract("base-pt:1"))
    far = _proc("2/2025", _contract("base-pt:2", value_eur=200000.0))
    pairs = {p.base.proc_id: p.x for p in candidates([_ted()], [far, near])}
    assert pairs["1/2025"]["value_rank_ted"] == 0.0
    assert pairs["2/2025"]["value_rank_ted"] == 1.0
    assert pairs["1/2025"]["value_gap_next"] > 0 > pairs["2/2025"]["value_gap_next"]
    assert pairs["1/2025"]["n_cands_ted"] == 2.0


def test_at_most_max_candidates_per_ted_procedure():
    procs = [_proc(f"{i}/2025", _contract(f"base-pt:{i}")) for i in range(MAX_CANDIDATES + 5)]
    assert len(candidates([_ted()], procs)) == MAX_CANDIDATES
