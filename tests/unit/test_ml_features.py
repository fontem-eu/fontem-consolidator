"""Pair features and profiles for the company-match model.

These run on both sides of the model: the training scripts and the rule.
The cases below are the ones that went wrong in the data: "S. L. U." left a
stray "u" in the name, Latvian and Lithuanian long legal forms were read as
words, "Spółka" folded to "społka", and a holding and its operating company
looked identical once legal forms were stripped.
"""

import math
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.consolidator.ml.features import (
    CONTEXT_FEATURES,
    FEATURES,
    fold,
    pair_features,
    parse,
    same_name,
    token_set,
)
from src.consolidator.ml.profile import Profile, from_contracts, load_profiles


def _f(a: Profile, b: Profile) -> dict[str, float]:
    return dict(zip(FEATURES, pair_features(a, b)))


@pytest.mark.parametrize("raw,folded", [
    ("Sanofi-Aventis, S.A.", "sanofi aventis s a"),
    ("Polgen Spółka", "polgen spolka"),
    ("Kauno švara", "kauno svara"),
    ("„Кюбико“ ЕООД", "кюбико еоод"),
    ("Ørsted A/S", "orsted a s"),
])
def test_fold(raw, folded):
    assert fold(raw) == folded


@pytest.mark.parametrize("name,core,forms", [
    ("Cepheid Iberia, S. L. U.", ["cepheid", "iberia"], {"sl"}),
    ("CEPHEID IBERIA SL", ["cepheid", "iberia"], {"sl"}),
    ('Sabiedrība ar ierobežotu atbildību "INTRAC Latvija"', ["intrac", "latvija"], {"sia"}),
    ('SIA "INTRAC Latvija"', ["intrac", "latvija"], {"sia"}),
    ("Uždaroji akcinė bendrovė „Biometrija“", ["biometrija"], {"uab"}),
    ("Polgen Spółka z ograniczoną odpowiedzialnością", ["polgen"], {"spzoo"}),
    ("Galp Energia, SGPS, S.A.", ["galp", "energia"], {"sgps", "sa"}),
    ("Martins & Filhos, S.A.", ["martins", "filhos"], {"sa"}),
])
def test_parse_finds_legal_forms(name, core, forms):
    _, got_core, got_forms = parse(name)
    assert got_core == core
    assert got_forms == forms


def test_a_legal_form_word_inside_a_name_is_a_word():
    # "sa" mid-name, five tokens from the end, is not a legal form.
    _, core, forms = parse("Casa Sa Nostra Ristorante Pizzeria Bar")
    assert "sa" in core
    assert not forms


def test_a_lone_legal_form_is_not_stripped_to_nothing():
    _, core, forms = parse("SA")
    assert core == ["sa"]
    assert not forms


def test_holding_and_operating_company_differ_on_legal_form():
    f = _f(Profile("Galp Energia, SGPS, S.A."), Profile("Galp Energia, S.A."))
    assert f["c_ratio"] == 100  # identical cores
    assert f["lf_conflict"] == 1.0
    assert f["lf_holding"] == 1.0


def test_number_guard_is_the_rule_guard():
    assert _f(Profile("Sector 2 Bucuresti"), Profile("Sector 6 Bucuresti"))["num_conflict"] == 1.0
    assert _f(Profile("Acme Lote 3"), Profile("Acme Lote 4"))["num_conflict"] == 0.0


def test_same_name_and_token_set_gate():
    assert same_name("ACME, S.A.", "acme s a")
    assert not same_name("ACME SA", "ACME Lda")
    assert token_set("Acme Portugal", "ACME PORTUGAL, LDA") == 100


def test_no_context_on_either_side_is_missing_not_zero():
    with_contracts = from_contracts("Acme", "PRT", _contracts(
        ("b1", 2, "PT170", "45000000", "2025", 1000)))
    f = _f(with_contracts, Profile("Acme Lda", "PRT"))
    assert f["ctx_both"] == 0.0
    for name in CONTEXT_FEATURES[1:]:
        assert math.isnan(f[name]), name


def _contracts(*rows):
    keys = ("buyer", "buyer_contracts", "nuts", "cpv", "year", "value")
    return [dict(zip(keys, r)) for r in rows]


def test_context_features_compare_buyers_places_sectors_years_prices():
    a = from_contracts("Acme", "PRT", _contracts(
        ("b1", 2, "PT170", "45210000", "2024", 1000),
        ("b2", 100, "PT11A", "45000000", "2025", 1000)))
    b = from_contracts("ACME Lda", "PRT", _contracts(
        ("b1", 2, "PT170", "45110000", "2025", 100000),
        ("b3", 9, "PT16E", "45330000", "2025", 100000)))
    f = _f(a, b)
    assert f["ctx_both"] == 1.0
    assert f["cp_jac"] == pytest.approx(1 / 3)
    assert f["cp_shared"] == 1.0
    assert f["cp_adamic"] == pytest.approx(1 / math.log(3))  # b1 signed 2 contracts
    assert f["nuts_jac"] == pytest.approx(1 / 3)
    assert f["nuts2_jac"] == pytest.approx(1 / 3)  # PT17 + PT11 vs PT17 + PT16
    assert f["cpv_top_eq"] == 1.0  # division 45 on both sides
    assert f["year_jac"] == pytest.approx(1 / 2)
    assert f["value_gap"] == pytest.approx(2.0)  # log10 1000 vs log10 100000


def test_profile_aggregation_and_round_trip():
    p = from_contracts("Acme", "PRT", _contracts(
        ("b1", 5, "PT170", "452100001", "2024", 100), ("b1", 5, None, None, None, 0),
        (None, None, "PT170", "45210000", "2025", None)))
    assert p.contracts == 3
    assert p.buyers == {"b1": 2}
    assert p.buyer_contracts == {"b1": 5}
    assert p.cpv == {"45210000": 2}  # truncated to 8 digits
    assert p.nuts == {"PT170": 2}
    assert p.years == {"2024": 1, "2025": 1}
    assert p.value_median == pytest.approx(2.0)  # zero and missing prices ignored
    assert Profile.from_json(p.to_json()) == p
    assert not p.without_context().has_context


class _Result:
    def __init__(self, records):
        self._records = records

    def __aiter__(self):
        self._it = iter(self._records)  # pylint: disable=attribute-defined-outside-init
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _driver(records):
    session = AsyncMock()
    session.run = AsyncMock(return_value=_Result(records))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    return driver, session


@pytest.mark.asyncio
async def test_load_profiles_reads_once_and_aggregates():
    rows = [{"id": "A", "name": "Acme", "country": "PRT", "contracts": [
        {"buyer": "b1", "buyer_contracts": 3, "nuts": "PT170", "cpv": "45000000",
         "year": "2025", "value": 100.0}]},
            {"id": "G", "name": None, "country": "PRT", "contracts": []}]
    driver, session = _driver(rows)
    got = await load_profiles(driver, "neo4j", ["A", "G"], max_contracts=7)
    assert session.run.await_count == 1
    assert session.run.call_args.kwargs == {"ids": ["A", "G"], "max_contracts": 7}
    assert driver.session.call_args.kwargs == {"database": "neo4j"}
    assert got["A"].buyers == {"b1": 1}
    assert got["A"].contracts == 1
    assert got["G"].name == ""
    assert not got["G"].has_context


@pytest.mark.asyncio
async def test_load_profiles_without_ids_reads_nothing():
    driver, session = _driver([])
    assert await load_profiles(driver, None, [], max_contracts=7) == {}
    assert session.run.await_count == 0
