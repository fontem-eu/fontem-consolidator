"""exact_register_number_match (gitops#782, Zucman Z15).

Pins: a nationwide register number links two records in its country; a
VAT that embeds the number links either way; elsewhere the number must sit
in the same register; funds, branches, annulled records and two LEIs are
left alone; a disagreeing identifier and a number several LEIs carry are
only flagged.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator import identifiers
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.register_number import (
    ExactRegisterNumberMatch,
    basis,
    looks_like_consortium,
)

LEI_A = "529900WTOG7RHO5TCH58"
LEI_B = "529900PC9XG1KHIJD788"


# ── identifiers ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("iso3, raw, expected", [
    ("LVA", "40003272411", "40003272411"),
    ("LVA", "000301757", None),               # pre-1991 numbering, not the register's shape
    ("LVA", "10101012345", None),             # a natural person's personal code
    ("POL", "0000123456", "0000123456"),      # KRS
    ("POL", "8271251882", None),              # a NIP, as GLEIF's CEIDG records carry it
    ("BEL", "403.199.702", "0403199702"),     # 9-digit form, padded
    ("FIN", "0112038-9", "01120389"),
    ("SWE", "556036-0793", "5560360793"),
    ("FRA", "552 081 317", "552081317"),
    ("FRA", "55208131700048", None),          # a SIRET names an establishment
    ("EST", "10137319", "10137319"),
    ("DEU", "HRB 248791", None),              # numbers per court: no nationwide space
    ("CZE", None, None),
])
def test_national_register_number(iso3, raw, expected):
    assert identifiers.national_register_number(iso3, raw) == expected


@pytest.mark.parametrize("iso3, number, vats", [
    ("LVA", "40003272411", ["LV40003272411"]),
    ("SWE", "5560360793", ["SE556036079301"]),
    ("FRA", "303265045", ["FR40303265045"]),
    ("FRA", "552120222", ["FR27552120222"]),
    ("CZE", "45274649", ["CZ45274649"]),
    ("BEL", "0403199702", ["BE0403199702"]),
    ("EST", "10137319", []),                  # Estonia issues VAT numbers separately
    ("POL", "0000123456", []),
])
def test_vats_embedding_register(iso3, number, vats):
    assert identifiers.vats_embedding_register(iso3, number) == vats


def test_registered_as_forms_print_the_register_s_spellings():
    assert identifiers.registered_as_forms("01120389", "FIN") == ["01120389", "0112038-9"]
    assert identifiers.registered_as_forms("0403199702", "BEL") == [
        "0403199702", "0403.199.702", "403199702"]
    assert identifiers.registered_as_forms(" HRB 248791 ", "DEU") == ["HRB 248791", "HRB248791"]


# ── basis ───────────────────────────────────────────────────────────────

def _co(**props):
    return {"country": "LVA", "name": 'SIA "Interlux"', **props}


def test_a_nationwide_number_is_one_person():
    gleif = _co(registered_as="40003272411", lei=LEI_A, registered_at="RA000423")
    assert basis(_co(registered_as="40003272411"), gleif) == "national_number"


def test_a_vat_that_embeds_the_number_is_one_person_either_way():
    register = _co(registered_as="40003272411")
    supplier = _co(vat="LV40003272411")
    assert basis(register, supplier) == "vat_embeds_register"
    assert basis(supplier, register) == "vat_embeds_register"


def test_two_countries_are_two_numbering_spaces():
    assert basis(_co(registered_as="12345678", country="CZE"),
                 _co(registered_as="12345678", country="SVK")) is None


def test_a_court_number_needs_its_court():
    hrb = {"country": "DEU", "registered_as": "HRB 248791"}
    spaced, packed = {**hrb, "registered_at": "RA000304"}, {**hrb, "registered_as": "HRB248791"}
    assert basis(spaced, {**packed, "registered_at": "RA000304"}) == "same_register"
    assert basis({**hrb, "registered_at": "RA000304"}, {**hrb, "registered_at": "RA000250"}) is None
    assert basis({**hrb, "registered_at": "RA000304"}, hrb) is None
    assert basis({**hrb, "registered_at": "RA888888"}, {**hrb, "registered_at": "RA888888"}) is None


def test_a_number_without_the_register_s_shape_names_nothing():
    assert basis(_co(registered_as="000301757"), _co(registered_as="000301757")) is None


# ── resolve ─────────────────────────────────────────────────────────────

RULE = ExactRegisterNumberMatch()


async def _resolve(a: dict, b: dict, leis: int = 1):
    entity = Entity("Company", "gmr-A", a)
    candidate = Candidate(Entity("Company", "gmr-B", b), {"basis": basis(a, b), "leis": leis})
    return await RULE.resolve(entity, candidate)


@pytest.mark.asyncio
async def test_merges_a_register_company_into_its_lei_record():
    d = await _resolve(_co(registered_as="40003272411"),
                       _co(registered_as="40003272411", lei=LEI_A, entity_kind="GENERAL"))
    assert d.action == "merge"
    assert d.confidence == 0.99
    assert d.details["basis"] == "national_number"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["FUND", "BRANCH"])
async def test_a_fund_or_branch_borrows_its_number(kind):
    d = await _resolve(_co(registered_as="40003272411"),
                       _co(registered_as="40003272411", lei=LEI_A, entity_kind=kind))
    assert d.action == "noop"
    assert d.details["skipped"] == "fund_or_branch"


@pytest.mark.asyncio
async def test_two_leis_are_two_legal_entities():
    d = await _resolve(_co(registered_as="40003272411", lei=LEI_B),
                       _co(registered_as="40003272411", lei=LEI_A))
    assert d.action == "noop"
    assert d.details["skipped"] == "two_leis"


@pytest.mark.asyncio
async def test_an_annulled_lei_record_is_left_alone():
    d = await _resolve(_co(registered_as="40003272411"),
                       _co(registered_as="40003272411", lei=LEI_A, registration_status="ANNULLED"))
    assert d.action == "noop"
    assert d.details["skipped"] == "annulled_lei"


@pytest.mark.asyncio
async def test_a_disagreeing_vat_is_flagged():
    d = await _resolve(_co(registered_as="40003272411", vat="LV40003272411"),
                       _co(registered_as="40003272411", vat="LV50003578531"))
    assert d.action == "flag"
    assert d.details["conflict"] is True


@pytest.mark.asyncio
async def test_names_that_share_no_word_go_to_review():
    """A rename and a VAT copied from the wrong supplier look the same."""
    d = await _resolve(_co(name='SIA "Tet"', vat="LV40003052786"),
                       _co(name='Sabiedrība ar ierobežotu atbildību "Lattelecom"',
                           registered_as="40003052786"))
    assert d.action == "flag"
    assert d.details["names_differ"] is True
    assert d.confidence == 0.95


@pytest.mark.asyncio
async def test_a_former_name_among_the_aliases_counts():
    d = await _resolve(_co(name="Lattelecom SIA", registered_as="40003052786"),
                       _co(name='SIA "Tet"', aliases=["Lattelecom"], registered_as="40003052786",
                           lei=LEI_A))
    assert d.action == "merge"


@pytest.mark.asyncio
async def test_legal_forms_and_generic_words_are_no_shared_word():
    d = await _resolve(_co(name="Baltic Holding Group SIA", registered_as="40003707863"),
                       _co(name='AS "Nordic Group"', vat="LV40003707863"))
    assert d.action == "flag"
    d = await _resolve(_co(name='Sabiedrība ar ierobežotu atbildību "RERE 04"',
                           registered_as="40003707863"),
                       _co(name='SIA "RERE MEISTARI"', registered_as="40003707863", lei=LEI_A))
    assert d.action == "merge"
    # The same pair on a VAT a buyer typed in is only proposed: not close.
    d = await _resolve(_co(name='Sabiedrība ar ierobežotu atbildību "RERE 04"',
                           registered_as="40003707863"),
                       _co(name='SIA "RERE MEISTARI"', vat="LV40003707863"))
    assert d.action == "flag"
    assert d.details["typed_vat"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("bid", [
    'PS "Vanpro un Nordserviss" biedrs SIA "Nordserviss"',
    'SIA "Vanpro" un SIA "Nordserviss"',
    "Konsorcijs Vanpro",
    "SM VINCENT PIRONT - HD SYSTEMS - BESIX - WUST",
    "THV Vanpro - Nordserviss",
    "Vanpro SIA; Nordserviss, gestores",
    "Vanpro Oy / Lapin Liikuntaklinikka Oy",
    "TM A. Cocquyt bvba-Audebo nv",
    "RTC Hitachi Energy Sweden AB - Hitachi Energy Italy S.p.A.",
    "AM De Graeve - Duchêne",
    "Asocierea OMLS formată din Thales Las France SAS – lider și Vanpro",
    "Společnost společníků Technodat Elektro, s.r.o., EGEM s.r.o.",
    "2Point Oy, muut osa-alueeseen valitut toimittajat liitteessä",
])
async def test_a_joint_bid_is_not_its_member(bid):
    d = await _resolve(_co(name=bid, vat="LV40003707863"),
                       _co(name='SIA "VANPRO"', registered_as="40003707863", lei=LEI_A))
    assert d.action == "flag"
    assert d.details["consortium"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("x, y", [
    ('Sabiedrība ar ierobežotu atbildību "4.A"', "4.A, Sabiedrība ar ierobežotu atbildību"),
    ("SIA GK Capital", 'SIA "GK Capital"'),
    ('SIA "Skonto Plan Ltd"', 'SIA "Skonto Plan Ltd"'),      # two forms, one firm
    ('Sabiedrība ar ierobežotu atbildību "EZERMAĻI-3"', "SIA Ezermaļi3"),
])
async def test_short_or_generic_names_compare_whole(x, y):
    d = await _resolve(_co(name=x, registered_as="40203054370"),
                       _co(name=y, registered_as="40203054370", lei=LEI_A))
    assert d.action == "merge"


@pytest.mark.asyncio
async def test_an_lei_record_does_not_take_a_number_another_lei_carries():
    """Shared, 2026-11-23: two LEIs of "Premier Restaurants Latvia" each
    merged the one register company, joining both LEIs in one cluster."""
    d = await _resolve(_co(registered_as="40003189347", lei=LEI_A),
                       _co(registered_as="40003189347"), leis=2)
    assert d.action == "flag"
    assert d.details["ambiguous"] == "number_on_several_leis"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "Rauta-Tomi Oy / K-Rauta Kouvola",          # a company and its trading name
    "TV-Sävel Oy Euronics",                     # TV is no joint-bid form
    "Ernst & Young Advisory SAS",
    "Oy Paulig Finland Ab",                     # two forms, one bilingual firm
    "M&S Åstrand Oy/K-rauta Vantaanportti",
    'SM Base, SIA',                             # a firm called "SM Base"
    'PS "Būvnieks"',                            # one registered partnership
    "Bayer SA/NV",                              # a bilingual legal form
    "Avanade Belgium SPRL/BVBA",
    "Kick and Rush SA/NV",                      # the "and" is the firm's name
    "BURO II & ARCHI + I BV CVBA",
])
async def test_one_firm_s_names_are_no_joint_bid(name):
    assert not looks_like_consortium({"name": name})


@pytest.mark.asyncio
async def test_a_typed_vat_needs_a_close_name():
    """Prod, 2026-11-24: a group sibling's VAT keeps the brand."""
    d = await _resolve(_co(name="Lonza Sales AG", vat="LV40003707863"),
                       _co(name="LONZA VERVIERS", registered_as="40003707863", lei=LEI_A))
    assert d.action == "flag"
    assert d.details["typed_vat"] is True


@pytest.mark.asyncio
async def test_a_typed_vat_with_a_former_name_merges():
    d = await _resolve(_co(name="Caternet Finland Oy", vat="LV40003707863"),
                       _co(name="Apetit Ruoka Oy", aliases=["Caternet Finland Oy"],
                           registered_as="40003707863", lei=LEI_A))
    assert d.action == "merge"


@pytest.mark.asyncio
async def test_a_register_number_keeps_its_looser_name_check():
    """Both sides official: a rename that shares a word still merges."""
    d = await _resolve(_co(name="Lonza Sales SIA", registered_as="40003707863"),
                       _co(name="LONZA VERVIERS", registered_as="40003707863", lei=LEI_A))
    assert d.action == "merge"


@pytest.mark.asyncio
async def test_a_number_several_leis_carry_is_flagged():
    d = await _resolve(_co(registered_as="40003272411"),
                       _co(registered_as="40003272411", lei=LEI_A), leis=2)
    assert d.action == "flag"
    assert d.details["ambiguous"] == "number_on_several_leis"


# ── find_candidates ─────────────────────────────────────────────────────

def _driver(records_per_call):
    calls = iter(records_per_call)

    class _Result:
        def __init__(self, recs):
            self._it = iter(recs)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    session = AsyncMock()
    session.run = AsyncMock(side_effect=lambda *a, **k: _Result(next(calls, [])))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = AsyncMock()
    driver.session = MagicMock(return_value=ctx)
    return driver, session


async def _find(entity, records_per_call):
    driver, session = _driver(records_per_call)
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        return await RULE.find_candidates(entity), session


@pytest.mark.asyncio
async def test_finds_by_number_and_by_vat_once_each():
    entity = Entity("Company", "gmr-A", _co(registered_as="40003272411"))
    gleif = {"c": _co(gmr_id="gmr-B", registered_as="40003272411", lei=LEI_A)}
    supplier = {"c": _co(gmr_id="gmr-C", vat="LV40003272411")}
    found, session = await _find(entity, [[gleif], [gleif, supplier]])
    assert sorted(c.entity.id for c in found) == ["gmr-B", "gmr-C"]
    assert all(c.context["leis"] == 1 for c in found)
    by_number, by_vat = session.run.await_args_list
    assert by_number.kwargs["forms"] == ["40003272411"]
    assert by_number.kwargs["country"] == "LVA"
    assert by_vat.kwargs["vats"] == ["LV40003272411"]


@pytest.mark.asyncio
async def test_a_vat_finds_the_number_it_embeds():
    entity = Entity("Company", "gmr-A", {"vat": "LV40003272411", "country": None})
    register = {"c": _co(gmr_id="gmr-B", registered_as="40003272411")}
    found, session = await _find(entity, [[register]])
    assert [c.entity.id for c in found] == ["gmr-B"]
    assert session.run.await_args.kwargs["country"] == "LVA"


@pytest.mark.asyncio
async def test_counts_the_leis_a_number_names_without_funds():
    entity = Entity("Company", "gmr-A", _co(registered_as="40003272411"))
    rows = [{"c": _co(gmr_id="gmr-B", registered_as="40003272411", lei=LEI_A)},
            {"c": _co(gmr_id="gmr-C", registered_as="40003272411", lei=LEI_B)},
            {"c": _co(gmr_id="gmr-D", registered_as="40003272411",
                      lei="529900T8BM49AURSDO55", entity_kind="FUND")}]
    found, _ = await _find(entity, [rows, []])
    assert {c.context["leis"] for c in found} == {2}


@pytest.mark.asyncio
async def test_does_not_apply_without_a_number_or_an_embedding_vat():
    assert await RULE.applies(Entity("Company", "x", {"name": "Acme", "country": "LVA"})) is False
    assert await RULE.applies(Entity("Company", "x", {"vat": "DE123456789"})) is False
    assert await RULE.applies(Entity("Company", "x", {"vat": "LV40003272411"})) is True
