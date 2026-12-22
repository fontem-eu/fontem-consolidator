"""ml_company_match proposes, never asserts, a pair whose names may be two
legal persons: two legal forms, or a consortium.

471 pairs prod would have linked automatically at the corrected line were
read by hand on 2026-12-21. Without these checks about 5% were two
companies: mostly a company and the partnership it runs, or a consortium
and a member. The names here are prod's.
"""
import pytest

from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company import ml_match
from src.consolidator.rules.company.ml_match import MlCompanyMatch, two_companies_by_name

TWO = [
    ("Proplasma Sp. z o.o.", "Proplasma Sp. z o. o. Sp.k.", "POL"),
    ("Nord Auto-Serwis Sp. z o.o.", "Nord Auto-Serwis Sp. z o.o. Sp. K.", "POL"),
    ("Media-Med Sp. z o.o. Sp.k.", "MEDIA-MED Sp. z o.o., ,", "POL"),
]
ONE = [
    ("Straumann Aktiebolag", "Straumann AB", "SWE"),
    ("Konkret Sp. z o.o., sp. komandytowa", "Konkret  Sp z o.o, sp k.", "POL"),
    ("Przedsiębiorstwo Handlowo Usługowe VECTOR Spółka z o.o.",
     "Przedsiębiorstwo Handlowo- Usługowe „Vector” Sp. z o.o.", "POL"),
    ("IBM Belgium", "IBM Belgium BVBA", "BEL"),     # one side states none
]


def _nodes(a, b, country):
    return {"name": a, "country": country}, {"name": b, "country": country}


@pytest.mark.parametrize("a,b", [
    ("Meeting Point V, Lda", "Meeting Point IV, Lda"),
    ("Juvex III – Equipamentos e Serviços, Lda.", "JUVEX IV - EQUIPAMENTOS E SERVIÇOS, LDA"),
    ("Szkoła Podstawowa nr 2 w Gdyni", "Szkoła Podstawowa nr 12 w Gdyni"),
    ("Fundo Ponte XXIX, S.A.", "Fundo Ponte XXVIII, S.A."),
])
def test_sister_companies_numbered_apart_are_held(a, b):
    assert two_companies_by_name(*_nodes(a, b, "PRT")) == "numbers_differ"


@pytest.mark.parametrize("a,b", [
    ("Electro Belarmino II, Lda.", "Electro Belarmino II Lda"),
    ("Med X-Ray Sistemas Médicos", "MED X-RAY SISTEMAS MEDICOS, LDA."),
    ("Ediprinter II Soluções", "Ediprinter Soluções"),       # one side carries none
    ("I.M. Comércio, Lda", "IM Comércio Lda"),
])
def test_the_same_number_or_none_is_no_difference(a, b):
    assert two_companies_by_name(*_nodes(a, b, "PRT")) is None


@pytest.mark.parametrize("a,b,country", TWO)
def test_a_company_and_its_partnership_state_two_forms(a, b, country):
    assert two_companies_by_name(*_nodes(a, b, country)) == "legal_forms_differ"


@pytest.mark.parametrize("a,b,country", ONE)
def test_one_form_spelt_two_ways_or_left_out_is_no_difference(a, b, country):
    assert two_companies_by_name(*_nodes(a, b, country)) is None


def test_a_consortium_is_none_of_its_members():
    firm, bid = _nodes("Citonet Warszawa Sp. z o.o.",
                       "Konsorcjum Citonet Warszawa Sp. z o.o. - Lider", "POL")
    assert two_companies_by_name(firm, bid) == "joint_bid"


@pytest.mark.asyncio
@pytest.mark.parametrize("pair,action", [(TWO[0], "flag"), (ONE[0], "merge")])
async def test_a_sure_score_asserts_only_without_two_forms(monkeypatch, pair, action):
    monkeypatch.setattr(ml_match.settings, "ml_match_pooling", True)
    monkeypatch.setattr(ml_match.settings, "ml_match_wide", True)
    a, b = _nodes(*pair)
    candidate = Candidate(Entity("Company", "B", b),
                          {"ml_probability": 0.99999, "ml_regime": "context"})
    decision = await MlCompanyMatch().resolve(Entity("Company", "A", a), candidate)
    assert decision.action == action
    assert ("held_for_review" in decision.details) is (action == "flag")
