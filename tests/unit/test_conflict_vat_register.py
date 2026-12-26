"""A VAT number that IS a register number conflicts with a different one.

A Latvian VAT number is "LV" + the company's 11-digit register number.
Sources split the two -- the register loader writes registered_as, TED
and GLEIF write vat -- so find_conflict, comparing each property with
itself, never saw "MOOZ!, SIA" (register 50003578531) and "SIA "MOOZ!""
(VAT LV40003272411) disagree, and the fuzzy rule asserted them one firm
(prod, 2026-11-23). Only documented equivalences are encoded (LV, BE, FI,
SE, FR, CZ, PT); see identifiers._VAT_REGISTER_PART for the sources.
"""
import pytest

from src.consolidator import identifiers
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.conflict import (
    VAT_REGISTER,
    find_conflict,
    vat_register_agrees,
    vat_register_conflict,
)


def _conflict(a: dict, b: dict):
    return find_conflict(Entity("Company", "A", a), Candidate(Entity("Company", "B", b), {}))


def test_a_latvian_vat_and_another_register_number_conflict():
    found = _conflict({"registered_as": "50003578531", "country": "LVA"},
                      {"vat": "LV40003272411", "country": "LVA"})
    assert found == (VAT_REGISTER, "50003578531", "40003272411")


def test_either_side_may_carry_the_vat():
    found = _conflict({"vat": "LV40003272411", "country": "LVA"},
                      {"registered_as": "50003578531", "country": "LVA"})
    assert found == (VAT_REGISTER, "40003272411", "50003578531")


def test_a_vat_that_is_the_register_number_agrees():
    a = {"vat": "LV 4000 3272 411", "country": "LVA"}
    b = {"registered_as": "40003272411", "country": "LVA"}
    assert _conflict(a, b) is None
    assert vat_register_agrees(a, b)


def test_a_natural_persons_vat_is_not_a_register_number():
    """Personal codes start with 0-3; they are not register numbers."""
    assert identifiers.register_number_in_vat("LV01057000000") is None
    assert vat_register_conflict({"vat": "LV01057000000", "country": "LVA"},
                                 {"registered_as": "40003272411", "country": "LVA"}) is None


def test_a_register_number_only_means_something_in_its_own_country():
    assert _conflict({"vat": "LV40003272411", "country": "LVA"},
                     {"registered_as": "50003578531", "country": "EST"}) is None


def test_a_strong_identifier_that_agrees_outranks_it():
    lei = "984500761OFEWB6A7E87"
    assert _conflict({"vat": "LV40003272411", "lei": lei, "country": "LVA"},
                     {"registered_as": "50003578531", "lei": lei, "country": "LVA"}) is None


@pytest.mark.parametrize("vat,register,country", [
    ("BE0440232718", "0440.232.718", "BEL"),
    ("BE0440232718", "440232718", "BEL"),          # the 9-digit form, before 2005
    ("FI07654321", "0765432-1", "FIN"),
    ("SE556677889901", "556677-8899", "SWE"),
    ("FR31734820078", "734 820 078", "FRA"),       # the SIREN
    ("FR31734820078", "73482007800012", "FRA"),    # a SIRET of it
    ("CZ61459445", "61459445", "CZE"),
    ("PT510739024", "510739024", "PRT"),
])
def test_documented_equivalences_agree(vat, register, country):
    a, b = {"vat": vat, "country": country}, {"registered_as": register, "country": country}
    assert vat_register_agrees(a, b)
    assert _conflict(a, b) is None


@pytest.mark.parametrize("vat,register,country", [
    ("BE0440232718", "0440.232.719", "BEL"),
    ("FI07654321", "0765433-1", "FIN"),
    ("SE556677889901", "556677-8898", "SWE"),
    ("FR31734820078", "734820079", "FRA"),
    ("CZ61459445", "61459446", "CZE"),
    ("PT510739024", "510739025", "PRT"),
])
def test_documented_equivalences_conflict(vat, register, country):
    found = _conflict({"vat": vat, "country": country},
                      {"registered_as": register, "country": country})
    assert found is not None
    assert found[0] == VAT_REGISTER


@pytest.mark.parametrize("vat,register,country", [
    ("DK12345678", "87654321", "DNK"),    # a VAT may be a group's or an SE number
    ("EE100931558", "10137319", "EST"),   # KMKR is issued apart from the registry code
    ("PL5270010985", "0000012345", "POL"),  # NIP is not the KRS number
    ("IT03945450793", "97113430793", "ITA"),  # codice fiscale may differ from partita IVA
])
def test_undocumented_countries_are_not_compared(vat, register, country):
    assert _conflict({"vat": vat, "country": country},
                     {"registered_as": register, "country": country}) is None


def test_a_register_number_of_the_wrong_shape_is_not_compared():
    """A French RCS mention or a Czech file mark is not the number."""
    assert identifiers.register_number_as_in_vat("FR", "RCS Paris B 734 820 078") is None
    assert identifiers.register_number_as_in_vat("CZ", "C 12345") is None
    assert identifiers.register_number_as_in_vat("LV", "4000327241") is None
