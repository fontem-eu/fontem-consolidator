"""exact_name_country_match_authority asserts only at a very low
false-positive rate (fontem/gitops#765).

What this pins, with pairs from prod (2026-11-23): two spellings of one
buyer still assert when their registry numbers agree, they sit in one
NUTS-3 region, or nothing says the name is more than one body; a generic
name, a short one, a pair whose regions or numbers disagree, and a name
whose nodes sit in two regions or carry two numbers are only proposed.
"""
import pytest

from src.consolidator.rules.authority.name_gate import (
    gate,
    group_evidence,
    is_generic,
    number,
    nuts3,
    same_number,
)


def _node(name, nuts=None, national_id=None):
    return {"name": name, "nuts": nuts, "national_id": national_id}


@pytest.mark.parametrize("x,y", [
    ("113-20-97-244", "1132097244"),               # NIP, formatted or not
    ("RO15203810", "15203810"),                    # country prefix
    ("A-86212420", "B86212420"),                   # the letter is a typo; the digits agree
    ("13001458200030", "13001458200022"),          # two SIRETs of one SIREN
    ("552 081 317", "55208131700048"),             # SIREN inside a SIRET
])
def test_numbers_that_name_one_body(x, y):
    assert same_number(number(x), number(y))


@pytest.mark.parametrize("x,y", [
    ("8212090331", "9542810852"),                  # two NIPs
    ("212000-0241", "212000-1611"),                # Håbo / Habo kommun
    ("4283767", "14283767999"),                    # a 7-digit number inside another
])
def test_numbers_that_do_not(x, y):
    assert not same_number(number(x), number(y))


@pytest.mark.parametrize("value", [None, "", "keine Angabe", "0", "000000", "12345"])
def test_no_number(value):
    assert number(value) == ""


def test_nuts3():
    assert nuts3("pl911") == "PL911"
    assert nuts3("PL9") == ""
    assert nuts3("PLZZZ") == ""
    assert nuts3(None) == ""


@pytest.mark.parametrize("name", [
    "Zakład Gospodarki Komunalnej",
    "Miejskie Przedsiębiorstwo Wodociągów i Kanalizacji Sp. z o.o.",
    "Zakład Utylizacji Odpadów Sp. z o.o.",
    "Szpital Powiatowy",
    "Centre Intercommunal d'Action Sociale",
    "Service informatique",
    "Zentrale Vergabestelle",
    "Städtisches Gebäudemanagement",
    "U.O.C. Provveditorato",
    "Ministry of Finance",
    "Stadt",
    "S.A.P.",
])
def test_generic_names(name):
    assert is_generic(name)


@pytest.mark.parametrize("name", [
    "Gmina Kietrz",
    "Okręgowy Szpital Kolejowy w Katowicach SPZOZ",
    "Stadt Coburg – Hochbauamt",
    "Fakultní nemocnice Bulovka",
    "Servicio Madrileno de Salud, Hospital Universitario La Paz",
])
def test_names_of_one_body(name):
    assert not is_generic(name)


def test_matching_numbers_assert_even_a_generic_name():
    a = _node("Zakład Gospodarki Komunalnej", national_id="NIP: 647-245-55-15")
    b = _node("ZAKŁAD  GOSPODARKI  KOMUNALNEJ", national_id="6472455515")
    assert gate(a, b, [a, b]) == ("identifier", None)


def test_a_generic_name_without_a_number_is_proposed():
    a = _node("Zakład Gospodarki Komunalnej", "PL227")
    b = _node("ZAKŁAD GOSPODARKI KOMUNALNEJ", "PL227")
    assert gate(a, b, [a, b]) == (None, "generic_name")


def test_two_regions_are_two_bodies():
    a = _node("Håbo kommun", "SE121", "212000-0241")
    b = _node("Habo kommun", "SE211", "212000-1611")
    assert gate(a, b, [a, b]) == (None, "regions_differ")


def test_two_numbers_are_proposed():
    a = _node("Gmina Rogóźno", national_id="8762310772")
    b = _node("Gmina Rogoźno", national_id="NIP: 6060066997")
    assert gate(a, b, [a, b]) == (None, "numbers_differ")


def test_one_region_asserts():
    a = _node("Universitat Politècnica de Catalunya", "ES511")
    b = _node("Universitat Politécnica de Catalunya", "ES511")
    assert gate(a, b, [a, b]) == ("region", None)


def test_a_short_name_needs_more():
    a, b = _node("SAP SRL"), _node("S.A.P. S.r.l.")
    assert gate(a, b, [a, b])[0] is None
    a, b = _node("SAP SRL"), _node("SAP S.R.L.")
    assert gate(a, b, [a, b]) == (None, "short_name")


def test_a_name_whose_nodes_sit_in_two_regions_is_proposed():
    a, b = _node("Gmina Rogoźno"), _node("Gmina  Rogoźno")
    group = [a, b, _node("Gmina Rogóźno", "PL616"), _node("Gmina Rogoźno.", "PL418")]
    assert group_evidence(group) == "regions"
    assert gate(a, b, group) == (None, "name_shared_across_regions")


def test_a_name_whose_nodes_carry_two_numbers_is_proposed():
    a, b = _node("Miejskie Wodociągi i Kanalizacja w Bydgoszczy"), _node(
        "Miejskie Wodociągi i Kanalizacja w Bydgoszczy.")
    group = [a, b, _node("x", national_id="5540311486"), _node("y", national_id="7420000915")]
    assert gate(a, b, group) == (None, "name_shared_across_numbers")


def test_a_unique_name_asserts():
    a = _node("Okręgowy Szpital Kolejowy w Katowicach – s.p.z.o.z.", "PL22A", "634-23-05-444")
    b = _node("Okręgowy Szpital Kolejowy w Katowicach SPZOZ")
    assert gate(a, b, [a, b, _node("z", "PL22A", "6342305444")]) == ("unique_name", None)


def test_a_short_kind_and_place_asserts():
    a, b = _node("Gmina Kietrz"), _node("GMINA KIETRZ.")
    assert gate(a, b, [a, b]) == ("unique_name", None)


@pytest.mark.parametrize("x, y", [
    ("CSC VITAE, SA", "CSCVITAE, S. A."),
    ("CSCVITAE, S. A.", "CSC VITAE, SA"),
    ("CSCVITAE, SA", "Csc Vitae, S. A."),
])
def test_a_connective_is_no_place(x, y):
    """ "sa" is a connective, not a kind of body: the short name is only
    proposed, in either order (prod 2026-11-23 asserted three of these)."""
    a, b = _node(x), _node(y)
    assert gate(a, b, [a, b]) == (None, "short_name")
    assert gate(b, a, [a, b]) == (None, "short_name")


def test_a_kind_of_body_in_either_spelling_names_a_place():
    a, b = _node("GMINAKIETRZ"), _node("Gmina Kietrz")
    assert gate(a, b, [a, b]) == ("unique_name", None)
    assert gate(b, a, [a, b]) == ("unique_name", None)
