"""Our identifiers, spelled the way the Wikidata mirror stores them.

Each expected value is the form sampled from the mirror on 2026-10-11; a
pair in any other spelling would never match and the link would silently
not happen.
"""
from src.consolidator.wikidata import ids


def test_company_lei_vat_and_opencorporates():
    pairs = ids.pairs_for("Company", {
        "country": "DEU", "lei": " w38rgi023j3wt1hwrp32 ",
        "vat": "DE 129 274 202", "jurisdiction": "DE", "registered_as": "HRB 6684",
    })
    assert (ids.LEI, "W38RGI023J3WT1HWRP32") in pairs
    assert (ids.VAT, "DE129274202") in pairs
    assert (ids.OPENCORPORATES, "de/HRB 6684") not in pairs  # a space is not asked
    assert all(p != ids.SIREN for p, _ in pairs)


def test_opencorporates_jurisdiction_spelling():
    pairs = ids.pairs_for("Company", {
        "country": "USA", "jurisdiction": "US-DE", "registered_as": "2927442",
    })
    assert pairs == [(ids.OPENCORPORATES, "us_de/2927442")]


def test_french_siret_and_vat_both_give_the_siren():
    authority = ids.pairs_for("Authority", {"country": "FRA", "national_id": "21130058700014"})
    assert authority == [(ids.SIREN, "211300587")]
    company = ids.pairs_for("Company", {"country": "FRA", "vat": "FR40303265045"})
    assert (ids.VAT, "FR40303265045") in company
    assert (ids.SIREN, "303265045") in company


def test_czech_ico_is_zero_padded_to_eight():
    assert ids.pairs_for("Authority", {"country": "CZE", "national_id": "509663"}) == [
        (ids.ICO, "00509663")]
    company = ids.pairs_for("Company", {"country": "CZE", "vat": "CZ00509663"})
    assert (ids.ICO, "00509663") in company


def test_belgian_enterprise_number_has_ten_digits():
    pairs = ids.pairs_for("Authority", {"country": "BEL", "national_id": "BE 0216.769.660"})
    assert (ids.VAT, "BE0216769660") in pairs
    assert (ids.BE_ENTERPRISE, "0216769660") in pairs


def test_companies_house_asks_padded_and_unpadded():
    pairs = ids.pairs_for("Company", {"country": "GBR", "registered_as": "00016180"})
    assert (ids.COMPANIES_HOUSE, "00016180") in pairs
    assert (ids.COMPANIES_HOUSE, "16180") in pairs


def test_dutch_kvk_takes_the_first_eight_digits():
    pairs = ids.pairs_for("Company", {"country": "NLD", "registered_as": "141304750000"})
    assert (ids.KVK, "14130475") in pairs


def test_lobbyist_transparency_register_id_as_is():
    assert ids.pairs_for("Lobbyist", {"disclosure_id": "880143435725-46"}) == [
        (ids.EU_TRANSPARENCY_REGISTER, "880143435725-46")]
    assert not ids.pairs_for("Lobbyist", {"disclosure_id": "not an id"})


def test_numbers_of_the_wrong_length_are_not_asked():
    # A 7-digit French number is neither a SIREN nor a SIRET.
    assert not ids.pairs_for("Authority", {"country": "FRA", "national_id": "1234567"})
    # A TED notice id stuffed into the VAT field is no identifier at all.
    assert not ids.pairs_for("Company", {"country": "ITA", "vat": "2019-123-45-6"})


def test_nothing_for_unknown_types_or_empty_props():
    assert not ids.pairs_for("Contract", {"vat": "DE129274202"})
    assert not ids.pairs_for("Company", {})


def test_pairs_are_unique():
    pairs = ids.pairs_for("Company", {"country": "FRA", "vat": "FR40303265045",
                                      "registered_as": "303265045", "jurisdiction": "FR"})
    assert len(pairs) == len(set(pairs))
    assert pairs.count((ids.SIREN, "303265045")) == 1
