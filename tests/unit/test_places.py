"""A name link between records far apart becomes a proposal."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator import actions, demote_far_places, place_check, places
from src.consolidator.rules.base import Decision


@pytest.mark.parametrize("country, code, want", [
    ("FRA", "69003", "69"), ("FRA", "F-31000", "31"), ("FRA", "750", None),
    ("FRA", "94523", "IDF"), ("FRA", "75008", "IDF"),  # Paris and its départements: one area
    ("DEU", "D - 10117", "10"), ("PRT", "2720-198", "27"), ("PRT", "0000-000", None),
    ("PRT", "2720", None), ("POL", "00-950", "00"), ("SWE", "111 46", "11"),
    ("BEL", "1000", "10"), ("LVA", "LV-1010", "10"), ("IRL", "D02 X285", None),
    ("LUX", "L-1234", None), ("FRA", None, None), (None, "94523", None),
])
def test_a_postcode_is_read_only_in_its_countrys_form(country, code, want):
    assert places.area(country, code) == want


@pytest.mark.parametrize("name, want", [
    ("RUNGIS CEDEX", "rungis"), ("Angoulême cedex 9", "angouleme"), ("  ", None),
    ("Plateau d'Hauteville", "plateaudhauteville"), ("Dublin 2", "dublin"),
    ("Paris 3e Arrondissement", "paris"), ("Lyon 1er arrondissement", "lyon"),
    ("La Celle-St-Cloud", "lacellesaintcloud"), ("la cellesaintcloud", "lacellesaintcloud"),
    ("Ste Geneviève des Bois", "saintegenevievedesbois"),
])
def test_a_town_is_compared_folded(name, want):
    assert places.town(name) == want


TRESCAL = {"country": "FRA", "registered_as": "562047050", "postal_code": "94150",
           "city": "RUNGIS", "notice_postal_codes": ["31000"], "notice_cities": ["Toulouse"]}


def test_a_records_places_are_its_seat_and_its_notices():
    got = places.of(TRESCAL)
    assert got.areas == {"IDF", "31"}
    assert got.towns == {"rungis", "toulouse"}


def test_a_seat_abroad_says_nothing_of_the_country():
    assert places.of({"country": "DEU", "postal_code": "75008"}, "FRA") == places.Places()
    hq = places.of({"country": "FRA", "postal_code": "75008", "hq_postal_code": "80331",
                    "hq_country": "DE"})
    assert hq.areas == {"IDF"}
    assert places.of({"country": "FRA", "hq_postal_code": "69001", "hq_country": "FR"}).areas == {
        "69"}


@pytest.mark.parametrize("name_only, apart", [
    ({"country": "FRA", "notice_postal_codes": ["31100"], "notice_cities": ["TOULOUSE"]}, False),
    ({"country": "FRA", "notice_postal_codes": ["69003"], "notice_cities": ["Lyon"]}, True),
    ({"country": "FRA", "notice_cities": ["Lyon"]}, False),  # no postcode: unknown
    ({"country": "FRA"}, False),
    ({"country": "FRA", "notice_postal_codes": ["69003"], "notice_cities": ["Rungis"]}, False),
])
def test_far_apart_is_no_town_and_no_area_in_common(name_only, apart):
    assert places.far_apart(places.of(name_only), places.of(TRESCAL)) is apart


def test_one_citys_postcode_areas_are_one_town():
    berlin_a = {"country": "DEU", "notice_postal_codes": ["10117"], "notice_cities": ["Berlin"]}
    berlin_b = {"country": "DEU", "postal_code": "12099", "city": "Berlin"}
    assert not places.far_apart(places.of(berlin_a), places.of(berlin_b))


def test_a_verdict_reads_both_sides_whole():
    lyon = [{"country": "FRA", "notice_postal_codes": ["69003"], "notice_cities": ["Lyon"]}]
    got = place_check.verdict("FRA", lyon, [TRESCAL])
    assert got == ("69 · lyon", "31, IDF · rungis, toulouse")
    numbered_in_lyon = {"country": "FRA", "vat": "FR22562047050", "notice_postal_codes": ["69007"]}
    assert place_check.verdict("FRA", lyon, [TRESCAL, numbered_in_lyon]) is None


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for row in self._rows:
            yield row


def _driver(rows):
    session = MagicMock()
    session.run = AsyncMock(return_value=_Result(rows))
    driver = MagicMock()
    driver.session.return_value.__aenter__ = AsyncMock(return_value=session)
    driver.session.return_value.__aexit__ = AsyncMock(return_value=False)
    return driver, session


LYON = {"country": "FRA", "notice_postal_codes": ["69003"], "notice_cities": ["Lyon"]}


def _pair(n, o, own, *members):
    return {"n": n, "o": o, "country": "FRA", "own": own, "members": list(members)}


@pytest.mark.asyncio
async def test_a_name_rule_joining_a_numberless_record_far_away_is_refused():
    driver, session = _driver([_pair("a", "b", LYON, TRESCAL)])
    got = await place_check.far(driver, "neo4j", "fuzzy_name_same_country", "a", "b")
    assert got == ("69 · lyon", "31, IDF · rungis, toulouse")
    assert session.run.call_args.kwargs["pairs"] == [{"n": "a", "o": "b"}, {"n": "b", "o": "a"}]
    driver, _ = _driver([_pair("a", "b", LYON, TRESCAL)])  # the numberless end is the target
    got = await place_check.far(driver, "neo4j", "ml_company_match", "b", "a")
    assert got == ("31, IDF · rungis, toulouse", "69 · lyon")


@pytest.mark.asyncio
async def test_two_numbered_records_or_an_identifier_rule_are_not_asked():
    driver, _ = _driver([])  # neither end is without a number
    assert await place_check.far(driver, "neo4j", "ml_company_match", "a", "b") is None
    driver, session = _driver([_pair("a", "b", LYON, TRESCAL)])
    assert await place_check.far(driver, "neo4j", "exact_vat_match", "a", "b") is None
    session.run.assert_not_called()


def _merge():
    return Decision(rule_name="fuzzy_name_same_country", action="merge", source_id="a",
                    target_id="b", confidence=1.0, entity_type="Company",
                    details={"force_auto_merge": True})


@pytest.mark.asyncio
async def test_a_far_link_is_proposed_with_both_places_and_not_remembered():
    proposed = AsyncMock(return_value="created")
    accept = AsyncMock(return_value=None)
    queue: list = []
    with patch.object(actions, "_is_settled", AsyncMock(return_value=False)), \
            patch.object(actions.place_check, "far", AsyncMock(return_value=("69", "31, 94"))), \
            patch.object(actions.class_conflict, "accept", accept), \
            patch.object(actions, "_propose_candidate", proposed):
        outcome = await actions.execute(MagicMock(), "neo4j", decision=_merge(), collect=queue)
    assert outcome == "conflict"
    assert not queue
    accept.assert_not_called()
    decision = proposed.call_args.kwargs["decision"]
    assert decision.details["conflicting_property"] == place_check.PLACES
    assert (decision.details["left"], decision.details["right"]) == ("69", "31, 94")


def _scanned(a, b, reviewer=None):
    return {"a_id": a, "b_id": b, "source_id": a, "target_id": b,
            "rule": "fuzzy_name_same_country", "confidence": 0.97, "reviewer": reviewer,
            "country": "FRA", "a_name": "Trescal", "b_name": "TRESCAL"}


def test_the_scan_demotes_far_pairs_once_and_spares_a_persons_decision():
    scan = demote_far_places.Scan()
    read = {("lyon", "reg"): _pair("lyon", "reg", LYON, TRESCAL),
            ("tls", "reg"): _pair("tls", "reg", {"country": "FRA", "notice_cities": ["Toulouse"]},
                                  TRESCAL)}
    for row in (_scanned("lyon", "reg"), _scanned("lyon", "reg"), _scanned("tls", "reg"),
                _scanned("x", "reg", reviewer="alice"), _scanned("y", "reg")):
        demote_far_places.judge(row, read, scan)
    assert [(p["source_id"], p["details"]["left"]) for p in scan.demote] == [("lyon", "69 · lyon")]
    assert scan.kept == {"places agree or unknown": 1, "a person decided": 1, "not read": 1}
