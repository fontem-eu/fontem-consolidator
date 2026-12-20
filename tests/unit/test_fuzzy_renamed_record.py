"""fuzzy_name_same_country does not assert for a record that was just renamed.

A record found by its VAT number takes the name of the last notice that
named it, and some notices pair one firm's name with another firm's number.
Prod, 2026-12-09: Philips Polska's record (VAT PL5260210955) was called
"Siemens Healthcare Sp. z o.o." for a while and the rule linked it to the
Siemens Healthcare records, beside the Philips Polska records it was already
linked to; HUS-yhtymä's record went the same way. The names here are prod's.
"""
# pylint: disable=protected-access
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.fuzzy import (
    NAMES_DIFFER_CONFIDENCE,
    FuzzyNameSameCountry,
    _mark_renamed,
    demotion_reason,
    names_far_apart,
    renamed_from,
    review_cap,
)
from tests.unit.test_fuzzy_name import _fake_driver

AUTO = FuzzyNameSameCountry.auto_merge_threshold

PHILIPS_RECORD = {"name": "Siemens Healthcare Sp. z o.o.", "country": "POL", "vat": "PL5260210955"}
# The names its fuzzy links were drawn under, before it was renamed.
PHILIPS_LINKS = ["PHILIPS POLSKA SP.ZO.O.", "Philips Polska Sp.zo.o.",
                 "Philips Polska Spółka z ograniczoną odpowiedzialnością."]


def test_a_record_linked_under_a_far_name_was_renamed():
    assert renamed_from(PHILIPS_RECORD, PHILIPS_LINKS) == "PHILIPS POLSKA SP.ZO.O."
    hus = {"name": "Siemens Healthcare", "country": "FIN", "vat": "FI15675350"}
    assert renamed_from(hus, ["HUS-yhtymä"]) == "HUS-yhtymä"


@pytest.mark.parametrize("name,linked", [
    # The same name in other spellings of its legal form.
    ("PHILIPS POLSKA spółka z ograniczoną odpowiedzialnością",
     ["PHILIPS POLSKA SP.ZO.O.", "Philips Polska Sp.zo.o."]),
    ('Sabiedrība ar ierobežotu atbildību "VALODU VĒSTNIECĪBA"', ['SIA "Valodu Vēstniecība"']),
    # A typo: close enough for the rule to propose.
    ("Siemens Aktiebolag i Sverige, filial i Finland",
     ["Siemen Aktiebolag i Sverige, filial i Finland"]),
])
def test_another_spelling_of_the_name_is_no_rename(name, linked):
    assert renamed_from({"name": name, "country": "LVA" if "SIA" in linked[0] else "POL"},
                        linked) is None


def test_a_record_without_name_links_was_not_renamed():
    assert renamed_from(PHILIPS_RECORD, []) is None


def test_a_renamed_record_is_proposed_not_asserted():
    other = {"name": "Siemens Healthcare  Sp. z o.o.", "country": "POL"}
    asserted, _ = review_cap(PHILIPS_RECORD, other, 1.0)
    assert asserted >= AUTO
    confidence, details = review_cap(PHILIPS_RECORD, other, 1.0, renamed="PHILIPS POLSKA SP.ZO.O.")
    assert confidence == NAMES_DIFFER_CONFIDENCE < AUTO
    assert details["renamed_from"] == "PHILIPS POLSKA SP.ZO.O."


def test_demotion_does_not_ask_about_the_links_beside_a_pair():
    other = {"name": "Siemens Healthcare  Sp. z o.o.", "country": "POL"}
    assert demotion_reason(PHILIPS_RECORD, other) is None


def _rows(linked_names):
    """One row list answering every query of find_candidates: the full-text
    hit, its relatives (none registered) and the entity's name links."""
    other = {"gmr_id": "B", "name": "Siemens Healthcare  Sp. z o.o.", "country": "POL"}
    rows = [{"node": other, "score": 9.0, "key": "B", "relatives": []}]
    rows += [{"node": other, "score": 9.0, "key": "B", "relatives": [], "linked_name": n}
             for n in linked_names]
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize("linked,asserted", [([], True), (PHILIPS_LINKS, False)])
async def test_the_rule_reads_the_name_links_of_the_record(linked, asserted):
    rule = FuzzyNameSameCountry()
    entity = Entity("Company", "A", dict(PHILIPS_RECORD))
    driver = _fake_driver(_rows(linked))
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(entity)
        decision = await rule.resolve(entity, out[0])
    assert (decision.confidence >= AUTO) is asserted
    assert decision.details.get("renamed_from") == (None if asserted else PHILIPS_LINKS[0])


@pytest.mark.asyncio
async def test_unread_name_links_fail_closed():
    session = AsyncMock()
    session.run = AsyncMock(side_effect=RuntimeError("store unavailable"))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    entity = Entity("Company", "A", dict(PHILIPS_RECORD))
    candidate = Candidate(Entity("Company", "B", {"name": "Siemens Healthcare Sp. z o.o.",
                                                  "country": "POL"}), {})
    await _mark_renamed(driver, entity, [candidate])
    assert candidate.context["renamed_from"] == "name_links_unread"


@pytest.mark.asyncio
async def test_only_pairs_the_rule_would_assert_are_checked():
    driver = MagicMock()
    entity = Entity("Company", "A", dict(PHILIPS_RECORD))
    candidate = Candidate(Entity("Company", "B", {"name": "Siemens Health Sp. z o.o.",
                                                  "country": "POL"}), {})
    await _mark_renamed(driver, entity, [candidate])
    driver.session.assert_not_called()
    assert "renamed_from" not in candidate.context


@pytest.mark.asyncio
async def test_only_the_rules_own_links_are_evidence_of_a_rename():
    """The ML rule links reordered names on purpose; they say nothing about
    a rename."""
    driver = _fake_driver([])
    entity = Entity("Company", "A", dict(PHILIPS_RECORD))
    candidate = Candidate(Entity("Company", "B", {"name": "Siemens Healthcare Sp. z o.o.",
                                                  "country": "POL"}), {})
    await _mark_renamed(driver, entity, [candidate])
    session = driver.session.return_value.__aenter__.return_value
    assert session.run.call_args.kwargs["methods"] == ["fuzzy_name_same_country"]
    assert candidate.context["renamed_from"] is None


@pytest.mark.parametrize("a,b", [
    ("Usługi Leśne Mirosław Świszcz", "Mirosław Świszcz Usługi Leśne"),
    ("Usługi Leśne Wobar Katarzyna Przytuła", "Katarzyna Przytuła Usługi Leśne WOBAR"),
    ("NL005033019B01", "Elsevier B.V."),
])
def test_word_order_and_a_number_for_a_name_are_not_far_apart(a, b):
    assert not names_far_apart(a, b, "POL")


@pytest.mark.parametrize("a,b", [
    ("BRISTOL MYERS SQUIBB S A", "Astrazeneca Farmacéutica Spain, SA"),
    ("Stryker Polska Sp. z o.o.", "ProCardia Medical sp. z o.o."),
    ("SP ZOZ ZESPÓŁ SZPITALI MIEJSKICH", "Siemens Healthcare Sp z.o.o."),
])
def test_two_firms_are_far_apart(a, b):
    assert names_far_apart(a, b, "POL")


@pytest.mark.parametrize("a,b", [
    ("Alcon Polska Sp. z o. o., ul. Marynarska 15, 02-674 Warszawa",
     "ALCON POLSKA SPÓŁKA Z OGRANICZONĄ ODPOWIEDZIALNOŚCIĄ"),
    ("Rosenbauer Polska sp. z o.o. – Lider, ul. Warszawska 5, 05-092 Łomianki",
     "Rosenbauer Polska Spółka z ograniczoną odpowiedzialnością"),
])
def test_what_a_notice_writes_after_the_legal_form_is_not_the_name(a, b):
    assert not names_far_apart(a, b, "POL")
