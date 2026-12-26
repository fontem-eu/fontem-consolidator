"""Classes that hold two companies, taken apart (split_classes.py)."""
import argparse
import io
import json
from unittest.mock import AsyncMock, patch

import pytest

from src.consolidator import split_classes as sc

ONE, TWO = "815222336", "983969544"     # two firms called "Renovation Services"


def _member(name, register=None, vat=None):
    return {"name": name, "registered_as": register, "vat": vat, "country": "FRA"}


def _link(a, b, rule="fuzzy_name_same_country", confidence=1.0, a_persons=False):
    return {"source_id": a, "target_id": b, "rule": rule, "confidence": confidence,
            "a_persons": a_persons}


MEMBERS = {"one": _member("SASU Renovation Services", ONE),
           "name": _member("Renovation Services"),
           "two": _member("RENOVATION SERVICES", TWO)}


def test_the_name_alone_goes_with_the_same_name():
    parts, between = sc.divide(MEMBERS, [_link("one", "name"), _link("name", "two")])
    assert parts.of("name") == parts.of("two") != parts.of("one")
    assert [(k["source_id"], k["target_id"]) for k in between] == [("one", "name")]


def test_a_better_founded_link_holds_against_a_name():
    parts, between = sc.divide(MEMBERS, [
        _link("one", "name", "ml_company_match", 0.998), _link("name", "two")])
    assert parts.of("name") == parts.of("one")
    assert between[0]["target_id"] == "two"


def test_every_link_between_two_parts_is_taken_back():
    _, between = sc.divide({**MEMBERS, "more": _member("Renovation Services")}, [
        _link("name", "two"), _link("more", "two"), _link("one", "name", confidence=0.97),
        _link("one", "more", confidence=0.97), _link("name", "more")])
    assert sorted((k["source_id"], k["target_id"]) for k in between) == [
        ("one", "more"), ("one", "name")]


def test_the_plan_says_why_and_leaves_a_persons_decision_alone():
    plan = sc.Plan()
    plan.add(MEMBERS, [_link("one", "name"), _link("name", "two")])
    (pair,) = plan.demote["fuzzy_name_same_country"]
    assert pair["details"] == {"conflict": True, "conflicting_property": "class_official_number",
                               "left": ONE, "right": TWO}
    plan.add(MEMBERS, [_link("one", "name", a_persons=True), _link("name", "two", a_persons=True)])
    assert plan.summary() == {"classes": 1, "links": {"fuzzy_name_same_country": 1},
                              "parts": {2: 1}, "left_to_a_person": 1}
    assert plan.examples[0]["links_cut"] == 1


def test_one_record_stands_for_each_contradictory_class():
    rows = [{"class": 1, "id": "one", "registered_as": ONE, "vat": None, "country": "FRA"},
            {"class": 1, "id": "two", "registered_as": TWO, "vat": None, "country": "FRA"},
            {"class": 2, "id": "fine", "registered_as": ONE, "vat": None, "country": "FRA"},
            {"class": 2, "id": "numberless", "registered_as": "HRB 1", "vat": None,
             "country": "DEU"}]
    assert sc.contradictory(rows) == ["two"]


class _Session:
    def __init__(self, asked, fail):
        self.asked, self.fail = asked, fail

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def run(self, query, **_):
        kind = next(k for k in ("drop", "project", "wcc", "subgraphNodes", "SAME_AS_CANDIDATE")
                    if k in query)
        self.asked.append(kind)
        if kind == "wcc" and self.fail:
            raise RuntimeError("timed out")
        return _aiter({
            "wcc": [{"class": 1, "id": k, **m} for k, m in MEMBERS.items()],
            "subgraphNodes": [{"id": k, **m} for k, m in MEMBERS.items()],
            "SAME_AS_CANDIDATE": [_link("one", "name"), _link("name", "two")]}.get(kind, []))


async def _aiter(rows):
    for row in rows:
        yield row


class _Driver:
    def __init__(self, fail=False):
        self.asked, self.fail = [], fail

    def session(self, **_):
        return _Session(self.asked, self.fail)


async def _run(dry_run, demoted=(1, True)):
    driver, out = _Driver(), io.StringIO()
    demote = AsyncMock(return_value=demoted)
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)), \
            patch("src.consolidator.neo4j.client.close_driver", AsyncMock()), \
            patch.object(sc.demotion, "demote", demote):
        complete = await sc.run(argparse.Namespace(dry_run=dry_run, batch=50), out)
    return complete, json.loads(out.getvalue()), demote, driver


@pytest.mark.asyncio
async def test_a_dry_run_plans_and_changes_nothing():
    complete, report, demote, driver = await _run(dry_run=True)
    assert complete
    assert report["classes"] == 1
    assert report["dry_run"] is True
    demote.assert_not_called()
    assert driver.asked == ["drop", "project", "wcc", "drop", "subgraphNodes",
                            "SAME_AS_CANDIDATE"]


@pytest.mark.asyncio
async def test_a_run_demotes_by_rule_and_says_if_it_stopped_short():
    complete, _, demote, _ = await _run(dry_run=False)
    assert complete
    assert demote.call_args.args[2].rule == "fuzzy_name_same_country"
    assert demote.call_args.args[2].reviewer == sc.REVIEWER
    assert demote.call_args.kwargs["batch"] == 50
    assert (await _run(dry_run=False, demoted=(0, False)))[0] is False


@pytest.mark.asyncio
async def test_the_copy_in_memory_is_dropped_whatever_happens():
    driver = _Driver(fail=True)
    with pytest.raises(RuntimeError):
        await sc.plan(driver, "neo4j")
    assert driver.asked[-1] == "drop"
