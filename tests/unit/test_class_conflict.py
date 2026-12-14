"""An assertion that would join two companies' classes becomes a proposal."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator import actions, class_conflict
from src.consolidator.rules.base import Decision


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


def _record(vat=None, register=None):
    return {"vat": vat, "registered_as": register, "country": "FRA"}


@pytest.mark.asyncio
async def test_classes_are_compared_whole():
    driver, session = _driver([_record(vat="FR32831133772"), _record(register="788678720")])
    found = await class_conflict.find(driver, "neo4j", "a", "b")
    assert found == (class_conflict.CLASS_NUMBERS, "788678720", "831133772")
    assert session.run.call_args.kwargs["ids"] == ["a", "b"]
    driver, _ = _driver([_record(vat="FR32831133772"), _record(register="831133772")])
    assert await class_conflict.find(driver, "neo4j", "a", "b") is None


def _merge(source="a", target="b", entity_type="Company", target_type=None):
    return Decision(rule_name="fuzzy_name_same_country", action="merge", source_id=source,
                    target_id=target, confidence=1.0, entity_type=entity_type,
                    target_type=target_type, details={"force_auto_merge": True})


async def _execute(decision, clash, collect=None):
    proposed = AsyncMock(return_value="created")
    find = AsyncMock(return_value=clash)
    queue = [] if collect is None else collect
    with patch.object(actions, "_is_settled", AsyncMock(return_value=False)), \
            patch.object(actions.class_conflict, "find", find), \
            patch.object(actions, "_propose_candidate", proposed):
        outcome = await actions.execute(MagicMock(), "neo4j", decision=decision, collect=queue)
    return outcome, queue, proposed, find


@pytest.mark.asyncio
async def test_a_forbidden_link_is_proposed_with_the_two_numbers():
    outcome, queue, proposed, _ = await _execute(
        _merge(), (class_conflict.CLASS_NUMBERS, "788678720", "831133772"))
    assert outcome == "conflict" and queue == []
    decision = proposed.call_args.kwargs["decision"]
    assert decision.action == "flag" and proposed.call_args.kwargs["conflict"] is True
    assert decision.details["conflicting_property"] == class_conflict.CLASS_NUMBERS
    assert (decision.details["left"], decision.details["right"]) == ("788678720", "831133772")


@pytest.mark.asyncio
async def test_a_link_nothing_forbids_is_asserted():
    outcome, queue, proposed, _ = await _execute(_merge(), None)
    assert outcome == "auto_assert" and len(queue) == 1
    proposed.assert_not_called()


@pytest.mark.asyncio
async def test_what_the_same_run_joined_counts_already():
    """A record with a name alone, like two numbered companies at once."""
    queue = [{"source_id": "a", "target_id": "first"}, {"source_id": "x", "target_id": "y"}]
    _, _, _, find = await _execute(_merge("a", "second"), None, queue)
    assert find.call_args.args[2:] == ("a", "first", "second")


@pytest.mark.asyncio
async def test_only_companies_have_these_numbers():
    for decision in (_merge(entity_type="Authority"), _merge(target_type="Authority")):
        outcome, _, _, find = await _execute(decision, None)
        assert outcome == "auto_assert"
        find.assert_not_called()
