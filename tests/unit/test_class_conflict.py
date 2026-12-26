"""An assertion that would join two companies' classes becomes a proposal."""
import asyncio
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


def _record(vat=None, register=None, key="a", approved=()):
    return {"id": key, "vat": vat, "registered_as": register, "country": "FRA",
            "approved": list(approved)}


@pytest.fixture(autouse=True)
def _nothing_accepted_yet():
    with patch.object(class_conflict, "_ACCEPTED", class_conflict.AcceptedPairs()):
        yield


def _graph(*records):
    """A driver over classes of one record each; a read takes a moment."""
    held = {r["id"]: r for r in records}

    async def read(_query, ids, **_):
        await asyncio.sleep(0)
        return _Result([held[i] for i in ids if i in held])

    driver, session = _driver([])
    session.run = AsyncMock(side_effect=read)
    return driver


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


async def _execute(decision, clash):
    proposed = AsyncMock(return_value="created")
    accept = AsyncMock(return_value=clash)
    queue = []
    with patch.object(actions, "_is_settled", AsyncMock(return_value=False)), \
            patch.object(actions.class_conflict, "accept", accept), \
            patch.object(actions, "_propose_candidate", proposed):
        outcome = await actions.execute(MagicMock(), "neo4j", decision=decision, collect=queue)
    return outcome, queue, proposed, accept


@pytest.mark.asyncio
async def test_a_forbidden_link_is_proposed_with_the_two_numbers():
    outcome, queue, proposed, _ = await _execute(
        _merge(), (class_conflict.CLASS_NUMBERS, "788678720", "831133772"))
    assert outcome == "conflict"
    assert queue == []
    decision = proposed.call_args.kwargs["decision"]
    assert decision.action == "flag"
    assert proposed.call_args.kwargs["conflict"] is True
    assert decision.details["conflicting_property"] == class_conflict.CLASS_NUMBERS
    assert (decision.details["left"], decision.details["right"]) == ("788678720", "831133772")


@pytest.mark.asyncio
async def test_a_link_nothing_forbids_is_asserted():
    outcome, queue, proposed, _ = await _execute(_merge(), None)
    assert outcome == "auto_assert"
    assert len(queue) == 1
    proposed.assert_not_called()


_OLD, _NEW = "FR32831133772", "788678720"


@pytest.mark.asyncio
async def test_an_approved_link_not_drawn_yet_counts():
    """The event is out and the sink has not applied it."""
    driver = _graph(_record(key="bare", approved=["old"]),
                    _record(vat=_OLD, key="old"), _record(register=_NEW, key="new"))
    assert await class_conflict.find(driver, "neo4j", "new", "bare") is not None
    driver = _graph(_record(key="bare"), _record(register=_NEW, key="new"))
    assert await class_conflict.find(driver, "neo4j", "new", "bare") is None


@pytest.mark.asyncio
async def test_two_runs_at_once_cannot_join_a_name_to_two_companies():
    driver = _graph(_record(key="bare"), _record(vat=_OLD, key="old"),
                    _record(register=_NEW, key="new"))
    answers = await asyncio.gather(*(
        class_conflict.accept(driver, "neo4j", company, "bare") for company in ("old", "new")))
    assert [answer is None for answer in answers] == [True, False]


@pytest.mark.asyncio
async def test_what_was_accepted_is_followed_from_link_to_link():
    driver = _graph(_record(key="bare"), _record(key="bare too"),
                    _record(vat=_OLD, key="old"), _record(register=_NEW, key="new"))
    assert await class_conflict.accept(driver, "neo4j", "old", "bare") is None
    assert await class_conflict.accept(driver, "neo4j", "bare", "bare too") is None
    assert await class_conflict.accept(driver, "neo4j", "bare too", "new") is not None


@pytest.mark.asyncio
async def test_an_accepted_pair_is_forgotten_once_its_mark_must_be_there():
    driver = _graph(_record(key="bare"), _record(vat=_OLD, key="old"),
                    _record(register=_NEW, key="new"))
    with patch.object(class_conflict.time, "monotonic", return_value=0.0):
        assert await class_conflict.accept(driver, "neo4j", "old", "bare") is None
    with patch.object(class_conflict.time, "monotonic",
                      return_value=class_conflict.REMEMBERED_SECONDS + 1.0):
        assert await class_conflict.accept(driver, "neo4j", "new", "bare") is None


@pytest.mark.asyncio
async def test_only_companies_have_these_numbers():
    for decision in (_merge(entity_type="Authority"), _merge(target_type="Authority")):
        outcome, _, _, accept = await _execute(decision, None)
        assert outcome == "auto_assert"
        accept.assert_not_called()
