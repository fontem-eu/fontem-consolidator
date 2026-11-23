"""demotion.demote: the block a demotion lifts is gone before it proposes.

The unblock is an auto-commit query on the run's session and the
proposals go through actions.execute in sessions of their own. Left
unconsumed, the unblock had not committed when they ran: they met the
:NOT_SAME_AS still standing and wrote nothing, and the pair ended with
neither an assertion nor a proposal (shared, 2026-11-23: 1,832 of 20,299
fuzzy demotions, 48 of 4,332 Company<->Authority ones).
"""
# pylint: disable=attribute-defined-outside-init
import asyncio
from unittest.mock import AsyncMock, patch

from src.consolidator import demotion


class _Result:
    def __init__(self, rows, log=None, name=None):
        self._rows, self._log, self._name = rows, log, name

    async def single(self):
        return self._rows[0] if self._rows else None

    async def consume(self):
        if self._log is not None:
            self._log.append(f"{self._name} consumed")


class _Session:
    def __init__(self, log):
        self.log = log

    async def run(self, query, **params):
        n = len(params["pairs"])
        if "AS standing" in query:
            return _Result([{"standing": 0, "blocked": n}])
        self.log.append("unblock sent")
        return _Result([{"lifted": n}], self.log, "unblock")


class _Driver:
    def __init__(self, session):
        self._session = session

    def session(self, database=None):  # pylint: disable=unused-argument
        session = self._session

        class _S:
            async def __aenter__(self):
                return session

            async def __aexit__(self, *_a):
                return False
        return _S()


def test_the_unblock_has_committed_before_any_proposal():
    log: list[str] = []

    async def _execute(*_a, **_k):
        log.append("propose")
        return "flag"

    spec = demotion.Demotion(rule="fuzzy_name_same_country", reviewer="r", reason="x")
    pairs = [{"source_id": f"a{i}", "target_id": f"b{i}", "confidence": 0.96} for i in range(3)]
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", AsyncMock(side_effect=len)), \
         patch.object(demotion.actions, "execute", _execute):
        done = asyncio.run(demotion.demote(_Driver(_Session(log)), "neo4j", spec, pairs, batch=10))
    assert done == (3, True)
    assert log == ["unblock sent", "unblock consumed", "propose", "propose", "propose"]


def test_no_batch_starts_after_the_window_closes():
    log: list[str] = []
    spec = demotion.Demotion(rule="r", reviewer="r", reason="x")
    pairs = [{"source_id": f"a{i}", "target_id": f"b{i}", "confidence": 0.96} for i in range(3)]
    emit = AsyncMock(side_effect=len)
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", emit), \
         patch.object(demotion.actions, "execute", AsyncMock(return_value="flag")):
        done = asyncio.run(demotion.demote(
            _Driver(_Session(log)), "neo4j", spec, pairs, batch=1,
            pace=demotion.Pace(batch=1, until=0.0)))
    assert done == (0, False)
    emit.assert_not_awaited()


class _StrandedSession(_Session):
    def __init__(self, log, rows):
        super().__init__(log)
        self.rows = rows

    async def run(self, query, **params):
        if "NOT_SAME_AS {reviewer: $reviewer}]->" in query:
            return _Rows(self.rows)
        return await super().run(query, **params)


class _Rows(_Result):
    def __init__(self, rows):
        super().__init__(rows)

    def __aiter__(self):
        self._it = iter(self._rows)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def test_pairs_an_interrupted_run_left_blocked_are_lifted_and_proposed():
    log: list[str] = []
    rows = [{"source_id": "a1", "target_id": "b1", "a": {"name": "X"}, "b": {"name": "Y"}}]
    spec = demotion.Demotion(rule="r", reviewer="r", reason="x")
    execute = AsyncMock(return_value="flag")
    with patch.object(demotion.actions, "execute", execute):
        n = asyncio.run(demotion.repair_stranded(
            _Driver(_StrandedSession(log, rows)), "neo4j", spec,
            lambda a, b: (0.96, {"demotion_reason": "names_differ"})))
    assert n == 1
    assert log == ["unblock sent", "unblock consumed"]
    decision = execute.await_args.kwargs["decision"]
    assert (decision.source_id, decision.target_id, decision.action) == ("a1", "b1", "flag")
