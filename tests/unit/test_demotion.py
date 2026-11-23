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
