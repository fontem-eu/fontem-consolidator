"""demote_company_authority: turn assertions the fixed rule would only
propose back into proposals.

What this pins: the scan keeps what the fixed rule still asserts and
demotes the rest; a run emits the batch's retractions, waits for the sink,
lifts only the block it caused, and proposes the pair again; a batch the
event store dropped stops the run with nothing lifted.
"""
# pylint: disable=protected-access,attribute-defined-outside-init,unused-argument
import asyncio
from unittest.mock import AsyncMock, patch

from src.consolidator import demote_company_authority as dm
from src.consolidator import demotion


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def __aiter__(self):
        self._it = iter(self._rows)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def single(self):
        return self._rows[0] if self._rows else None

    async def consume(self):
        self._rows = []


def _row(gid, name, companies=1, authorities=1, **company):
    return {"gmr_id": gid, "authority_id": f"a-{gid}",
            "company": {"name": name, "country": "POL", **company},
            "authority": {"name": name, "country": "POL"},
            "companies": companies, "authorities": authorities}


class _Graph:
    def __init__(self, rows, applied=True):
        self.rows, self.applied, self.calls = rows, applied, []

    async def run(self, query, **params):
        self.calls.append(query)
        if "WITH DISTINCT c, a" in query:
            return _Result(self.rows)
        if "AS standing" in query:
            n = len(params["pairs"])
            return _Result([{"standing": 0 if self.applied else n, "blocked": n}])
        return _Result([{"lifted": len(params.get("pairs", []))}])


class _Driver:
    def __init__(self, graph):
        self.graph = graph

    def session(self, database=None):
        graph = self.graph

        class _S:
            async def __aenter__(self):
                return graph

            async def __aexit__(self, *_a):
                return False
        return _S()


ROWS = [
    _row("c1", "Gmina Manowo"),                                  # unique, a place: kept
    _row("c2", "Powiatowy Zakład Opieki Zdrowotnej"),            # template: demoted
    _row("c3", "Miasto Opole", companies=2, authorities=2),      # not unique: demoted
    _row("c4", "Miasto Opole", companies=2, vat="PL7540001000"), # still not corroborated
]


def test_the_scan_demotes_what_the_fixed_rule_would_only_propose():
    pairs, read = asyncio.run(dm.scan(_Driver(_Graph(ROWS)), "neo4j"))
    assert read == 4
    assert [p["gmr_id"] for p in pairs] == ["c2", "c3", "c4"]


def test_a_run_retracts_waits_lifts_its_own_block_and_proposes_again():
    graph = _Graph(ROWS)
    pairs, _ = asyncio.run(dm.scan(_Driver(graph), "neo4j"))
    emit = AsyncMock(side_effect=len)
    execute = AsyncMock(return_value="flag")
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", emit), \
         patch.object(demotion.actions, "execute", execute):
        done, complete = asyncio.run(dm.demote(_Driver(graph), "neo4j", pairs, batch=2))
    assert (done, complete) == (3, True)
    assert emit.await_count == 2
    row = emit.await_args_list[0].args[0][0]
    assert row["a_iri"].endswith("/Company/c2")
    assert row["b_iri"].endswith("/Authority/a-c2")
    assert row["reviewer"] == dm.REVIEWER
    assert sum("DELETE n" in q for q in graph.calls) == 2
    decisions = [c.kwargs["decision"] for c in execute.await_args_list]
    assert [d.action for d in decisions] == ["flag"] * 3
    assert (decisions[0].entity_type, decisions[0].target_type) == ("Company", "Authority")


def test_a_dropped_batch_stops_with_nothing_lifted():
    graph = _Graph(ROWS)
    pairs, _ = asyncio.run(dm.scan(_Driver(graph), "neo4j"))
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", AsyncMock(return_value=0)), \
         patch.object(demotion.actions, "execute", AsyncMock()) as execute:
        done, complete = asyncio.run(dm.demote(_Driver(graph), "neo4j", pairs, batch=10))
    assert (done, complete) == (0, False)
    assert not any("DELETE n" in q for q in graph.calls)
    execute.assert_not_awaited()


def test_a_sink_that_has_not_applied_the_batch_stops_the_run():
    graph = _Graph(ROWS, applied=False)
    pairs, _ = asyncio.run(dm.scan(_Driver(graph), "neo4j"))
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", AsyncMock(side_effect=len)), \
         patch.object(demotion.actions, "execute", AsyncMock()), \
         patch.object(demotion.asyncio, "sleep", AsyncMock()):
        done, complete = asyncio.run(
            dm.demote(_Driver(graph), "neo4j", pairs, batch=10, timeout_s=0.01))
    assert (done, complete) == (0, False)
    assert not any("DELETE n" in q for q in graph.calls)
