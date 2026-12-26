"""demote_authority_names: turn name assertions the fixed rule would only
propose back into proposals.

What this pins: the scan reads each page's name groups and keeps what the
fixed rule still asserts or a person decided; the rest is demoted with
its reason; a run retracts and re-proposes Authority <-> Authority pairs.
"""
# pylint: disable=protected-access,attribute-defined-outside-init,unused-argument
import asyncio
from unittest.mock import AsyncMock, patch

from src.consolidator import demote_authority_names as dm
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


def _n(name, nuts=None, nid=None):
    return {"name": name, "name_clean": name.lower().replace(" ", ""), "country": "POL",
            "nuts": nuts, "national_id": nid}


def _row(i, a, b, reviewer=None):
    return {"a_id": f"a{i}", "b_id": f"b{i}", "a": a, "b": b, "reviewer": reviewer}


ROWS = [
    _row(1, _n("Gmina Kietrz", nid="1234567890"), _n("Gmina Kietrz", nid="123-456-78-90")),
    _row(2, _n("Zakład Gospodarki Komunalnej"), _n("Zakład Gospodarki Komunalnej")),
    _row(3, _n("Okręgowy Szpital Kolejowy"), _n("Okręgowy Szpital Kolejowy")),
    _row(4, _n("Gmina Rogoźno", "PL616"), _n("Gmina Rogoźno", "PL418")),
    _row(5, _n("Szpital Powiatowy"), _n("Szpital Powiatowy"), reviewer="someone"),
]
#: The other nodes carrying the third name sit in two regions.
GROUPS = {"okręgowyszpitalkolejowy": [_n("x", "PL22A"), _n("y", "PL911")]}


class _Graph:
    def __init__(self, rows, applied=True):
        self.rows, self.applied, self.calls, self.pages = rows, applied, [], 0

    async def run(self, query, **params):
        self.calls.append(query)
        if "SKIP $skip" in query:
            self.pages += 1
            return _Result([] if self.pages > 1 else [{"id": "zzz"}])
        if "MATCH (a)-[e:SAME_AS]->(b:Authority)" in query:
            return _Result(self.rows if params["after"] == "" else [])
        if "UNWIND $keys" in query:
            return _Result([{"name_clean": k[0], "country": k[1],
                             "nodes": GROUPS.get(k[0], [])} for k in params["keys"]])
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


def test_the_scan_keeps_what_the_fixed_rule_asserts_or_a_person_decided():
    scan = asyncio.run(dm.scan_graph(_Driver(_Graph(ROWS)), "neo4j"))
    assert len(scan.seen) == 5
    assert dict(scan.kept_why) == {"identifier": 1, "reviewed": 1}
    assert [(p["source_id"], p["reason"]) for p in scan.demote] == [
        ("a2", "generic_name"), ("a3", "name_shared_across_regions"), ("a4", "regions_differ")]
    report = dm.report(scan, dry_run=True, outcome=(0, True))
    assert report["counts"]["to_demote"] == {
        "generic_name": 1, "name_shared_across_regions": 1, "regions_differ": 1}


def test_a_pair_read_from_both_ends_is_counted_once():
    rows = ROWS[:1] + [{**ROWS[0], "a_id": "b1", "b_id": "a1"}]
    scan = asyncio.run(dm.scan_graph(_Driver(_Graph(rows)), "neo4j"))
    assert len(scan.seen) == 1
    assert scan.kept == 1


def test_a_run_retracts_and_proposes_authority_pairs():
    graph = _Graph(ROWS)
    scan = asyncio.run(dm.scan_graph(_Driver(graph), "neo4j"))
    emit = AsyncMock(side_effect=len)
    execute = AsyncMock(return_value="flag")
    with patch.object(demotion.eventlog, "emit_retract_same_as_many", emit), \
         patch.object(demotion.actions, "execute", execute):
        done, complete = asyncio.run(demotion.demote(
            _Driver(graph), "neo4j", dm.SPEC, scan.demote, batch=2))
    assert (done, complete) == (3, True)
    row = emit.await_args_list[0].args[0][0]
    assert row["a_iri"].endswith("/Authority/a2")
    assert row["b_iri"].endswith("/Authority/b2")
    assert row["reviewer"] == dm.REVIEWER
    assert row["retracted_method"] == dm.RULE
    decisions = [c.kwargs["decision"] for c in execute.await_args_list]
    assert [d.action for d in decisions] == ["flag"] * 3
    assert (decisions[0].entity_type, decisions[0].target_type) == ("Authority", None)
    assert decisions[0].details["propose_reason"] == "generic_name"
