"""retract_number_conflicts: withdraw fuzzy equivalences between names
that carry different numbers, emit first and record second.

What this pins: the decision is the rule's own guard; a pair sharing a
hard identifier, or one a person decided, is spared and shown; a dry run
writes and emits nothing; a run batches, records only after a batch
landed, and stops on a short batch; an edge and its approved candidate
are one pair; the CLI's defaults and its exit code on a short run.
"""
# pylint: disable=protected-access,unused-argument,attribute-defined-outside-init
from __future__ import annotations

import asyncio
import io
import json
from unittest.mock import AsyncMock, patch

import pytest

from src.consolidator import retract_number_conflicts as rn


def _row(a_name, b_name, **kw):
    row = {
        "a_id": kw.pop("a_id", "a"), "a_name": a_name, "a_country": "POL",
        "a_lei": None, "a_vat": None, "a_reg": None,
        "b_id": kw.pop("b_id", "b"), "b_name": b_name, "b_country": "POL",
        "b_lei": None, "b_vat": None, "b_reg": None,
        "method": "fuzzy_name_same_country", "confidence": 0.99, "reviewer": None,
    }
    row.update(kw)
    return row


# ── the decision ──────────────────────────────────────────────────────


def test_a_number_conflict_is_retracted():
    assert rn.classify(_row("Městská část Praha 10", "Městská část Praha 1")) == (True, None)


def test_numbers_that_agree_are_not_a_conflict():
    assert rn.classify(_row("ACME 2000 S.L.", "ACME 2.000 S.L.U.")) == (False, None)
    assert rn.classify(_row("titulaire 2 ARCHEODUNUM", "titulaire 3 ARCHEODUNUM")) == (False, None)


@pytest.mark.parametrize("field,expected", [
    ("lei", "shared_lei"), ("vat", "shared_vat"), ("reg", "shared_registered_as"),
])
def test_a_shared_hard_identifier_spares_the_pair(field, expected):
    row = _row("Jantar 2 Sp. z o.o.", "Jantar 8 Sp. z o.o.",
               **{f"a_{field}": "PL 123-456", f"b_{field}": "pl123456"})
    assert rn.classify(row) == (True, expected)


def test_a_register_number_only_counts_within_one_country():
    row = _row("Jantar 2", "Jantar 8", a_reg="123", b_reg="123", b_country="CZE")
    assert rn.classify(row) == (True, None)


def test_different_identifiers_do_not_spare():
    row = _row("Jantar 2", "Jantar 8", a_vat="PL1", b_vat="PL2")
    assert rn.classify(row) == (True, None)


def test_a_reviewed_pair_is_spared():
    row = _row("Jantar 2", "Jantar 8", reviewer="someone")
    assert rn.classify(row) == (True, "reviewed")


# ── fakes ─────────────────────────────────────────────────────────────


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


class _Graph:
    """Rows the scan returns; every write statement is recorded."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.corrected: set[frozenset] = set()
        self.writes: list[tuple[str, dict]] = []
        self.reviews = AsyncMock()
        self.pages = 0

    def run(self, query, **params):
        if "SKIP $skip" in query:
            self.pages += 1
            ids = sorted({r["a_id"] for r in self.rows if r["a_id"] > params["after"]})
            skip = params["skip"]
            return _Result([{"id": ids[skip]}] if len(ids) > skip else [])
        if "SAME_AS|SAME_AS_CANDIDATE" in query:
            assert params["methods"]
            return _Result([r for r in self.rows
                            if params["after"] < r["a_id"] <= params["upto"]
                            and frozenset((r["a_id"], r["b_id"])) not in self.corrected])
        self.writes.append((query, params))
        if "NOT_SAME_AS" in query:
            self.corrected.add(frozenset((params["from"], params["to"])))
        return _Result([])


class _Driver:
    def __init__(self, graph):
        self.graph = graph

    def session(self, database=None):
        graph = self.graph

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def run(self, query, **params):
                return graph.run(query, **params)
        return _S()


def _praha(i):
    return _row(f"Městská část Praha {i}", f"Městská část Praha {i}{i}",
                a_id=f"p{i}", b_id=f"q{i}")


def _scan(graph, page=10_000):
    return asyncio.run(rn.scan(_Driver(graph), "neo4j", list(rn.DEFAULT_METHODS), page))


# ── scan ──────────────────────────────────────────────────────────────


def test_the_scan_sorts_conflicts_spared_and_passing_pairs():
    graph = _Graph([
        _praha(1),
        _row("Jantar 2", "Jantar 8", a_id="j2", b_id="j8", a_lei="L1", b_lei="L1"),
        _row("ACME 2000", "ACME 2.000", a_id="x", b_id="y"),
    ])
    conflicts, spared, scanned = _scan(graph)
    assert scanned == 3
    assert [(c["a_id"], c["b_id"]) for c in conflicts] == [("p1", "q1")]
    assert conflicts[0]["numbers"] == [["1"], ["11"]]
    assert [(s["a_id"], s["spared"]) for s in spared] == [("j2", "shared_lei")]


def test_an_edge_and_its_approved_candidate_are_one_pair():
    graph = _Graph([_praha(1), {**_praha(1), "a_id": "q1", "b_id": "p1"}])
    conflicts, _, scanned = _scan(graph)
    assert scanned == 1
    assert len(conflicts) == 1


def test_the_scan_pages_by_start_node_and_reads_every_edge_once():
    graph = _Graph([_praha(i) for i in range(1, 6)])
    conflicts, _, scanned = _scan(graph, page=2)
    assert scanned == 5
    assert len(conflicts) == 5
    # p1..p5 in pages of two: boundaries after p2 and p4, then the tail.
    assert graph.pages == 3


# ── the run ───────────────────────────────────────────────────────────


def _retract(graph, pairs, *, batch=2, emit=None):
    emit = emit or AsyncMock(side_effect=len)
    with patch.object(rn.eventlog, "emit_retract_same_as_many", emit), \
         patch("src.consolidator.actions.audit.record_review", graph.reviews):
        out = asyncio.run(rn.retract(
            _Driver(graph), "neo4j", pairs, batch=batch, reviewer="bot",
        ))
    return out, emit


def test_a_run_emits_per_batch_then_records_each_pair():
    graph = _Graph([_praha(i) for i in range(1, 6)])
    conflicts, _, _ = _scan(graph)
    (retracted, complete), emit = _retract(graph, conflicts, batch=2)
    assert (retracted, complete) == (5, True)
    assert emit.await_count == 3
    first = emit.await_args_list[0].args[0]
    assert first[0]["a_iri"].endswith("/Company/p1")
    assert first[0]["b_iri"].endswith("/Company/q1")
    assert first[0]["retracted_method"] == "fuzzy_name_same_country"
    assert first[0]["reviewer"] == "bot"
    assert "#412" in first[0]["reason"]
    assert graph.corrected == {frozenset((f"p{i}", f"q{i}")) for i in range(1, 6)}
    assert graph.reviews.await_count == 5


def test_a_short_batch_records_nothing_and_stops():
    graph = _Graph([_praha(i) for i in range(1, 6)])
    conflicts, _, _ = _scan(graph)
    (retracted, complete), emit = _retract(
        graph, conflicts, batch=2, emit=AsyncMock(side_effect=[2, 0]),
    )
    assert (retracted, complete) == (2, False)
    assert emit.await_count == 2
    assert graph.corrected == {frozenset(("p1", "q1")), frozenset(("p2", "q2"))}


def test_a_re_run_finds_nothing_to_do():
    graph = _Graph([_praha(1), _praha(2)])
    _retract(graph, _scan(graph)[0])
    assert _scan(graph)[0] == []


def test_run_writes_the_report_and_a_dry_run_emits_nothing():
    graph = _Graph([_praha(1), _row("Jantar 2", "Jantar 8", a_id="j2", b_id="j8",
                                    reviewer="human")])
    emit = AsyncMock()
    out = io.StringIO()
    with patch.object(rn, "get_driver", AsyncMock(return_value=_Driver(graph))), \
         patch.object(rn, "close_driver", AsyncMock()) as close, \
         patch.object(rn.eventlog, "emit_retract_same_as_many", emit):
        assert asyncio.run(rn.run(rn.Options(dry_run=True), out)) is True
    emit.assert_not_awaited()
    close.assert_awaited_once()
    assert not graph.writes
    rep = json.loads(out.getvalue())
    assert rep["dry_run"] is True
    assert rep["counts"] == {"scanned": 2, "conflicts": 1,
                             "spared": {"reviewed": 1}, "retracted": 0}


def test_run_retracts_and_reports():
    graph = _Graph([_praha(1)])
    out = io.StringIO()
    with patch.object(rn, "get_driver", AsyncMock(return_value=_Driver(graph))), \
         patch.object(rn, "close_driver", AsyncMock()), \
         patch.object(rn.eventlog, "emit_retract_same_as_many", AsyncMock(side_effect=len)), \
         patch("src.consolidator.actions.audit.record_review", graph.reviews):
        assert asyncio.run(rn.run(rn.Options(), out)) is True
    rep = json.loads(out.getvalue())
    assert rep["counts"]["retracted"] == 1
    assert rep["complete"] is True


def test_only_matching_retracts_the_family_and_holds_the_rest():
    graph = _Graph([
        _row("Gara aggiudicata come da determina n. 12", "Gara aggiudicata come da determina n. 9",
             a_id="g1", b_id="g2"),
        _praha(1),
    ])
    out = io.StringIO()
    with patch.object(rn, "get_driver", AsyncMock(return_value=_Driver(graph))), \
         patch.object(rn, "close_driver", AsyncMock()), \
         patch.object(rn.eventlog, "emit_retract_same_as_many", AsyncMock(side_effect=len)), \
         patch("src.consolidator.actions.audit.record_review", graph.reviews):
        assert asyncio.run(rn.run(rn.Options(only_matching="(?i)^gara aggiudicata"), out))
    rep = json.loads(out.getvalue())
    assert rep["counts"]["retracted"] == 1
    assert rep["counts"]["held"] == 1
    assert [p["a_id"] for p in rep["held"]] == ["p1"]
    assert graph.corrected == {frozenset(("g1", "g2"))}


def test_without_a_pattern_nothing_is_held():
    assert rn.split_held([{"a_name": "x", "b_name": "y"}], None) == (
        [{"a_name": "x", "b_name": "y"}], [])


# ── CLI ───────────────────────────────────────────────────────────────


def test_cli_defaults_and_report_file(tmp_path):
    report = tmp_path / "r.json"
    with patch.object(rn, "run", AsyncMock(return_value=True)) as run:
        rn.main(["--dry-run", "--report", str(report)])
    opts = run.await_args.args[0]
    assert opts.dry_run is True
    assert opts.batch == 100
    assert opts.page == 10_000
    assert opts.methods == rn.DEFAULT_METHODS
    assert opts.reviewer == rn.DEFAULT_REVIEWER


def test_cli_flags_and_a_short_run_exits_nonzero():
    with patch.object(rn, "run", AsyncMock(return_value=False)) as run, \
         pytest.raises(SystemExit) as exc:
        rn.main(["--batch", "7", "--method", "m1", "--method", "m2", "--reviewer", "r"])
    assert exc.value.code == 1
    opts = run.await_args.args[0]
    assert opts.batch == 7
    assert opts.methods == ("m1", "m2")
    assert opts.reviewer == "r"
