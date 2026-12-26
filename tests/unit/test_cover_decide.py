"""cover.decide: one TED procedure per BASE procedure, asserted only when nothing competes."""

import asyncio

from fontem_event_schemas import validate

from src.consolidator import eventlog
from src.consolidator.cover.decide import Decision, choose, decide
from src.consolidator.cover.features import FEATURES
from src.consolidator.cover.graph import Buyer, CoverState
from src.consolidator.cover.write import PREDICATE, relationship_rows
from src.consolidator.ml.model import FORMAT, TreeModel
from tests.unit.test_cover_features import BUYER, _contract, _proc, _ted

AUTO, CANDIDATE = 0.9, 0.5


def test_a_clear_best_is_asserted_and_a_close_runner_up_is_proposed():
    assert choose([("P", "T1", 0.95), ("P", "T2", 0.1)], AUTO, CANDIDATE) == {
        ("P", "T1"): ("assert", 0.1)}
    assert choose([("P", "T1", 0.95), ("P", "T2", 0.6)], AUTO, CANDIDATE) == {
        ("P", "T1"): ("propose", 0.6)}


def test_two_procedures_claiming_one_ted_procedure_go_to_review():
    out = choose([("P2023", "T", 0.97), ("P2024", "T", 0.96)], AUTO, CANDIDATE)
    assert out == {("P2023", "T"): ("propose", 0.0), ("P2024", "T"): ("propose", 0.0)}


def test_below_candidate_nothing_happens():
    assert not choose([("P", "T", 0.5), ("Q", "T", 0.2)], AUTO, CANDIDATE)
    assert choose([("P", "T", 0.7)], AUTO, CANDIDATE) == {("P", "T"): ("propose", 0.0)}


def _model() -> TreeModel:
    """Exact value -> 0.99, otherwise -> 0.01 (one split on v_exact)."""
    return TreeModel.from_json({
        "format": FORMAT, "name": "contract-cover", "version": "test", "features": list(FEATURES),
        "baseline": 0.0, "domain": {"min_token_set": 0.0},
        "thresholds": {"cover": {"auto": AUTO, "candidate": CANDIDATE}},
        "trees": [{"feature": [FEATURES.index("v_exact"), 0, 0], "threshold": [0.5, -4.6, 4.6],
                   "left": [1, -1, -1], "right": [2, -1, -1], "missing_left": [1, 0, 0]}],
    })


def _buyer(*procs, state=None):
    return Buyer(BUYER, [_ted()], list(procs), state or CoverState())


def test_every_lot_of_an_asserted_procedure_is_covered():
    lots = _proc("7256/2025", _contract("base-pt:1", value_eur=136343.29),
                 _contract("base-pt:2", value_eur=100000.0))
    decisions, _ = decide(_buyer(lots), _model())
    assert [(d.action, d.base_key, d.ted_key) for d in decisions] == [
        ("assert", "base-pt:1", "123456-2025"), ("assert", "base-pt:2", "123456-2025")]
    [row, _] = relationship_rows(decisions)
    assert row["predicate"] == PREDICATE
    assert row["src_iri"] == "http://data.fontem.eu/id/ContractEntity/base-pt:1"
    assert row["dst_iri"] == "http://data.fontem.eu/id/ContractEntity/123456-2025"


def test_covered_and_declined_contracts_are_left_alone():
    state = CoverState(covered_by={"base-pt:1": {"999-2025"}},
                       proposed={("base-pt:2", "123456-2025"): "declined"})
    a = _proc("1/2025", _contract("base-pt:1"))
    b = _proc("2/2025", _contract("base-pt:2", signed_date="2024-06-05"))
    decisions, _ = decide(_buyer(a, b, state=state), _model())
    assert not decisions


def test_identical_annual_contracts_are_proposed_not_asserted():
    this_year = _proc("1/2025", _contract("base-pt:1"))
    last_year = _proc("1/2024", _contract("base-pt:2", signed_date="2024-06-05"))
    decisions, _ = decide(_buyer(this_year, last_year), _model())
    assert {d.action for d in decisions} == {"propose"}
    assert len(decisions) == 2


class _Log:  # the fontem_events EventLog surface emit_relationships_many uses
    def __init__(self, fail=False):
        self.events, self.fail = [], fail

    def batch(self, batch_id, producer):  # pylint: disable=unused-argument
        log = self

        class _Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def upsert(self, event_type, *, iri, domain, payload):
                if log.fail:
                    raise RuntimeError("events database down")
                log.events.append((event_type, iri, domain, payload))
        return _Batch()


def test_assertions_are_one_batch_of_valid_upsert_relationship_events(monkeypatch):
    log = _Log()
    monkeypatch.setattr(eventlog, "_get_log", lambda: log)
    lots = _proc("7256/2025", _contract("base-pt:1", value_eur=136343.29),
                 _contract("base-pt:2", value_eur=100000.0))
    decisions, _ = decide(_buyer(lots), _model())
    assert asyncio.run(eventlog.emit_relationships_many(relationship_rows(decisions))) == 2
    for event_type, iri, domain, payload in log.events:
        validate(event_type, 1, payload)
        assert (iri, domain) == (payload["src_iri"], "consolidation")
        assert payload["properties"]["method"] == "contract_cover_v1"


def test_a_failed_batch_reports_nothing_landed(monkeypatch):
    monkeypatch.setattr(eventlog, "_get_log", lambda: _Log(fail=True))
    rows = relationship_rows([Decision("assert", "base-pt:1", "T", "P", 0.99, 0.0)])
    assert asyncio.run(eventlog.emit_relationships_many(rows)) == 0


def test_write_without_an_event_log_refuses_to_run(monkeypatch, capsys):
    from src.consolidator.cover import __main__ as job  # pylint: disable=import-outside-toplevel
    monkeypatch.delenv("EVENTS_DATABASE_URL", raising=False)
    try:
        job.main(["--write", "--nif", "509574513"])
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("--write ran without an event log")
    assert "EVENTS_DATABASE_URL" in capsys.readouterr().err
