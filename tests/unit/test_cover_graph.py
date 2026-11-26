"""cover.graph: one buyer's procedures and cover state from the read rows."""

import asyncio

from src.consolidator.cover import graph
from tests.unit.test_candidates_route import _stub_session

TED = {"key": "123456-2025", "buyer_nif": "509574513", "same_as_nifs": [], "buyer": "A. R. M.",
       "history_dates": ["2025-07-01"], "history_kinds": ["award"], "value": 1000.0,
       "title": "Lavandaria", "notices": [], "winners": []}


def _base(key, proc, covered_by=(), proposed=()):
    return {"k": {"contract_key": key, "source_procedure_id": proc, "value_eur": 500.0,
                  "signed_date": "2025-06-05", "title": "Lavandaria"},
            "winners": [{"name": "Pessoa singular", "private_name": "Mónica Gonçalves",
                         "entity_kind": "NATURAL_PERSON"}],
            "bidders": [], "covered_by": list(covered_by), "proposed": list(proposed)}


def test_read_buyer_groups_lots_and_keeps_the_cover_state():
    driver = _stub_session([
        [TED, {**TED, "buyer": "A.R.M. (second authority node)"}],
        [_base("base-pt:1", "7256", covered_by=["999-2025"]),
         _base("base-pt:2", "7256", proposed=[{"ted": "123456-2025", "status": "declined"}, None]),
         _base("base-pt:3", None)],
    ])
    buyer = asyncio.run(graph.read_buyer(driver, "509574513"))
    assert [t.key for t in buyer.teds] == ["123456-2025"]
    groups = sorted((p.proc_id, len(p.contracts)) for p in buyer.bases)
    assert groups == [("7256", 2), ("base-pt:3", 1)]
    assert buyer.state.covered_by == {"base-pt:1": {"999-2025"}}
    assert buyer.state.proposed == {("base-pt:2", "123456-2025"): "declined"}
    winner = buyer.bases[0].contracts[0].winners[0]
    assert winner.person and winner.name == "Mónica Gonçalves"


def test_reads_are_read_only():
    driver = _stub_session([[], []])
    asyncio.run(graph.read_buyer(driver, "509574513"))
    for call in driver.session.call_args_list:
        assert call.kwargs["default_access_mode"] == graph.READ_ACCESS
