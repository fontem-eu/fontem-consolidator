"""demote_fuzzy_names: fuzzy assertions the fixed rule would only propose
go back to review.

What this pins: the scan keeps what the rule still asserts, what two
identifiers tie together and what a person decided, and demotes the rest
with the reason and a proposal below the auto-merge line; a bare name's
relatives are read once per page; a run goes through demotion.demote with
Company on both ends.
"""
# pylint: disable=protected-access,attribute-defined-outside-init
import asyncio
import io
from datetime import datetime, time as dtime, timezone
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from src.consolidator import demote_fuzzy_names as dm
from src.consolidator import demotion
from src.consolidator.rules.company.fuzzy import FuzzyNameSameCountry

AUTO = FuzzyNameSameCountry.auto_merge_threshold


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


def _edge(a_id, a, b_id, b, reviewer=None):
    return {"a_id": a_id, "b_id": b_id, "a": {"country": "LVA", **a},
            "b": {"country": "LVA", **b}, "confidence": 0.98, "reviewer": reviewer}


EDGES = [
    _edge("a1", {"name": 'SIA "Dzintaru koncertzāle"', "registered_as": "40003378932"},
          "b1", {"name": 'Sabiedrība ar ierobežotu atbildību "Dzintaru koncertzāle"'}),
    _edge("a2", {"name": 'SIA "M Holding"', "vat": "LV40203392939"},
          "b2", {"name": "SIA MF HOLDING", "registered_as": "40203287299"}),
    _edge("a3", {"name": "SIA “Sladus gaļas kombināts”"},
          "b3", {"name": 'SIA "SALDUS GAĻAS KOMBINĀTS"', "registered_as": "48503005555"}),
    _edge("a4", {"name": "SIA GP Projects", "vat": "LV40103481785"},
          "b4", {"name": "SIA GPT Projects", "registered_as": "40103481785"}),
    _edge("a5", {"name": "SIA GP Projekts"}, "b5", {"name": "SIA GPT Projects"},
          reviewer="anna"),
    # the same edge read from its other end
    _edge("b1", {"name": 'Sabiedrība ar ierobežotu atbildību "Dzintaru koncertzāle"'},
          "a1", {"name": 'SIA "Dzintaru koncertzāle"', "registered_as": "40003378932"}),
]


class _Session:
    def __init__(self, relatives=None):
        self.relatives, self.calls = relatives or {}, []

    async def run(self, query, **params):
        self.calls.append(query)
        rows = [{"key": r["key"], "relatives": self.relatives.get(r["key"], [])}
                for r in params.get("rows", [])]
        return _Result(rows)


def _scan(edges, session=None):
    scan = dm.Scan()
    asyncio.run(dm.classify_page(session or _Session(), edges, scan))
    return scan


def test_the_scan_keeps_what_the_rule_asserts_ties_or_a_person_decided():
    scan = _scan(EDGES)
    assert len(scan.seen) == 5
    assert dict(scan.kept_why) == {"asserted": 1, "shared_vat_registered_as": 1, "reviewed": 1}
    assert {p["source_id"]: p["reason"] for p in scan.demote} == {
        "a2": "identifier_conflict", "a3": "names_differ"}


def test_a_demoted_pair_is_proposed_below_the_auto_merge_line():
    scan = _scan(EDGES)
    by = {p["source_id"]: p for p in scan.demote}
    assert all(p["confidence"] < AUTO for p in scan.demote)
    conflict = by["a2"]["details"]
    assert conflict["conflict"] is True
    assert conflict["conflicting_property"] == "vat_registered_as"
    assert (conflict["left"], conflict["right"]) == ("40203392939", "40203287299")
    assert by["a3"]["details"]["demotion_reason"] == "names_differ"


def test_bare_names_have_their_relatives_read_once_per_page():
    bare = _edge("p1", {"name": "pierre fabre", "country": "FRA"},
                 "p2", {"name": "PIERRE FABRE SA", "country": "FRA"})
    bare["a"]["country"] = bare["b"]["country"] = "FRA"
    session = _Session({"p1|p2": [{"name": "Pierre Fabre Médicament", "lei": "969500ZZ"}]})
    scan = _scan([bare, EDGES[0]], session)
    assert len(session.calls) == 1
    assert [p["reason"] for p in scan.demote] == ["ambiguous_bare_name"]


def test_a_run_demotes_through_demotion_with_company_on_both_ends():
    scan = _scan(EDGES)
    spec_seen = {}

    async def _demote(_driver, _database, spec, pairs, *, batch, pace):
        spec_seen.update(spec=spec, pairs=pairs, batch=batch, pace=pace)
        return len(pairs), True

    class _Opts:
        dry_run, batch, page, kept_sample = False, 50, 10, 5
        pause, window, tz, no_pairs = 1.5, None, "Europe/Lisbon", False
        different_only = False

    async def _scan_graph(*_a, **_k):
        return scan

    with patch.object(dm, "scan_graph", _scan_graph), \
         patch.object(dm.demotion, "demote", _demote), \
         patch.object(dm.demotion, "repair_stranded", AsyncMock(return_value=0)), \
         patch("src.consolidator.neo4j.client.get_driver", AsyncMock()), \
         patch("src.consolidator.neo4j.client.close_driver", AsyncMock()):
        out = io.StringIO()
        assert asyncio.run(dm.run(_Opts(), out)) is True
    spec = spec_seen["spec"]
    assert (spec.source_label, spec.target_label, spec.rule) == (
        "Company", "Company", "fuzzy_name_same_country")
    assert [p["source_id"] for p in spec_seen["pairs"]] == ["a2", "a3"]
    assert (spec_seen["pace"].batch, spec_seen["pace"].pause) == (50, 1.5)
    assert '"demoted": 2' in out.getvalue()


def test_retract_rows_name_both_companies():
    rows = demotion.retract_rows(dm.SPEC, [{"source_id": "a2", "target_id": "b2"}])
    assert rows[0]["a_iri"].endswith("/Company/a2")
    assert rows[0]["b_iri"].endswith("/Company/b2")
    assert rows[0]["reviewer"] == dm.REVIEWER
    assert rows[0]["retracted_method"] == "fuzzy_name_same_country"


def test_kept_pairs_are_counted_and_sampled_not_listed():
    """Prod keeps ~1M; the report holds a fixed-size uniform sample."""
    scan = dm.Scan(sample_size=10)
    for i in range(1000):
        scan.keep({"source_id": f"s{i}", "target_id": f"t{i}"}, "asserted")
    assert scan.kept == 1000
    assert len(scan.kept_sample) == 10
    assert len({p["source_id"] for p in scan.kept_sample}) == 10
    assert any(int(p["source_id"][1:]) >= 10 for p in scan.kept_sample)


def test_a_window_open_now_runs_now_and_a_closed_one_opens_tomorrow():
    tz = ZoneInfo("Europe/Lisbon")
    start, end = dtime(9, 45), dtime(19, 30)
    now = datetime(2026, 11, 23, 12, 0, tzinfo=tz)
    assert dm.next_window(now, start, end) == (now, datetime(2026, 11, 23, 19, 30, tzinfo=tz))
    early = datetime(2026, 11, 24, 7, 0, tzinfo=tz)
    assert dm.next_window(early, start, end)[0] == datetime(2026, 11, 24, 9, 45, tzinfo=tz)
    late = datetime(2026, 11, 23, 19, 30, tzinfo=tz)
    assert dm.next_window(late, start, end) == (
        datetime(2026, 11, 24, 9, 45, tzinfo=tz), datetime(2026, 11, 24, 19, 30, tzinfo=tz))


def test_a_stranded_pair_is_proposed_like_any_demoted_one():
    a = {"name": "SIA GP Projects", "country": "LVA"}
    b = {"name": "SIA GPT Projects", "country": "LVA"}
    confidence, details = dm._propose_stranded(a, b)
    assert confidence < AUTO
    assert details["demotion_reason"] == "names_differ"


def test_utc_needs_no_tz_database():
    """The image has no tz database; a window in UTC must still work."""
    assert dm._zone("UTC") is timezone.utc
    assert dm._zone("utc") is timezone.utc


def _pol(a_id, a, b_id, b):
    edge = _edge(a_id, a, b_id, b)
    edge["a"]["country"] = edge["b"]["country"] = "POL"
    return edge


#: Prod, 2026-12-20: Philips Polska's record (its VAT) next to a record its
#: links were drawn to while a notice had it named "Siemens Healthcare".
RENAMED = _pol("p1", {"name": "PHILIPS POLSKA spółka z ograniczoną odpowiedzialnością",
                      "vat": "PL5260210955"},
               "s1", {"name": "Siemens Healthcare Sp. z o.o."})


def test_different_only_demotes_what_says_two_firms_and_keeps_near_names():
    scan = dm.Scan(different_only=True)
    asyncio.run(dm.classify_page(_Session(), EDGES + [RENAMED], scan))
    assert {p["source_id"]: p["reason"] for p in scan.demote} == {
        "a2": "identifier_conflict", "p1": "names_differ"}
    # A typo of one name is not evidence of two firms: kept, and counted.
    assert scan.kept_why["not_different:names_differ"] == 1
    assert dm.report(scan, dry_run=True, outcome=(0, True))["different_only"] is True


def test_without_the_option_every_pair_the_rule_would_not_assert_is_demoted():
    scan = _scan(EDGES + [RENAMED])
    assert {p["source_id"] for p in scan.demote} == {"a2", "a3", "p1"}


def test_names_far_apart_is_what_the_rule_would_not_even_propose():
    assert dm.different(RENAMED["a"], RENAMED["b"], "names_differ")
    near = EDGES[2]
    assert not dm.different(near["a"], near["b"], "names_differ")
    assert dm.different({}, {}, "country_differs")
    assert not dm.different({}, {}, "homonym_firms")


def test_restore_reads_the_pairs_and_scans_nothing(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text('[{"source_id": "a", "target_id": "b", "a_name": "ignored"}]', encoding="utf-8")
    seen = {}

    async def _restore(_driver, _database, spec, pairs, *, confidence, reason):
        seen.update(spec=spec, pairs=pairs, confidence=confidence, reason=reason)
        return 1, 0

    class _Opts:
        restore = str(path)

    with patch.object(dm.demotion, "restore", _restore), \
         patch.object(dm, "scan_graph", AsyncMock(side_effect=AssertionError("scanned"))), \
         patch("src.consolidator.neo4j.client.get_driver", AsyncMock()), \
         patch("src.consolidator.neo4j.client.close_driver", AsyncMock()):
        out = io.StringIO()
        assert asyncio.run(dm.run(_Opts(), out)) is True
    assert seen["pairs"] == [{"source_id": "a", "target_id": "b"}]
    assert seen["confidence"] == AUTO
    assert seen["spec"].rule == "fuzzy_name_same_country"
    assert '"asserted": 1' in out.getvalue()
