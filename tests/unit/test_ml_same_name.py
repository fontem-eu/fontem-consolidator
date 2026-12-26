"""The same-name model's population features and rule.

Neo4j is faked; the shipped same-name model scores the pairs, so these also
pin that the rule feeds it features in the order it was trained on.
"""

# protected-access: the tests drive the rule's private retrieval seam.
# pylint: disable=protected-access

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import settings
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import FEATURES
from src.consolidator.ml.population import POPULATION_FEATURES, load_population, summarise
from src.consolidator.ml.profile import Profile, from_contracts
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.ml_same_name import DEFAULT_PATH, MlSameNameMatch
from src.consolidator.rules.loader import load_all
from src.consolidator.rules.registry import list_rules

MODEL = ml_model.load(DEFAULT_PATH)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(settings, "ml_same_name_enabled", True)


class _Result:
    def __init__(self, records):
        self._records = records

    def __aiter__(self):
        self._it = iter(self._records)  # pylint: disable=attribute-defined-outside-init
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _driver(records):
    session = AsyncMock()
    session.run = AsyncMock(return_value=_Result(records))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    return driver, session


def test_population_counts_distinct_registered_firms_and_vats():
    others = [
        {"lei": "529900T8BM49AURSDO55", "registered_as": "HRB 1", "vat": "DE123456789",
         "contracts": True},
        {"lei": "529900T8BM49AURSDO55", "vat": "DE 123 456 789", "contracts": False},  # same firm
        {"registered_as": "HRB 2", "contracts": True},
        {"vat": "DE987654321"},
    ]
    nodes, registered, vats, with_contracts = summarise(others)
    assert nodes == pytest.approx(math.log1p(4))
    assert registered == 2  # the LEI holder (twice) and HRB 2
    assert vats == 2  # canonical VATs, spacing aside
    assert with_contracts == pytest.approx(math.log1p(2))


def test_population_of_a_name_nobody_else_bears():
    assert summarise([]) == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_population_read_excludes_the_pair_and_keys_rows():
    driver, session = _driver([{"key": "k", "others": [{"vat": "DE123456789"}]}])
    rows = [{"key": "k", "clean": "acme", "name": "Acme", "country": "DEU", "exclude": ["a", "b"]}]
    got = await load_population(driver, "neo4j", rows)
    assert session.run.call_args.kwargs == {"rows": rows}
    assert got["k"][2] == 1.0
    assert await load_population(driver, None, []) == {}


def test_model_reads_the_serving_features_in_order():
    assert list(MODEL.features) == FEATURES + POPULATION_FEATURES
    for regime in ("context", "name_only"):
        assert MODEL.thresholds[regime].candidate < MODEL.thresholds[regime].auto


@pytest.mark.asyncio
async def test_off_unless_enabled(monkeypatch):
    monkeypatch.setattr(settings, "ml_same_name_enabled", False)
    entity = Entity("Company", "a", {"name": "x", "country": "PRT"})
    assert not await MlSameNameMatch().applies(entity)


def _contracts(n):
    return [{"buyer": "b1", "buyer_contracts": 40, "nuts": "PT170", "cpv": "45000000",
             "year": "2025", "value": 50000} for _ in range(n)]


@pytest.mark.asyncio
async def test_candidates_are_the_namesakes_that_fold_to_one_name():
    me = Entity("Company", "me", {"gmr_id": "me", "name": "Farmácia Central, Lda",
                                  "name_clean": "farmaciacentrallda", "country": "PRT"})
    hits = [{"gmr_id": "same", "name": "FARMACIA CENTRAL LDA", "country": "PRT"},
            # One name_clean, other words: not the same name.
            {"gmr_id": "glued", "name": "FarmaciaCentral Lda", "country": "PRT"}]
    profiles = {"me": from_contracts(me.properties["name"], "PRT", _contracts(4)),
                "same": from_contracts(hits[0]["name"], "PRT", _contracts(3))}
    population = AsyncMock(return_value={"same": [math.log1p(3), 2.0, 1.0, math.log1p(2)]})
    with patch.object(MlSameNameMatch, "_namesakes", AsyncMock(return_value=hits)), \
            patch("src.consolidator.rules.company.ml_same_name.load_profiles",
                  AsyncMock(return_value=profiles)), \
            patch("src.consolidator.rules.company.ml_same_name.load_population", population), \
            patch("src.consolidator.neo4j.client.get_driver", AsyncMock()):
        candidates = await MlSameNameMatch().find_candidates(me)
    assert [c.entity.id for c in candidates] == ["same"]
    (row,) = population.call_args.args[2]
    assert row["exclude"] == ["me", "same"]
    assert row["clean"] == "farmaciacentrallda"
    assert candidates[0].context["ml_regime"] == "context"
    assert 0.0 <= candidates[0].context["ml_probability"] <= 1.0


def _candidate(p, regime="context", **props):
    target = Entity("Company", "them", {"gmr_id": "them", "name": "x", "country": "PRT", **props})
    return Candidate(entity=target, context={"ml_probability": p, "ml_regime": regime})


@pytest.mark.asyncio
@pytest.mark.parametrize("regime", ["context", "name_only"])
async def test_thresholds_decide_per_regime(regime):
    th = MODEL.thresholds[regime]
    me = Entity("Company", "me", {"gmr_id": "me", "name": "x", "country": "PRT"})
    rule = MlSameNameMatch()
    assert (await rule.resolve(me, _candidate(th.auto + 1e-6, regime))).action == "merge"
    between = (th.auto + th.candidate) / 2
    assert (await rule.resolve(me, _candidate(between, regime))).action == "flag"
    assert (await rule.resolve(me, _candidate(th.candidate, regime))).action == "noop"


@pytest.mark.asyncio
async def test_a_hard_identifier_conflict_is_never_matched():
    me = Entity("Company", "me", {"gmr_id": "me", "name": "x", "country": "PRT",
                                  "vat": "PT501234567"})
    decision = await MlSameNameMatch().resolve(me, _candidate(0.99999, vat="PT509876543"))
    assert decision.action == "noop"
    assert decision.details["skipped"] == "hard_id_conflict"


def test_registered_beside_the_company_matcher():
    load_all()
    names = [r.name for r in list_rules()]
    assert names.index("ml_same_name_match") < names.index("exact_name_country_match")
    rule = next(r for r in list_rules() if r.name == "ml_same_name_match")
    assert not rule.force_auto_merge


def test_a_profile_without_contracts_is_the_name_only_regime():
    assert not Profile("x").has_context


def test_evaluator_reproduces_scikit_learn_for_the_same_name_model():
    golden = json.loads((Path(__file__).with_name("fixtures")
                         / "company_same_name_v1_golden.json").read_text())["rows"]
    assert len(golden) >= 100
    for row in golden:
        x = [math.nan if v is None else v for v in row["x"]]
        assert MODEL.probability(x) == pytest.approx(row["p"], abs=1e-9)


def test_shipped_same_name_model_is_the_released_one():
    manifest = Path(__file__).parents[2] / "ml" / "releases" / "company-same-name-v1.json"
    files = {f["file"]: f for f in json.loads(manifest.read_text())["files"]}
    shipped = hashlib.sha256(DEFAULT_PATH.read_bytes()).hexdigest()
    assert files[DEFAULT_PATH.name]["sha256"] == shipped
    for dataset in MODEL.meta["training"]["datasets"]:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]
