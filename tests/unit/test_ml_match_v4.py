"""ml_company_match with model v4: the wide read, the model's own feature
selection, the shipped weights and the release they came from.

v4 is switched on by two settings (pooling + wide); the rule must then read
both sides with ml/context.py and score them with exactly the columns the
model file names -- a selected subset of FEATURES_V4, picked by name.
"""

# protected-access: the tests drive the rule's private retrieval seam.
# pylint: disable=protected-access

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.context import wide_profile
from src.consolidator.ml.features import FEATURES_V4, pair_features_v4
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.ml_match import V4_PATH, MlCompanyMatch, _featurize, _model

ROWS = [{"key": f"k{i}", "buyer": "b1", "buyer_contracts": 9, "nuts": "PL911", "cpv": "33696500",
         "year": "2025", "value": 1000.0, "title": "Odczynniki do diagnostyki", "procedure": "open",
         "tenders": 2, "framework": False, "single": False, "partners": []} for i in range(3)]


@pytest.fixture(name="wide")
def _wide(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", True)
    monkeypatch.setattr(settings, "ml_match_pooling", True)
    monkeypatch.setattr(settings, "ml_match_wide", True)


def _profile(gid: str, name: str, rows=ROWS, **members):
    return wide_profile("POL", [{"gmr_id": gid, "name": name, **members}], rows, {})


@pytest.mark.usefixtures("wide")
def test_both_switches_select_v4():
    assert _model().version == "4"
    assert _model().name == "company-match"


def test_v4_scores_its_own_columns_by_name():
    model = ml_model.load(V4_PATH)
    assert set(model.features) <= set(FEATURES_V4)
    a = _profile("a", "Euroimmun Polska Sp. z o.o.")
    b = _profile("b", '"EUROIMMNUN POLSKA" Sp. z o.o.')
    full = dict(zip(FEATURES_V4, pair_features_v4(a, b)))
    picked = _featurize(model, closest=False)(a, b)
    assert len(picked) == len(model.features)
    for name, value in zip(model.features, picked):
        assert value == full[name] or (math.isnan(value) and math.isnan(full[name]))


@pytest.mark.asyncio
@pytest.mark.usefixtures("wide")
async def test_the_wide_read_feeds_both_sides():
    me = Entity("Company", "me", {"gmr_id": "me", "name": "Euroimmun Polska Sp. z o.o.",
                                  "country": "POL"})
    hits = [{"gmr_id": "t", "name": '"EUROIMMNUN POLSKA" Sp. z o.o.'}]
    loader = AsyncMock(side_effect=[{"me": _profile("me", me.properties["name"])},
                                    {"t": _profile("t", hits[0]["name"])}])
    with patch.object(MlCompanyMatch, "_search", AsyncMock(return_value=hits)), \
            patch("src.consolidator.rules.company.ml_match.load_wide_profiles", loader), \
            patch("src.consolidator.neo4j.client.get_driver", AsyncMock()):
        (candidate,) = await MlCompanyMatch().find_candidates(me)
    assert loader.await_count == 2
    assert loader.call_args.kwargs["max_contracts"] == settings.ml_match_max_contracts
    assert candidate.context["ml_regime"] == "context"
    assert 0.0 <= candidate.context["ml_probability"] <= 1.0
    decision = await MlCompanyMatch().resolve(me, candidate)
    assert decision.details["ml_model"] == "company-match/4"


def test_v4_evaluator_reproduces_scikit_learn():
    golden = json.loads((Path(__file__).with_name("fixtures")
                         / "company_match_v4_golden.json").read_text())["rows"]
    model = ml_model.load(V4_PATH)
    assert len(golden) >= 100
    for row in golden:
        x = [math.nan if v is None else v for v in row["x"]]
        assert model.probability(x) == pytest.approx(row["p"], abs=1e-9)


def test_shipped_v4_is_the_released_one():
    manifest = Path(__file__).parents[2] / "ml" / "releases" / "company-match-v4.json"
    files = {f["file"]: f for f in json.loads(manifest.read_text())["files"]}
    assert files[V4_PATH.name]["sha256"] == hashlib.sha256(V4_PATH.read_bytes()).hexdigest()
    for dataset in ml_model.load(V4_PATH).meta["training"]["datasets"]:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]
