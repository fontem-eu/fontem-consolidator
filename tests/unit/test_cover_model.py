"""The shipped contract-cover model, read by the runtime evaluator.

ml/train_cover.py records what scikit-learn predicted for 300 training rows;
replaying them keeps the evaluator and the trees in step (a NaN routed the
wrong way changes these numbers long before it changes a decision).
"""

import json
import math
from pathlib import Path

import pytest

from src.consolidator.cover.decide import MODEL_PATH
from src.consolidator.cover.features import FEATURES
from src.consolidator.ml import model as ml_model

GOLDEN = Path(__file__).with_name("fixtures") / "contract_cover_v1_golden.json"


@pytest.fixture(scope="module", name="shipped")
def _shipped() -> ml_model.TreeModel:
    return ml_model.load(MODEL_PATH)


def test_evaluator_reproduces_scikit_learn(shipped):
    golden = json.loads(GOLDEN.read_text())
    assert golden["model"] == MODEL_PATH.name
    rows = golden["rows"]
    assert len(rows) >= 100
    assert any(v is None for row in rows for v in row["x"])  # missing values are exercised
    for row in rows:
        x = [math.nan if v is None else v for v in row["x"]]
        assert shipped.probability(x) == pytest.approx(row["p"], abs=1e-9)


def test_the_model_reads_the_features_the_matcher_computes(shipped):
    assert shipped.features == FEATURES


def test_assert_is_never_below_propose(shipped):
    th = shipped.thresholds["cover"]
    assert 0.5 < th.candidate <= th.auto < 1.0
