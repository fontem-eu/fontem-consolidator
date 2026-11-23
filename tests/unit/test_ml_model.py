"""The shipped company-match model, read by the runtime evaluator.

ml/train.py exports scikit-learn's trees to JSON and records what
scikit-learn itself predicted for 300 held-out rows. Replaying those rows
here is what keeps the pure-Python evaluator honest: a wrong comparison
direction, a NaN routed the wrong way or a dropped baseline changes these
numbers long before it changes a decision anyone would notice.
"""

import json
import math
from pathlib import Path

import pytest

from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import FEATURES

GOLDEN = Path(__file__).with_name("fixtures") / "company_match_v1_golden.json"


@pytest.fixture(scope="module", name="shipped")
def _shipped() -> ml_model.TreeModel:
    return ml_model.load(ml_model.DEFAULT_PATH)


def test_evaluator_reproduces_scikit_learn(shipped):
    rows = json.loads(GOLDEN.read_text())["rows"]
    assert len(rows) >= 100
    for row in rows:
        x = [math.nan if v is None else v for v in row["x"]]
        assert shipped.probability(x) == pytest.approx(row["p"], abs=1e-9)


def test_golden_rows_exercise_missing_context(shipped):
    # Without NaN rows the missing-value routing would go untested.
    rows = json.loads(GOLDEN.read_text())["rows"]
    assert any(v is None for row in rows for v in row["x"])
    assert len(shipped.trees) > 0


def test_model_features_are_the_serving_features(shipped):
    # The model indexes features by position: a reordered or renamed
    # feature list would feed it the wrong numbers without an error.
    assert list(shipped.features) == FEATURES


def test_thresholds_cover_both_regimes_in_order(shipped):
    for regime in ("context", "name_only"):
        th = shipped.thresholds[regime]
        assert 0.5 < th.candidate < th.auto < 1.0
    assert shipped.min_token_set == 80


def test_rejects_unknown_format(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"format": "pickle"}))
    with pytest.raises(ValueError, match="unsupported model format"):
        ml_model.load(path)


def test_rejects_wrong_feature_count(shipped):
    with pytest.raises(ValueError, match="expected"):
        shipped.probability([0.0])


def _stump(threshold: float, missing_left: bool) -> dict:
    return {"feature": [0, 0, 0], "threshold": [threshold, -1.0, 2.0],
            "left": [1, -1, -1], "right": [2, -1, -1],
            "missing_left": [int(missing_left), 0, 0]}


def _tiny(missing_left: bool) -> ml_model.TreeModel:
    return ml_model.TreeModel.from_json({
        "format": ml_model.FORMAT, "name": "t", "version": "0", "features": ["f"],
        "baseline": 0.5, "trees": [_stump(10.0, missing_left)],
        "thresholds": {"context": {"auto": 0.9, "candidate": 0.8}},
        "domain": {"min_token_set": 80},
    })


def test_split_goes_left_at_the_threshold_itself():
    tiny = _tiny(missing_left=True)
    assert tiny.raw([10.0]) == pytest.approx(0.5 - 1.0)
    assert tiny.raw([10.000001]) == pytest.approx(0.5 + 2.0)


@pytest.mark.parametrize("missing_left,expected", [(True, -0.5), (False, 2.5)])
def test_missing_value_follows_the_learned_direction(missing_left, expected):
    assert _tiny(missing_left).raw([math.nan]) == pytest.approx(expected)


def test_probability_is_a_stable_sigmoid():
    tiny = _tiny(missing_left=True)
    assert tiny.probability([0.0]) == pytest.approx(1 / (1 + math.exp(0.5)))
    assert 0.0 <= tiny.probability([1e9]) <= 1.0
