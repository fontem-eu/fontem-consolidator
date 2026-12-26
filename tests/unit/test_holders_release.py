"""The shipped shareholder model is the released one, trained on the released datasets
(ml/publish.py, ml/releases/shareholder-match-v1.json)."""

import hashlib
import json
from pathlib import Path

from src.consolidator.ml import model as ml_model

MANIFEST = Path(__file__).parents[2] / "ml" / "releases" / "shareholder-match-v1.json"
MODEL = ml_model.DEFAULT_PATH.with_name("shareholder_match_v1.json")


def _files() -> dict[str, dict]:
    return {f["file"]: f for f in json.loads(MANIFEST.read_text())["files"]}


def test_the_shipped_model_is_the_released_one():
    assert _files()[MODEL.name]["sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()


def test_the_model_was_trained_on_the_released_datasets():
    trained = json.loads(MODEL.read_text())["training"]["datasets"]
    assert {d["file"] for d in trained} == {"holder-pool-v1.jsonl.gz", "holder-cases-v1.jsonl.gz",
                                           "holder-labels-v1.jsonl.gz"}
    files = _files()
    for dataset in trained:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]
