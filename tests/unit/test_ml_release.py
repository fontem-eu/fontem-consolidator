"""The shipped model is the released one, trained on the released data.

ml/publish.py writes a manifest naming every file of a release by sha256;
the model records the sha256 of each dataset it was trained on. If either
side changes without the other -- a retrained model committed without
publishing, a manifest edited by hand -- the weights in the image stop
pointing at the data that produced them.
"""

import hashlib
import json
from pathlib import Path

from src.consolidator.ml import model as ml_model

MANIFEST = Path(__file__).parents[2] / "ml" / "releases" / "company-match-v1.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_shipped_model_is_the_released_model():
    files = {f["file"]: f for f in json.loads(MANIFEST.read_text())["files"]}
    assert files[ml_model.DEFAULT_PATH.name]["sha256"] == _sha256(ml_model.DEFAULT_PATH)


def test_model_was_trained_on_the_released_datasets():
    files = {f["file"]: f for f in json.loads(MANIFEST.read_text())["files"]}
    trained_on = ml_model.load(ml_model.DEFAULT_PATH).meta["training"]["datasets"]
    assert trained_on
    for dataset in trained_on:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]


def test_a_directory_is_published_file_by_file_under_its_name(tmp_path):
    # pylint: disable-next=import-outside-toplevel
    from ml.publish import files_of
    model = tmp_path / "mdeberta-base-labels"
    model.mkdir()
    for name in ("config.json", "model.safetensors"):
        (model / name).write_text("{}")
    data = tmp_path / "hand-labels-r3-v1.jsonl.gz"
    data.write_bytes(b"")
    assert [name for _, name in files_of([model, data])] == [
        "mdeberta-base-labels/config.json", "mdeberta-base-labels/model.safetensors",
        "hand-labels-r3-v1.jsonl.gz"]
