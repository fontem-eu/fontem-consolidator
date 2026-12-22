"""The model directory, checked, and the OpenVINO model compiled on a device.

A model directory holds model.json, model.xml, model.bin and tokenizer.json.
model.json names the model, its lines and the sha256 of the other three;
the deployment pins the sha256 of model.json itself (MODEL_SHA256), so what
runs is what git names, whatever the volume holds. A mismatch stops the
server before it listens.
"""

import hashlib
import json
from pathlib import Path

from src.encoder.scoring import Infer, ModelCard

FILES = ("model.xml", "model.bin", "tokenizer.json")


class ModelMismatch(RuntimeError):
    """A file in the model directory is not the one its manifest names."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_card(model_dir: Path, expected_sha256: str) -> tuple[ModelCard, dict]:
    """The model card, after every file is checked against the pinned manifest."""
    manifest = model_dir / "model.json"
    if not expected_sha256:
        raise ModelMismatch("MODEL_SHA256 is not set: nothing pins the model")
    if (got := sha256(manifest)) != expected_sha256:
        raise ModelMismatch(f"model.json is {got}, the deployment pins {expected_sha256}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for name in FILES:
        want = data["files"][name]["sha256"]
        if (got := sha256(model_dir / name)) != want:
            raise ModelMismatch(f"{name} is {got}, model.json names {want}")
    return ModelCard.from_json(data), data


def compile_model(model_dir: Path, device: str, precision: str) -> tuple[Infer, dict]:  # pragma: no cover
    """OpenVINO on `device`; the tokenizer's own truncation (192, longest
    first) and padding (batch longest), as in training. Needs the serving
    image: openvino, numpy and tokenizers are not this repo's dependencies.
    Checked on the iGPUs by ml/igpu/bench.py and after deploy by parity."""
    # pylint: disable=import-outside-toplevel,import-error
    import numpy as np
    import openvino as ov
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    core = ov.Core()
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if device == "GPU":
        config["INFERENCE_PRECISION_HINT"] = precision
    compiled = core.compile_model(str(model_dir / "model.xml"), device, config)
    request = compiled.create_infer_request()

    def infer(seqs: list[tuple[str, str]]) -> list[float]:
        enc = tokenizer.encode_batch(seqs)
        out = request.infer({
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)})
        return [float(x) for x in next(iter(out.values())).reshape(-1)]

    info = {"device": device, "device_name": core.get_property(device, "FULL_DEVICE_NAME"),
            "precision": precision if device == "GPU" else "f32", "openvino": ov.__version__}
    return infer, info
