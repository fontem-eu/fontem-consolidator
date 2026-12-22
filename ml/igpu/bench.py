"""Score company pairs with an OpenVINO pair encoder: parity with torch fp32,
latency, throughput, memory.

usage: python bench.py IR_DIR SAMPLE.jsonl --device GPU|CPU [--threads N]
           [--precision f16|f32] [--lines 7.502,7.597,7.890,7.971] [--out RESULT.json]

A pair is scored as in ml/gpu/train_encoder.py: both orders, mean logit, the
tokenizer's own truncation (192, longest first) and padding (batch longest).
"""
# openvino, torch and tokenizers are the conversion or serving machine's, not this repo's.
# pylint: disable=import-error
import argparse
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov
from tokenizers import Tokenizer


def encode(tok: Tokenizer, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Both orders of every row in one batch: rows first as (a, b), then as (b, a)."""
    pairs = [(r["a"], r["b"]) for r in rows] + [(r["b"], r["a"]) for r in rows]
    enc = tok.encode_batch(pairs)
    return (np.array([e.ids for e in enc], dtype=np.int64),
            np.array([e.attention_mask for e in enc], dtype=np.int64))


def score(request: ov.InferRequest, tok: Tokenizer, rows: list[dict]) -> np.ndarray:
    ids, mask = encode(tok, rows)
    out = request.infer({"input_ids": ids, "attention_mask": mask})
    logits = next(iter(out.values())).reshape(-1)
    return (logits[:len(rows)] + logits[len(rows):]) / 2


def by_length(rows: list[dict], size: int) -> list[list[dict]]:
    order = sorted(rows, key=lambda r: len(r["a"]) + len(r["b"]))
    return [order[i:i + size] for i in range(0, len(order), size)]


def ranks(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def memory() -> dict:
    out = {}
    for name in ("memory.current", "memory.peak"):
        f = Path("/sys/fs/cgroup") / name
        if f.exists():
            out[name] = round(int(f.read_text()) / 2 ** 20)
    return out


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("ir", type=Path)
    p.add_argument("sample", type=Path)
    p.add_argument("--device", default="GPU")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--precision", default="f16")
    p.add_argument("--lines", default="7.502,7.597,7.890,7.971")
    p.add_argument("--out", type=Path)
    p.add_argument("--batch", type=int, default=8, help="pairs a call, at most")
    return p.parse_args()


def parity(scores: dict, ref: dict, lines: str) -> dict:
    """How far the scores are from torch's fp32 ones, and how many pairs land
    on the other side of each line."""
    common = [i for i in scores if str(i) in ref]
    a = np.array([scores[i] for i in common])
    b = np.array([ref[str(i)] for i in common])
    d = np.abs(a - b)
    return {"pairs": len(common), "max_abs": round(float(d.max()), 4),
            "mean_abs": round(float(d.mean()), 5),
            "spearman": round(float(np.corrcoef(ranks(a), ranks(b))[0, 1]), 6),
            "flips_at_lines": {line: int(((a > line) != (b > line)).sum())
                               for line in map(float, lines.split(","))}}


def speed(request: ov.InferRequest, tok: Tokenizer, rows: list[dict], batch: int) -> dict:
    """Latency of one pair a call (two sequences), and pairs a second over the
    whole sample batched by length."""
    lat = []
    for r in rows[:200]:
        t = time.perf_counter()
        score(request, tok, [r])
        lat.append((time.perf_counter() - t) * 1000)
    out = {"latency_ms_one_pair": {"p50": round(float(np.percentile(lat, 50)), 1),
                                   "p95": round(float(np.percentile(lat, 95)), 1)},
           "pairs_per_s": {}}
    for size in sorted({1, batch}):
        t = time.perf_counter()
        for chunk in by_length(rows, size):
            score(request, tok, chunk)
        out["pairs_per_s"][size] = round(len(rows) / (time.perf_counter() - t), 1)
    return out


def main() -> None:
    o = arguments()
    with o.sample.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    ref_path = o.ir / "reference.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    tok = Tokenizer.from_file(str(o.ir / "tokenizer.json"))
    core = ov.Core()
    result = {"device": o.device, "model": o.ir.name, "openvino": ov.__version__,
              "device_name": core.get_property(o.device, "FULL_DEVICE_NAME")}
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if o.device == "GPU":
        config["INFERENCE_PRECISION_HINT"] = result["precision"] = o.precision
    else:
        config["INFERENCE_NUM_THREADS"] = result["threads"] = o.threads
    t = time.time()
    request = core.compile_model(str(o.ir / "model.xml"), o.device, config).create_infer_request()
    result["compile_s"] = round(time.time() - t, 1)
    score(request, tok, rows[:4])                       # warm-up
    scores = {}
    for chunk in by_length(rows, o.batch):              # in the batches served
        scores.update({r["i"]: float(v) for r, v in zip(chunk, score(request, tok, chunk))})
    if ref:
        result["parity"] = parity(scores, ref, o.lines)
    result.update(speed(request, tok, rows, o.batch))
    result["memory_mb"] = memory()
    print(json.dumps(result, indent=1))
    if o.out:
        o.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
