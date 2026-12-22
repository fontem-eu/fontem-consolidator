"""An encoder against the trees, and the two together, on the same folds.

usage: python -m ml.compare_encoder OUT.json --base ... --labels ... [--auto ...]
           --scores NAME=oof.json [NAME=oof.json ...] [--trees CACHE.npy]

The rows are ml/export_pairs.py's, in its order; oof.json comes from
ml/gpu/train_encoder.py. Three models are measured per encoder: the trees
alone, the encoder alone, and the trees given the encoder's score as one more
feature. Each draws its own lines from its own scores of reliable negatives
(train_v4.calibrate), so all three are held to the same false matches.

Shares outside Portugal are weighted back to what the rule sees: a round-3 pair
was drawn by the trees' score, and counts for the pairs of its band that were
not (`pool`); every other pair counts once. The interval is a bootstrap over
pairs with the lines fixed.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ml.train_v4 import TRAIN_ONLY, args_after, calibrate, load, out_of_fold
from src.consolidator.ml.features import FEATURES_V4


def sampling_weights(rows: list[dict]) -> np.ndarray:
    """How many pairs each stands for: its band's pairs over those labelled."""
    taken: dict[tuple, int] = {}
    for r in rows:
        if r["pool"] and not r["masked"]:
            key = (r["country"], r["band"])
            taken[key] = taken.get(key, 0) + 1
    return np.array([r["pool"] / taken[(r["country"], r["band"])]
                     if r["pool"] and not r["masked"] else 1.0 for r in rows])


def share(hit: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> dict:
    """The weighted share that is hit, with a 95% bootstrap interval."""
    draws = rng.integers(0, len(hit), (1000, len(hit)))
    values = (hit[draws] * w[draws]).sum(1) / w[draws].sum(1)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {"share": float((hit * w).sum() / w.sum()), "low": float(lo), "high": float(hi)}


def measure(rows: list[dict], s: np.ndarray, w: np.ndarray) -> dict:
    """Found (above the candidate line) and asserted (above the automatic one)
    among matches, and what each lets through among reliable negatives."""
    lines = calibrate(rows, s)
    above = {k: np.array([v > lines[r["regime"]][k] for r, v in zip(rows, s)], dtype=float)
             for k in ("candidate", "auto")}
    above["auto"] *= np.array([not r["held"] for r in rows])
    real = np.array([not r["masked"] and r["basis"] not in TRAIN_ONLY and r["basis"] != "identifier"
                     for r in rows])
    y = np.array([r["y"] for r in rows])
    sure = np.array([r["reliable"] and not r["vetoed"] for r in rows])
    out: dict = {"lines": lines}
    for name in ("outside_portugal", "portugal"):
        where = np.array([(r["country"] == "PRT") == (name == "portugal") for r in rows])
        pos, neg, rng = (real & where & (y == 1), real & where & (y == 0) & sure,
                         np.random.default_rng(0))
        out[name] = {"matches": int(pos.sum()), "negatives": int(neg.sum()),
                     "auc": float(roc_auc_score(y[real & where], s[real & where])),
                     "found": share(above["candidate"][pos], w[pos], rng),
                     "asserted": share(above["auto"][pos], w[pos], rng),
                     "false_found": int(above["candidate"][neg].sum()),
                     "false_asserted": int(above["auto"][neg].sum())}
    return out


def line(m: dict) -> str:
    shares = "  ".join(f"{k} {100 * m[k]['share']:.1f}% "
                       f"({100 * m[k]['low']:.1f}-{100 * m[k]['high']:.1f})"
                       for k in ("found", "asserted"))
    return (f"AUC {m['auc']:.4f}  {shares}  false {m['false_found']}/{m['false_asserted']}"
            f" of {m['negatives']}")


def main() -> None:
    rows, _ = load(80.0, random.Random(83), by_component=True)
    cols, w = list(range(len(FEATURES_V4))), sampling_weights(rows)
    cache = Path(args_after("--trees")[0]) if "--trees" in sys.argv else None
    if cache and cache.exists():
        trees = np.load(cache)
    else:
        trees = out_of_fold(rows, cols)
        if cache:
            np.save(cache, trees)
    report = {"trees": measure(rows, trees, w)}
    for spec in args_after("--scores") if "--scores" in sys.argv else []:
        name, path = spec.split("=", 1)
        scores = json.loads(Path(path).read_text(encoding="utf-8"))["scores"]
        if len(scores) != len(rows):
            raise SystemExit(f"{path}: {len(scores)} scores for {len(rows)} rows")
        s = np.array([scores[str(i)] for i in range(len(rows))])
        report[name] = measure(rows, s, w)
        both = [{**r, "x": [*r["x"], float(v)]} for r, v in zip(rows, s)]
        report[f"trees + {name}"] = measure(rows, out_of_fold(both, [*cols, len(cols)]), w)
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    for name, r in report.items():
        for where in ("outside_portugal", "portugal"):
            print(f"{name:26} {where:17} {line(r[where])}")


if __name__ == "__main__":
    main()
