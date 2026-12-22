"""The trees and an encoder side by side: assert when either is past its own
automatic line, propose when either is past its candidate line.

usage: python -m ml.experiments.either_model TREES.npy SCORES.json --base ... --holders ...
           --labels ... [--auto ...]

TREES.npy is ml/compare_encoder.py's --trees cache for the same rows, SCORES
an oof.json of ml/gpu/train_encoder.py. Both lines of both models are drawn on
the same reliable negatives, so "no false assertion" there is true by
construction; the second table draws them on half of those negatives (by
fold parity) and counts what passes on the other half.
"""

import json
import random
import sys

import numpy as np

from ml.compare_encoder import sampling_weights
from ml.train_v4 import TRAIN_ONLY, calibrate, load


def past(rows: list[dict], s: np.ndarray, lines: dict, kind: str) -> np.ndarray:
    """Which pairs are past the line; a held pair (two_companies_by_name) is never asserted."""
    return np.array([v > lines[r["regime"]][kind] and not (kind == "auto" and r["held"])
                     for r, v in zip(rows, s)])


def main() -> None:
    trees_path, scores_path = sys.argv[1:3]
    del sys.argv[1:3]
    rows, _ = load(80.0, random.Random(83), by_component=True)
    weights, y = sampling_weights(rows), np.array([r["y"] for r in rows])
    trees = np.load(trees_path)
    with open(scores_path, encoding="utf-8") as fh:
        scores = json.load(fh)["scores"]
    encoder = np.array([scores[str(i)] for i in range(len(rows))])
    real = np.array([not r["masked"] and r["basis"] not in TRAIN_ONLY | {"identifier"}
                     for r in rows])
    sure = np.array([r["reliable"] and not r["vetoed"] for r in rows])
    regions = {"abroad": np.array([r["country"] != "PRT" for r in rows])}
    regions["Portugal"] = ~regions["abroad"]

    def table(drawn_on: list[dict], counted: np.ndarray) -> None:
        lines = {"trees": calibrate(drawn_on, trees), "encoder": calibrate(drawn_on, encoder)}
        for region, where in regions.items():
            pos, neg = real & where & (y == 1), real & where & (y == 0) & sure & counted
            for kind in ("candidate", "auto"):
                hits = {name: past(rows, s, lines[name], kind)
                        for name, s in (("trees", trees), ("encoder", encoder))}
                hits["either"] = hits["trees"] | hits["encoder"]
                print(f"  {region:9} {kind:9} " + "  ".join(
                    f"{name} {100 * (h[pos] * weights[pos]).sum() / weights[pos].sum():5.1f}%"
                    f" ({int(h[neg].sum())}/{int(neg.sum())} false)" for name, h in hits.items()))

    print("lines drawn on every reliable negative:")
    table(rows, np.ones(len(rows), dtype=bool))
    for half in (0, 1):
        print(f"lines drawn on folds of parity {half}, false ones counted on the others:")
        table([{**r, "reliable": r["reliable"] and r["fold"] % 2 == half} for r in rows],
              np.array([r["fold"] % 2 != half for r in rows]))


if __name__ == "__main__":
    main()
