"""The company-match model at run time: gradient-boosted trees read from JSON.

The weights ship as plain JSON (format "fontem-trees/1"), not a pickle:
loading a pickle runs code, a JSON file of numbers cannot, and the file
diffs and reviews like any other. ml/train.py exports it from scikit-learn's
HistGradientBoostingClassifier and writes golden predictions that
tests/unit/test_ml_model.py replays, so this evaluator and scikit-learn
cannot drift apart unnoticed.

Each tree is five parallel arrays over its nodes: feature index, threshold,
left child, right child (-1 on a leaf), and whether a missing value (NaN)
goes left. A leaf's output is its threshold slot. A sample goes left when
its value is <= the threshold, as in scikit-learn.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

FORMAT = "fontem-trees/1"
DEFAULT_PATH = Path(__file__).with_name("models") / "company_match_v1.json"


@dataclass(frozen=True)
class Thresholds:
    auto: float       # above: no calibration negative scored this high (FP0) -> assert
    candidate: float  # above: <= 0.1% of calibration negatives (FP0.1) -> SAME_AS_CANDIDATE


@dataclass(frozen=True)
class Tree:
    feature: tuple[int, ...]
    threshold: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    missing_left: tuple[bool, ...]

    def value(self, x: list[float]) -> float:
        node = 0
        while self.left[node] != -1:
            v = x[self.feature[node]]
            if math.isnan(v):
                node = self.left[node] if self.missing_left[node] else self.right[node]
            elif v <= self.threshold[node]:
                node = self.left[node]
            else:
                node = self.right[node]
        return self.threshold[node]


# One field per part of the model file; grouping them would only rename them.
@dataclass(frozen=True)
class TreeModel:  # pylint: disable=too-many-instance-attributes
    name: str
    version: str
    features: tuple[str, ...]
    baseline: float
    trees: tuple[Tree, ...]
    thresholds: dict[str, Thresholds]
    min_token_set: float
    meta: dict

    @classmethod
    def from_json(cls, data: dict) -> TreeModel:
        if data.get("format") != FORMAT:
            raise ValueError(f"unsupported model format {data.get('format')!r}")
        trees = tuple(
            Tree(tuple(t["feature"]), tuple(float(v) for v in t["threshold"]), tuple(t["left"]),
                 tuple(t["right"]), tuple(bool(m) for m in t["missing_left"]))
            for t in data["trees"]
        )
        return cls(
            name=data["name"], version=data["version"], features=tuple(data["features"]),
            baseline=float(data["baseline"]), trees=trees,
            thresholds={k: Thresholds(**v) for k, v in data["thresholds"].items()},
            min_token_set=float(data["domain"]["min_token_set"]),
            meta={k: data[k] for k in ("training", "metrics") if k in data},
        )

    def raw(self, x: list[float]) -> float:
        if len(x) != len(self.features):
            raise ValueError(f"expected {len(self.features)} features, got {len(x)}")
        return self.baseline + sum(tree.value(x) for tree in self.trees)

    def probability(self, x: list[float]) -> float:
        z = self.raw(x)
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)


def load(path: str | Path) -> TreeModel:
    with open(path, encoding="utf-8") as fh:
        return TreeModel.from_json(json.load(fh))


@lru_cache(maxsize=4)
def cached(path: str) -> TreeModel:
    """One parse per process: the file is ~1 MB and every sweep entity uses it."""
    return load(path)
