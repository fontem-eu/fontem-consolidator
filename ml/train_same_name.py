"""Train, calibrate and export the same-name model (company-same-name).

usage: python -m ml.train_same_name OUT_MODEL.json GOLDEN.json SAME_NAME.jsonl.gz

As ml/train.py, for pairs whose two names fold to one string:
- features: the company-match features (the name part is constant here; the
  contract context and legal form carry the signal) plus the population
  features (src/consolidator/ml/population.py: who ELSE bears the name);
- rows with contracts on both sides are added again with one side's
  contracts removed, for the name_only regime (a GLEIF record meeting a TED
  supplier of the same name);
- 5 folds grouped by name, so no name is on both sides of a split;
- thresholds per regime from out-of-fold negatives (FP0 = auto, FP0.1 =
  candidate), the cross-fold check next to them; recall on real pairs only.
"""

import gzip
import hashlib
import json
import math
import random
import sys

import numpy as np
import sklearn

from ml.train import CANDIDATE_FPR, PARAMS, export_trees, fit, sha256, summary, thresholds
from src.consolidator.ml.features import FEATURES, fold, pair_features, same_name
from src.consolidator.ml.model import FORMAT
from src.consolidator.ml.population import POPULATION_FEATURES
from src.consolidator.ml.profile import Profile

FOLDS = 5


def load(path: str, rng: random.Random) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            a, b = Profile.from_json(r["a"]), Profile.from_json(r["b"])
            if not same_name(a.name, b.name):
                continue
            base = {"y": r["label"], "source": r["source"], "basis": r["basis"], "id": r["id"],
                    "fold": int(hashlib.sha1(fold(a.name).encode()).hexdigest(), 16) % FOLDS}
            pop = r["population"]
            both = a.has_context and b.has_context
            out.append({**base, "x": pair_features(a, b) + pop, "masked": False,
                        "regime": "context" if both else "name_only"})
            if both:
                if rng.random() < 0.5:
                    a2, b2 = a.without_context(), b
                else:
                    a2, b2 = a, b.without_context()
                out.append({**base, "x": pair_features(a2, b2) + pop, "masked": True,
                            "regime": "name_only"})
    return out


def out_of_fold(rows: list[dict]) -> np.ndarray:
    scores = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        clf = fit([r for r in rows if r["fold"] != f])
        scores[held] = clf.predict_proba(np.array([rows[i]["x"] for i in held]))[:, 1]
    return scores


def cross_fold(sub: list[dict], s: np.ndarray) -> dict:
    y = np.array([r["y"] for r in sub])
    folds = np.array([r["fold"] for r in sub])
    out = {"negatives": int(np.sum(y == 0)), "positives": int(np.sum(y == 1)),
           "fp_auto": 0, "fp_candidate": 0, "tp_auto": 0, "tp_candidate": 0}
    for f in range(FOLDS):
        if not np.any((folds != f) & (y == 0)):
            continue
        th = thresholds(s[(folds != f) & (y == 0)])
        for kind in ("auto", "candidate"):
            out[f"fp_{kind}"] += int(np.sum(s[(folds == f) & (y == 0)] > th[kind]))
            out[f"tp_{kind}"] += int(np.sum(s[(folds == f) & (y == 1)] > th[kind]))
    return out


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, dataset = sys.argv[1], sys.argv[2], sys.argv[3]
    rng = random.Random(47)
    rows = load(dataset, rng)
    scores = out_of_fold(rows)
    th, metrics = {}, {"regimes": {}, "by_source": {}, "cross_fold": {}}
    for regime in ("context", "name_only"):
        idx = [i for i, r in enumerate(rows) if r["regime"] == regime]
        sub, s = [rows[i] for i in idx], scores[idx]
        y = np.array([r["y"] for r in sub])
        th[regime] = thresholds(s[y == 0])
        real = np.array([r["basis"] != "synthetic" for r in sub])
        real_rows = [r for r, k in zip(sub, real) if k]
        metrics["regimes"][regime] = summary(real_rows, s[real], th[regime])
        metrics["cross_fold"][regime] = cross_fold(real_rows, s[real])
        for key in sorted({(r["source"], r["basis"], r["masked"]) for r in sub}):
            j = [k for k, r in enumerate(sub) if (r["source"], r["basis"], r["masked"]) == key]
            label = f"{regime}/{key[0]}/{key[1]}" + ("/masked" if key[2] else "")
            metrics["by_source"][label] = summary([sub[k] for k in j], s[j], th[regime])
    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "company-same-name", "version": "1",
        "features": FEATURES + POPULATION_FEATURES,
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf), "thresholds": th, "domain": {"min_token_set": 100.0},
        "training": {"datasets": [{"file": dataset.rsplit("/", 1)[-1], "sha256": sha256(dataset)}],
                     "rows": len(rows), "folds": FOLDS, "scikit_learn": sklearn.__version__,
                     "params": PARAMS, "candidate_fpr": CANDIDATE_FPR},
        "metrics": metrics,
    }
    with open(model_out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    pick = rng.sample(range(len(rows)), min(300, len(rows)))
    final = clf.predict_proba(np.array([rows[i]["x"] for i in pick]))[:, 1]
    with open(golden_out, "w", encoding="utf-8") as fh:
        json.dump({"model": "company_same_name_v1.json",
                   "rows": [{"x": [None if math.isnan(v) else v for v in rows[i]["x"]],
                             "p": float(p)} for i, p in zip(pick, final)]}, fh)
    print(json.dumps({"thresholds": th, **metrics}, indent=1))


if __name__ == "__main__":
    main()
