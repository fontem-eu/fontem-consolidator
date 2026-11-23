"""Train, calibrate and export the company-match model.

usage: python -m ml.train OUT_MODEL.json GOLDEN.json DATASET.jsonl.gz [DATASET.jsonl.gz ...]

1. Every pair inside the model's domain -- token-set ratio >= 80 on folded
   names, names not identical -- becomes one feature row (pair_features).
   Positives outside the domain are counted: they are recall the rule never
   gets to see.
2. Training rows that have context on both sides are added a second time
   with one side's contracts removed, which is how a GLEIF record (no
   contracts) meets a TED supplier. The model learns both regimes.
3. scikit-learn HistGradientBoostingClassifier, fixed seed.
4. Thresholds per regime ("context": both sides have contracts;
   "name_only": otherwise) from out-of-fold scores (5 folds, grouped by the
   anchor company, so every pair is scored by a model that never saw it):
     auto      = the highest-scoring negative: nothing above it was wrong (FP0)
     candidate = the score with 0.1% of negatives above it (FP0.1)
   A pair must score strictly above a threshold to pass it. The maximum of a
   few thousand negatives is a noisy estimate of where "no false positives"
   starts, which is why every negative we hold is used, and why the
   cross-fold check (thresholds from four folds, false positives counted on
   the fifth) is reported next to it.
5. The shipped model is trained on every row; export to fontem-trees/1 JSON
   plus golden predictions the unit tests replay against the runtime
   evaluator.
"""

import gzip
import hashlib
import json
import math
import random
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.consolidator.ml.features import FEATURES, pair_features, same_name, token_set
from src.consolidator.ml.model import FORMAT
from src.consolidator.ml.profile import Profile

MIN_TOKEN_SET = 80.0
PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
          "l2_regularization": 1.0, "early_stopping": False, "random_state": 0}
CANDIDATE_FPR = 0.001
FOLDS = 5


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def regime(a: Profile, b: Profile) -> str:
    return "context" if a.has_context and b.has_context else "name_only"


def load(paths: list[str], rng: random.Random):
    """Feature rows: dicts with x, y, fold, regime, source, basis, id, masked."""
    out, outside = [], {"positives": 0, "negatives": 0, "same_name": 0}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                a, b = Profile.from_json(r["a"]), Profile.from_json(r["b"])
                if same_name(a.name, b.name):
                    outside["same_name"] += 1
                    continue
                if token_set(a.name, b.name) < MIN_TOKEN_SET:
                    outside["positives" if r["label"] else "negatives"] += 1
                    continue
                fold = int(hashlib.sha1(r["a"]["ref"].encode()).hexdigest(), 16) % FOLDS
                base = {"y": r["label"], "fold": fold, "source": r["source"],
                        "basis": r["basis"], "id": r["id"]}
                out.append({**base, "x": pair_features(a, b), "regime": regime(a, b),
                            "masked": False})
                if a.has_context and b.has_context:
                    if rng.random() < 0.5:
                        a2, b2 = a.without_context(), b
                    else:
                        a2, b2 = a, b.without_context()
                    out.append({**base, "x": pair_features(a2, b2), "regime": "name_only",
                                "masked": True})
    return out, outside


def thresholds(neg: np.ndarray) -> dict:
    s = np.sort(neg)[::-1]
    return {"auto": float(s[0]), "candidate": float(s[int(len(s) * CANDIDATE_FPR)])}


def summary(rows: list[dict], scores: np.ndarray, th: dict) -> dict:
    y = np.array([r["y"] for r in rows])
    pos, neg = scores[y == 1], scores[y == 0]
    out = {"positives": int(len(pos)), "negatives": int(len(neg)),
           "recall_auto": float(np.mean(pos > th["auto"])) if len(pos) else None,
           "recall_candidate": float(np.mean(pos > th["candidate"])) if len(pos) else None,
           "fp_auto": int(np.sum(neg > th["auto"])),
           "fp_candidate": int(np.sum(neg > th["candidate"]))}
    if len(pos) and len(neg):
        out["auc"] = float(roc_auc_score(y, scores))
    return out


def export_trees(clf: HistGradientBoostingClassifier) -> list[dict]:
    trees = []
    for (predictor,) in clf._predictors:  # pylint: disable=protected-access
        nodes = predictor.nodes
        leaf = nodes["is_leaf"].astype(bool)
        trees.append({
            "feature": [int(f) for f in nodes["feature_idx"]],
            "threshold": [float(v if is_leaf else t) for v, t, is_leaf
                          in zip(nodes["value"], nodes["num_threshold"], leaf)],
            "left": [-1 if is_leaf else int(n) for n, is_leaf in zip(nodes["left"], leaf)],
            "right": [-1 if is_leaf else int(n) for n, is_leaf in zip(nodes["right"], leaf)],
            "missing_left": [int(m) for m in nodes["missing_go_to_left"]],
        })
    return trees


def fit(rows: list[dict]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**PARAMS).fit(
        np.array([r["x"] for r in rows]), np.array([r["y"] for r in rows]))


def out_of_fold(rows: list[dict]) -> np.ndarray:
    scores = np.zeros(len(rows))
    for f in range(FOLDS):
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        clf = fit([r for r in rows if r["fold"] != f])
        scores[held] = clf.predict_proba(np.array([rows[i]["x"] for i in held]))[:, 1]
    return scores


def cross_fold_check(sub: list[dict], s: np.ndarray) -> dict:
    """Thresholds from four folds' negatives, applied to the fifth, summed."""
    y = np.array([r["y"] for r in sub])
    folds = np.array([r["fold"] for r in sub])
    out = {"negatives": int(np.sum(y == 0)), "positives": int(np.sum(y == 1)),
           "fp_auto": 0, "fp_candidate": 0, "tp_auto": 0, "tp_candidate": 0}
    for f in range(FOLDS):
        th = thresholds(s[(folds != f) & (y == 0)])
        here = folds == f
        for kind in ("auto", "candidate"):
            out[f"fp_{kind}"] += int(np.sum(s[here & (y == 0)] > th[kind]))
            out[f"tp_{kind}"] += int(np.sum(s[here & (y == 1)] > th[kind]))
    return out


def main() -> None:  # pylint: disable=too-many-locals
    model_out, golden_out, datasets = sys.argv[1], sys.argv[2], sys.argv[3:]
    rng = random.Random(23)
    rows, outside = load(datasets, rng)
    scores = out_of_fold(rows)

    th, metrics = {}, {"outside_domain": outside, "regimes": {}, "by_source": {}, "cross_fold": {}}
    for name in ("context", "name_only"):
        idx = [i for i, r in enumerate(rows) if r["regime"] == name]
        sub, s = [rows[i] for i in idx], scores[idx]
        y = np.array([r["y"] for r in sub])
        th[name] = thresholds(s[y == 0])
        # Headline recall on real pairs only: synthetic positives are training data.
        real = np.array([r["basis"] != "synthetic" for r in sub])
        metrics["regimes"][name] = summary([r for r, k in zip(sub, real) if k], s[real], th[name])
        metrics["cross_fold"][name] = cross_fold_check([r for r, k in zip(sub, real) if k], s[real])
        for key in sorted({(r["source"], r["basis"], r["masked"]) for r in sub}):
            j = [k for k, r in enumerate(sub) if (r["source"], r["basis"], r["masked"]) == key]
            label = f"{name}/{key[0]}/{key[1]}" + ("/masked" if key[2] else "")
            metrics["by_source"][label] = summary([sub[k] for k in j], s[j], th[name])

    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "company-match", "version": "1", "features": FEATURES,
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf), "thresholds": th, "domain": {"min_token_set": MIN_TOKEN_SET},
        "training": {
            "datasets": [{"file": p.rsplit("/", 1)[-1], "sha256": sha256(p)} for p in datasets],
            "rows": len(rows), "folds": FOLDS,
            "scikit_learn": sklearn.__version__, "params": PARAMS,
            "candidate_fpr": CANDIDATE_FPR,
        },
        "metrics": metrics,
    }
    with open(model_out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))

    pick = rng.sample(range(len(rows)), min(300, len(rows)))
    final = clf.predict_proba(np.array([rows[i]["x"] for i in pick]))[:, 1]
    golden = [{"x": [None if math.isnan(v) else v for v in rows[i]["x"]], "p": float(p)}
              for i, p in zip(pick, final)]
    with open(golden_out, "w", encoding="utf-8") as fh:
        json.dump({"model": "company_match_v1.json", "rows": golden}, fh)
    print(json.dumps({"thresholds": th, **metrics}, indent=1))


if __name__ == "__main__":
    main()
