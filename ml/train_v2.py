"""Train, calibrate and export company-match v2: pooled SAME_AS clusters built in.

usage: python -m ml.train_v2 OUT_MODEL.json GOLDEN.json DATASET.jsonl.gz [...]

As ml/train.py, with each side of a pair possibly a pooled cluster
(src/consolidator/ml/cluster.py):
- features: pair_features_v2 -- name features on the closest pair of
  spellings, contract context over the pooled contracts, cluster sizes;
- domain: the closest spellings are similar (token-set >= 80) and not the same
  name -- what the rule scores;
- VAT labels count only when both sides hold a VAT that passes its country's
  check digits and no two are within two edits (ml/vat_check.py: a VAT field
  often holds another number, or one firm's VAT mistyped);
- datasets may mix single-node rows (v1's files) and pooled rows; a row's
  `pooling` says which, and the metrics are reported for both;
- thresholds per regime AND pooling: a pooled pair meets each lookalike with
  the best of several spellings, so its negatives score higher, and one shared
  FP0 would hold single nodes to the pooled bar. "context" / "name_only" are
  single-node pairs (v1's calibration), "context_pooled" / "name_only_pooled"
  are pairs where either side is a cluster of 2+;
- grouped 5-fold out-of-fold calibration, cross-fold check, recall on real pairs
  only (synthetic and rule-asserted positives only train). Rows of a pooled
  dataset marked `pooling: single` are skipped: v1's files hold those pairs.
"""

import gzip
import hashlib
import json
import math
import random
import sys

import numpy as np
import sklearn
from rapidfuzz.distance import Levenshtein

from ml.train import (CANDIDATE_FPR, FOLDS, MIN_TOKEN_SET, PARAMS, cross_fold_check, export_trees,
                      fit, out_of_fold, sha256, summary, thresholds)
from ml.vat_check import real_vat
from src.consolidator.ml.features import (FEATURES_V2, FEATURES_V3, in_domain_v2,
                                          pair_features_v2, pair_features_v3)
from src.consolidator.ml.model import FORMAT
from src.consolidator.ml.profile import Profile

UNREPORTED = {"synthetic", "asserted"}
# Variant switches (set from the command line):
#   CLOSEST: judge names on the closest spellings of the two clusters (True)
#            or on each node's own spelling (False);
#   SPLIT:   calibrate pooled pairs separately (True) or with single ones (False).
OPTIONS = {"closest": True, "split": True, "both": False}


def featurize(a: Profile, b: Profile) -> list[float]:
    """The feature vector of the variant in OPTIONS."""
    if OPTIONS["both"]:
        return pair_features_v3(a, b)
    return pair_features_v2(a, b, OPTIONS["closest"])


def in_domain(a: Profile, b: Profile) -> bool:
    """With both comparisons the domain is the closest spellings': a candidate
    near some spelling of a cluster is scored even if far from the node's own."""
    return in_domain_v2(a, b, MIN_TOKEN_SET, OPTIONS["closest"] or OPTIONS["both"])
REGIMES = ("context", "name_only", "context_pooled", "name_only_pooled")


def vat_label_ok(a: Profile, b: Profile) -> bool:
    va = [v for v in a.identifiers.get("vat", ()) if real_vat(v)]
    vb = [v for v in b.identifiers.get("vat", ()) if real_vat(v)]
    if not va or not vb:
        return not a.identifiers.get("vat") and not b.identifiers.get("vat")  # v1 rows: no ids kept
    return all(Levenshtein.distance(x, y) > 2 for x in va for y in vb)


def load(paths: list[str], rng: random.Random):  # pylint: disable=too-many-locals
    rows, outside = [], {"positives": 0, "negatives": 0, "vat_label_dropped": 0}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                a, b = Profile.from_json(r["a"]), Profile.from_json(r["b"])
                if r["basis"] == "vat" and r["label"] == 0 and not vat_label_ok(a, b):
                    outside["vat_label_dropped"] += 1
                    continue
                if not in_domain(a, b):
                    outside["positives" if r["label"] else "negatives"] += 1
                    continue
                if r.get("pooling") == "single" and r["source"] == "base-pt":
                    continue  # base-pt-v1 holds the single-node BASE pairs
                pooling = "pooled" if a.members > 1 or b.members > 1 else "single"
                base = {"y": r["label"], "source": r["source"], "basis": r["basis"], "id": r["id"],
                        "pooling": pooling,
                        "fold": int(hashlib.sha1(r["a"]["ref"].encode()).hexdigest(), 16) % FOLDS}
                both = a.has_context and b.has_context
                suffix = "_pooled" if pooling == "pooled" and OPTIONS["split"] else ""
                rows.append({**base, "x": featurize(a, b), "masked": False,
                             "regime": ("context" if both else "name_only") + suffix})
                if both:
                    if rng.random() < 0.5:
                        a2, b2 = a.without_context(), b
                    else:
                        a2, b2 = a, b.without_context()
                    rows.append({**base, "x": featurize(a2, b2), "masked": True,
                                 "regime": "name_only" + suffix})
    return rows, outside


def report(rows: list[dict], scores: np.ndarray):
    th, metrics = {}, {"regimes": {}, "cross_fold": {}, "by_pooling": {}, "by_source": {}}
    for regime in [r for r in REGIMES if OPTIONS["split"] or not r.endswith("_pooled")]:
        idx = [i for i, r in enumerate(rows) if r["regime"] == regime]
        sub, s = [rows[i] for i in idx], scores[idx]
        y = np.array([r["y"] for r in sub])
        th[regime] = thresholds(s[y == 0])
        real = np.array([r["basis"] not in UNREPORTED for r in sub])
        real_rows = [r for r, k in zip(sub, real) if k]
        metrics["regimes"][regime] = summary(real_rows, s[real], th[regime])
        metrics["cross_fold"][regime] = cross_fold_check(real_rows, s[real])
        for group, key in (("by_pooling", lambda r: r["pooling"]),
                           ("by_source", lambda r: f"{r['source']}/{r['basis']}"
                                                   + ("/masked" if r["masked"] else ""))):
            for value in sorted({key(r) for r in sub}):
                j = [k for k, r in enumerate(sub) if key(r) == value]
                metrics[group][f"{regime}/{value}"] = summary([sub[k] for k in j], s[j], th[regime])
    return th, metrics


def parse_options(argv: list[str]) -> list[str]:
    """--own-spelling / --joint-calibration / --both-names set OPTIONS; the rest
    are returned."""
    OPTIONS["closest"] = "--own-spelling" not in argv
    OPTIONS["split"] = "--joint-calibration" not in argv
    OPTIONS["both"] = "--both-names" in argv
    flags = ("--own-spelling", "--joint-calibration", "--both-names", "--search-all")
    return [a for a in argv if a not in flags]


def main() -> None:
    args = parse_options(sys.argv[1:])
    model_out, golden_out, datasets = args[0], args[1], args[2:]
    rng = random.Random(67)
    rows, outside = load(datasets, rng)
    scores = out_of_fold(rows)
    th, metrics = report(rows, scores)
    metrics["outside_domain"] = outside
    clf = fit(rows)
    model = {
        "format": FORMAT, "name": "company-match", "version": "3" if OPTIONS["both"] else "2",
        "features": FEATURES_V3 if OPTIONS["both"] else FEATURES_V2,
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),  # pylint: disable=protected-access
        "trees": export_trees(clf), "thresholds": th, "domain": {"min_token_set": MIN_TOKEN_SET},
        "training": {"datasets": [{"file": p.rsplit("/", 1)[-1], "sha256": sha256(p)}
                                  for p in datasets],
                     "rows": len(rows), "folds": FOLDS, "scikit_learn": sklearn.__version__,
                     "params": PARAMS, "candidate_fpr": CANDIDATE_FPR, "pooling": True,
                     "spelling": ("both" if OPTIONS["both"]
                                  else "closest" if OPTIONS["closest"] else "own"),
                     "calibration": "split" if OPTIONS["split"] else "joint"},
        "metrics": metrics,
    }
    with open(model_out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    pick = rng.sample(range(len(rows)), min(300, len(rows)))
    final = clf.predict_proba(np.array([rows[i]["x"] for i in pick]))[:, 1]
    with open(golden_out, "w", encoding="utf-8") as fh:
        json.dump({"model": "company_match_v2.json",
                   "rows": [{"x": [None if math.isnan(v) else v for v in rows[i]["x"]],
                             "p": float(p)} for i, p in zip(pick, final)]}, fh)
    print(json.dumps({"thresholds": th, **metrics}, indent=1))


if __name__ == "__main__":
    main()
