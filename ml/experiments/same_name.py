"""Same country, same name: general model with a fair share of such pairs, or a specialist?

Variants, scored out of fold (5 folds; same-name rows grouped by name):
  M0  the shipped v1 model on same-name pairs (what lifting its abstention would do)
  M1  general model retrained on v1 data + same-name data, v1 features
  M2  M1 + name_freq (log of how many entities carry that exact name)
  M3  specialist: same-name data only, v1 features + name_freq
  M3b M3 without name_freq
plus the rules as they stand: fuzzy_name_same_country's review_cap (asserts the
same name unless one word or ambiguous; the ambiguity read is taken as clear)
and exact_name_country_match (flags every same-name pair).

Same-name thresholds are calibrated on same-name negatives only, per regime.
Synthetic positives train; they are never in a reported recall.

usage: python -m ml.experiments.same_name V1_DATASETS... -- SAME_NAME_DATASETS...
"""
# A one-off study: report tables are wide f-strings, and main() walks the variants in order.
# pylint: disable=line-too-long,too-many-locals

import gzip
import hashlib
import json
import math
import random
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ml.train import CANDIDATE_FPR, PARAMS
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import fold, pair_features, same_name, token_set
from src.consolidator.ml.profile import Profile
from src.consolidator.rules.company.fuzzy import FuzzyNameSameCountry, review_cap

FOLDS = 5


def load(paths: list[str], rng: random.Random) -> list[dict]:
    out = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                a, b = Profile.from_json(r["a"]), Profile.from_json(r["b"])
                same = same_name(a.name, b.name)
                if not same and token_set(a.name, b.name) < 80:
                    continue
                key = fold(a.name) if same else r["a"]["ref"]
                freq = math.log1p(r["name_entities"]) if "name_entities" in r else math.nan
                base = {"y": r["label"], "same": same, "source": r["source"], "basis": r["basis"],
                        "fold": int(hashlib.sha1(key.encode()).hexdigest(), 16) % FOLDS,
                        "freq": freq, "names": (a.name, b.name, a.country)}
                both = a.has_context and b.has_context
                out.append({**base, "x": pair_features(a, b), "masked": False,
                            "regime": "context" if both else "name_only"})
                if both:
                    a2, b2 = (a.without_context(), b) if rng.random() < 0.5 else (a, b.without_context())
                    out.append({**base, "x": pair_features(a2, b2), "masked": True,
                                "regime": "name_only"})
    return out


def matrix(rows: list[dict], with_freq: bool) -> np.ndarray:
    return np.array([r["x"] + [r["freq"]] if with_freq else r["x"] for r in rows])


def oof(rows: list[dict], with_freq: bool) -> np.ndarray:
    x, y = matrix(rows, with_freq), np.array([r["y"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    s = np.zeros(len(rows))
    for f in range(FOLDS):
        clf = HistGradientBoostingClassifier(**PARAMS).fit(x[folds != f], y[folds != f])
        s[folds == f] = clf.predict_proba(x[folds == f])[:, 1]
    return s


def report(name: str, rows: list[dict], s: np.ndarray, same: bool) -> None:
    for regime in ("context", "name_only"):
        idx = [i for i, r in enumerate(rows) if r["same"] == same and r["regime"] == regime]
        real = [i for i in idx if rows[i]["basis"] != "synthetic"]
        y = np.array([rows[i]["y"] for i in real])
        sc = s[real]
        neg = np.sort(sc[y == 0])[::-1]
        if len(neg) == 0 or y.sum() == 0:
            print(f"  {name:28} {regime:9} positives {int(y.sum())}, negatives {len(neg)}: nothing to measure")
            continue
        auto, cand = neg[0], neg[int(len(neg) * CANDIDATE_FPR)]
        folds = np.array([rows[i]["fold"] for i in real])
        xf = sum(int(np.sum((sc[(folds == f) & (y == 0)]) > np.sort(sc[(folds != f) & (y == 0)])[-1]))
                 for f in range(FOLDS) if np.any((folds != f) & (y == 0)))
        print(f"  {name:28} {regime:9} pos {int(y.sum()):5d} neg {len(neg):5d}  AUC {roc_auc_score(y, sc):.3f}"
              f"  recall@FP0 {np.mean(sc[y == 1] > auto):6.1%}  @FP0.1 {np.mean(sc[y == 1] > cand):6.1%}"
              f"  cross-fold FP@auto {xf}")


def shared_names(name: str, rows: list[dict], s: np.ndarray) -> None:
    """BASE only (a complete register: every supplier has a NIF): recall at the
    same-name FP0 threshold for names one company bears vs names several bear."""
    for regime in ("context", "name_only"):
        sub = [i for i, r in enumerate(rows) if r["same"] and r["regime"] == regime
               and r["source"] == "base-pt-same-name"]
        y = np.array([rows[i]["y"] for i in sub])
        if not np.any(y == 0):
            continue
        auto = np.max(s[sub][y == 0])
        unique = np.array([rows[i]["freq"] <= math.log1p(1) for i in sub])
        for label, keep in (("one company bears it", unique), ("several bear it", ~unique)):
            pos = s[sub][(y == 1) & keep]
            print(f"    {name:26} {regime:9} {label:22} positives {len(pos):5d}"
                  f"  recall@FP0 {np.mean(pos > auto) if len(pos) else float('nan'):6.1%}")


def rules(rows: list[dict]) -> None:
    print("\nRules on same-name real pairs (unmasked):")
    for regime in ("context", "name_only"):
        sub = [r for r in rows if r["same"] and not r["masked"] and r["basis"] != "synthetic"
               and r["regime"] == regime]
        y = np.array([r["y"] for r in sub])
        auto = np.array([review_cap({"name": r["names"][0], "country": r["names"][2]},
                                    {"name": r["names"][1], "country": r["names"][2]}, 1.0)[0]
                         >= FuzzyNameSameCountry.auto_merge_threshold for r in sub])
        print(f"  fuzzy assert {regime:9}: recall {np.mean(auto[y == 1]):6.1%}  FP {int(np.sum(auto & (y == 0)))}"
              f" / {int(np.sum(y == 0))}   exact_name flags all: recall 100%, FP {int(np.sum(y == 0))}")


def main() -> None:
    cut = sys.argv.index("--")
    v1, same_paths = sys.argv[1:cut], sys.argv[cut + 1:]
    rng = random.Random(41)
    rows = load(v1 + same_paths, rng)
    same_rows = [r for r in rows if r["same"]]
    print(f"rows: {len(rows)}, same-name {len(same_rows)} "
          f"(real positives {sum(r['y'] and r['basis'] != 'synthetic' and not r['masked'] for r in same_rows)}, "
          f"negatives {sum(not r['y'] and not r['masked'] for r in same_rows)})\n")

    shipped = ml_model.load(ml_model.DEFAULT_PATH)
    m0 = np.array([shipped.probability(r["x"]) for r in rows])
    print("Same-name pairs:")
    report("M0 shipped v1", rows, m0, True)
    for th_regime in ("context", "name_only"):
        sub = [i for i, r in enumerate(rows) if r["same"] and not r["masked"] and r["regime"] == th_regime
               and r["y"] == 0]
        over = int(np.sum(m0[sub] > shipped.thresholds[th_regime].auto))
        print(f"    M0 at v1's own auto threshold, {th_regime}: {over} of {len(sub)} same-name negatives asserted")
    m1, m2 = oof(rows, False), oof(rows, True)
    report("M1 general + same-name", rows, m1, True)
    report("M2 M1 + name_freq", rows, m2, True)
    m3 = np.zeros(len(rows))
    m3b = np.zeros(len(rows))
    idx = [i for i, r in enumerate(rows) if r["same"]]
    m3[idx], m3b[idx] = oof(same_rows, True), oof(same_rows, False)
    report("M3 specialist + name_freq", rows, m3, True)
    report("M3b specialist", rows, m3b, True)
    print("\n  BASE same-name pairs by how many NIFs bear the name:")
    for label, scores in (("M3 specialist + name_freq", m3), ("M3b specialist", m3b)):
        shared_names(label, rows, scores)
    print("\nDifferent-name pairs (does the fair share cost v1 anything?):")
    v1_rows = load(v1, random.Random(23))
    report("v1 data only (as shipped)", v1_rows, oof(v1_rows, False), False)
    report("M1 general + same-name", rows, m1, False)
    rules(rows)


if __name__ == "__main__":
    main()
