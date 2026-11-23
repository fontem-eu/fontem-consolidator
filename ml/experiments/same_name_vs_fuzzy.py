"""The same-name model against fuzzy_name_same_country's same-name path, same pairs.

On two names that fold to one string, the fuzzy rule (#417-#425) asserts
unless the name rests on one uncorroborated word or is ambiguous: other firms
with that very name whose register-issued identifiers name two firms. Here
that read is the population feature pop_registered >= 2 (other nodes, the
pair excluded); brand families do not arise when both names fold alike.
Identifiers of the pair itself are hidden from both, as when one side has
none -- the only pairs either rule decides.

usage: python -m ml.experiments.same_name_vs_fuzzy SAME_NAME.jsonl.gz
"""
# A one-off study: report tables are wide f-strings.
# pylint: disable=line-too-long,too-many-locals

import gzip
import json
import random
import sys

import numpy as np

from ml.train import thresholds
from ml.train_same_name import load, out_of_fold
from src.consolidator.rules.company.fuzzy import FuzzyNameSameCountry, review_cap


def main() -> None:
    path = sys.argv[1]
    names = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            names[r["id"]] = (r["a"]["name"], r["b"]["name"], r["a"].get("country"), r["population"][1])
    rows = load(path, random.Random(47))
    s = out_of_fold(rows)
    for regime in ("context", "name_only"):
        idx = [i for i, r in enumerate(rows) if r["regime"] == regime]
        y = np.array([rows[i]["y"] for i in idx])
        sc = s[idx]
        th = thresholds(sc[y == 0])
        real = np.array([rows[i]["basis"] != "synthetic" for i in idx])
        fuzzy = []
        for i in idx:
            a, b, country, registered = names[rows[i]["id"]]
            conf, _ = review_cap({"name": a, "country": country}, {"name": b, "country": country}, 1.0,
                                 ambiguity="homonym_firms" if registered >= 2 else None)
            fuzzy.append(conf >= FuzzyNameSameCountry.auto_merge_threshold)
        fuzzy = np.array(fuzzy)
        model_auto, model_cand = sc > th["auto"], sc > th["candidate"]
        print(f"== {regime}: real positives {int(np.sum((y == 1) & real))}, negatives {int(np.sum(y == 0))}")
        for label, decided in (("fuzzy same-name assert", fuzzy), ("model FP0 (assert)", model_auto),
                               ("model FP0.1 (candidate)", model_cand)):
            tp = int(np.sum(decided & (y == 1) & real))
            fp = int(np.sum(decided & (y == 0)))
            print(f"  {label:26} recall {tp / max(1, np.sum((y == 1) & real)):6.1%}   FP {fp:5d} ({fp / max(1, np.sum(y == 0)):.2%})")
        for src in sorted({rows[i]["source"] + "/" + rows[i]["basis"] for i in idx}):
            m = np.array([rows[i]["source"] + "/" + rows[i]["basis"] == src for i in idx])
            print(f"    {src:28} pos {int(np.sum(m & (y == 1))):5d} neg {int(np.sum(m & (y == 0))):5d}"
                  f"  fuzzy FP {int(np.sum(m & fuzzy & (y == 0))):5d}  model-auto FP {int(np.sum(m & model_auto & (y == 0))):4d}"
                  f"  fuzzy TP {int(np.sum(m & fuzzy & (y == 1))):5d}  model-auto TP {int(np.sum(m & model_auto & (y == 1))):5d}")


if __name__ == "__main__":
    main()
