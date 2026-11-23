"""Rules engine vs company-match model on the same labelled pairs.

For every real labelled pair (BASE by NIF, graph by VAT/LEI), what would
  - fuzzy_name_same_country decide (JW >= 0.92 on _normalise'd names, the
    shared-prefix and number guards, then its review_cap: asserts only the
    same name, legal form and punctuation aside),
  - exact_name_country_match decide (apoc.text.clean equal: flag),
  - the model decide (out-of-fold score vs its thresholds; abstains on
    identical and dissimilar names)?
Both rules are replicated with the rule modules' own functions. Retrieval is
assumed (every pair counts as found), which favours the rules and the model
equally. Identifier rules are not compared: these labels ARE identifiers.

Then: can trees trained on the rules' own fields (the two names) reproduce
the rules' decisions, and at the rules' false-positive rate, what recall do
trees trained on the truth reach with the same fields?

usage: python -m ml.experiments.rules_vs_model DATASET.jsonl.gz [...]
"""
# A one-off study: report tables are wide f-strings.
# pylint: disable=line-too-long,too-many-locals

import gzip
import json
import random
import sys
from collections import Counter

import numpy as np
from rapidfuzz.distance import JaroWinkler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

from ml.train import load, out_of_fold, thresholds
from src.config import settings
from src.consolidator.ml.features import NAME_FEATURES, fold
from src.consolidator.rules.company.fuzzy import (
    FuzzyNameSameCountry,
    _normalise,
    _numbers_agree,
    _shared_prefix_ok,
    review_cap,
)


def fuzzy_rule(a: str, b: str, country: str | None) -> str:
    """none | flag | auto, as FuzzyNameSameCountry decides (no identifiers held).

    Its own gates and review_cap (#417-#425: assert only the same name). The
    ambiguity read -- other registered firms the name could mean -- needs the
    graph and is taken as clear, so this overstates what the rule asserts.
    """
    na, nb = _normalise(a), _normalise(b)
    if min(len(na), len(nb)) < settings.fuzzy_min_distinctive_chars:
        return "none"
    sim = JaroWinkler.normalized_similarity(na, nb)
    th = settings.fuzzy_name_threshold
    if sim < th or not _shared_prefix_ok(na, nb, th) or not _numbers_agree(a, b):
        return "none"
    confidence, _ = review_cap({"name": a, "country": country}, {"name": b, "country": country}, sim)
    return "auto" if confidence >= FuzzyNameSameCountry.auto_merge_threshold else "flag"


def exact_rule(a: str, b: str) -> str:
    # apoc.text.clean: diacritics folded, non-alphanumerics dropped, lower case.
    return "flag" if fold(a).replace(" ", "") == fold(b).replace(" ", "") else "none"


def rates(decided: np.ndarray, y: np.ndarray) -> str:
    tp, fp = int(np.sum(decided & (y == 1))), int(np.sum(decided & (y == 0)))
    return (f"recall {tp / max(1, np.sum(y == 1)):6.1%}  FP {fp:5d} / {int(np.sum(y == 0))} "
            f"= {fp / max(1, np.sum(y == 0)):.3%}  precision {tp / max(1, tp + fp):6.1%}")


def main() -> None:  # pylint: disable=too-many-locals
    datasets = sys.argv[1:]
    pairs = []
    for path in datasets:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["basis"] != "synthetic":
                    pairs.append((r["id"], r["a"]["name"], r["b"]["name"], r["label"],
                                  r["a"].get("country")))
    y = np.array([p[3] for p in pairs])
    fz = np.array([fuzzy_rule(p[1], p[2], p[4]) for p in pairs])
    ex = np.array([exact_rule(p[1], p[2]) for p in pairs])

    rows, _ = load(datasets, random.Random(23))
    oof = out_of_fold(rows)
    th = {}
    for regime in ("context", "name_only"):
        neg = np.array([s for r, s in zip(rows, oof) if r["regime"] == regime and r["y"] == 0])
        th[regime] = thresholds(neg)
    score = {r["id"]: (s, r["regime"]) for r, s in zip(rows, oof) if not r["masked"]}
    model = np.array(["none"] * len(pairs), dtype=object)
    for i, p in enumerate(pairs):
        if p[0] in score:
            s, regime = score[p[0]]
            model[i] = ("auto" if s > th[regime]["auto"] else
                        "flag" if s > th[regime]["candidate"] else "none")

    rules_any = (fz != "none") | (ex != "none")
    source = np.array([p[0].split(":")[0] for p in pairs])
    # BASE carries no identifiers, so there neither side is helped by the
    # identifier veto; most graph negatives are LEI conflicts it would block.
    for label, keep in (("all real pairs", np.ones(len(pairs), bool)),
                        ("BASE only (no identifiers on either side)", source == "base-pt")):
        yy = y[keep]
        print(f"== {label}: {int(yy.sum())} same, {int((yy == 0).sum())} different")
        print("AUTO tier (asserts without review)")
        print(f"  fuzzy >= 0.97          {rates(fz[keep] == 'auto', yy)}")
        print(f"  model FP0              {rates(model[keep] == 'auto', yy)}")
        print("REVIEW tier or better (anything the rule proposes)")
        print(f"  fuzzy (any)            {rates(fz[keep] != 'none', yy)}")
        print(f"  exact name+country     {rates(ex[keep] != 'none', yy)}")
        print(f"  rules (fuzzy | exact)  {rates(rules_any[keep], yy)}")
        print(f"  model FP0.1            {rates(model[keep] != 'none', yy)}")
        print(f"  rules | model          {rates(rules_any[keep] | (model[keep] != 'none'), yy)}\n")
    only_rules = rules_any & (model == "none")
    print("\nWhat the rules catch that the model does not (positives):",
          Counter(("same_name" if ex[i] != "none" else "fuzzy") for i in np.where(only_rules & (y == 1))[0]))
    print("and the negatives they propose there:",
          Counter(("same_name" if ex[i] != "none" else "fuzzy") for i in np.where(only_rules & (y == 0))[0]))

    # Can trees reproduce the rules from the rules' own inputs (two names)?
    idx = [i for i, p in enumerate(pairs) if p[0] in score]
    by_id = {r["id"]: r for r in rows if not r["masked"]}
    x = np.array([by_id[pairs[i][0]]["x"][:len(NAME_FEATURES)] for i in idx])
    groups = [pairs[i][0].split(":")[0] + str(hash(pairs[i][1]) % 50) for i in idx]
    target = np.array([fz[i] != "none" for i in idx], dtype=int)
    mimic = cross_val_predict(HistGradientBoostingClassifier(random_state=0), x, target,
                              cv=GroupKFold(5), groups=groups)
    print(f"\nTrees fitted to the fuzzy rule's decisions from name features: "
          f"agreement {np.mean(mimic == target):.2%} on {len(idx)} in-domain pairs")
    # Same fields, trained on the truth: recall at the fuzzy rule's own FPR.
    truth = np.array([pairs[i][3] for i in idx])
    s = cross_val_predict(HistGradientBoostingClassifier(random_state=0), x, truth,
                          cv=GroupKFold(5), groups=groups, method="predict_proba")[:, 1]
    rule_fp = np.mean((target == 1) & (truth == 0)) / max(1e-9, np.mean(truth == 0))
    neg = np.sort(s[truth == 0])[::-1]
    t = neg[min(len(neg) - 1, int(rule_fp * len(neg)))]
    print(f"Same name features trained on the truth, at the fuzzy rule's FPR "
          f"({rule_fp:.2%}): recall {np.mean(s[truth == 1] > t):.1%} vs fuzzy "
          f"{np.mean(target[truth == 1]):.1%}")


if __name__ == "__main__":
    main()
