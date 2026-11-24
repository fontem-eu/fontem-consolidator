"""Does knowing a company's SAME_AS cluster make the next match easier?

Today every rule scores one node against one node. Here a known cluster is
simulated with BASE: for a NIF spelled three or more ways, two spellings (A,
C) count as already linked and the third (B) is the new candidate.

  single: A vs B                     -- what the rules see now
  pooled: A+C vs B                   -- contracts pooled (200 most recent of the
                                        union), the cluster spelling closest to
                                        B as the name

Negatives are lookalikes D of other NIFs (token-set >= 80), retrieved the way
each side would: single finds lookalikes of A; pooled finds lookalikes of A
or C, since a cluster is searchable under every spelling it holds. The
shipped company-match model scores everything, unchanged, at its own
thresholds.

usage: python -m ml.experiments.cluster_pooling contratos2024.zip contratos2025.zip
"""
# A one-off study: report tables are wide f-strings; main() walks the steps in order.
# pylint: disable=line-too-long,too-many-locals,too-many-branches,too-many-statements

import collections
import random
import sys

from rapidfuzz import fuzz, process
from sklearn.metrics import roc_auc_score

from ml.build_base_pt import MAX_CONTRACTS, read
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import fold, pair_features, parse, same_name
from src.consolidator.ml.profile import from_contracts


def profile(mentions_, keys, buyer_contracts, name):
    rows = sorted((r for k in keys for r in mentions_[k]["rows"]), key=lambda r: r["_date"], reverse=True)
    rows = [{**r, "buyer_contracts": buyer_contracts.get(r["buyer"]) if r["buyer"] else None}
            for r in rows[:MAX_CONTRACTS]]
    return from_contracts(name, "PRT", rows)


def main() -> None:
    rng = random.Random(53)
    mentions, buyer_contracts = read(sys.argv[1:])
    raw = {k: m["raw"].most_common(1)[0][0] for k, m in mentions.items()}
    by_nif = collections.defaultdict(list)
    for key in mentions:
        by_nif[key[0]].append(key)
    clusters = []
    for nif, keys in by_nif.items():
        if len(keys) >= 3:
            a, c, b = sorted(keys, key=lambda k: -len(mentions[k]["rows"]))[:3]
            clusters.append((a, c, b))
    canon = {nif: max(keys, key=lambda k: len(mentions[k]["rows"])) for nif, keys in by_nif.items()}
    blocks = collections.defaultdict(list)
    for nif, key in canon.items():
        core = parse(raw[key])[1]
        if core:
            blocks[core[0]].append(nif)

    def lookalikes(key, exclude_nif):
        core = parse(raw[key])[1]
        if not core:
            return []
        pool = {o: raw[canon[o]] for o in blocks[core[0]][:4000] if o != exclude_nif}
        return [o for _, _, o in process.extract(raw[key], pool, scorer=fuzz.token_set_ratio,
                                                limit=5, score_cutoff=80)
                if not same_name(raw[key], pool[o])]

    model = ml_model.load(ml_model.DEFAULT_PATH)
    single, pooled = [], []  # (label, p, regime)
    for a, c, b in clusters:
        nif = a[0]
        name_ab = raw[a]
        cluster_names = [raw[a], raw[c]]
        best = max(cluster_names, key=lambda n, nb=raw[b]: fuzz.token_set_ratio(fold(n), fold(nb)))
        pa, pac = profile(mentions, [a], buyer_contracts, name_ab), profile(mentions, [a, c], buyer_contracts, best)
        pb = profile(mentions, [b], buyer_contracts, raw[b])

        def score(x, y):
            regime = "context" if x.has_context and y.has_context else "name_only"
            return model.probability(pair_features(x, y)), regime

        for side, mine in (("single", pa), ("pooled", pac)):
            if same_name(mine.name, pb.name) or fuzz.token_set_ratio(fold(mine.name), fold(pb.name)) < 80:
                p, regime = None, None  # outside the model's domain: it abstains
            else:
                p, regime = score(mine, pb)
            (single if side == "single" else pooled).append((1, p, regime))
        for side, sources in (("single", [a]), ("pooled", [a, c])):
            seen = set()
            for src in sources:
                for o in lookalikes(src, nif):
                    if o in seen:
                        continue
                    seen.add(o)
                    pd = profile(mentions, [canon[o]], buyer_contracts, raw[canon[o]])
                    if side == "single":
                        mine = pa
                    else:
                        mine = profile(mentions, [a, c], buyer_contracts,
                                       max(cluster_names, key=lambda n, d=pd.name: fuzz.token_set_ratio(fold(n), fold(d))))
                    if same_name(mine.name, pd.name) or fuzz.token_set_ratio(fold(mine.name), fold(pd.name)) < 80:
                        continue
                    p, regime = score(mine, pd)
                    (single if side == "single" else pooled).append((0, p, regime))
    rng.shuffle(clusters)
    print(f"NIFs spelled 3+ ways: {len(clusters)}")
    for label, rows in (("single (today)", single), ("pooled (cluster-aware)", pooled)):
        pos = [r for r in rows if r[0] == 1]
        neg = [r for r in rows if r[0] == 0]
        in_domain = [r for r in pos if r[1] is not None]
        decided = collections.Counter()
        for y, p, regime in rows:
            if p is None:
                continue
            th = model.thresholds[regime]
            decided[(y, "auto" if p > th.auto else "candidate" if p > th.candidate else "none")] += 1
        n_pos = len(pos)
        ys = [y for y, p, _ in rows if p is not None]
        ps = [p for y, p, _ in rows if p is not None]
        print(f"\n{label}: positives {n_pos} (scored {len(in_domain)}), negatives scored {len(neg)}, AUC {roc_auc_score(ys, ps):.3f}")
        print(f"  same company asserted   {decided[(1, 'auto')]:5d} ({decided[(1, 'auto')] / n_pos:.1%})   proposed {decided[(1, 'candidate')]:5d}"
              f"   -> found at all {(decided[(1, 'auto')] + decided[(1, 'candidate')]) / n_pos:.1%}")
        print(f"  different company asserted {decided[(0, 'auto')]:3d}   proposed {decided[(0, 'candidate')]:4d}  (of {len(neg)})")
        reg = collections.Counter(r[2] for r in in_domain)
        print(f"  positives by regime: {dict(reg)}")


if __name__ == "__main__":
    main()
