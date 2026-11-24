"""v1 on single nodes against v2 on SAME_AS clusters: what changes in production.

For a company spelled 3+ ways in BASE, two spellings (A, C) count as already
linked and the third (B) is the candidate; lookalikes of other NIFs are the
negatives. Production today scores A alone (v1, single-node features);
with pooling it scores the cluster A+C (v2, pooled features), searchable under
both spellings. Both models are trained five times, each time without the
fold the evaluated company falls in (folds by NIF, as in training), and judged
at their own shipped thresholds.

usage: python -m ml.experiments.pooling_v2 V1_MODEL V2_MODEL [--own-spelling] [--joint-calibration]
       --v1 FILES... --v2 FILES... --zips ZIPS...
"""
# A one-off study: report tables are wide f-strings; main() walks the steps in order.
# pylint: disable=line-too-long,too-many-locals,too-many-branches,too-many-statements

import collections
import hashlib
import random
import sys

import numpy as np
from rapidfuzz import fuzz, process

from ml import train, train_v2
from ml.build_base_pt import read
from ml.build_base_pt_pooled import group_profile
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import pair_features, parse, same_name, token_set


def args_after(flag: str) -> list[str]:
    i = sys.argv.index(flag) + 1
    out = []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        out.append(sys.argv[i])
        i += 1
    return out


def fold_of(nif: str) -> int:
    return int(hashlib.sha1(nif.encode()).hexdigest(), 16) % train.FOLDS


def main() -> None:
    v1_th = ml_model.load(sys.argv[1]).thresholds
    v2_th = ml_model.load(sys.argv[2]).thresholds
    v1_rows, _ = train.load(args_after("--v1"), random.Random(23))
    train_v2.parse_options(sys.argv)
    split = train_v2.OPTIONS["split"]
    # Search under every spelling of the cluster, or under the node's own.
    search_all = "--search-all" in sys.argv
    v2_rows, _ = train_v2.load(args_after("--v2"), random.Random(67))
    mentions, buyer_contracts = read(args_after("--zips"))
    rng = random.Random(71)
    raw = {k: m["raw"].most_common(1)[0][0] for k, m in mentions.items()}
    by_nif = collections.defaultdict(list)
    for key in mentions:
        by_nif[key[0]].append(key)
    for keys in by_nif.values():
        keys.sort(key=lambda k: -len(mentions[k]["rows"]))
    blocks = collections.defaultdict(list)
    for nif, keys in by_nif.items():
        core = parse(raw[keys[0]])[1]
        if core:
            blocks[core[0]].append(nif)

    def lookalikes(key, exclude):
        core = parse(raw[key])[1]
        if not core:
            return []
        pool = {o: raw[by_nif[o][0]] for o in blocks[core[0]][:4000] if o != exclude}
        return [o for _, _, o in process.extract(raw[key], pool, scorer=fuzz.token_set_ratio, limit=5, score_cutoff=80)]

    cases = []  # (fold, view, label, profile_a, profile_b)
    owner = []  # the company (NIF) each case belongs to
    for nif, keys in by_nif.items():
        if len(keys) < 3:
            continue
        a, c, b = keys[0], keys[1], keys[2]
        f = fold_of(nif)
        single_a, pooled_ac = group_profile(mentions, [a], buyer_contracts), group_profile(mentions, [a, c], buyer_contracts)
        pb = group_profile(mentions, [b], buyer_contracts)
        start = len(cases)
        cases.append((f, "single", 1, single_a, pb))
        cases.append((f, "pooled", 1, pooled_ac, pb))
        # The anchor as a record with no contracts of its own (a GLEIF entry)
        # whose cluster holds a spelling that has some.
        pooled_ca = group_profile(mentions, [c, a], buyer_contracts)
        cases.append((f, "pooled_c", 1, pooled_ca, pb))
        single_c = group_profile(mentions, [c], buyer_contracts)
        cases.append((f, "single_c", 1, single_c, pb))
        bare_a = single_a.without_context()
        bare_ac = group_profile(mentions, [c], buyer_contracts)
        bare_ac = type(bare_ac)(**{**bare_ac.__dict__, "name": single_a.name,
                                   "names": (single_a.name,) + bare_ac.spellings, "members": 2})
        cases.append((f, "single_bare", 1, bare_a, pb))
        cases.append((f, "pooled_bare", 1, bare_ac, pb))
        # A cluster judged on its own spelling is searched under it alone.
        for view, sources, mine in (("single", [a], single_a), ("pooled", [a, c] if search_all else [a], pooled_ac),
                                    ("single_bare", [a], bare_a), ("pooled_bare", [a, c] if search_all else [a], bare_ac),
                                    ("pooled_c", [c], pooled_ca), ("single_c", [c], single_c)):
            seen = set()
            for src in sources:
                for o in lookalikes(src, nif):
                    if o not in seen:
                        seen.add(o)
                        other = by_nif[o][:1] if rng.random() < 0.5 or len(by_nif[o]) < 2 else by_nif[o][:2]
                        cases.append((f, view, 0, mine, group_profile(mentions, other, buyer_contracts)))
        owner.extend([nif] * (len(cases) - start))
    print(f"companies spelled 3+ ways: {sum(1 for k in by_nif.values() if len(k) >= 3)}, cases {len(cases)}")

    results = collections.defaultdict(list)  # (model, view) -> (label, decision)
    by_company = collections.defaultdict(lambda: collections.defaultdict(list))  # nif -> view -> decisions
    v1_by_company = collections.defaultdict(lambda: collections.defaultdict(list))
    false_asserts = []
    for f in range(train.FOLDS):
        m1 = train.fit([r for r in v1_rows if r["fold"] != f])
        m2 = train.fit([r for r in v2_rows if r["fold"] != f])
        for idx, (fold, view, label, pa, pb) in enumerate(cases):
            if fold != f:
                continue
            both = pa.has_context and pb.has_context
            regime = "context" if both else "name_only"
            # v1 sees one node: the cluster's own spelling and contracts only.
            if view in ("single", "single_bare", "single_c"):
                if same_name(pa.name, pb.name) or token_set(pa.name, pb.name) < 80:
                    results[("v1", view)].append((label, "abstain"))
                else:
                    p = m1.predict_proba(np.array([pair_features(pa, pb)]))[0, 1]
                    th = v1_th[regime]
                    results[("v1", view)].append((label, "auto" if p > th.auto else "candidate" if p > th.candidate else "none"))
                    v1_by_company[owner[idx]][view].append((label, results[("v1", view)][-1][1]))
            if not train_v2.in_domain(pa, pb):
                results[("v2", view)].append((label, "abstain"))
                continue
            pooled = pa.members > 1 or pb.members > 1
            th = v2_th[regime + ("_pooled" if pooled and split else "")]
            p = m2.predict_proba(np.array([train_v2.featurize(pa, pb)]))[0, 1]
            results[("v2", view)].append((label, "auto" if p > th.auto else "candidate" if p > th.candidate else "none"))
            by_company[owner[idx]][view].append((label, results[("v2", view)][-1][1]))
            if label == 0 and p > th.auto:
                false_asserts.append((view, round(float(p), 4), pa.spellings[:2], pb.spellings[:2], pa.contracts, pb.contracts))
        print(f"fold {f} done", flush=True)

    print(f"\n{'model / what it sees':34} {'found':>7} {'asserted':>9} {'proposed':>9} {'false assert':>13} {'false proposal':>15} {'negatives':>10}")
    for key in (("v1", "single"), ("v2", "single"), ("v2", "pooled"),
                ("v1", "single_bare"), ("v2", "single_bare"), ("v2", "pooled_bare")):
        rows = results[key]
        pos = [d for y, d in rows if y == 1]
        neg = [d for y, d in rows if y == 0]
        auto, cand = pos.count("auto"), pos.count("candidate")
        label = {"single": "one node (today)", "pooled": "its SAME_AS cluster",
                 "single_bare": "node w/o contracts (today)",
                 "pooled_bare": "its cluster (has contracts)"}[key[1]]
        print(f"{key[0] + ' / ' + label:34} {(auto + cand) / len(pos):7.1%} {auto / len(pos):9.1%} {cand / len(pos):9.1%}"
              f" {neg.count('auto'):13d} {neg.count('candidate'):15d} {len(neg):10d}")
    # Production evaluates every member of a cluster: a duplicate is found when
    # any member's turn finds it, and every member's turn can make a mistake.
    # v1 gets the same: each member with its own spelling and contracts.
    for label, table, views_used in (("v1 / every member alone", v1_by_company, ("single", "single_c")),
                                     ("v2 / every member, cluster pooled", by_company, ("pooled", "pooled_c"))):
        found = asserted = fa = fp = negs = 0
        for views in table.values():
            pos = [d for v in views_used for y, d in views.get(v, []) if y == 1]
            neg = [d for v in views_used for y, d in views.get(v, []) if y == 0]
            found += any(d in ("auto", "candidate") for d in pos)
            asserted += "auto" in pos
            fa += neg.count("auto")
            fp += neg.count("candidate")
            negs += len(neg)
        n = len(table)
        print(f"{label:34} {found / n:7.1%} {asserted / n:9.1%} {'':>9} {fa:13d} {fp:15d} {negs:10d}")
    print("\nv2 false assertions:")
    for row in false_asserts:
        print("  ", row)


if __name__ == "__main__":
    main()
