"""Pooled company-match pairs from BASE: SAME_AS clusters simulated by tax number.

A company spelled k ways in BASE is k mentions; a SAME_AS cluster is some of
them already linked. Every pair here is two groups of mentions, each pooled
the way ml/cluster.py pools a cluster (spellings, the most recent contracts of
the union), for the v2 model:

- single positives: a NIF's two most-used spellings, one each (v1's pairs);
- pooled positives: a NIF spelled 3+ ways, its spellings shuffled and cut in
  two non-empty groups;
- negatives: lookalikes of other NIFs (token-set >= 80), found under EVERY
  spelling an anchor group holds, since a cluster is searchable under all of
  them; an anchor spelled 2+ ways is always a group, the lookalike a random
  group of its NIF's spellings half the time.

Legal persons only; split by NIF (as build_base_pt.py). The model's domain
(closest spellings similar, not the same name) is applied in training.

usage: python -m ml.build_base_pt_pooled OUT.jsonl.gz contratos2024.zip contratos2025.zip
"""

import collections
import gzip
import json
import random
import sys

from rapidfuzz import fuzz, process

from ml.build_base_pt import MAX_CONTRACTS, read, split_of
from src.consolidator.ml.features import parse
from src.consolidator.ml.profile import Profile, from_contracts

LOOKALIKES = 5


def group_profile(mentions: dict, keys: list, buyer_contracts) -> Profile:
    seen, rows = set(), []
    for key in keys:
        for row in mentions[key]["rows"]:
            if id(row) not in seen:
                seen.add(id(row))
                rows.append(row)
    nif = keys[0][0]
    rows = sorted(rows, key=lambda r: r["_date"], reverse=True)[:MAX_CONTRACTS]
    rows = [{**r, "buyer_contracts": buyer_contracts.get(r["buyer"]) if r["buyer"] else None,
             "partners": [w for w in r.get("_winners") or () if w and w != nif]}
            for r in rows]
    names = [mentions[k]["raw"].most_common(1)[0][0] for k in keys]
    base = from_contracts(names[0], "PRT", rows)
    bids = tuple(sorted({b for k in keys for b in mentions[k].get("bids") or ()}))
    return Profile(**{**base.__dict__, "names": tuple(dict.fromkeys(names)),
                      "members": len(keys),
                      "tenders": tuple(dict.fromkeys(base.tenders + bids))})


# One linear pass: positives, then negatives, then the file.
def main() -> None:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    out, zips = sys.argv[1], sys.argv[2:]
    rng = random.Random(59)
    mentions, buyer_contracts = read(zips)
    by_nif = collections.defaultdict(list)
    for key in mentions:
        by_nif[key[0]].append(key)
    for keys in by_nif.values():
        keys.sort(key=lambda k: -len(mentions[k]["rows"]))
    raw = {k: m["raw"].most_common(1)[0][0] for k, m in mentions.items()}

    def group(nif: str, pooled: bool) -> list:
        keys = by_nif[nif]
        if not pooled or len(keys) < 2:
            return [keys[0]]
        return [keys[0]] + rng.sample(keys[1:], rng.randint(1, len(keys) - 1))

    pairs = []  # (keys_a, keys_b, label, kind, nif_a)
    for nif, keys in by_nif.items():
        if len(keys) >= 2:
            pairs.append(([keys[0]], [keys[1]], 1, "single", nif))
        if len(keys) >= 3:
            shuffled = keys[:]
            rng.shuffle(shuffled)
            cut = rng.randint(1, len(shuffled) - 1)
            pairs.append((shuffled[:cut], shuffled[cut:], 1, "pooled", nif))

    blocks = collections.defaultdict(list)
    for nif, keys in by_nif.items():
        core = parse(raw[keys[0]])[1]
        if core:
            blocks[(split_of(nif), core[0])].append(nif)
    anchors = sorted(by_nif)
    rng.shuffle(anchors)
    target, negatives = 4 * len(pairs), 0
    seen = set()
    for nif in anchors:
        if negatives >= target:
            break
        # Every anchor spelled 2+ ways searches as a group: single-node pairs
        # are v1's base-pt file, this file is for what pooling adds.
        pooled = len(by_nif[nif]) >= 2
        mine = group(nif, pooled)
        for key in mine:
            core = parse(raw[key])[1]
            if not core:
                continue
            block = {o: raw[by_nif[o][0]]
                     for o in blocks[(split_of(nif), core[0])][:4000] if o != nif}
            for _, _, other in process.extract(raw[key], block, scorer=fuzz.token_set_ratio,
                                               limit=LOOKALIKES, score_cutoff=80):
                if (nif, other) in seen:
                    continue
                seen.add((nif, other))
                pairs.append((mine, group(other, rng.random() < 0.5), 0,
                              "pooled" if pooled else "single", nif))
                negatives += 1
    rng.shuffle(pairs)
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        n = 0
        for keys_a, keys_b, label, kind, nif in pairs:
            a = group_profile(mentions, keys_a, buyer_contracts)
            b = group_profile(mentions, keys_b, buyer_contracts)
            kind = kind if (a.members > 1 or b.members > 1) else "single"
            split = split_of(nif)
            counts[(split, label, kind)] += 1
            fh.write(json.dumps({
                "id": f"base-pt-pooled:{n}", "source": "base-pt", "split": split, "label": label,
                "basis": "nif", "pooling": kind,
                "a": {"ref": keys_a[0][0], **a.to_json()},
                "b": {"ref": keys_b[0][0], **b.to_json()},
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"pairs (split, label, pooling): {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
