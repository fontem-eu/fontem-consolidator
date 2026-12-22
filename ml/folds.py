"""Folds for out-of-fold scores, standard library only, so the unit tests can
import them where the training packages are not installed (CI)."""

import collections

FOLDS = 5


def component_folds(raw: list[dict]) -> list[int]:
    """A fold per pair such that no company is in two: pairs that share a
    record, directly or through others, go together. Folds by side A alone
    leave 55% of Portugal's B sides in another fold too, which trees over
    numbers do not notice and a network that reads names can memorise."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in raw:
        ids = [f"{r['country']}:{i}" for side in (r["a"], r["b"])
               for i in (side.get("ref") or side["name"], *side.get("member_ids", ()))]
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    roots = [find(f"{r['country']}:{r['a'].get('ref') or r['a']['name']}") for r in raw]
    folds, size = {}, [0] * FOLDS
    for root, n in sorted(collections.Counter(roots).items(), key=lambda kv: (-kv[1], kv[0])):
        folds[root] = size.index(min(size))  # the largest first, each to the emptiest fold
        size[folds[root]] += n
    return [folds[root] for root in roots]
