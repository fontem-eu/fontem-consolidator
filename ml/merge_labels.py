"""One labelled dataset from label-set rounds and the labellers' verdicts.

usage: python -m ml.merge_labels OUT.jsonl.gz --pairs PAIRS.jsonl [...] --verdicts V.jsonl [...]

PAIRS files come from ml/build_label_set.py (one per round); VERDICTS are the
labellers' lines ({"id", "label", "confidence", "reason"}). A verdict in a
later file replaces an earlier one on the same pair (a relabel under a
revised brief). Every pair is written once, with its final verdict (or none,
for a pair nobody labelled) and the round it was drawn in.
"""

import gzip
import json
import sys


def _after(flag: str) -> list[str]:
    i, out = sys.argv.index(flag) + 1, []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        out.append(sys.argv[i])
        i += 1
    return out


def main() -> None:
    out = sys.argv[1]
    pairs: dict[str, dict] = {}
    for n, path in enumerate(_after("--pairs"), start=1):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                pairs.setdefault(row["id"], {**row, "round": n})
    verdicts: dict[str, dict] = {}
    for path in _after("--verdicts"):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                v = json.loads(line)
                verdicts[v["id"]] = {k: v.get(k) for k in ("label", "confidence", "reason")}
    unknown = set(verdicts) - set(pairs)
    if unknown:
        raise SystemExit(f"{len(unknown)} verdicts name no pair, e.g. {sorted(unknown)[:3]}")
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for pid in sorted(pairs):
            fh.write(json.dumps({**pairs[pid], "verdict": verdicts.get(pid)},
                                ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs, {len(verdicts)} verdicts", file=sys.stderr)


if __name__ == "__main__":
    main()
