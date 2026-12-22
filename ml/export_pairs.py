"""The training pairs as text, for ml/gpu/train_encoder.py.

usage: python -m ml.export_pairs OUT.jsonl.gz --base ... --labels ... [--auto ...]

The rows, folds and weights are train_v4's own (masked copies included), so an
encoder trained on this file and the trees are compared on the same pairs.
Folds follow connected records (train_v4.component_folds). The file holds
company names, seats and contract titles from public notices, and no
identifier.
"""

import gzip
import json
import random
import sys

from src.consolidator.ml.pair_text import pair_text
from ml.train_v4 import load, weights


def main() -> None:
    rows, counts = load(80.0, random.Random(83), describe=pair_text, by_component=True)
    with gzip.open(sys.argv[1], "wt", encoding="utf-8") as fh:
        for i, (r, w) in enumerate(zip(rows, weights(rows))):
            row = {"i": i, "a": r["text"][0], "b": r["text"][1], "y": r["y"],
                   "w": round(float(w), 4), "fold": r["fold"]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows; {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
