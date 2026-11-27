"""Round-2 picks from the round-1 model's scores: uncertain, contested, confident.

usage: python -m ml.cover_select <pairs.jsonl.gz> <model.json> <out picks.jsonl> <n> <seed> --exclude cases.jsonl,...
"""
import collections, gzip, json, random, sys
from src.consolidator.ml.model import load

pairs_path, model_path, out, n, seed = sys.argv[1:6]
n, rng = int(n), random.Random(int(seed))
exclude = set()
if "--exclude" in sys.argv:
    for p in sys.argv[sys.argv.index("--exclude") + 1].split(","):
        exclude |= {json.loads(l)["ted"] for l in open(p)}
m = load(model_path)
th = m.thresholds["cover"]
by_ted = collections.defaultdict(list)
for line in gzip.open(pairs_path, "rt"):
    r = json.loads(line)
    if r["ted"] in exclude:
        continue
    x = [float("nan") if v is None else v for v in r["x"]]
    by_ted[r["ted"]].append(m.probability(x))
strata = collections.defaultdict(list)
for ted, scores in by_ted.items():
    scores.sort(reverse=True)
    top, second = scores[0], (scores[1] if len(scores) > 1 else 0.0)
    if second > 0.5:
        strata["contested"].append(ted)
    elif top > th.auto:
        strata["confident"].append(ted)
    elif top >= 0.05:
        strata["uncertain"].append(ted)
    else:
        strata["low"].append(ted)
print({k: len(v) for k, v in strata.items()}, "auto", round(th.auto, 4), "candidate", round(th.candidate, 4),
      file=sys.stderr)
share = {"uncertain": 0.45, "contested": 0.25, "confident": 0.2, "low": 0.1}
with open(out, "w") as fh:
    for s, f in share.items():
        pool = sorted(strata[s]); rng.shuffle(pool)
        for ted in pool[:round(n * f)]:
            fh.write(json.dumps({"ted": ted, "stratum": s}) + "\n")
