#!/bin/sh
# run.sh NAME ARGS... : bench.py with a memory sampler (max of each cgroup counter, MB)
name=$1; shift
cd /work
( while :; do awk '/^(anon|file|shmem|kernel) /{print $1, $2}' /sys/fs/cgroup/memory.stat; echo "current $(cat /sys/fs/cgroup/memory.current)"; sleep 0.5; done ) > mem-$name.log &
S=$!
PYTHONPATH=/work/py:$PYTHONPATH timeout 1200 python3 bench.py "$@" --out $name.json > /dev/null 2> $name.err
kill $S
python3 - "$name" <<'PY'
import json, sys, collections
name = sys.argv[1]
peak = collections.defaultdict(int)
for line in open(f"mem-{name}.log"):
    k, v = line.split()
    peak[k] = max(peak[k], int(v))
r = json.load(open(f"{name}.json"))
r["memory_peak_mb"] = {k: round(v / 2 ** 20) for k, v in peak.items()}
json.dump(r, open(f"{name}.json", "w"), indent=1)
print(name, json.dumps({k: r.get(k) for k in ("compile_s", "latency_ms_one_pair", "pairs_per_s", "parity", "memory_peak_mb")}))
PY
