"""Ask a served encoder (src/encoder/) about the benchmark sample: parity with
torch fp32, and the time a request takes through the real path.

usage: python check_served.py URL SAMPLE.jsonl REFERENCE.json [--per-request 8]
           [--workers 1] [--out RESULT.json]

Standard library only, so it runs from any pod with Python (the consolidator's
included) as well as from a workstation through a port-forward. Requests carry
`--per-request` pairs, as an entity's candidates would; `--workers` sends that
many at once, as the sweeper's concurrency does.
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(url: str, pairs: list[list[str]]) -> tuple[dict, float]:
    body = json.dumps({"pairs": pairs}).encode()
    request = urllib.request.Request(url + "/score", data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    return data, (time.perf_counter() - started) * 1000


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("sample", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--per-request", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path)
    o = p.parse_args()
    rows = [json.loads(line) for line in o.sample.read_text(encoding="utf-8").splitlines()]
    ref = json.loads(o.reference.read_text(encoding="utf-8"))
    chunks = [rows[i:i + o.per_request] for i in range(0, len(rows), o.per_request)]
    started = time.perf_counter()
    with ThreadPoolExecutor(o.workers) as pool:
        answers = list(pool.map(lambda c: post(o.url, [[r["a"], r["b"]] for r in c]), chunks))
    wall = time.perf_counter() - started
    card = answers[0][0]
    lines = sorted({v for regime in card["lines"].values() for v in regime.values()})
    gaps, flips = [], dict.fromkeys(lines, 0)
    for chunk, (data, _) in zip(chunks, answers):
        for r, s in zip(chunk, data["scores"]):
            want = ref[str(r["i"])]
            gaps.append(abs(s - want))
            for line in lines:
                flips[line] += (s > line) != (want > line)
    result = {
        "model": card["model"], "pairs": len(rows), "per_request": o.per_request,
        "workers": o.workers, "pairs_per_s": round(len(rows) / wall, 1),
        "request_ms": {"p50": percentile([ms for _, ms in answers], 0.5),
                       "p95": percentile([ms for _, ms in answers], 0.95),
                       "server_p50": percentile([d["ms"] for d, _ in answers], 0.5)},
        "parity": {"max_abs": round(max(gaps), 4), "mean_abs": round(statistics.mean(gaps), 5),
                   "flips_at_lines": flips},
    }
    print(json.dumps(result, indent=1))
    if o.out:
        o.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
