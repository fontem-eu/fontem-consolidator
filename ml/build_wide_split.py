"""Synthetic same-company pairs per country, with the wide context. Read-only.

As ml/build_graph_split.py, for model v4 and balanced by country: TED
suppliers with at least four contracts, their contracts split in two
interleaved halves (each half keeping its own titles, prices, partners), one
half's name varied the way notices vary it. Training data only.

usage: NEO4J_URI=... python -m ml.build_wide_split OUT.jsonl.gz [--per-country 150]
"""
# A dataset builder: query and record lines are long.
# pylint: disable=line-too-long

import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import sys

from neo4j import READ_ACCESS, AsyncGraphDatabase

from ml.build_graph_split import variants
from ml.build_label_set import COUNTRIES
from src.consolidator.ml.context import load_wide_rows, wide_profile
from src.consolidator.ml.features import same_name, token_set

MAX_CONTRACTS = 400
_SUPPLIERS = """
MATCH (c:Company)
WHERE c.gmr_id STARTS WITH $p AND c.country = $cc AND c.lei IS NULL AND c.name IS NOT NULL
  AND COUNT { (c)<-[:AWARDED_TO]-(:Contract) } >= 4
RETURN c.gmr_id AS id LIMIT 40
"""


async def main() -> None:  # pylint: disable=too-many-locals
    out = sys.argv[1]
    per_country = int(sys.argv[sys.argv.index("--per-country") + 1]) if "--per-country" in sys.argv else 150
    rng = random.Random(79)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    counts = collections.Counter()
    try:
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            for cc in COUNTRIES:
                prefixes = [f"{i:02x}" for i in range(256)]
                rng.shuffle(prefixes)
                ids = []
                async with driver.session(default_access_mode=READ_ACCESS) as session:
                    for p in prefixes:
                        if len(ids) >= per_country:
                            break
                        result = await session.run(_SUPPLIERS, p=p, cc=cc)
                        ids += [r["id"] async for r in result]
                loaded = {}
                for i in range(0, len(ids[:per_country]), 50):
                    loaded.update(await load_wide_rows(driver, None, ids[i:i + 50],
                                                       max_contracts=MAX_CONTRACTS, max_hops=0))
                for gid, (country, members, contracts, extra) in loaded.items():
                    name = members[0].get("name") or ""
                    varied = next((v for v in variants(name, rng)
                                   if not same_name(name, v) and token_set(name, v) >= 80), None)
                    if varied is None or len(contracts) < 4:
                        continue
                    bids = extra.get("bids") or []
                    halves = []
                    for part, label in ((0, name), (1, varied)):
                        m = [{**members[0], "name": label}]
                        halves.append(wide_profile(country, m, contracts[part::2],
                                                   {**extra, "bids": bids[part::2]}))
                    split = "test" if int(hashlib.sha1(gid.encode()).hexdigest(), 16) % 10 < 3 else "train"
                    fh.write(json.dumps({
                        "id": f"wide-split:{cc}:{gid[:8]}", "source": "graph-split", "country": cc,
                        "split": split, "label": 1, "basis": "synthetic",
                        "a": {"ref": gid, **halves[0].to_json()}, "b": {"ref": gid, **halves[1].to_json()},
                    }, ensure_ascii=False) + "\n")
                    counts[cc] += 1
                print(f"{cc}: {counts[cc]}", file=sys.stderr, flush=True)
    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
