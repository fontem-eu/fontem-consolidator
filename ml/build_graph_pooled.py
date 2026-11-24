"""Pooled company-match pairs from a Neo4j graph (read-only), for the v2 model.

- labelled: the pairs of an existing graph dataset (ml/build_graph.py: same or
  different VAT / LEI), each side read again as its SAME_AS cluster with
  ml/cluster.py, the serving read. A pair whose two nodes already share a
  cluster is dropped: the rule never scores it;
- asserted: clusters of TED suppliers (a node with at least one :SAME_AS),
  their members split in two groups, each group pooled -> a positive. Real
  multilingual spellings of one firm, labelled by the rules' own assertions,
  so they train the model and stay out of the reported recall.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... \\
       python -m ml.build_graph_pooled OUT.jsonl.gz GRAPH_V1.jsonl.gz [--pages N]
"""

import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import sys

from neo4j import READ_ACCESS, AsyncGraphDatabase

from src.consolidator.ml.cluster import MAX_MEMBERS, load_cluster_profiles, pooled
from src.consolidator.ml.profile import load_contract_rows

MAX_CONTRACTS = 200
CLUSTERS_PER_PAGE = 40
_CLUSTERED = """
MATCH (c:Company)
WHERE c.gmr_id STARTS WITH $p AND c.lei IS NULL AND EXISTS { (c)-[:SAME_AS]-(:Company) }
CALL apoc.path.subgraphNodes(c, {relationshipFilter: 'SAME_AS', labelFilter: '+Company',
                                 maxLevel: 3, limit: $max_members}) YIELD node
WITH c, collect(node {.gmr_id, .name, .lei, .vat, .cik, .registered_as}) AS members
WHERE size(members) >= 2
RETURN c.gmr_id AS id, c.country AS country, members LIMIT $n
"""


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 < 3 else "train"


# Read the clusters, then their members' contracts, then split: one pass.
async def asserted_pairs(  # pylint: disable=too-many-locals
        driver, pages: int, rng: random.Random) -> list[dict]:
    prefixes = [f"{i:02x}" for i in range(256)]
    rng.shuffle(prefixes)
    clusters, seen = [], set()
    async with driver.session(default_access_mode=READ_ACCESS) as session:
        for prefix in prefixes[:pages]:
            result = await session.run(_CLUSTERED, p=prefix, max_members=MAX_MEMBERS,
                                       n=CLUSTERS_PER_PAGE)
            async for r in result:
                ids = frozenset(m["gmr_id"] for m in r["members"])
                if ids not in seen:
                    seen.add(ids)
                    clusters.append((r["id"], r["country"], [dict(m) for m in r["members"]]))
    rows_by_id = {}
    member_ids = sorted({m["gmr_id"] for _, _, ms in clusters for m in ms})
    for i in range(0, len(member_ids), 200):
        rows_by_id.update(await load_contract_rows(driver, None, member_ids[i:i + 200],
                                                   max_contracts=MAX_CONTRACTS))
    out = []
    for anchor, country, members in clusters:
        rng.shuffle(members)
        cut = rng.randint(1, len(members) - 1)
        groups = []
        for part in (members[:cut], members[cut:]):
            contracts = [row for m in part
                         for row in rows_by_id.get(m["gmr_id"], ("", None, []))[2]]
            groups.append(pooled(country, part, contracts[:MAX_CONTRACTS]))
        out.append({"source": "graph-cluster", "label": 1, "basis": "asserted",
                    "split": split_of(anchor),
                    "a": {"ref": groups[0].member_ids[0], **groups[0].to_json()},
                    "b": {"ref": groups[1].member_ids[0], **groups[1].to_json()}})
    return out


async def main() -> None:  # pylint: disable=too-many-locals
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pages = int(sys.argv[sys.argv.index("--pages") + 1]) if "--pages" in sys.argv else 64
    if "--pages" in sys.argv:
        args.remove(str(pages))
    out, graph_v1 = args
    rng = random.Random(61)
    with gzip.open(graph_v1, "rt", encoding="utf-8") as fh:
        labelled = [json.loads(line) for line in fh]
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    try:
        ids = sorted({r[s]["ref"] for r in labelled for s in ("a", "b")})
        clusters = {}
        for i in range(0, len(ids), 100):
            clusters.update(await load_cluster_profiles(driver, None, ids[i:i + 100],
                                                        max_contracts=MAX_CONTRACTS))
        asserted = await asserted_pairs(driver, pages, rng)
    finally:
        await driver.close()
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        n = 0
        for r in labelled:
            a, b = clusters.get(r["a"]["ref"]), clusters.get(r["b"]["ref"])
            if a is None or b is None or r["b"]["ref"] in a.member_ids:
                continue
            pooling = "pooled" if a.members > 1 or b.members > 1 else "single"
            counts[(r["basis"], r["label"], pooling)] += 1
            fh.write(json.dumps({**r, "id": f"graph-pooled:{n}", "pooling": pooling,
                                 "a": {"ref": r["a"]["ref"], **a.to_json()},
                                 "b": {"ref": r["b"]["ref"], **b.to_json()}},
                                ensure_ascii=False) + "\n")
            n += 1
        for r in asserted:
            counts[("asserted", 1, "pooled")] += 1
            fh.write(json.dumps({**r, "id": f"graph-pooled:{n}", "pooling": "pooled"},
                                ensure_ascii=False) + "\n")
            n += 1
    print(f"pairs (basis, label, pooling): {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
