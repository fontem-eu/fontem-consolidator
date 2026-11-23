"""Company-match pairs from a Neo4j graph, labelled by hard identifiers. Read-only.

Labels come from identifiers two nodes both carry, canonicalised the way the
conflict check does (src/consolidator/identifiers.py):

- vat positives: two :Company nodes with the same canonical VAT;
- vat negatives: a VAT node and a name-search hit with a different valid VAT;
- lei negatives: a GLEIF node and a name-search hit with a different LEI, and
  pending :SAME_AS_CANDIDATE pairs whose LEIs differ.

Identifier conflicts never reach the model in production (find_conflict
vetoes them first), but the pairs are still the best available picture of
"two different companies with similar names" across all EU languages, and
that is what the thresholds have to hold against.

Profiles come from src/consolidator/ml/profile.load_profiles -- the serving
code itself -- so these rows are exactly what the rule will see.

usage: NEO4J_URI=bolt://127.0.0.1:17687 NEO4J_USER=... NEO4J_PASSWORD=... \\
       python -m ml.build_graph OUT.jsonl.gz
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
from neo4j.exceptions import Neo4jError

from src.consolidator.identifiers import canon_lei, canon_vat
from src.consolidator.ml.features import token_set
from src.consolidator.ml.profile import load_profiles

MAX_CONTRACTS = 200
SEARCH_LIMIT = 10
VAT_ANCHORS = 8000
LEI_ANCHORS = 6000
PENDING_LEI_PAIRS = 4000


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 < 3 else "train"


async def rows(session, query: str, **params) -> list[dict]:
    result = await session.run(query, **params)
    return [dict(r) async for r in result]


async def search(session, node: dict) -> list[dict]:
    # Lower case: Lucene reads upper-case AND / OR / NOT as operators.
    text = "".join(ch if ch.isalnum() else " " for ch in node["name"] or "").strip().lower()
    if not text:
        return []
    try:
        return await rows(session, """
            CALL db.index.fulltext.queryNodes('company_name_ft', $text) YIELD node
            WHERE node.gmr_id <> $id AND node.country = $country
            RETURN node.gmr_id AS id, node.name AS name, node.vat AS vat, node.lei AS lei
            LIMIT $limit""", text=text, id=node["id"], country=node["country"], limit=SEARCH_LIMIT)
    except Neo4jError as exc:  # one unparseable name must not end the build
        print(f"search failed for {node['id']}: {exc.code}", file=sys.stderr)
        return []


# One linear pass per label source; its locals are the stages.
async def collect_pairs(  # pylint: disable=too-many-locals
        session, rng: random.Random) -> list[tuple[str, str, int, str, str]]:
    """(id_a, id_b, label, basis, split key)."""
    pairs = []
    vat_nodes = await rows(session, """
        MATCH (c:Company) WHERE c.vat IS NOT NULL
        RETURN c.gmr_id AS id, c.name AS name, c.country AS country, c.vat AS vat""")
    groups = collections.defaultdict(list)
    for n in vat_nodes:
        if canon_vat(n["vat"]):
            groups[canon_vat(n["vat"])].append(n)
    for vat, members in groups.items():
        members.sort(key=lambda n: n["id"])
        for a, b in list(zip(members, members[1:]))[:3]:
            pairs.append((a["id"], b["id"], 1, "vat", vat))
    print(f"vat groups {sum(len(m) > 1 for m in groups.values())}, positives {len(pairs)}",
          file=sys.stderr, flush=True)

    anchors = [n for n in vat_nodes if canon_vat(n["vat"]) and n["name"]]
    rng.shuffle(anchors)
    for n in anchors[:VAT_ANCHORS]:
        for hit in await search(session, n):
            other = canon_vat(hit["vat"])
            similar = token_set(n["name"], hit["name"] or "") >= 80
            if other and other != canon_vat(n["vat"]) and similar:
                pairs.append((n["id"], hit["id"], 0, "vat", n["id"]))
    print(f"after vat negatives {len(pairs)}", file=sys.stderr, flush=True)

    prefix = f"{rng.randrange(256):02x}"
    gleif = await rows(session, """
        MATCH (c:Company) WHERE c.gmr_id STARTS WITH $prefix AND c.lei IS NOT NULL
        RETURN c.gmr_id AS id, c.name AS name, c.country AS country, c.lei AS lei
        LIMIT $n""", prefix=prefix, n=LEI_ANCHORS)
    for n in gleif:
        for hit in await search(session, n):
            other = canon_lei(hit["lei"])
            similar = token_set(n["name"], hit["name"] or "") >= 80
            if other and other != canon_lei(n["lei"]) and similar:
                pairs.append((n["id"], hit["id"], 0, "lei", n["id"]))
    print(f"after lei search negatives {len(pairs)}", file=sys.stderr, flush=True)

    pending = await rows(session, """
        MATCH (a:Company)-[r:SAME_AS_CANDIDATE]->(b:Company)
        WHERE r.status = 'pending' AND a.lei IS NOT NULL AND b.lei IS NOT NULL AND a.lei <> b.lei
        WITH a, b LIMIT 200000
        WITH a, b ORDER BY rand() LIMIT $n
        RETURN a.gmr_id AS a, b.gmr_id AS b""", n=PENDING_LEI_PAIRS)
    for p in pending:
        pairs.append((p["a"], p["b"], 0, "lei", p["a"]))
    print(f"after pending lei negatives {len(pairs)}", file=sys.stderr, flush=True)
    return pairs


async def main() -> None:  # pylint: disable=too-many-locals
    out = sys.argv[1]
    rng = random.Random(23)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    try:
        async with driver.session(default_access_mode=READ_ACCESS) as session:
            pairs = await collect_pairs(session, rng)
        uniq = {}
        for a, b, label, basis, key in pairs:
            uniq.setdefault(tuple(sorted((a, b))), (a, b, label, basis, key))
        ids = sorted({i for a, b, *_ in uniq.values() for i in (a, b)})
        profiles = {}
        for i in range(0, len(ids), 200):
            profiles.update(await load_profiles(driver, None, ids[i:i + 200],
                                                max_contracts=MAX_CONTRACTS))
    finally:
        await driver.close()
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for n, (a, b, label, basis, key) in enumerate(uniq.values()):
            if a not in profiles or b not in profiles:
                continue
            split = split_of(key)
            counts[(split, basis, label)] += 1
            fh.write(json.dumps({
                "id": f"graph:{n}", "source": "graph", "split": split, "label": label,
                "basis": basis, "a": {"ref": a, **profiles[a].to_json()},
                "b": {"ref": b, **profiles[b].to_json()},
            }, ensure_ascii=False) + "\n")
    print(f"pairs {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
