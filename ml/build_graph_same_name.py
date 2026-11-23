"""Same-name pairs from a Neo4j graph (identical name_clean, same country). Read-only.

- vat: two nodes with one name, both with a valid VAT: same VAT -> positive,
  different -> negative;
- lei: pending SAME_AS_CANDIDATE pairs with one name and different LEIs
  (GLEIF homonyms: "Katholische Kirchengemeinde Heilig Geist" x 40) -> negative;
- synthetic: a TED supplier's contracts split in two, name unchanged ->
  positive (training only).

Each row records `name_entities`: how many :Company nodes in that country
carry that name_clean -- the distinctiveness signal the exact-name rule's
docstring says it lacks.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... \\
       python -m ml.build_graph_same_name OUT.jsonl.gz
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

from src.consolidator.identifiers import canon_vat
from src.consolidator.ml.profile import from_contracts, load_contract_rows, load_profiles

MAX_CONTRACTS = 200
LEI_PAIRS = 4000
SYNTHETIC = 4000


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 < 3 else "train"


async def rows(session, query: str, **params) -> list[dict]:
    result = await session.run(query, **params)
    return [dict(r) async for r in result]


async def collect(session, rng: random.Random):  # pylint: disable=too-many-locals
    vat_pairs = await rows(session, """
        MATCH (c:Company) WHERE c.vat IS NOT NULL AND c.name_clean IS NOT NULL
        MATCH (o:Company {name_clean: c.name_clean})
        WHERE o.country = c.country AND o.gmr_id > c.gmr_id AND o.vat IS NOT NULL
        RETURN c.gmr_id AS a, o.gmr_id AS b, c.vat AS va, o.vat AS vb, c.name_clean AS name""")
    labelled = []
    for p in vat_pairs:
        va, vb = canon_vat(p["va"]), canon_vat(p["vb"])
        if va and vb:
            labelled.append((p["a"], p["b"], int(va == vb), "vat", p["name"]))
    labels = collections.Counter(x[2] for x in labelled)
    print(f"vat same-name pairs {labels}", file=sys.stderr, flush=True)
    lei = await rows(session, """
        MATCH (a:Company)-[r:SAME_AS_CANDIDATE]->(b:Company)
        WHERE r.status = 'pending' AND a.name_clean = b.name_clean
          AND a.lei IS NOT NULL AND b.lei IS NOT NULL AND a.lei <> b.lei
        WITH a, b LIMIT 200000
        WITH a, b ORDER BY rand() LIMIT $n
        RETURN a.gmr_id AS a, b.gmr_id AS b, a.name_clean AS name""", n=LEI_PAIRS)
    labelled += [(p["a"], p["b"], 0, "lei", p["name"]) for p in lei]
    prefixes = [f"{i:02x}" for i in range(256)]
    rng.shuffle(prefixes)
    synth = []
    for prefix in prefixes:
        if len(synth) >= SYNTHETIC:
            break
        synth += [r["id"] for r in await rows(session, """
            MATCH (c:Company) WHERE c.gmr_id STARTS WITH $p AND c.lei IS NULL
              AND COUNT { (c)<-[:AWARDED_TO]-(:Contract) } >= 4
            RETURN c.gmr_id AS id LIMIT 600""", p=prefix)]
    return labelled, synth[:SYNTHETIC]


async def name_counts(session, ids: list[str]) -> dict[str, int]:
    out = {}
    for i in range(0, len(ids), 500):
        for r in await rows(session, """
                UNWIND $ids AS id MATCH (c:Company {gmr_id: id})
                RETURN id, COUNT { (o:Company {name_clean: c.name_clean})
                                   WHERE o.country = c.country } AS n""",
                            ids=ids[i:i + 500]):
            out[r["id"]] = r["n"]
    return out


async def main() -> None:  # pylint: disable=too-many-locals
    out = sys.argv[1]
    rng = random.Random(37)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    try:
        async with driver.session(default_access_mode=READ_ACCESS) as session:
            labelled, synth = await collect(session, rng)
            ids = sorted({i for a, b, *_ in labelled for i in (a, b)} | set(synth))
            counts = await name_counts(session, ids)
        profiles, raw = {}, {}
        for i in range(0, len(ids), 200):
            chunk = ids[i:i + 200]
            profiles.update(await load_profiles(driver, None, chunk, max_contracts=MAX_CONTRACTS))
        for i in range(0, len(synth), 200):
            raw.update(await load_contract_rows(driver, None, synth[i:i + 200],
                                                max_contracts=2 * MAX_CONTRACTS))
    finally:
        await driver.close()
    tally = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        n = 0
        for a, b, label, basis, name in labelled:
            if a in profiles and b in profiles:
                split = split_of(name)
                tally[(split, basis, label)] += 1
                fh.write(json.dumps({
                    "id": f"graph-same-name:{n}", "source": "graph-same-name", "split": split,
                    "label": label, "basis": basis, "name_entities": counts.get(a, 1),
                    "a": {"ref": a, **profiles[a].to_json()},
                    "b": {"ref": b, **profiles[b].to_json()},
                }, ensure_ascii=False) + "\n")
                n += 1
        for gid in synth:
            name, country, contract_rows = raw.get(gid, ("", None, []))
            if len(contract_rows) < 4 or not name:
                continue
            split = split_of(gid)
            tally[(split, "synthetic", 1)] += 1
            fh.write(json.dumps({
                "id": f"graph-same-name:{n}", "source": "graph-same-name", "split": split,
                "label": 1, "basis": "synthetic", "name_entities": counts.get(gid, 1),
                "a": {"ref": gid, **from_contracts(name, country, contract_rows[0::2]).to_json()},
                "b": {"ref": gid, **from_contracts(name, country, contract_rows[1::2]).to_json()},
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"pairs {dict(tally)}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
