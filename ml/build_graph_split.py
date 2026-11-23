"""Synthetic same-company pairs from the graph: one supplier's contracts split in two.

Real multilingual positives are scarce (shared holds 476 VAT groups), and
BASE is Portuguese only. This takes TED suppliers with at least four
contracts in every country the graph covers, splits each one's contracts
into two interleaved halves, and gives one half a varied spelling of the
name -- the way one firm turns into two supplier nodes across notices:

- legal form expanded or abbreviated (eval/perturb.py's table, the drift
  seen in the real VAT-variant pairs), or dropped;
- accents stripped, "&" spelled out;
- an address glued on ("Weber Ingenieure, Richard-Wagner-Str. 42");
- a one-letter typo in a word of four or more letters ("EUROIMMNUN");
- quotes added around the name.

Training data only. Recall is reported on real pairs (BASE NIF, graph VAT)
and thresholds come from real negatives, so these rows cannot make a
threshold look safer than it is.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... \\
       python -m ml.build_graph_split OUT.jsonl.gz
"""

import asyncio
import gzip
import hashlib
import json
import os
import random
import re
import sys

from neo4j import READ_ACCESS, AsyncGraphDatabase

from src.consolidator.eval.perturb import perturbations
from src.consolidator.ml.features import same_name, token_set
from src.consolidator.ml.profile import from_contracts, load_contract_rows

MAX_CONTRACTS = 200
TARGET = 6000
_TRAILING_FORM = re.compile(
    r"(?i)[,\s]+(gmbh|ag|s\.?a\.?|s\.?l\.?u?|s\.?r\.?l\.?|sp\. z o\.o\.|ltd\.?|limited|kft\.?|"
    r"zrt\.?|s\.?r\.?o\.?|oy|ab|bv|b\.v\.|nv|lda\.?|sarl|sas)$")
_STREETS = ["Hauptstraße 12", "ul. Polna 7", "Via Roma 21", "Rue de la Gare 3", "Calle Mayor 15",
            "Kungsgatan 4", "Brīvības iela 9", "Vilniaus g. 8", "Rua Direita 30", "Nám. Míru 2"]


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 < 3 else "train"


def variants(name: str, rng: random.Random) -> list[str]:
    out = [p.name for p in perturbations(name)]
    words = name.split()
    long_words = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    if long_words:
        i = rng.choice(long_words)
        w = words[i]
        j = rng.randrange(1, len(w) - 1)
        typo = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
        out.append(" ".join(words[:i] + [typo] + words[i + 1:]))
    out.append(f"{name}, {rng.choice(_STREETS)}")
    out.append(f'"{name}"')
    stripped = _TRAILING_FORM.sub("", name)
    if stripped != name:
        out.append(stripped)
    rng.shuffle(out)
    return out


async def main() -> None:  # pylint: disable=too-many-locals
    out_path = sys.argv[1]
    rng = random.Random(29)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    ids: list[str] = []
    try:
        prefixes = [f"{i:02x}" for i in range(256)]
        rng.shuffle(prefixes)
        async with driver.session(default_access_mode=READ_ACCESS) as session:
            for prefix in prefixes:
                if len(ids) >= TARGET:
                    break
                result = await session.run("""
                    MATCH (c:Company) WHERE c.gmr_id STARTS WITH $p AND c.lei IS NULL
                      AND COUNT { (c)<-[:AWARDED_TO]-(:Contract) } >= 4
                    RETURN c.gmr_id AS id LIMIT 600""", p=prefix)
                ids += [r["id"] async for r in result]
        loaded = {}
        for i in range(0, len(ids), 200):
            loaded.update(await load_contract_rows(driver, None, ids[i:i + 200],
                                                   max_contracts=MAX_CONTRACTS))
    finally:
        await driver.close()
    written = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for gid, (name, country, rows) in loaded.items():
            if len(rows) < 4 or not name:
                continue
            varied = next((v for v in variants(name, rng)
                           if not same_name(name, v) and token_set(name, v) >= 80), None)
            if varied is None:
                continue
            a = from_contracts(name, country, rows[0::2])
            b = from_contracts(varied, country, rows[1::2])
            fh.write(json.dumps({
                "id": f"graph-split:{written}", "source": "graph-split", "split": split_of(gid),
                "label": 1, "basis": "synthetic", "a": {"ref": gid, **a.to_json()},
                "b": {"ref": gid, **b.to_json()},
            }, ensure_ascii=False) + "\n")
            written += 1
    print(f"nodes {len(loaded)}, synthetic positives {written}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
