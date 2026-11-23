"""Same-name pairs for the same-name model, from a Neo4j graph (read-only) and BASE.

Every pair bears one name: the two names fold to the same string (the case
the company-match model abstains on). Sources:

- graph, labelled: two nodes with one name_clean in one country, both with a
  comparable identifier -- canonical VAT, LEI or register number. Same value
  -> same company; different -> different, unless the two are within two
  edits (a typo as often as not: no label) or a "VAT" fails its country's
  check digits (another number in the VAT field: ml/vat_check.py). A name
  that is an eForms placeholder ("ORG-0017") is no label either. LEI pairs (GLEIF homonyms, many
  parishes and foundations) are capped per page so they do not swamp the rest;
- graph, synthetic: a TED supplier's contracts split in two, name unchanged
  (training only);
- BASE (an existing ml/build_base_pt_same_name.py file): positives and
  negatives labelled by NIF, population read from the graph by name.

Population features come from src/consolidator/ml/population.py, the
serving read, with the pair's own nodes excluded. The graph is walked in
gmr_id prefix pages (an index range scan), so no single read is heavy.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... \\
       python -m ml.build_same_name OUT.jsonl.gz [BASE_SAME_NAME.jsonl.gz] [--pages N]
"""

import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import re
import sys

from neo4j import READ_ACCESS, AsyncGraphDatabase
from rapidfuzz.distance import Levenshtein

from ml.vat_check import real_vat
from src.consolidator.identifiers import canon_lei, canon_registration_number, canon_vat
from src.consolidator.ml.features import fold
from src.consolidator.ml.population import load_population
from src.consolidator.ml.profile import from_contracts, load_contract_rows, load_profiles

MAX_CONTRACTS = 200
# eForms organisation ids standing in for a name ("ORG-0017").
_PLACEHOLDER = re.compile(r"(?i)org-\d+")
LEI_PAIRS_PER_PAGE = 25
SYNTHETIC_PER_PAGE = 25
_PAGE = """
MATCH (c:Company)
WHERE c.gmr_id STARTS WITH $p AND c.name_clean IS NOT NULL
  AND (c.vat IS NOT NULL OR c.lei IS NOT NULL OR c.registered_as IS NOT NULL)
CALL (c) {
  MATCH (o:Company)
  USING INDEX o:Company(name_clean)
  WHERE o.name_clean = c.name_clean AND o.country = c.country AND o.gmr_id > c.gmr_id
    AND (o.vat IS NOT NULL OR o.lei IS NOT NULL OR o.registered_as IS NOT NULL)
  RETURN o LIMIT 5
}
RETURN c {.gmr_id, .name, .name_clean, .country, .vat, .lei, .registered_as} AS a,
       o {.gmr_id, .name, .name_clean, .country, .vat, .lei, .registered_as} AS b
"""
_SUPPLIERS = """
MATCH (c:Company)
WHERE c.gmr_id STARTS WITH $p AND c.lei IS NULL AND c.name_clean IS NOT NULL
  AND COUNT { (c)<-[:AWARDED_TO]-(:Contract) } >= 4
RETURN c.gmr_id AS id, c.name_clean AS clean, c.country AS country LIMIT $n
"""


def label(a: dict, b: dict) -> tuple[int, str] | None:
    """(same?, basis), or None when the identifiers cannot say.

    Two VATs or register numbers within two edits of each other on one name
    are as often one firm mistyped as two firms (Janssen-Cilag Polska
    PL5222665719 / PL5122665719), so such a pair is no label at all. LEIs are
    issued, not typed, and keep their verdict.
    """
    if _PLACEHOLDER.fullmatch(a.get("name") or ""):
        return None
    for basis, canon in (("vat", canon_vat), ("lei", canon_lei),
                         ("registered_as", canon_registration_number)):
        x, y = canon(a.get(basis)), canon(b.get(basis))
        if x and y:
            if basis == "vat" and not (real_vat(x) and real_vat(y)):
                return None  # another number in the VAT field (ml/vat_check.py)
            if x != y and basis != "lei" and Levenshtein.distance(x, y) <= 2:
                return None
            return int(x == y), basis
    return None


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 < 3 else "train"


async def walk(driver, pages: int, rng: random.Random):  # pylint: disable=too-many-locals
    prefixes = [f"{i:02x}" for i in range(256)]
    rng.shuffle(prefixes)
    labelled, synthetic = [], []
    async with driver.session(default_access_mode=READ_ACCESS) as session:
        for n, prefix in enumerate(prefixes[:pages]):
            result = await session.run(_PAGE, p=prefix)
            lei_pairs = 0
            async for r in result:
                a, b = dict(r["a"]), dict(r["b"])
                got = label(a, b)
                if got is None or fold(a["name"] or "") != fold(b["name"] or ""):
                    continue
                if got[1] == "lei":
                    lei_pairs += 1
                    if lei_pairs > LEI_PAIRS_PER_PAGE:
                        continue
                labelled.append((a, b, *got))
            result = await session.run(_SUPPLIERS, p=prefix, n=SYNTHETIC_PER_PAGE)
            synthetic += [dict(r) async for r in result]
            if n % 16 == 0:
                print(f"page {n}: labelled {len(labelled)}, synthetic {len(synthetic)}",
                      file=sys.stderr, flush=True)
    return labelled, synthetic


async def main() -> None:  # pylint: disable=too-many-locals,too-many-branches
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pages = int(sys.argv[sys.argv.index("--pages") + 1]) if "--pages" in sys.argv else 256
    if "--pages" in sys.argv:
        args.remove(str(pages))
    out, base_path = args[0], (args[1] if len(args) > 1 else None)
    rng = random.Random(43)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    rows_out = []
    try:
        labelled, synthetic = await walk(driver, pages, rng)
        ids = sorted({x["gmr_id"] for a, b, *_ in labelled for x in (a, b)})
        profiles, raw = {}, {}
        for i in range(0, len(ids), 200):
            profiles.update(await load_profiles(driver, None, ids[i:i + 200],
                                                max_contracts=MAX_CONTRACTS))
        syn_ids = [s["id"] for s in synthetic]
        for i in range(0, len(syn_ids), 200):
            raw.update(await load_contract_rows(driver, None, syn_ids[i:i + 200],
                                                max_contracts=2 * MAX_CONTRACTS))
        pop_rows = [{"key": f"l{i}", "clean": a["name_clean"], "name": a["name"],
                     "country": a["country"], "exclude": [a["gmr_id"], b["gmr_id"]]}
                    for i, (a, b, *_) in enumerate(labelled)]
        pop_rows += [{"key": f"s{i}", "clean": s["clean"], "name": None, "country": s["country"],
                      "exclude": [s["id"]]} for i, s in enumerate(synthetic)]
        base = []
        if base_path:
            with gzip.open(base_path, "rt", encoding="utf-8") as fh:
                base = [json.loads(line) for line in fh]
            pop_rows += [{"key": f"b{i}", "clean": None, "name": r["a"]["name"], "country": "PRT",
                          "exclude": []} for i, r in enumerate(base)]
        population = {}
        for i in range(0, len(pop_rows), 200):
            population.update(await load_population(driver, None, pop_rows[i:i + 200]))
    finally:
        await driver.close()

    for i, (a, b, y, basis) in enumerate(labelled):
        if a["gmr_id"] in profiles and b["gmr_id"] in profiles:
            rows_out.append({"source": "graph", "label": y, "basis": basis,
                             "population": population[f"l{i}"],
                             "a": {"ref": a["gmr_id"], **profiles[a["gmr_id"]].to_json()},
                             "b": {"ref": b["gmr_id"], **profiles[b["gmr_id"]].to_json()}})
    for i, s in enumerate(synthetic):
        name, country, contracts = raw.get(s["id"], ("", None, []))
        if len(contracts) >= 4 and name:
            rows_out.append({"source": "graph-split", "label": 1, "basis": "synthetic",
                             "population": population[f"s{i}"],
                             "a": {"ref": s["id"],
                                   **from_contracts(name, country, contracts[0::2]).to_json()},
                             "b": {"ref": s["id"],
                                   **from_contracts(name, country, contracts[1::2]).to_json()}})
    for i, r in enumerate(base):
        rows_out.append({"source": "base-pt", "label": r["label"], "basis": "nif",
                         "population": population[f"b{i}"], "a": r["a"], "b": r["b"]})
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for n, r in enumerate(rows_out):
            r["id"] = f"same-name:{n}"
            r["split"] = split_of(fold(r["a"]["name"]))
            counts[(r["source"], r["basis"], r["label"])] += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"pairs {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
