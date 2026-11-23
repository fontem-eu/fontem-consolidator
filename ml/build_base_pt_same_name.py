"""Same-name pairs from BASE: can context tell apart companies whose names are identical?

The consolidator's pending pile is dominated by identical names (40,662
TED-to-TED and 17,174 TED-to-GLEIF pairs in fontem-shared, 2026-11-23), and
v1 abstains on them. Here every pair has one folded name on both sides:

- a mention is one company's contracts under one folded name, split in two
  interleaved halves -- the way one firm becomes two supplier nodes;
- positive: the two halves of one NIF;
- negative: a half of NIF x and a half of NIF y, same folded name, x != y
  (at most 10 per name, so big homonym groups do not dominate).

Positives come from every name two or more NIFs share, plus a 5% sample of
companies whose name is unique -- the usual case of an identical name that
really is one firm. Each row records `name_entities`: how many distinct
NIFs bear that folded name across the years read.

Split by name (sha1 % 10 < 3 -> test). Legal persons only.

usage: python -m ml.build_base_pt_same_name OUT.jsonl.gz contratosYYYY.zip [...]
"""

import collections
import gzip
import hashlib
import json
import random
import sys
import zipfile
from decimal import Decimal

import ijson

from ml.build_base_pt import nif_ok
from src.consolidator.ml.features import fold
from src.consolidator.ml.profile import from_contracts

MAX_CONTRACTS = 200
NEGATIVES_PER_NAME = 10


def records(zips: list[str]):
    for path in zips:
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            yield from ijson.items(fh, "item")


def suppliers(rec: dict):
    for party in rec.get("adjudicatarios") or []:
        nif = str(party.get("nifEntContrato") or "").strip()
        name = (party.get("descEntContrato") or "").strip()
        if name and nif_ok(nif):
            yield nif, name


def contract_row(rec: dict) -> tuple[str | None, dict]:
    buyers = [(str(p.get("nifEntContrato") or "").strip(), p.get("NUTsCod"))
              for p in rec.get("adjudicante") or []]
    buyer, nuts = buyers[0] if buyers else (None, None)
    cpvs = [str(c.get("cpvID") or "")[:8] for c in rec.get("CPV") or []]
    date = str(rec.get("dataCelebracaoContrato") or rec.get("dataPublicacao") or "")
    price = rec.get("precoContratual")
    return buyer or None, {
        "buyer": buyer or None, "nuts": nuts or None, "cpv": cpvs[0] if cpvs and cpvs[0] else None,
        "year": date[:4] or None, "_date": date,
        "value": float(price) if isinstance(price, (int, float, Decimal)) else None}


def sampled(nif: str) -> bool:
    return int(hashlib.sha1(("u" + nif).encode()).hexdigest(), 16) % 20 == 0


def main() -> None:  # pylint: disable=too-many-locals
    out, zips = sys.argv[1], sys.argv[2:]
    rng = random.Random(31)
    nifs_by_name = collections.defaultdict(set)
    for rec in records(zips):
        for nif, name in suppliers(rec):
            nifs_by_name[fold(name)].add(nif)
    homonym = {n for n, s in nifs_by_name.items() if len(s) > 1 and n}
    print(f"names {len(nifs_by_name)}, shared by 2+ NIFs {len(homonym)}",
          file=sys.stderr, flush=True)

    mentions = collections.defaultdict(lambda: {"raw": collections.Counter(), "rows": []})
    buyer_contracts = collections.Counter()
    for rec in records(zips):
        buyer, row = contract_row(rec)
        if buyer:
            buyer_contracts[buyer] += 1
        for nif, name in suppliers(rec):
            folded = fold(name)
            if folded in homonym or sampled(nif):
                m = mentions[(nif, folded)]
                m["raw"][name] += 1
                m["rows"].append(row)

    halves = {}
    for key, m in mentions.items():
        rows = sorted(m["rows"], key=lambda r: r["_date"], reverse=True)
        if len(rows) < 2:
            continue
        rows = [{**r, "buyer_contracts": buyer_contracts.get(r["buyer"]) if r["buyer"] else None}
                for r in rows[:2 * MAX_CONTRACTS]]
        name = m["raw"].most_common(1)[0][0]
        halves[key] = (from_contracts(name, "PRT", rows[0::2]),
                       from_contracts(name, "PRT", rows[1::2]))

    pairs = [(key, key, 1) for key in halves]
    by_name = collections.defaultdict(list)
    for nif, folded in halves:
        by_name[folded].append(nif)
    for folded, nifs in by_name.items():
        cross = [(x, y) for x in nifs for y in nifs if x != y]
        rng.shuffle(cross)
        pairs += [((x, folded), (y, folded), 0) for x, y in cross[:NEGATIVES_PER_NAME]]
    rng.shuffle(pairs)
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for i, (ka, kb, label) in enumerate(pairs):
            bucket = int(hashlib.sha1(ka[1].encode()).hexdigest(), 16) % 10
            split = "test" if bucket < 3 else "train"
            counts[(split, label, ka[1] in homonym)] += 1
            fh.write(json.dumps({
                "id": f"base-pt-same-name:{i}", "source": "base-pt-same-name", "split": split,
                "label": label, "basis": "nif", "name_entities": len(nifs_by_name[ka[1]]),
                "a": {"ref": ka[0], **halves[ka][0].to_json()},
                "b": {"ref": kb[0], **halves[kb][1].to_json()},
            }, ensure_ascii=False) + "\n")
    print("pairs (split, label, homonym name):", dict(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
