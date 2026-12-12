"""Every candidate (TED procedure, BASE procedure) pair with its features, one buyer at a time.

usage: python -m ml.build_cover_pairs <base_payloads.jsonl.gz> <ted.jsonl> <workdir>
           [--register decp-fr] [--buyers buyers.json] [--part 0/3]

Inputs: ``ml/build_cover_base.py`` (BASE, as the loader emits it; DECP:
``ml/build_cover_decp.py``) and
``ml/dump_cover_ted.py`` (TED, as the run time reads it). Writes
``<workdir>/pairs.jsonl.gz`` — what ``cover.features.candidates`` yields for
every buyer — and keeps the BASE rows sorted by buyer
(``base_by_buyer.tsv.gz``) for the dossiers. Memory stays at one buyer:
the 2.3M BASE rows are sorted on disk first.

TED buyers without a NIF (about 10%) are given one here by name when a
BASE buyer's name agrees token for token (typos allowed, places not:
"Sertã" is not "Serpa"). The run time does not do this — it reads the
NIF, or a legacy SAME_AS to an authority carrying one — so those TED
procedures train the model but are matched in production only once the
authority rules join their buyer. France needs no such guess: ``--buyers``
maps the TED authorities without a SIREN to the one their contracts show
(fontem-api ``decp_fr_buyers``, the links production asserts).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import subprocess
import sys
import time

from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from src.consolidator.cover.features import candidates
from src.consolidator.cover.procedures import BaseContract, BaseProcedure, TedProcedure
from src.consolidator.cover.registers import BASE_PT, REGISTERS, Register
from src.consolidator.ml.text import fold

_STOP = {"de", "da", "do", "dos", "das", "e", "a", "o", "sa", "s", "lda", "l", "ip", "i", "p",
         "epe", "crl", "em", "eem", "unipessoal"}


def same_buyer(a: str, b: str) -> bool:
    """Folded names whose significant tokens all have a near-identical
    counterpart; one extra short token (an acronym) allowed."""
    ta = [t for t in a.split() if t not in _STOP]
    tb = [t for t in b.split() if t not in _STOP]

    def unmatched(x, y):
        return [t for t in x if not any(JaroWinkler.similarity(t, u) >= 0.93 for u in y)]

    extra = unmatched(ta, tb) + unmatched(tb, ta)
    return not extra or (len(extra) == 1 and len(extra[0]) <= 6 and len(ta) >= 2 and len(tb) >= 2)


def buyer_names(base_path: str) -> dict[str, str]:
    """Folded BASE buyer name -> its most frequent NIF."""
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with gzip.open(base_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("buyer_nif"):
                counts[fold(r.get("buyer") or "")][r["buyer_nif"]] += 1
    return {name: c.most_common(1)[0][0] for name, c in counts.items() if name}


def ted_by_buyer(ted_path: str, by_name: dict[str, str], register: Register = BASE_PT,
                 identified: dict[str, str] | None = None) -> tuple[dict, collections.Counter]:
    """The TED procedures of each buyer number, and how each was found.
    ``identified`` maps a TED authority to its number (--buyers)."""
    identified = identified or {}
    teds: dict[str, list[TedProcedure]] = collections.defaultdict(list)
    how: collections.Counter = collections.Counter()
    choices = list(by_name)
    with open(ted_path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            t = TedProcedure.of(row, register.number)
            nif = identified.get(str(row.get("buyer_id"))) or register.number(row.get("buyer_nif"))
            if nif:
                how["identified" if row.get("buyer_id") in identified else "direct"] += 1
            elif t.buyer_nifs:
                nif = sorted(t.buyer_nifs)[0]
                how["same_as"] += 1
            elif not by_name:
                how["unresolved"] += 1
                continue
            else:
                name = fold(t.buyer_name)
                best = None
                if name and name not in by_name:
                    best = process.extractOne(name, choices, scorer=fuzz.token_sort_ratio,
                                              score_cutoff=88)
                if name in by_name:
                    nif = by_name[name]
                    how["name exact"] += 1
                elif best and same_buyer(name, best[0]):
                    nif = by_name[best[0]]
                    how["name close"] += 1
                else:
                    how["unresolved"] += 1
                    continue
            if all(o.key != t.key for o in teds[nif]):  # one procedure under two authority nodes
                teds[nif].append(t)
    return teds, how


def sort_by_buyer(base_path: str, nifs, work: str) -> str:
    path = f"{work}/base_by_buyer.tsv.gz"
    if os.path.exists(path):
        return path
    with subprocess.Popen(["sh", "-c", f"LC_ALL=C sort -t '\t' -k1,1 -S 400M -T {work} "
                           f"| gzip -1 > {path}"], stdin=subprocess.PIPE, text=True) as sort:
        with gzip.open(base_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                nif = json.loads(line).get("buyer_nif")
                if nif in nifs:
                    sort.stdin.write(nif + "\t" + line)
        sort.stdin.close()
    return path


def by_buyer(sorted_path: str):
    current, rows = None, []
    with gzip.open(sorted_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            nif, js = line.split("\t", 1)
            if nif != current and rows:
                yield current, rows
                rows = []
            current = nif
            rows.append(json.loads(js))
    if rows:
        yield current, rows


def procedures(nif: str, rows: list[dict]) -> list[BaseProcedure]:
    procs: dict[str, BaseProcedure] = {}
    for r in rows:
        pid = r.get("source_procedure_id") or r["contract_key"]
        procs.setdefault(pid, BaseProcedure(pid, nif)).contracts.append(BaseContract.of(r))
    return list(procs.values())


def main() -> None:  # pylint: disable=too-many-locals
    """Read both sides, write the pairs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("base")
    parser.add_argument("ted")
    parser.add_argument("work")
    parser.add_argument("--register", choices=sorted(REGISTERS), default=BASE_PT.source)
    parser.add_argument("--buyers", help="JSON: TED authority_id -> buyer number")
    parser.add_argument("--part", default="0/1", help="i/n: every n-th buyer from the i-th, "
                        "into pairs-<i>.jsonl.gz (cat them into pairs.jsonl.gz)")
    opts = parser.parse_args()
    part, parts = (int(v) for v in opts.part.split("/"))
    register, work = REGISTERS[opts.register], opts.work
    identified = {}
    if opts.buyers:
        with open(opts.buyers, encoding="utf-8") as fh:
            identified = json.load(fh)
    os.makedirs(work, exist_ok=True)
    started = time.monotonic()
    by_name = buyer_names(opts.base) if register is BASE_PT else {}
    teds, how = ted_by_buyer(opts.ted, by_name, register, identified)
    print("TED buyers", dict(how), file=sys.stderr, flush=True)
    stats: collections.Counter = collections.Counter()
    name = f"pairs-{part}" if parts > 1 else "pairs"
    with gzip.open(f"{work}/{name}.jsonl.gz", "wt") as out:
        for i, (nif, rows) in enumerate(by_buyer(sort_by_buyer(opts.base, set(teds), work))):
            if i % parts != part:
                continue
            procs = procedures(nif, rows)
            pairs = candidates(teds[nif], procs)
            for p in pairs:
                out.write(json.dumps({"ted": p.ted.key, "proc": p.base.proc_id, "buyer": nif,
                                      "hint": round(p.hint, 4),
                                      "x": [None if v != v else round(v, 5) for v in p.vector(register.features)]})
                          + "\n")
            stats.update(buyers=1, pairs=len(pairs), base_procedures=len(procs))
            if stats["buyers"] % 200 == 0:
                print(dict(stats), f"{time.monotonic() - started:.0f}s", file=sys.stderr, flush=True)
    print("features", len(register.features), dict(stats), file=sys.stderr)


if __name__ == "__main__":
    main()
