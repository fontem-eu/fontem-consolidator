"""Labelling cases for the holder model: a holder record and up to six candidates.

Input: pool.jsonl (one record a line: issuer, names, groups, stakes, cands), made by
fontem-api's pool step (or /config/decp-work/holders/pool.py before it). The six are
the record's shortlist (src/consolidator/holders/features.py: the names' likeness, legal
forms aside, an acronym, a bonus for a tie to the issuer), the ones the run-time decision
is taken among. Round 1 (2026-12-25) used an earlier copy of that order, whose near-ties and
legal forms differ a little: its six are the shortlist's for 266 of its 400 cases. A labelled
pair trains as shown either way. Letters are shuffled.

    python -m ml.holder_dossiers pool.jsonl OUT --sample 400 --seed 1 [--skip done.jsonl]

Writes OUT/cases.jsonl ({"case", "issuer", "key", "candidates": {"A": gmr_id, ...}}) and
OUT/dossier-NN.txt (60 cases each) for the labelling brief (ml/holder_labelling_brief.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from src.consolidator.holders.features import shortlist
from src.consolidator.holders.graph import to_record

SHOWN = 6
PER_FILE = 60
def case_id(record: dict) -> str:
    """A record's case id: its issuer and key."""
    return "ho-" + hashlib.sha1(f"{record['issuer']}|{record['key']}".encode()).hexdigest()[:10]


def _tie(c: dict) -> str:
    rels = [r for r in c.get("rels") or [] if r != "twin"]
    words = {"owns": "owns the issuer", "director": "director of the issuer", "parent": "parent of the issuer"}
    if c.get("hop") == 1:
        said = ", ".join(words[r] for r in rels if r in words) or "tied to the issuer"
        return said + (" (twin of one)" if "twin" in (c.get("rels") or []) else "")
    if c.get("hop") == 2:
        return "2 hops from the issuer (" + ", ".join(sorted(set(rels))) + ")"
    return "none (found by its name)"


def _pct(v) -> str:
    return "?" if v is None else f"{v:g}%"


def block(case: str, record: dict, letters: dict[str, dict]) -> str:
    """The dossier text of one case."""
    lines = [f"CASE {case}", f"ISSUER  {record.get('issuer_name')}"]
    names = record["names"]
    also = "; ".join(f'"{n}"' for n in names[:-1])
    lines.append(f'HOLDER  "{names[-1]}"' + (f"   also printed: {also}" if also else ""))
    if record.get("groups"):
        lines.append("        in the table's group: " + "; ".join(f'"{g}"' for g in record["groups"]))
    stakes = "; ".join(f"{s['as_of']}{' (year)' if s.get('year_only') else ''} {_pct(s.get('pct_capital'))} capital"
                       + (f", {_pct(s['pct_votes'])} votes" if s.get("pct_votes") is not None else "")
                       for s in record["stakes"][-6:])
    lines.append(f"        stakes: {stakes}")
    for letter, c in letters.items():
        kind = "Fund" if "InvestmentFund" in (c.get("labels") or []) else "Company"
        facts = [f"{kind}, {c.get('country') or 'country ?'}"]
        if c.get("lei"):
            facts.append(f"LEI {c['lei']}")
        if c.get("reg"):
            facts.append(f"register {c['reg']}")
        if c.get("created"):
            facts.append(f"created {str(c['created'])[:10]}")
        if c.get("active") is False:
            facts.append("inactive")
        lines.append(f"  [{letter}] {c.get('name')} — " + "; ".join(facts))
        aliases = [a for a in (c.get("aliases") or []) if a and a != c.get("name")][:5]
        if aliases:
            lines.append("      also named: " + "; ".join(aliases))
        lines.append(f"      tie: {_tie(c)}")
        lines.append(f"      owns {c.get('owns_out', 0)} companies in the graph; owned by {c.get('owns_in', 0)}; "
                     f"{c.get('twins', 0)} SAME_AS twins")
    return "\n".join(lines)


def shown(record: dict) -> list[tuple[str, dict]]:
    """The candidates a case shows: the record's shortlist (holders.features.shortlist),
    the ones the run-time decision is taken among."""
    return [(c.gmr_id, record["cands"][c.gmr_id]) for c in shortlist(to_record(record), SHOWN)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pool")
    parser.add_argument("out")
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--skip", default=None, help="cases.jsonl of earlier rounds")
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.pool, encoding="utf-8")]
    done = set()
    if args.skip:
        done = {json.loads(line)["case"] for line in open(args.skip, encoding="utf-8")}
    rng = random.Random(args.seed)
    todo = [r for r in records if case_id(r) not in done and r["cands"]]
    rng.shuffle(todo)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, blocks = [], []
    for record in todo[:args.sample]:
        picked = shown(record)
        rng.shuffle(picked)
        letters = {chr(65 + i): c for i, (_, c) in enumerate(picked)}
        case = case_id(record)
        cases.append({"case": case, "issuer": record["issuer"], "key": record["key"],
                      "candidates": {chr(65 + i): gid for i, (gid, _) in enumerate(picked)}})
        blocks.append(block(case, record, letters))
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c) + "\n" for c in cases)
    for i in range(0, len(blocks), PER_FILE):
        (out / f"dossier-{i // PER_FILE:02d}.txt").write_text("\n\n".join(blocks[i:i + PER_FILE]) + "\n",
                                                              encoding="utf-8")
    print(f"{len(cases)} cases in {(len(blocks) + PER_FILE - 1) // PER_FILE} dossiers; "
          f"{len(todo) - len(cases)} records left")


if __name__ == "__main__":
    main()
