"""Labelling cases for the registrant model: a register entry and up to six candidates.

Input: pool.jsonl (``python -m src.consolidator.lobbying --dump``: one registrant a line
with its pool). The six are the registrant's shortlist (src/consolidator/lobbying/
features.py), the ones the run-time decision is taken among. Letters are shuffled.

Registrants with a candidate of their exact name (legal forms aside) are where the lane
will assert, and the minority: ``--exact`` of the sample is drawn from them, the rest
from the others, so both strata are known by their share of the population.

    python -m ml.lobbying_dossiers pool.jsonl OUT --sample 1200 --exact 0.5 --seed 1

Writes OUT/cases.jsonl ({"case", "tr_id", "stratum", "candidates": {"A": gmr_id, ...}}),
OUT/strata.json (population and sample of each stratum) and OUT/dossier-NN.txt
(100 cases each) for the labelling brief (ml/lobbying_labelling_brief.md).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.consolidator.lobbying.features import features, shortlist, to_record

SHOWN = 6
PER_FILE = 100


def case_id(record: dict) -> str:
    """A registrant's case id."""
    return f"lb-{record['tr_id']}"


def _place(city, code, country=None) -> str:
    text = " ".join(str(p) for p in (city, code) if p)
    return f"{text} ({country})" if country and text else text or "?"


def _candidate(letter: str, c: dict, reg_qids: set[str]) -> list[str]:
    facts = [c.get("country") or "country ?"]
    for key, label in (("lei", "LEI"), ("register", "register"), ("vat", "VAT"), ("cik", "CIK")):
        if c.get(key):
            facts.append(f"{label} {c[key]}")
    if not any(c.get(k) for k in ("lei", "register", "vat", "cik")):
        facts.append("no number (a name another source recorded)")
    if c.get("created"):
        facts.append(f"created {str(c['created'])[:10]}")
    if c.get("active") is False:
        facts.append("inactive")
    lines = [f"  [{letter}] {c.get('name')} — " + "; ".join(facts)]
    aliases = [a for a in (c.get("aliases") or []) if a and a != c.get("name")][:5]
    if aliases:
        lines.append("      also named: " + "; ".join(aliases))
    where = [f"seat {_place(c.get('city'), c.get('postcode'))}"]
    if c.get("hq_city") or c.get("hq_postcode"):
        where.append(f"head office {_place(c.get('hq_city'), c.get('hq_postcode'), c.get('hq_country'))}")
    if c.get("notice_cities"):
        where.append("in tender notices: " + ", ".join(sorted(set(c["notice_cities"]))[:5]))
    lines.append("      " + "; ".join(where))
    if c.get("websites"):
        lines.append("      websites (tender notices): " + ", ".join(sorted(set(c["websites"]))[:3]))
    qids = {w.split("|")[0] for w in c.get("wiki") or ()}
    if qids:
        same = "the registrant's item" if qids & reg_qids else "not the registrant's item"
        lines.append(f"      Wikidata: {', '.join(sorted(qids))} ({same})")
    lines.append(f"      {c.get('contracts', 0)} contracts won; {c.get('filings', 0)} filings; "
                 f"parent of {c.get('children', 0)}; subsidiary of {c.get('parents', 0)}; "
                 f"{c.get('twins', 0)} SAME_AS twins")
    return lines


def block(case: str, record: dict, letters: dict[str, dict]) -> str:
    """The dossier text of one case."""
    names = f'"{record["name"]}"'
    if record.get("name_latin"):
        names += f'   in Latin letters: "{record["name_latin"]}"'
    if record.get("acronym"):
        names += f'   acronym: "{record["acronym"]}"'
    reg_qids = {w.split("|")[0] for w in record.get("wiki") or ()}
    lines = [f"CASE {case}", f"REGISTRANT {names}",
             f"  category: {record.get('category')}; legal form as typed: {record.get('form')}; "
             f"registered {record.get('registered')}",
             f"  head office: {_place(record.get('city'), record.get('postcode'), record.get('country'))}"
             f"; website: {record.get('website') or '?'}"]
    if reg_qids:
        lines.append("  Wikidata: " + ", ".join(
            f"{w.split('|')[0]} (by {'its register id' if 'P2657' in w else 'its name'})"
            for w in record["wiki"]))
    for letter, c in letters.items():
        lines += _candidate(letter, c, reg_qids)
    if not letters:
        lines.append("  (no candidate)")
    return "\n".join(lines)


def stratum(record: dict) -> str:
    """'exact' when a candidate bears the registrant's name, legal forms aside."""
    x = features(to_record(record))
    return "exact" if any(v[0] == 1.0 for v in x.values()) else "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pool")
    parser.add_argument("out")
    parser.add_argument("--sample", type=int, default=1200)
    parser.add_argument("--exact", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.pool, encoding="utf-8")]
    rng = random.Random(args.seed)
    strata: dict[str, list[dict]] = {"exact": [], "other": []}
    for record in records:
        if record["cands"]:
            strata[stratum(record)].append(record)
    want = {"exact": round(args.sample * args.exact)}
    want["other"] = args.sample - want["exact"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, blocks = [], []
    for name, members in strata.items():
        rng.shuffle(members)
        for record in members[:want[name]]:
            picked = [(c.gmr_id, record["cands"][c.gmr_id])
                      for c in shortlist(to_record(record), SHOWN)]
            rng.shuffle(picked)
            case = case_id(record)
            cases.append({"case": case, "tr_id": record["tr_id"], "stratum": name,
                          "candidates": {chr(65 + i): g for i, (g, _) in enumerate(picked)}})
            blocks.append(block(case, record, {chr(65 + i): c for i, (_, c) in enumerate(picked)}))
    order = list(range(len(cases)))
    rng.shuffle(order)
    cases = [cases[i] for i in order]
    blocks = [blocks[i] for i in order]
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c) + "\n" for c in cases)
    (out / "strata.json").write_text(json.dumps(
        {"population": {k: len(v) for k, v in strata.items()},
         "without_pool": sum(not r["cands"] for r in records), "sample": want}, indent=1))
    for i in range(0, len(blocks), PER_FILE):
        (out / f"dossier-{i // PER_FILE:02d}.txt").write_text(
            "\n\n".join(blocks[i:i + PER_FILE]) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases in {(len(blocks) + PER_FILE - 1) // PER_FILE} dossiers; "
          f"strata {({k: len(v) for k, v in strata.items()})}")


if __name__ == "__main__":
    main()
