"""Lines for the served pair encoder, from new pairs labelled by hand. Read-only.

The encoder's first lines came from the out-of-fold scores of five fold
models, whose scores reach 8.13. The served model is the final one, trained
on every label; it tops out at 7.82 and never reached the automatic line
(2026-12-22). Its lines must come from its own scores on pairs it never saw.

draw: anchors from random gmr_id prefix pages (every country, as the sweeper
      rotates), candidates exactly as ml_company_match finds them (the rule
      itself runs, encoder asked), every in-domain pair scored by both models.
      Writes OUT/pool.jsonl (every pair, scores and vetoes), OUT/sample.jsonl
      (drawn by encoder score band) and OUT/dossiers/NN.txt: blind, shuffled,
      no score. Pairs any earlier label set holds are skipped.
lines: reads OUT/labels.txt ("enc-xxxxxxxxxx same|different|unsure [note]")
      and weights each band back to the pool: precision above a line, and the
      share of all non-matches that pass it.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... ENCODER_URL=... \\
       python -m ml.build_encoder_lines draw OUT [--anchors 10000] [--exclude a.jsonl.gz,...]
       python -m ml.build_encoder_lines lines OUT
"""
# A dataset builder: long dossier f-strings, linear stages.
# pylint: disable=line-too-long,too-many-locals

import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from neo4j import READ_ACCESS

from ml.build_label_set import dossier_side, names_of, rows
from src.config import settings
from src.consolidator.neo4j.client import get_driver
from src.consolidator.rules.base import Entity
from src.consolidator.rules.company import ml_match

#: Encoder score bands (logits) and how many pairs to read from each. The top
#: of the final model's scale (7.5-7.82) is where both lines will fall.
BANDS = {"7.78:99": 50, "7.74:7.78": 50, "7.70:7.74": 50, "7.65:7.70": 45, "7.60:7.65": 40,
         "7.50:7.60": 40, "7.35:7.50": 35, "7.00:7.35": 25, "5.00:7.00": 15, "-99:5.00": 10}
#: Pairs a record may join in the sample: a common name must not fill a band.
MAX_PER_RECORD = 3
_ANCHORS = """
MATCH (c:Company) WHERE c.gmr_id STARTS WITH $p AND c.name IS NOT NULL AND c.country IS NOT NULL
RETURN c.gmr_id AS id, c.name AS name, c.country AS country LIMIT 3
"""


def band_of(score: float) -> str:
    for band in BANDS:
        lo, hi = map(float, band.split(":"))
        if lo <= score < hi:
            return band
    raise ValueError(score)


def trained_on(paths: list[str]) -> dict[str, set[str]]:
    """ref -> refs it was paired with in any earlier label set."""
    seen = collections.defaultdict(set)
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                a, b = (r.get("a") or {}).get("ref"), (r.get("b") or {}).get("ref")
                if a and b:
                    seen[a].add(b)
                    seen[b].add(a)
    return seen


def was_labelled(seen: dict[str, set[str]], mine, theirs) -> bool:
    return any(seen.get(x, set()) & set(theirs.member_ids) for x in mine.member_ids)


async def entity_pairs(rule, anchor: dict, captured: dict) -> list[dict]:
    """The rule's own candidates for one anchor and its decision on each."""
    entity = Entity("Company", anchor["id"], {"gmr_id": anchor["id"], "name": anchor["name"],
                                              "country": anchor["country"]})
    out = []
    for candidate in await rule.find_candidates(entity):
        enc = candidate.context.get("encoder")
        if not enc:
            continue
        mine, theirs = captured[(entity.id, candidate.entity.id)]
        decision = await rule.resolve(entity, candidate)
        d = decision.details
        out.append({"a": entity.id, "b": candidate.entity.id, "country": anchor["country"],
                    "encoder": round(enc["score"], 4), "regime": enc["regime"],
                    "trees": round(d["ml_probability"], 5), "tree_regime": d["ml_regime"],
                    "tree_action": decision.action, "skipped": d.get("skipped"),
                    "held": d.get("held_for_review"), "_profiles": (mine, theirs)})
    return out


def capture_profiles(captured: dict):
    """Wrap ml_match.ask_encoder so the profiles it reads are kept for the dossiers."""
    original = ml_match.ask_encoder

    async def ask(mine, theirs_by_id, candidates):
        await original(mine, theirs_by_id, candidates)
        for c in candidates:
            for gid in mine.member_ids:
                captured[(gid, c.entity.id)] = (mine, theirs_by_id[c.entity.id])
    ml_match.ask_encoder = ask


async def draw(out: Path, n_anchors: int, exclude: list[str]) -> None:
    settings.ml_match_enabled = settings.ml_match_pooling = settings.ml_match_wide = True
    settings.ml_encoder_url = os.environ["ENCODER_URL"]
    settings.neo4j_uri = os.environ["NEO4J_URI"]
    settings.neo4j_user = os.environ["NEO4J_USER"]
    settings.neo4j_password = os.environ["NEO4J_PASSWORD"]
    seen = trained_on(exclude)
    rng = random.Random(29)
    driver = await get_driver()
    prefixes = [f"{i:03x}" for i in range(4096)]
    rng.shuffle(prefixes)
    anchors = []
    async with driver.session(default_access_mode=READ_ACCESS) as session:
        for p in prefixes:
            if len(anchors) >= n_anchors:
                break
            anchors += await rows(session, _ANCHORS, p=p)
    print(f"{len(anchors)} anchors", file=sys.stderr, flush=True)
    captured: dict = {}
    capture_profiles(captured)
    rule = ml_match.MlCompanyMatch()
    pool, keys, labelled = [], set(), 0
    for start in range(0, len(anchors), 4):
        for pairs in await asyncio.gather(*(entity_pairs(rule, a, captured)
                                            for a in anchors[start:start + 4])):
            for r in pairs:
                mine, theirs = r["_profiles"]
                key = frozenset(mine.member_ids) | frozenset(theirs.member_ids)
                if key in keys:
                    continue
                keys.add(key)
                if was_labelled(seen, mine, theirs):
                    labelled += 1
                    continue
                pool.append(r)
        if start % 400 == 0:
            print(f"{start} anchors read, {len(pool)} pairs", file=sys.stderr, flush=True)
    print(f"pool {len(pool)} pairs, {labelled} skipped as labelled before", file=sys.stderr)
    by_band = collections.defaultdict(list)
    for r in pool:
        r["band"] = band_of(r["encoder"])
        if not r["skipped"]:
            by_band[r["band"]].append(r)
    sample, uses = [], collections.Counter()
    for band, n in BANDS.items():
        candidates = by_band[band]
        rng.shuffle(candidates)
        taken = 0
        for r in candidates:
            if taken >= n:
                break
            if uses[r["a"]] < MAX_PER_RECORD and uses[r["b"]] < MAX_PER_RECORD:
                uses.update((r["a"], r["b"]))
                r["id"] = "enc-" + hashlib.sha1((r["a"] + r["b"]).encode()).hexdigest()[:10]
                sample.append(r)
                taken += 1
    profiles = [p for r in sample for p in r["_profiles"]]
    buyers = await names_of(driver, sorted({b for p in profiles for b in p.buyers}), "Authority", "authority_id")
    partners = await names_of(driver, sorted({x for p in profiles for x in p.partners}), "Company", "gmr_id")
    await driver.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "dossiers").mkdir(exist_ok=True)
    pool_counts = collections.Counter(r["band"] for r in pool if not r["skipped"])
    with open(out / "pool.jsonl", "w", encoding="utf-8") as fh:
        for r in pool:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "_profiles"}, ensure_ascii=False) + "\n")
    with open(out / "sample.jsonl", "w", encoding="utf-8") as fh:
        for r in sample:
            mine, theirs = r["_profiles"]
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "_profiles"},
                                 "pool": pool_counts[r["band"]],
                                 "pa": mine.to_json(), "pb": theirs.to_json()}, ensure_ascii=False) + "\n")
    blocks = [f"PAIR {r['id']}\n{dossier_side('A', r['_profiles'][0], buyers, partners, False)}\n"
              f"{dossier_side('B', r['_profiles'][1], buyers, partners, False)}\n" for r in sample]
    rng.shuffle(blocks)
    for i in range(0, len(blocks), 40):
        (out / "dossiers" / f"{i // 40:02d}.txt").write_text("\n".join(blocks[i:i + 40]), encoding="utf-8")
    print(f"sample {len(sample)}: " + ", ".join(f"{b} {sum(r['band'] == b for r in sample)}/{pool_counts[b]}"
                                              for b in BANDS), file=sys.stderr)


def lines(out: Path) -> None:
    sample = {r["id"]: r for r in map(json.loads, (out / "sample.jsonl").read_text(encoding="utf-8").splitlines())}
    labels = {}
    for line in (out / "labels.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) >= 2 and parts[0] in sample:
            labels[parts[0]] = parts[1]
    pool = collections.Counter()
    for r in map(json.loads, (out / "pool.jsonl").read_text(encoding="utf-8").splitlines()):
        if not r["skipped"]:
            pool[r["band"]] += 1
    rows_ = [{**sample[i], "label": v} for i, v in labels.items() if v in ("same", "different")]
    print(f"{len(labels)} labelled: {collections.Counter(labels.values())}")
    print("band          pool  read  same  diff  unsure  precision")
    total_neg = 0.0
    stats = {}
    for band in BANDS:
        in_band = [r for r in rows_ if r["band"] == band]
        unsure = sum(1 for i, v in labels.items() if v == "unsure" and sample[i]["band"] == band)
        same = sum(r["label"] == "same" for r in in_band)
        diff = len(in_band) - same
        prec = same / len(in_band) if in_band else float("nan")
        stats[band] = (same, diff, prec)
        total_neg += pool[band] * (1 - prec if in_band else 1)
        print(f"{band:12} {pool[band]:6} {len(in_band) + unsure:5} {same:5} {diff:5} {unsure:7}  {prec:9.3f}")
    print("\nline   precision above   non-matches above (share of all)   matches above")
    neg_above = pos_above = 0.0
    for band in BANDS:
        same, diff, prec = stats[band]
        if same + diff:
            pos_above += pool[band] * prec
            neg_above += pool[band] * (1 - prec)
        lo = band.split(":")[0]
        p = pos_above / (pos_above + neg_above) if pos_above + neg_above else float("nan")
        print(f">={lo:6}  {p:8.3f}   {neg_above:8.1f} ({neg_above / total_neg:.4%})   {pos_above:8.1f}")


def main() -> None:
    if sys.argv[1] == "draw":
        n = int(sys.argv[sys.argv.index("--anchors") + 1]) if "--anchors" in sys.argv else 10000
        exclude = sys.argv[sys.argv.index("--exclude") + 1].split(",") if "--exclude" in sys.argv else []
        asyncio.run(draw(Path(sys.argv[2]), n, exclude))
    else:
        lines(Path(sys.argv[2]))


if __name__ == "__main__":
    main()
