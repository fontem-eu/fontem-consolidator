"""Country-balanced candidate pairs to label by hand, with full-context dossiers. Read-only.

For each country: anchor companies (TED suppliers with contracts, GLEIF records)
from random gmr_id prefix pages; candidates the way the rule finds them (the
Company.name fulltext index, same country, top 20); every company read with
ml/context.py (its SAME_AS cluster, contracts, registers). Pairs fall in three
strata by name: "similar" (token-set >= 80, not the same name -- the model's
domain), "same_name" (one folded name -- the same-name model's case), "loose"
(60-79: acronyms, renames, word order). Skipped: pairs already in one cluster,
pairs whose identifiers agree (already joined) or conflict (labelled already).

Controls, labels known and identifiers hidden from the labeller:
- different: two real VATs (check digits) more than two edits apart, or two LEIs;
- same: two nodes joined by an identifier rule (exact VAT / LEI / register
  number / GLEIF succession), read as single nodes so the dossier shows nothing
  the cluster would give away.

usage: NEO4J_URI=... python -m ml.build_label_set OUT_DIR [--per-country 100] [--controls 16]
Writes OUT_DIR/pairs.jsonl (profiles + truth for controls) and OUT_DIR/dossiers/<CC>.txt.

--score-bands 0:0.2=0.15,0.2:0.9=0.4,... draws "similar" pairs by the shipped v4
model's score instead of by name stratum: reading goes where the model is
unsure. Each pair keeps its score, its band and how many pairs the band held
("pool"), so a measure over them can be weighted back to what the rule sees.
"""
# A dataset builder: dossier lines are long f-strings.
# One read per country, then the dossiers: linear stages with many locals.
# pylint: disable=line-too-long,too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements

import asyncio
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from neo4j import READ_ACCESS, AsyncGraphDatabase
from neo4j.exceptions import Neo4jError
from rapidfuzz.distance import Levenshtein

from ml.vat_check import real_vat
from src.consolidator.ml.cluster import cluster_conflict
from src.consolidator.ml.context import load_wide_profiles
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import FEATURES_V4, in_domain_v2, pair_features_v4, same_name, token_set
from src.consolidator.ml.profile import Profile

AUTO_DIFFERENT = 150
AUTO_SAME = 80
COUNTRIES = ["FRA", "POL", "DEU", "GBR", "ESP", "ITA", "NLD", "SWE", "GRC", "BEL", "BGR",
             "ROU", "FIN", "CZE", "PRT", "AUT", "HUN", "DNK", "IRL", "LVA", "LTU"]
STRATA = {"similar": 0.6, "same_name": 0.2, "loose": 0.2}
# A short generic name ("B&V", "UAB") comes back for dozens of anchors; past
# this many pairs one record would outweigh the rest of its country.
MAX_PER_RECORD = 5
MAX_CONTRACTS = 200
# Identifier rules whose "same" a dossier can in principle show. GLEIF
# succession is left out: a merger or rename leaves two unrelated-looking
# records ("Marsh Investments International" / "Mercer Global Investments
# Europe") that only the succession record ties together.
ID_METHODS = ["exact_vat_match", "exact_lei_match", "exact_register_number_match"]
CPV_DIV = {
    "03": "agriculture", "09": "fuels", "14": "mining", "15": "food", "16": "agri machinery",
    "18": "clothing", "19": "leather/textiles", "22": "printed matter", "24": "chemicals",
    "30": "office/IT equipment", "31": "electrical equipment", "32": "telecom equipment",
    "33": "medical equipment/pharma", "34": "transport equipment", "35": "security/defence",
    "37": "sports/toys", "38": "lab instruments", "39": "furniture", "41": "water",
    "42": "industrial machinery", "43": "construction machinery", "44": "construction materials",
    "45": "construction work", "48": "software", "50": "repair/maintenance",
    "51": "installation", "55": "hotel/catering", "60": "transport services",
    "63": "transport support", "64": "postal/telecom services", "65": "utilities",
    "66": "finance/insurance", "70": "real estate", "71": "architecture/engineering",
    "72": "IT services", "73": "R&D", "75": "public administration", "76": "oil/gas services",
    "77": "agri/forestry services", "79": "business services", "80": "education/training",
    "85": "health/social", "90": "waste/cleaning/environment", "92": "culture/sport",
    "98": "other community services",
}
_ANCHORS = """
MATCH (c:Company)
WHERE c.gmr_id STARTS WITH $p AND c.country = $cc AND c.name IS NOT NULL
  AND (c.lei IS NOT NULL OR EXISTS { (c)<-[:AWARDED_TO]-(:Contract) })
RETURN c.gmr_id AS id, c.name AS name, c.lei IS NOT NULL AS gleif LIMIT 60
"""
_SEARCH = """
CALL db.index.fulltext.queryNodes('company_name_ft', $text) YIELD node
WHERE node.gmr_id <> $id AND node.country = $cc
RETURN node.gmr_id AS id, node.name AS name LIMIT 20
"""
_ID_PAIRS = """
MATCH (a:Company) WHERE a.gmr_id STARTS WITH $p AND a.country = $cc
MATCH (a)-[r:SAME_AS]->(b:Company)
WHERE r.method IN $methods AND a.name_clean <> b.name_clean
RETURN a.gmr_id AS a, b.gmr_id AS b, r.method AS method LIMIT 20
"""


async def rows(session, query: str, **params) -> list[dict]:
    try:
        result = await session.run(query, **params)
        return [dict(r) async for r in result]
    except Neo4jError:
        return []


def stratum(a: str, b: str) -> str | None:
    if same_name(a, b):
        return "same_name"
    ts = token_set(a, b)
    return "similar" if ts >= 80 else "loose" if ts >= 60 else None


def shared_id(a: Profile, b: Profile) -> bool:
    return any(set(a.identifiers.get(k, ())) & set(b.identifiers.get(k, ())) for k in a.identifiers)


def vat_negative(a: Profile, b: Profile) -> bool:
    va = [v for v in a.identifiers.get("vat", ()) if real_vat(v)]
    vb = [v for v in b.identifiers.get("vat", ()) if real_vat(v)]
    return bool(va and vb) and all(Levenshtein.distance(x, y) > 2 for x in va for y in vb)


def v4_scorer():
    """The shipped v4 model's probability for two profiles; None outside its domain."""
    model = ml_model.cached(str(ml_model.DEFAULT_PATH.with_name("company_match_v4.json")))
    cols = [FEATURES_V4.index(f) for f in model.features]

    def score(a: Profile, b: Profile) -> float | None:
        if not in_domain_v2(a, b, model.min_token_set, closest=False):
            return None
        x = pair_features_v4(a, b)
        return model.probability([x[i] for i in cols])
    return score


def parse_bands(text: str) -> dict[str, float]:
    """"0:0.2=0.15,0.2:0.9=0.4" -> {"0:0.2": 0.15, "0.2:0.9": 0.4}."""
    return {k: float(v) for k, v in (kv.split("=") for kv in text.split(","))}


def band_of(score: float | None, bands: dict[str, float]) -> str | None:
    """The band a score falls in: lower end included, upper end not, 1 in the last."""
    if score is None:
        return None
    for band in bands:
        lo, hi = map(float, band.split(":"))
        if lo <= score < hi or score == hi == 1:
            return band
    return None


async def country_pairs(driver, session, cc: str, per_country: int, n_controls: int,
                        rng: random.Random, *, strata: dict[str, float] | None = None,
                        exclude: frozenset = frozenset(), anchors_per_pair: int = 6,
                        bands: dict[str, float] | None = None):
    """Pairs to label, controls and identifier-labelled pairs for one country.
    `strata` overrides STRATA's shares; pairs in `exclude` (frozensets of the
    two gmr_ids, from earlier rounds) are never drawn again."""
    strata = bands or strata or STRATA
    score = v4_scorer() if bands else None
    prefixes = [f"{i:02x}" for i in range(256)]
    rng.shuffle(prefixes)
    anchors, id_pairs = [], []
    for p in prefixes:
        if len(anchors) >= anchors_per_pair * per_country and len(id_pairs) >= AUTO_SAME:
            break
        if len(anchors) < anchors_per_pair * per_country:
            anchors += await rows(session, _ANCHORS, p=p, cc=cc)
        if len(id_pairs) < AUTO_SAME:
            id_pairs += await rows(session, _ID_PAIRS, p=p, cc=cc, methods=ID_METHODS)
    rng.shuffle(anchors)
    found = []
    for anchor in anchors[:anchors_per_pair * per_country]:
        text = "".join(ch if ch.isalnum() else " " for ch in anchor["name"]).strip().lower()
        if not text:
            continue
        for hit in await rows(session, _SEARCH, text=text, id=anchor["id"], cc=cc):
            kind = stratum(anchor["name"], hit["name"] or "")
            if kind:
                found.append((anchor["id"], hit["id"], kind))
    ids = sorted({i for a, b, _ in found for i in (a, b)})
    prof = {}
    for i in range(0, len(ids), 100):
        prof.update(await load_wide_profiles(driver, None, ids[i:i + 100], max_contracts=MAX_CONTRACTS))
    by_kind, negatives, seen = collections.defaultdict(list), [], set()
    for a, b, kind in found:
        pa, pb = prof.get(a), prof.get(b)
        key = frozenset((a, b))
        if not pa or not pb or key in seen or key in exclude or b in pa.member_ids:
            continue
        seen.add(key)
        if shared_id(pa, pb):
            continue
        if cluster_conflict(pa, pb):
            if vat_negative(pa, pb) or set(pa.identifiers.get("lei", ())) and set(pb.identifiers.get("lei", ())):
                negatives.append((a, b, kind))
            continue
        if not score:
            by_kind[kind].append((a, b, kind, {}))
        elif kind == "similar" and (band := band_of(p := score(pa, pb), bands)):
            by_kind[band].append((a, b, kind, {"score": round(p, 5), "band": band}))
    picked, uses = [], collections.Counter()
    for kind, share in strata.items():
        pool = by_kind[kind]
        rng.shuffle(pool)
        taken = []
        for a, b, k, drawn in pool:
            if len(taken) >= round(per_country * share):
                break
            if uses[a] < MAX_PER_RECORD and uses[b] < MAX_PER_RECORD:
                uses.update((a, b))
                taken.append((a, b, k, {**drawn, "pool": len(pool)}))
        picked += taken
    rng.shuffle(negatives)
    controls = [(a, b, kind, "different", "identifier_conflict")
                for a, b, kind in negatives[:n_controls // 2]]
    single = {}
    ctrl_ids = sorted({x for r in id_pairs[:AUTO_SAME] for x in (r["a"], r["b"])})
    for i in range(0, len(ctrl_ids), 100):
        single.update(await load_wide_profiles(driver, None, ctrl_ids[i:i + 100],
                                               max_contracts=MAX_CONTRACTS, max_hops=0))
    same = [(r["a"], r["b"], stratum(single[r["a"]].name, single[r["b"]].name) or "loose", "same",
             r["method"]) for r in id_pairs if r["a"] in single and r["b"] in single
            and frozenset((r["a"], r["b"])) not in exclude]
    controls += same[:n_controls - len(controls)]
    # Everything else the identifiers label: training data, never shown to the labeller.
    auto = ([(a, b, kind, "different", "identifier_conflict")
             for a, b, kind in negatives[n_controls // 2:AUTO_DIFFERENT]]
            + same[n_controls - n_controls // 2:])
    return picked, controls, auto, prof, single


async def names_of(driver, ids: list[str], label: str, key: str) -> dict[str, str]:
    out = {}
    async with driver.session(default_access_mode=READ_ACCESS) as session:
        for i in range(0, len(ids), 500):
            out.update({r["id"]: r["name"] for r in await rows(
                session, f"UNWIND $ids AS id MATCH (x:{label} {{{key}: id}}) RETURN id, x.name AS name",
                ids=ids[i:i + 500])})
    return out


def dossier_side(tag: str, p: Profile, buyers: dict, partners: dict, hide_ids: bool) -> str:
    lines = [f"{tag}: " + " / ".join(p.spellings[:6]) + (f"  [cluster of {p.members}]" if p.members > 1 else "")]
    reg = []
    if p.legal_form_codes:
        reg.append("legal form " + ",".join(p.legal_form_codes[:3]))
    if p.cities or p.postal_codes:
        reg.append("seat " + ", ".join(list(p.cities[:2]) + list(p.postal_codes[:2])))
    if p.seats:
        reg.append("seat region " + ",".join(p.seats[:3]))
    if not hide_ids:
        for k, v in p.identifiers.items():
            reg.append(f"{k} {','.join(v[:3])}")
        if p.wiki:
            reg.append("wikidata " + ",".join(p.wiki[:2]))
        if p.listings:
            reg.append("ISIN " + ",".join(p.listings[:2]))
    if reg:
        lines.append("   register: " + "; ".join(reg))
    if p.contracts:
        years = sorted(p.years)
        top_buyers = sorted(p.buyers.items(), key=lambda kv: -kv[1])[:3]
        sectors = collections.Counter()
        for code, n in p.cpv.items():
            sectors[CPV_DIV.get(code[:2], code[:2])] += n
        lines.append(f"   contracts: {p.contracts} ({years[0]}-{years[-1]})" if years else f"   contracts: {p.contracts}")
        if p.value_min is not None:
            lines.append(f"   value: EUR {10 ** p.value_min:,.0f} - {10 ** p.value_max:,.0f}")
        lines.append("   buyers: " + "; ".join(f"{(buyers.get(b) or b)[:50]} x{n}" for b, n in top_buyers))
        lines.append("   sectors: " + ", ".join(f"{s} x{n}" for s, n in sectors.most_common(3)))
        if p.nuts:
            lines.append("   places: " + ", ".join(k for k, _ in sorted(p.nuts.items(), key=lambda kv: -kv[1])[:4]))
        for title in p.titles[:5]:
            lines.append(f"   - {title[:110]}")
        if p.partners:
            lines.append("   won contracts together with: " + "; ".join(
                (partners.get(x) or x)[:40] for x, _ in sorted(p.partners.items(), key=lambda kv: -kv[1])[:3]))
    else:
        lines.append("   contracts: none")
    return "\n".join(lines)


async def main() -> None:  # pylint: disable=too-many-locals
    out = Path(sys.argv[1])
    per_country = int(sys.argv[sys.argv.index("--per-country") + 1]) if "--per-country" in sys.argv else 100
    n_controls = int(sys.argv[sys.argv.index("--controls") + 1]) if "--controls" in sys.argv else 16
    rng = random.Random(int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 73)
    strata = ({k: float(v) for k, v in (kv.split("=") for kv in
                                        sys.argv[sys.argv.index("--strata") + 1].split(","))}
              if "--strata" in sys.argv else None)
    bands = parse_bands(sys.argv[sys.argv.index("--score-bands") + 1]) if "--score-bands" in sys.argv else None
    anchors_per_pair = (int(sys.argv[sys.argv.index("--anchors-per-pair") + 1])
                        if "--anchors-per-pair" in sys.argv else 6)
    exclude = frozenset(
        frozenset((r["a"]["ref"], r["b"]["ref"]))
        for path in (sys.argv[sys.argv.index("--exclude") + 1].split(",") if "--exclude" in sys.argv else ())
        for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()))
    (out / "dossiers").mkdir(parents=True, exist_ok=True)
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    records, autos = [], []
    try:
        for cc in os.environ.get("LABEL_COUNTRIES", ",".join(COUNTRIES)).split(","):
            async with driver.session(default_access_mode=READ_ACCESS) as session:
                picked, controls, auto, prof, single = await country_pairs(
                    driver, session, cc, per_country, n_controls, rng, strata=strata,
                    exclude=exclude, anchors_per_pair=anchors_per_pair, bands=bands)
            for a, b, kind, drawn in picked:
                records.append({"country": cc, "kind": kind, "control": None, "drawn": drawn,
                                "pa": prof[a], "pb": prof[b]})
            for a, b, kind, truth, method in controls:
                src = single if truth == "same" else prof
                records.append({"country": cc, "kind": kind, "control": truth, "method": method,
                                "pa": src[a], "pb": src[b]})
            for a, b, kind, truth, method in auto:
                src = single if truth == "same" else prof
                autos.append({"country": cc, "kind": kind, "truth": truth, "method": method,
                              "pa": src[a], "pb": src[b]})
            print(f"{cc}: {len(picked)} pairs + {len(controls)} controls, {len(auto)} labelled by identifiers",
                  file=sys.stderr, flush=True)
        buyer_ids = sorted({b for r in records for p in (r["pa"], r["pb"]) for b in p.buyers})
        partner_ids = sorted({x for r in records for p in (r["pa"], r["pb"]) for x in p.partners})
        buyers = await names_of(driver, buyer_ids, "Authority", "authority_id")
        partners = await names_of(driver, partner_ids, "Company", "gmr_id")
    finally:
        await driver.close()
    with open(out / "auto.jsonl", "w", encoding="utf-8") as fh:
        for r in autos:
            pid = "auto-" + hashlib.sha1((r["pa"].member_ids[0] + r["pb"].member_ids[0]).encode()).hexdigest()[:10]
            fh.write(json.dumps({"id": pid, "country": r["country"], "kind": r["kind"], "truth": r["truth"],
                                 "method": r["method"],
                                 "a": {"ref": r["pa"].member_ids[0], **r["pa"].to_json()},
                                 "b": {"ref": r["pb"].member_ids[0], **r["pb"].to_json()}},
                                ensure_ascii=False) + "\n")
    by_country = collections.defaultdict(list)
    with open(out / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            pid = "lbl-" + hashlib.sha1((r["pa"].member_ids[0] + r["pb"].member_ids[0]).encode()).hexdigest()[:10]
            fh.write(json.dumps({"id": pid, "country": r["country"], "kind": r["kind"], "control": r["control"],
                                 "method": r.get("method"), **r.get("drawn", {}),
                                 "a": {"ref": r["pa"].member_ids[0], **r["pa"].to_json()},
                                 "b": {"ref": r["pb"].member_ids[0], **r["pb"].to_json()}},
                                ensure_ascii=False) + "\n")
            hide = r["control"] is not None
            by_country[r["country"]].append(
                f"PAIR {pid}\n{dossier_side('A', r['pa'], buyers, partners, hide)}\n"
                f"{dossier_side('B', r['pb'], buyers, partners, hide)}\n")
    for cc, blocks in by_country.items():
        rng.shuffle(blocks)  # controls mixed in, not grouped
        (out / "dossiers" / f"{cc}.txt").write_text("\n".join(blocks), encoding="utf-8")
    print(f"pairs {len(records)}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
