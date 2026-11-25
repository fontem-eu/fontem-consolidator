"""Company-match pairs from Portugal's BASE contract register, labelled by tax number.

A mention is one spelling of one supplier's tax number (NIF) together with
the contracts filed under that spelling -- what a TED supplier node looks like
before consolidation. Two mentions with the same NIF are the same legal
entity; two with different NIFs are not.

- positives: the two most-used spellings of each NIF that has more than one;
- negatives: for a shuffled anchor, the five most similar other NIFs
  (token-set ratio >= 80 on folded names, same first core token), never two
  identical folded names (those are the same-name problem, kept apart).

Legal persons only: a NIF starting 5, 6 or 9 with a valid check digit. Split
by NIF (sha1 % 10 < 3 -> test), so no company is on both sides.

Profiles follow src/consolidator/ml/profile.py exactly: the first buyer of a
contract, its main CPV, the 200 most recent contracts.

usage: python -m ml.build_base_pt OUT.jsonl.gz contratos2024.zip contratos2025.zip
Input: the yearly bulk files from https://www.base.gov.pt/Base4/pt/resultados/
"""

import collections
import gzip
import hashlib
import json
import random
import re
import sys
import zipfile
from decimal import Decimal

import ijson
from rapidfuzz import fuzz, process

from src.consolidator.ml.features import fold, parse
from src.consolidator.ml.profile import Profile, from_contracts

MAX_CONTRACTS = 200  # = settings.ml_match_max_contracts
NEGATIVES_PER_POSITIVE = 4


def nif_ok(nif: str) -> bool:
    if not re.fullmatch(r"\d{9}", nif or "") or nif[0] not in "569":
        return False
    total = sum(int(d) * w for d, w in zip(nif[:8], range(9, 1, -1)))
    check = 11 - total % 11
    return int(nif[8]) == (0 if check >= 10 else check)


def split_of(nif: str) -> str:
    return "test" if int(hashlib.sha1(nif.encode()).hexdigest(), 16) % 10 < 3 else "train"


def _bidders(rec: dict) -> list[tuple[str, str]]:
    """(NIF, name) of every bidder BASE lists ("500187916-Mathias")."""
    out = []
    for entry in rec.get("concorrentes") or []:
        nif, _, name = str(entry).partition("-")
        if nif_ok(nif.strip()):
            out.append((nif.strip(), name.strip()))
    return out


def _performance_nuts(rec: dict) -> str | None:
    """The contract's place as NUTS-3 ("PT16G - Viseu Dão Lafões"), the way TED
    records it; None when BASE does not say."""
    for entry in rec.get("NUTs") or []:
        code = str(entry).split(" ", 1)[0].strip()
        if len(code) >= 4:
            return code
    return None


def read(zips: list[str]):  # pylint: disable=too-many-locals
    """mentions: (nif, folded name) -> {raw spelling: n, rows: [contract rows], bids: {key}};
    buyer sizes. Rows carry the wide context (model v4): title, procedure, bidders,
    framework / EU-recovery / single-bidder flags, co-winners."""
    mentions: dict = collections.defaultdict(
        lambda: {"raw": collections.Counter(), "rows": [], "bids": set()})
    buyer_contracts: collections.Counter = collections.Counter()
    lost: dict = collections.defaultdict(set)  # bids that did not win, by spelling
    for path in zips:
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            for rec in ijson.items(fh, "item"):
                buyers = [(str(p.get("nifEntContrato") or "").strip(), p.get("NUTsCod"))
                          for p in rec.get("adjudicante") or []]
                buyer, nuts = buyers[0] if buyers else (None, None)
                if buyer:
                    buyer_contracts[buyer] += 1
                cpvs = [str(c.get("cpvID") or "")[:8] for c in rec.get("CPV") or []]
                date = str(rec.get("dataCelebracaoContrato") or rec.get("dataPublicacao") or "")
                price = rec.get("precoContratual")
                bidders = _bidders(rec)
                winners = [str(p.get("nifEntContrato") or "").strip()
                           for p in rec.get("adjudicatarios") or []]
                key = str(rec.get("idcontrato") or "")
                row = {"buyer": buyer or None, "nuts": _performance_nuts(rec) or nuts or None,
                       "cpv": cpvs[0] if cpvs and cpvs[0] else None, "year": date[:4] or None,
                       # ijson yields Decimal for every non-integer number.
                       "value": float(price) if isinstance(price, (int, float, Decimal)) else None,
                       "_date": date, "key": key or None,
                       "title": (rec.get("objectoContrato") or rec.get("descContrato") or None),
                       "procedure": rec.get("tipoprocedimento") or None,
                       "tenders": len(bidders) or None,
                       "framework": bool(str(rec.get("numAcordoQuadro") or "").strip()),
                       "eu": "PRR" in str(rec.get("TipoMEC") or "")
                             or "Recupera" in str(rec.get("TipoMEC") or ""),
                       "single": len(bidders) == 1 if bidders else None,
                       "_winners": winners}
                for nif, name in bidders:
                    if key and nif not in winners and name:
                        lost[(nif, fold(name))].add(key)
                for party in rec.get("adjudicatarios") or []:
                    nif = str(party.get("nifEntContrato") or "").strip()
                    name = (party.get("descEntContrato") or "").strip()
                    if name and nif_ok(nif):
                        m = mentions[(nif, fold(name))]
                        m["raw"][name] += 1
                        m["rows"].append(row)
    for key, m in mentions.items():  # a company that only ever lost is no mention
        m["bids"] = lost.get(key, set())
    return mentions, buyer_contracts


def profile(m: dict, buyer_contracts, nif: str = "") -> dict:
    rows = sorted(m["rows"], key=lambda r: r["_date"], reverse=True)[:MAX_CONTRACTS]
    rows = [{**r, "buyer_contracts": buyer_contracts.get(r["buyer"]) if r["buyer"] else None,
             "partners": [w for w in r.get("_winners") or () if w and w != nif]}
            for r in rows]
    name = m["raw"].most_common(1)[0][0]
    base = from_contracts(name, "PRT", rows)
    bids = tuple(sorted(m.get("bids") or ()))
    return Profile(**{**base.__dict__,
                      "tenders": tuple(dict.fromkeys(base.tenders + bids))}).to_json()


def main() -> None:  # pylint: disable=too-many-locals
    out, zips = sys.argv[1], sys.argv[2:]
    rng = random.Random(23)
    mentions, buyer_contracts = read(zips)
    by_nif = collections.defaultdict(list)
    for key, m in mentions.items():
        by_nif[key[0]].append((len(m["rows"]), key))
    pairs = []
    for nif, keys in by_nif.items():
        if len(keys) >= 2:
            (_, ka), (_, kb) = sorted(keys, reverse=True)[:2]
            pairs.append((ka, kb, 1))
    n_pos = len(pairs)

    canon = {nif: max(keys)[1] for nif, keys in by_nif.items()}
    blocks = collections.defaultdict(list)
    for nif, key in canon.items():
        core = parse(mentions[key]["raw"].most_common(1)[0][0])[1]
        if core:
            blocks[(split_of(nif), core[0])].append(nif)
    anchors = sorted(canon)
    rng.shuffle(anchors)
    seen = set()
    for nif in anchors:
        if len(pairs) - n_pos >= NEGATIVES_PER_POSITIVE * n_pos:
            break
        core = parse(mentions[canon[nif]]["raw"].most_common(1)[0][0])[1]
        if not core:
            continue
        block = [o for o in blocks[(split_of(nif), core[0])] if o != nif][:4000]
        choices = {o: canon[o][1] for o in block}
        for _, _, other in process.extract(canon[nif][1], choices, scorer=fuzz.token_set_ratio,
                                           limit=5, score_cutoff=80):
            key = tuple(sorted((nif, other)))
            if key in seen or canon[nif][1] == canon[other][1]:
                continue
            seen.add(key)
            pairs.append((canon[nif], canon[other], 0))
    rng.shuffle(pairs)
    counts = collections.Counter()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for i, (ka, kb, label) in enumerate(pairs):
            split = split_of(ka[0])
            counts[(split, label)] += 1
            fh.write(json.dumps({
                "id": f"base-pt:{i}", "source": "base-pt", "split": split, "label": label,
                "basis": "nif",
                "a": {"ref": ka[0], **profile(mentions[ka], buyer_contracts, ka[0])},
                "b": {"ref": kb[0], **profile(mentions[kb], buyer_contracts, kb[0])},
            }, ensure_ascii=False) + "\n")
    print(f"mentions {len(mentions)}, pairs {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
