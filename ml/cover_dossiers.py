"""Side-by-side dossiers for hand labelling: one TED procedure, its best BASE candidates.

usage: python -m ml.cover_dossiers <workdir> <ted.jsonl> <out dir> <n cases> <batches> <seed>
           [--exclude cases.jsonl,...] [--pick picks.jsonl] [--register decp-fr]
<workdir> is ml.build_cover_pairs'. Round 1 samples the strata below; a later
round passes --pick (ml.cover_select: where the previous model is unsure).
Strata (TED procedures with at least one candidate):
  clear      the top candidate has the value to the euro and the winner, and is the only one
  ambiguous  two or more candidates near the value (5%), or the two best hints within 1
  weak       no candidate near the value (or no TED value)
  other      one candidate near the value, not exact
Controls: "clear" cases shown without any NIF / VAT; truth = that candidate.
France (--register decp-fr) shows six candidates and one from ranks 7-12: the
lots of one TED procedure can be several candidates.
"""
import collections, gzip, html, json, os, random, sys
from src.consolidator.cover.features import FEATURES  # a prefix of every register's

work, ted_path, out, n_cases, n_batches, seed = sys.argv[1:7]
n_cases, n_batches, seed = int(n_cases), int(n_batches), int(seed)
exclude = set()
if "--exclude" in sys.argv:
    for p in sys.argv[sys.argv.index("--exclude") + 1].split(","):
        exclude |= {json.loads(l)["ted"] for l in open(p)}
rng = random.Random(seed)
F = {f: i for i, f in enumerate(FEATURES)}
SHARE = {"ambiguous": 0.45, "weak": 0.25, "other": 0.15, "clear": 0.15}
CONTROLS_PER_BATCH = 4
LETTERS = "ABCDEFGH"
REGISTER = sys.argv[sys.argv.index("--register") + 1] if "--register" in sys.argv else "base-pt"
NAME, NUMBER, SHOWN = ("DECP", "SIREN", 6) if REGISTER == "decp-fr" else ("BASE", "NIF", 4)


def near(x):
    v = [u for u in (x[F["v_sum"]], x[F["v_best"]]) if u is not None]
    return min(v) if v else None


by_ted = collections.defaultdict(list)
for line in gzip.open(f"{work}/pairs.jsonl.gz", "rt"):
    r = json.loads(line)
    by_ted[r["ted"]].append(r)

strata = collections.defaultdict(list)
for key, cands in by_ted.items():
    if key in exclude:
        continue
    cands.sort(key=lambda c: -c["hint"])
    x0 = cands[0]["x"]
    nears = [c for c in cands if (near(c["x"]) is not None and near(c["x"]) <= 0.05)]
    exact_win = [c for c in cands if c["x"][F["v_exact"]] == 1 and
                 (c["x"][F["w_vat"]] == 1 or (c["x"][F["w_name"]] or 0) >= 0.9)]
    if len(exact_win) == 1 and exact_win[0] is cands[0]:
        s = "clear"
    elif len(nears) >= 2 or (len(cands) >= 2 and cands[0]["hint"] - cands[1]["hint"] < 1.0):
        s = "ambiguous"
    elif not nears:
        s = "weak"
    else:
        s = "other"
    strata[s].append(key)
sizes = {s: len(v) for s, v in strata.items()}
print("strata", sizes, file=sys.stderr)

controls_n = CONTROLS_PER_BATCH * n_batches
picked = {}
if "--pick" in sys.argv:
    for line in open(sys.argv[sys.argv.index("--pick") + 1]):
        r = json.loads(line)
        if r["ted"] in by_ted:
            picked[r["ted"]] = r["stratum"]
    SHARE = {}
for s, share in SHARE.items():
    pool = sorted(strata[s])
    rng.shuffle(pool)
    k = round(n_cases * share)
    for key in pool[:k]:
        picked[key] = s
clear_rest = [k for k in sorted(strata["clear"]) if k not in picked]
rng.shuffle(clear_rest)
controls = clear_rest[:controls_n]

ted = {}
for line in open(ted_path):
    r = json.loads(line)
    if r["key"] in picked or r["key"] in controls:
        ted[r["key"]] = r

# the candidates shown: top 4 by hint + one from ranks 5..12
shown = {}
for key in list(picked) + controls:
    cands, seen = [], set()
    for c in by_ted[key]:  # hint order; one line per BASE procedure
        if (c["buyer"], c["proc"]) not in seen:
            seen.add((c["buyer"], c["proc"]))
            cands.append(c)
    rest = cands[SHOWN:]
    show = cands[:SHOWN] + ([rng.choice(rest)] if rest else [])
    rng.shuffle(show)
    shown[key] = show
need = {(c["buyer"], c["proc"]) for v in shown.values() for c in v}
contracts = collections.defaultdict(list)
for line in gzip.open(f"{work}/base_by_buyer.tsv.gz", "rt", encoding="utf-8"):
    nif, js = line.split("\t", 1)
    r = json.loads(js)
    pid = r.get("source_procedure_id") or r["contract_key"]
    if (nif, pid) in need:
        contracts[(nif, pid)].append(r)


def eur(v):
    return "?" if v is None else f"EUR {v:,.2f}"


def vat(v, hide):
    return "" if hide or not v else f" [VAT {v}]"


def ted_block(r, hide):
    notices = sorted(zip(r.get("history_dates") or [], r.get("history_kinds") or []))
    awards = [d for d, k in notices if k == "award"]
    first = awards[0] if awards else (notices[0][0] if notices else r.get("date"))
    others = ", ".join(f"{d} ({k})" for d, k in notices if d != first)
    titles = list(dict.fromkeys(t for t in [r.get("title")] + [n.get("title") for n in r.get("notices") or []] if t))
    nif = "" if hide or not r.get("buyer_nif") else f" [{NUMBER} {r['buyer_nif']}]"
    lines = [f"TED  buyer: {html.unescape(r.get('buyer') or '?')}{nif}",
             f"     award notice {first}" + (f"; other notices: {others}" if others else ""),
             *[f"     title: {html.unescape(t)}" for t in titles[:3]],
             f"     awarded: {eur(r.get('value'))}; estimated {eur(r.get('estimated'))}; procedure "
             f"{r.get('procedure') or '?'}; tenders {r.get('tenders') if r.get('tenders') is not None else '?'}; "
             f"framework {'?' if r.get('framework') is None else ('yes' if r.get('framework') else 'no')}",
             f"     CPV {r.get('cpv') or '?'}; place {r.get('nuts') or '?'}",
             "     winners: " + ("; ".join(f"{w.get('name')}{vat(w.get('vat') or w.get('registered_as'), hide)}"
                                       for w in r.get("winners") or []) or "?")]
    return lines


def base_block(letter, pid, rows, hide):
    rows = sorted(rows, key=lambda r: -(r.get("value_eur") or 0))
    if not rows:
        return [f"  [{letter}] {NAME} procedure {pid} — (no contracts found)"]
    dates = sorted(d for d in (r.get("signed_date") or r.get("publication_date") for r in rows) if d)
    pubs = sorted(r["publication_date"] for r in rows if r.get("publication_date"))
    decs = sorted(r["decision_date"] for r in rows if r.get("decision_date"))
    total = sum(r.get("value_eur") or 0 for r in rows)
    base = max((r.get("base_price_eur") or 0 for r in rows), default=0) or None
    raw = next((r.get("procedure_type_raw") for r in rows if r.get("procedure_type_raw")), "?")
    kinds = sorted({r["contract_type"] for r in rows if r.get("contract_type")})
    raw += "".join(f"; {k}" for k in kinds) if REGISTER == "decp-fr" else ""
    raw += "; framework" if REGISTER == "decp-fr" and any(r.get("is_framework") for r in rows) else ""
    out = [f"  [{letter}] {NAME} procedure {pid} — {raw}; {len(rows)} contract{'s' if len(rows) > 1 else ''}",
           f"     signed {dates[0] if dates else '?'}" + (f" … {dates[-1]}" if len(dates) > 1 and dates[-1] != dates[0] else "")
           + f"; on portal {pubs[0] if pubs else '?'}; award decision {decs[0] if decs else '?'}",
           f"     base price {eur(base)}; contracts total {eur(total)}"]
    winners = {html.unescape(p["name"]) for r in rows for p in r["parties"] if p["role"] == "winner"}
    bidders = list(dict.fromkeys(html.unescape(p["name"]) for r in rows for p in r["parties"]
                                 if p["role"] != "winner" and html.unescape(p["name"]) not in winners))
    for r in rows[:8]:
        win = "; ".join(f"{html.unescape(p['name'])}{vat(p.get('vat'), hide)}" for p in r["parties"]
                        if p["role"] == "winner") or "?"
        doubt = " (doubtful)" if r.get("value_low_confidence") else ""
        out.append(f"     - {html.unescape(r.get('title') or '?')} — {eur(r.get('value_eur'))}{doubt} — signed "
                   f"{r.get('signed_date') or '?'} — CPV {r.get('cpv') or '?'} — winner: {win}")
    if len(rows) > 8:
        out.append(f"     … and {len(rows) - 8} more contracts (all {len(rows)} total {eur(total)})")
    if bidders:
        more = f" … and {len(bidders) - 8} more" if len(bidders) > 8 else ""
        out.append(f"     other bidders: {', '.join(bidders[:8])}{more}")
    return out


cases = []
for key in list(picked) + controls:
    hide = key in controls
    cid = "cv-" + "%08x" % rng.getrandbits(32)
    letters = {}
    lines = [f"CASE {cid}", *ted_block(ted[key], hide)]
    for letter, c in zip(LETTERS, shown[key]):
        letters[letter] = c["proc"]
        lines += base_block(letter, c["proc"], contracts[(c["buyer"], c["proc"])], hide)
    truth = None
    if hide:
        top = by_ted[key][0]["proc"]
        truth = [l for l, p in letters.items() if p == top]
    cases.append({"case": cid, "ted": key, "buyer": shown[key][0]["buyer"], "stratum": picked.get(key, "control"),
                  "candidates": letters, "control": truth, "text": "\n".join(lines)})
rng.shuffle(cases)
os.makedirs(out, exist_ok=True)
with open(f"{out}/cases.jsonl", "w") as fh:
    for c in cases:
        fh.write(json.dumps({k: v for k, v in c.items() if k != "text"}, ensure_ascii=False) + "\n")
batches = [cases[i::n_batches] for i in range(n_batches)]
for i, b in enumerate(batches):
    with open(f"{out}/dossier_{i:02d}.txt", "w") as fh:
        fh.write("\n\n".join(c["text"] for c in b) + "\n")
print("cases", len(cases), "batches", [len(b) for b in batches],
      "controls", sum(1 for c in cases if c["control"]), file=sys.stderr)
