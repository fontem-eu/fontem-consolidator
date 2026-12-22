"""Pairs from what notices write beside one tax number: free labels, names only.

A notice names a winner and its VAT number; another notice writes the name
another way. Two names under one real number are one firm ("same"); two
lookalike names under two real numbers are two ("different"). Both sides are
drawn from the same notices, so nothing but the names tells the classes apart.

Kept out:
- numbers that fail their country's check, or whose country has none that we
  know (ml/vat_check.real_vat);
- a name seen under several numbers (a buyer typing another firm's), and a
  consortium's, which notices put under its leader's number;
- names the same but for case, punctuation and legal form (the same-name
  model's case), and names less than MIN_TOKEN_SET alike (outside the model's
  domain; also what a record that took another firm's name looks like);
- for "different": numbers two slips of the keys apart (one firm, mistyped).

usage: python -m ml.build_name_variants OUT.jsonl.gz NAMES.jsonl [...] [--per-country 600]
NAMES lines: {"c": country, "v": VAT number, "n": name, "k": notices}, from the
event log (UpsertCompany events of the TED loader that carry a VAT number).
"""

import collections
import gzip
import hashlib
import itertools
import json
import random
import sys

from rapidfuzz.distance import Levenshtein

from ml.vat_check import real_vat
from src.consolidator.joint_bids import looks_like_consortium
from src.consolidator.ml.features import parse, same_name, token_set

MIN_TOKEN_SET = 80
#: Lookalikes are sought among firms sharing a word this rare or rarer.
MAX_SHARING_A_WORD = 60
#: Pairs one firm may give, so a large supplier does not fill its country.
PER_FIRM = 2


def read(paths: list[str]) -> dict[str, dict[str, set[str]]]:
    """{country: {VAT number: its names}}, ambiguous names and bad numbers left out."""
    names: dict = collections.defaultdict(lambda: collections.defaultdict(set))
    holders: dict = collections.defaultdict(set)
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                name = " ".join((r["n"] or "").split())
                if (not 4 <= len(name) <= 150 or not real_vat(r["v"])
                        or looks_like_consortium({"name": name})):
                    continue
                names[r["c"]][r["v"]].add(name)
                holders[(r["c"], parse(name)[0])].add(r["v"])
    return {c: {v: kept for v, ns in by_vat.items()
                if (kept := {n for n in ns if len(holders[(c, parse(n)[0])]) == 1})}
            for c, by_vat in names.items()}


def in_domain(a: str, b: str) -> bool:
    return not same_name(a, b) and token_set(a, b) >= MIN_TOKEN_SET


def matches(firms: dict[str, set[str]], rng: random.Random) -> list[tuple]:
    out = []
    for vat, names in sorted(firms.items()):
        pairs = [p for p in itertools.combinations(sorted(names), 2) if in_domain(*p)]
        out += [(a, b, vat, vat) for a, b in rng.sample(pairs, min(PER_FIRM, len(pairs)))]
    return out


def _by_word(firms: dict[str, set[str]]) -> list[list[tuple[str, str]]]:
    """(number, name) of the firms sharing each word that few share."""
    groups = collections.defaultdict(set)
    for vat, names in firms.items():
        for name in names:
            for word in parse(name)[1]:
                groups[word].add((vat, name))
    return [sorted(g) for _, g in sorted(groups.items()) if len(g) <= MAX_SHARING_A_WORD]


def lookalikes(firms: dict[str, set[str]], rng: random.Random) -> list[tuple]:
    found, uses = {}, collections.Counter()
    for group in _by_word(firms):
        for (va, a), (vb, b) in itertools.combinations(group, 2):
            if va != vb and Levenshtein.distance(va, vb) > 2 and in_domain(a, b):
                found[frozenset((va, vb))] = (a, b, va, vb)
    pairs = [found[k] for k in sorted(found, key=sorted)]
    rng.shuffle(pairs)
    out = []
    for pair in pairs:
        if max(uses[pair[2]], uses[pair[3]]) < PER_FIRM:
            uses.update(pair[2:])
            out.append(pair)
    return out


def row(country: str, truth: str, pair: tuple) -> dict:
    a, b, va, vb = pair
    digest = hashlib.sha1(f"{a}|{b}".encode()).hexdigest()[:10]
    return {"id": f"var-{digest}", "country": country, "truth": truth, "method": "vat_in_notices",
            "a": {"ref": va, "name": a, "country": country},
            "b": {"ref": vb, "name": b, "country": country}}


def main() -> None:
    args = sys.argv[1:]
    cap = int(args[args.index("--per-country") + 1]) if "--per-country" in args else 600
    if "--per-country" in args:
        del args[args.index("--per-country"):args.index("--per-country") + 2]
    rng, counts = random.Random(97), {}
    with gzip.open(args[0], "wt", encoding="utf-8") as fh:
        for country, firms in sorted(read(args[1:]).items()):
            same, different = matches(firms, rng), lookalikes(firms, rng)
            # As many of each: a country with only one class would teach it.
            n = min(cap, len(same), len(different))
            for truth, pairs in (("same", rng.sample(same, n)), ("different", different[:n])):
                for pair in pairs:
                    fh.write(json.dumps(row(country, truth, pair), ensure_ascii=False) + "\n")
            counts[country] = (len(firms), len(same), len(different), n)
    print("country: firms, matches found, lookalikes found, kept of each", file=sys.stderr)
    print(json.dumps(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
