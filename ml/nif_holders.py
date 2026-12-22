"""Are the two tax numbers of a Portuguese "different" pair really two firms'?

BASE labels a pair by its suppliers' numbers, and buyers mistype them: the same
firm under its own number and a wrong one is a "different" pair whose names
agree. Those score highest of all, so they, and not real namesakes, drew the
lines for every country. The more a model learns, the higher it scores them.

A pair counts as two firms only when the VAT register (VIES) shows it: both
numbers valid, each held by the firm the contract names on that side, and by
that one rather than the other. The rest are left out, not turned into
matches: a closed firm's number is invalid too.

NUMBERS lines: {"nif": "...", "valid": true, "name": "HOLDER LDA"}.
"""

import json

from rapidfuzz import fuzz

from src.consolidator.ml.features import token_set
from src.consolidator.ml.text import fold

#: The holder's registered name may be much longer than what BASE writes.
MIN_SHARED_WORDS = 80


def read(path: str) -> dict[str, str]:
    """{number: its holder}, valid numbers whose holder VIES names."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["valid"] and (r.get("name") or "---").strip("- "):
                out[r["nif"]] = r["name"]
    return out


def two_firms(a: dict, b: dict, holders: dict[str, str]) -> bool:
    """Whether the register shows two firms behind {"ref": number, "name": ...}."""
    mine, theirs = holders.get(str(a["ref"])), holders.get(str(b["ref"]))
    return bool(mine and theirs) and _is(a["name"], mine, theirs) and _is(b["name"], theirs, mine)


def _is(name: str, holder: str, other: str) -> bool:
    return (token_set(name, holder) >= MIN_SHARED_WORDS
            and fuzz.ratio(fold(name), fold(holder)) >= fuzz.ratio(fold(name), fold(other)))
