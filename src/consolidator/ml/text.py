"""Folding company names: one string per spelling, any script.

Its own module, with no dependencies, so the name helpers that the rules and
the model share (src/consolidator/joint_bids.py, ml/features.py) can import
it without importing each other.
"""

import re
import unicodedata

_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
# Letters NFKD does not decompose: "Spółka" must fold to "spolka" like "Spolka".
_UNDECOMPOSED = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe", "ħ": "h",
                               "ı": "i", "þ": "th", "ð": "d"})


def fold(text: str) -> str:
    """Casefold, strip accents (any script), punctuation to single spaces."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    bare = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_WORD.sub(" ", bare.casefold().translate(_UNDECOMPOSED)).strip()
