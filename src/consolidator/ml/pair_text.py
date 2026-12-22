"""A pair of company profiles as text, for a language model to read.

What the trees get as numbers (ml/features.py) and what they cannot see: the
words of the names and of what each company sold. Identifiers are left out --
the rule checks them before any model is asked, and a model shown them would
learn to compare digits. So are ids of buyers and partners, which mean nothing
to a reader; how many the two share is said instead. Buyers also type numbers
and e-mail addresses into the name itself ("Aroma Limpa, SA (506645541)"):
those are taken out of every name and title.
"""

import re
from collections import Counter

from src.consolidator.ml.profile import Profile

MAX_SPELLINGS = 3
MAX_TITLES = 3
TITLE_CHARS = 80
NAME_CHARS = 120

#: CPV divisions (the code's first two digits) in words, as the encoder read them.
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


#: An e-mail address; a number of seven digits or more, whole or in groups,
#: with the letters, of any alphabet, a tax number starts or ends with.
_HIDDEN = re.compile(r"\S+@\S+|\b(?:[^\W\d_]{1,4}-?)?\d{7,}[^\W_]*\b"
                     r"|\b(?:[A-Z]{2} ?)?\d{2,4}(?:[ .-]\d{2,4}){2,}\b")


def _short(text: str, limit: int) -> str:
    return " ".join(_HIDDEN.sub(" ", text).split())[:limit]


def _top(counts: dict[str, int], n: int) -> list[str]:
    return [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def _sectors(p: Profile) -> list[str]:
    counts: Counter = Counter()
    for code, n in p.cpv.items():
        counts[CPV_DIV.get(code[:2], code[:2])] += n
    return _top(counts, 3)


def side_text(p: Profile) -> str:
    """One company: its name first, then other spellings, seat and contracts."""
    parts = [_short(p.name, NAME_CHARS)]
    others = list(dict.fromkeys(_short(n, NAME_CHARS) for n in p.spellings))
    others = [n for n in others if n != parts[0]][:MAX_SPELLINGS - 1]
    if others:
        parts.append("also " + " / ".join(others))
    seat = [*p.cities[:1], *p.postal_codes[:1]] or list(p.seats[:1])
    if seat:
        parts.append("seat " + " ".join(seat))
    if p.has_context:
        years = sorted(p.years)
        span = f" {years[0]}-{years[-1]}" if years else ""
        parts.append(f"{p.contracts} contracts{span}")
        if p.nuts:
            parts.append("in " + " ".join(_top(p.nuts, 3)))
        if p.cpv:
            parts.append(", ".join(_sectors(p)))
        parts += [_short(t, TITLE_CHARS) for t in p.titles[:MAX_TITLES]]
    return " | ".join(parts)


def shared_text(a: Profile, b: Profile) -> str:
    """What the two companies' contracts have in common, counted."""
    if not (a.has_context and b.has_context):
        return "no contracts to compare"
    together = sum(a.partners.get(m, 0) for m in b.member_ids) + sum(
        b.partners.get(m, 0) for m in a.member_ids)
    return (f"shared buyers {len(a.buyers.keys() & b.buyers.keys())}"
            f" of {min(len(a.buyers), len(b.buyers))}"
            f", shared tenders {len(set(a.tenders) & set(b.tenders))}"
            f", won together {together}")


def pair_text(a: Profile, b: Profile) -> tuple[str, str]:
    """(first segment, second segment). What the two share opens the first,
    so a long title is cut before it is."""
    return f"{shared_text(a, b)} | {side_text(a)}", side_text(b)
