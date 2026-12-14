"""The official numbers that surely name a company, and whether they clash.

``conflict.find_conflict`` compares the two ends of a pair. A SAME_AS class
is read whole: A is like B and B like C, and A and C may be two companies
though nobody ever compared them. 836 of the 24,652 classes in prod that
could be checked held two (2026-12-14; fontem-api's data-quality check
``consistency.same_as_class_is_one_company``, which this follows).

Compared are the countries whose VAT number is the register number
(``identifiers.register_number_in_vat``). A buyer types these in, so a
number counts only when its check digit holds, and two that differ by a slip
of the keys are no contradiction: "Dräger Portugal" is 508771323 and, in one
notice, 508713323.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from rapidfuzz.distance import Levenshtein

from src.consolidator import identifiers

Number = tuple[str, str]


def _luhn(number: str) -> bool:
    total = 0
    for i, digit in enumerate(reversed(number)):
        n = int(digit) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _weighted(number: str, weights: Iterable[int]) -> int:
    return sum(int(d) * w for d, w in zip(number, weights))


def _czech(number: str) -> bool:
    return number[0] != "9" and (
        (11 - _weighted(number[:7], range(8, 1, -1)) % 11) % 10 == int(number[7]))


def _portuguese(number: str) -> bool:
    return (11 - _weighted(number[:8], range(9, 1, -1)) % 11) % 11 % 10 == int(number[8])


#: Each register's published check, by VAT prefix.
_CHECK: dict[str, Callable[[str], bool]] = {
    "BE": lambda n: 97 - int(n[:8]) % 97 == int(n[8:]),
    "CZ": _czech,
    "FI": lambda n: _weighted(n, (7, 9, 10, 5, 8, 4, 2, 1)) % 11 == 0,
    "FR": _luhn,
    "LV": lambda n: _weighted(n, (9, 1, 4, 8, 3, 10, 2, 5, 7, 6, 1)) % 11 == 3,
    "PT": _portuguese,
    "SE": _luhn,
}
#: La Poste: the one SIREN that fails the check INSEE gives the others.
_EXEMPT = frozenset({("FR", "356000000")})


def _sure(prefix: str, number: str | None) -> bool:
    return number is not None and (
        (prefix, number) in _EXEMPT or _CHECK[prefix](number))


def official_numbers(props: Mapping[str, Any]) -> frozenset[Number]:
    """The (VAT prefix, register number) pairs a record surely carries, from
    its VAT and its register number."""
    found = set()
    embedded = identifiers.register_number_in_vat(props.get("vat"))
    if embedded and _sure(*embedded):
        found.add(embedded)
    for prefix in identifiers.vat_prefixes(props.get("country")):
        if prefix in _CHECK:
            number = identifiers.register_number_as_in_vat(prefix, props.get("registered_as"))
            if _sure(prefix, number):
                found.add((prefix, number))
    return frozenset(found)


def _slip(a: str, b: str) -> bool:
    """Two strokes of the keys apart: digits swapped, or one too many here
    and one too few there (Olympus Iberia: 980047471 and 980474710)."""
    return Levenshtein.distance(a, b, score_cutoff=2) <= 2


def contradiction(numbers: Iterable[Number]) -> tuple[str, str, str] | None:
    """(prefix, one, another) that cannot both be one company's, or None."""
    by_prefix: dict[str, set[str]] = defaultdict(set)
    for prefix, number in numbers:
        by_prefix[prefix].add(number)
    for prefix in sorted(by_prefix):
        held = sorted(by_prefix[prefix])
        for i, one in enumerate(held):
            for another in held[i + 1:]:
                if not _slip(one, another):
                    return prefix, one, another
    return None
