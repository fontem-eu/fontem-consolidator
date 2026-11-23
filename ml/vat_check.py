"""Is a canonical VAT a real VAT? Check digits for the countries where tender
notices put other numbers in the VAT field. Training labels only.

On one name, two "VATs" are often one VAT and some other identifier the
notice wrote there: Spain's ES300... codes next to real CIFs (Medela, GE
Healthcare), Poland's PL0000... court-register numbers next to real NIPs
(HORIBA, Edwards Lifesciences). Labelled "different", those are one firm.
A pair is only labelled by VAT when both numbers pass their country's check.
Countries without a check here pass on format alone.
"""

import re

_PL_WEIGHTS = (6, 5, 7, 2, 3, 4, 5, 6, 7)
_ES_CIF = re.compile(r"[ABCDEFGHJNPQRSUVW]\d{7}[0-9A-J]")
_ES_NIF = re.compile(r"\d{8}[A-Z]")
_ES_NIE = re.compile(r"[XYZ]\d{7}[A-Z]")


def _pl(digits: str) -> bool:
    if not re.fullmatch(r"\d{10}", digits):
        return False
    check = sum(int(d) * w for d, w in zip(digits, _PL_WEIGHTS)) % 11
    return check != 10 and check == int(digits[9])


def _it(digits: str) -> bool:
    if not re.fullmatch(r"\d{11}", digits):
        return False
    total = 0
    for i, ch in enumerate(digits[:10]):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return (10 - total % 10) % 10 == int(digits[10])


def _pt(digits: str) -> bool:
    if not re.fullmatch(r"\d{9}", digits):
        return False
    check = 11 - sum(int(d) * w for d, w in zip(digits[:8], range(9, 1, -1))) % 11
    return int(digits[8]) == (0 if check >= 10 else check)


def _be(digits: str) -> bool:
    return bool(re.fullmatch(r"[01]\d{9}", digits)) and 97 - int(digits[:8]) % 97 == int(digits[8:])


def _es(body: str) -> bool:
    return bool(_ES_CIF.fullmatch(body) or _ES_NIF.fullmatch(body) or _ES_NIE.fullmatch(body))


_CHECKS = {"PL": _pl, "IT": _it, "PT": _pt, "BE": _be, "ES": _es}


def real_vat(canonical: str | None) -> bool:
    """canonical: identifiers.canon_vat output, country prefix first."""
    if not canonical or len(canonical) < 4:
        return False
    check = _CHECKS.get(canonical[:2])
    return check(canonical[2:]) if check else True
