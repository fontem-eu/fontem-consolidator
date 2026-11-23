"""Which "VATs" are VATs: the label filter of the same-name training data.

Values are from prod tender notices, 2026-11-23: each pair is one firm whose
VAT field also held another number.
"""

import pytest

from ml.vat_check import real_vat


@pytest.mark.parametrize("vat", [
    "ESB63682850", "ESA41050113", "ESG01019124",  # Spanish CIFs
    "PL5252191781", "PL5242811785",               # Polish NIPs
    "IT09600400965", "PT503552461", "BE0439126918",
    "DE219056708",                                # no check here: format passes
])
def test_real_vats_pass(vat):
    assert real_vat(vat)


@pytest.mark.parametrize("not_vat", [
    "ES300110627",   # a TED code in Medela's VAT field
    "PL0000094176",  # a KRS court-register number in Aesculap Chifa's
    "PL0000122456",  # HORIBA ABX's
    "PT501455842",   # a wrong check digit
    None, "", "PL",
])
def test_other_numbers_fail(not_vat):
    assert not real_vat(not_vat)
