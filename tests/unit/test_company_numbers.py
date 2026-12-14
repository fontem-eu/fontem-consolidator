"""Official numbers, and what clashes (company_numbers.py)."""
import pytest

from src.consolidator.company_numbers import contradiction, official_numbers

AMARANTE, OTHER = "831133772", "788678720"


@pytest.mark.parametrize("props,numbers", [
    ({"vat": "FR32831133772"}, {("FR", AMARANTE)}),
    ({"country": "FRA", "registered_as": "788 678 720"}, {("FR", OTHER)}),
    ({"country": "FRA", "registered_as": "788678721"}, set()),       # fails its check
    ({"country": "FRA", "registered_as": "356000000"}, {("FR", "356000000")}),
    ({"country": "BEL", "registered_as": "403170701"}, {("BE", "0403170701")}),
    ({"country": "BEL", "vat": "BE 403.170.701"}, {("BE", "0403170701")}),
    ({"country": "FIN", "vat": "FI01120389", "registered_as": "0112038-9"}, {("FI", "01120389")}),
    ({"vat": "SE556012579001"}, {("SE", "5560125790")}),
    ({"vat": "PT500697256"}, {("PT", "500697256")}),
    ({"country": "CZE", "registered_as": "45274649"}, {("CZ", "45274649")}),
    ({"country": "CZE", "registered_as": "99414376"}, set()),        # no IČO starts with 9
    ({"country": "LVA", "registered_as": "40003032949"}, {("LV", "40003032949")}),
    ({"country": "DNK", "vat": "DK24256790", "registered_as": "24256790"}, set()),
    ({"country": None, "vat": None}, set()),
])
def test_the_numbers_a_record_surely_carries(props, numbers):
    assert official_numbers(props) == numbers


def test_what_clashes():
    assert contradiction({("FR", AMARANTE), ("FR", OTHER)}) == ("FR", OTHER, AMARANTE)
    for slip in (("508771323", "508713323"), ("980047471", "980474710"),
                 ("510728189", "510772889")):     # Dräger, Olympus, ITEN: all in Portugal
        assert contradiction({("PT", number) for number in slip}) is None
    assert contradiction({("FR", AMARANTE), ("BE", "0403170701")}) is None
    assert contradiction(set()) is None
