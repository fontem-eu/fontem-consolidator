"""fuzzy_name_same_country asserts only the same name.

Latvia's register load (prod, 2026-11-23) drew 57 fuzzy assertions and 15
were two companies; two more were doubtful. All 57 scored >= 0.97, so the
score could not tell them apart. What the correct ones differed in was the
legal form, quotes, case or diacritics; what the wrong ones differed in was
a letter or a word ("GP" / "GPT", "M" / "MF"), a legal form ("AS" / "SIA",
an Estonian "OÜ"), or their register numbers. The pairs here are those 57,
names as prod held them.
"""
# pylint: disable=protected-access
from unittest.mock import AsyncMock, patch

import pytest

from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.fuzzy import (
    NAMES_DIFFER_CONFIDENCE,
    SINGLE_TOKEN_CONFIDENCE,
    FuzzyNameSameCountry,
    ambiguous_name,
    bare_side,
    demotion_reason,
    review_cap,
)
from src.consolidator.rules.company.legal_forms import name_key, same_name
from tests.unit.test_fuzzy_name import _fake_driver

AUTO = FuzzyNameSameCountry.auto_merge_threshold

# The same company: legal form, quotes, case or diacritics apart.
SAME = [
    ('Sabiedrība ar ierobežotu atbildību "RĪGAS PSIHONEIROLOĢISKO SLIMNIEKU REHABILITĀCIJA"',
     "SIA “Rīgas Psihoneiroloģisko Slimnieku Rehabilitācija”"),
    ("Latvijas šķirnes dzīvnieku audzētāju savienība, Sabiedrība ar ierobežotu atbildību",
     "SIA “Latvijas Šķirnes dzīvnieku audzētāju savienība”"),
    ('Sabiedrība ar ierobežotu atbildību "VESELĪBAS CENTRS 4"',
     "VESELĪBAS CENTRS 4, Sabiedrība ar ierobežotu atbildību"),
    ('Sabiedrība ar ierobežotu atbildību "ACG NYSTROM Ltd"', "SIA “ACG Nystrom Ltd.”"),
    ("SIA ''ADI KARTES''", 'Sabiedrība ar ierobežotu atbildību "ADI KARTES"'),
    ('Sabiedrība ar ierobežotu atbildību "INŽENIERU BIROJS "BŪVE UN FORMA""',
     'SIA "Inženieru birojs "Būve un Forma""'),
    ('"Royal Canin Latvia" SIA', "SIA “Royal Canin Latvia”"),
    ('"A. PUNDURA KONSULTĀCIJU CENTRS" , SIA', "SIA “A.Pundura konsultāciju centrs”"),
    ("NAGLIS & ERR,", "SIA “Naglis & ERR”"),
    ('"AVE MTP" , SIA', 'SIA "AVE MTP"'),
    ("SPH Engineering, SIA", 'SIA "SPH Engineering"'),
    ('SIA "Dobeles enerģija"', "“Dobeles enerģija”, SIA"),
]

# Two companies, or not provably one: names apart by more than form.
DIFFERENT = [
    ('Sabiedrība ar ierobežotu atbildību "A Tehnika"',
     'Sabiedrība ar ierobežotu atbildību "AD TEHNIKA"'),
    ("Sabiedrība ar ierobežotu atbildību „GP Projects”",
     'Sabiedrība ar ierobežotu atbildību "GPT Projects"'),
    ('Sabiedrība ar ierobežotu atbildību "PRO-BALTIC"',
     'Sabiedrība ar ierobežotu atbildību "SL-PRO BALTIC"'),
    ('SIA "M Holding"', "SIA MF HOLDING"),
    ('SIA "M Holding"', "MX Holding SIA"),
    ('SIA "E-MANAGEMENT"', "SIA EV management"),
    ('SIA "E-MANAGEMENT"', "VE MANAGEMENT SIA"),
    ("AB Grupa SIA", "SIA SC GRUPA"),
    ('SIA "SP Dundaga"', 'SIA "DUNDAGA"'),
    ("Arck Holding SIA", "SIA ARK HOLDING"),
    ('SIA "ARIOLS LTD"', 'Sabiedrība ar ierobežotu atbildību "ARIOLS"'),
    # Doubtful: an Estonian OÜ against a Latvian SIA, a joint-stock company
    # against a limited one.
    ("Nova natura OÜ", "SIA Nova natura"),
    ("AS “Lauku Avīze”", 'SIA "LAUKU AVĪZE"'),
    # A typo is a different name too; these two were one company and wait
    # for a reviewer now.
    ("SIA “Dobeles neerģija”", 'SIA "Dobeles enerģija"'),
    ("SIA “Sladus gaļas kombināts”", 'SIA "SALDUS GAĻAS KOMBINĀTS"'),
]

# Same name, different register numbers: the identifier guard's to catch.
CONFLICTING = [
    ('Sabiedrība ar ierobežotu atbildību "A Tehnika"', {"registered_as": "40103381661"},
     'Sabiedrība ar ierobežotu atbildību "AD TEHNIKA"', {"vat": "LV44103082942"}),
    ('Sabiedrība ar ierobežotu atbildību "PRO-BALTIC"', {"vat": "LV40003850621"},
     'Sabiedrība ar ierobežotu atbildību "SL-PRO BALTIC"', {"registered_as": "40103912275"}),
    ('SIA "M Holding"', {"vat": "LV40203392939"},
     "SIA MF HOLDING", {"registered_as": "40203287299"}),
    ("AB Grupa SIA", {"registered_as": "40203308938"}, "SIA SC GRUPA", {"vat": "LV48503000026"}),
    ('SIA "SP Dundaga"', {"registered_as": "40203399481"}, 'SIA "DUNDAGA"',
     {"vat": "LV59003000631"}),
    ("Arck Holding SIA", {"vat": "LV40203389341"}, "SIA ARK HOLDING",
     {"registered_as": "40203542380"}),
    ('SIA "ARIOLS LTD"', {"registered_as": "42403028542"},
     'Sabiedrība ar ierobežotu atbildību "ARIOLS"', {"vat": "LV40002013387"}),
    ("MOOZ!, SIA", {"registered_as": "50003578531"}, 'SIA "MOOZ!"', {"vat": "LV40003272411"}),
    ('Sabiedrība ar ierobežotu atbildību "LAUKSAIMNIEKS"', {"registered_as": "44603000473"},
     "SIA Lauksaimnieks A.S.", {"vat": "LV40203731622"}),
]


def _node(name, **props):
    return {"name": name, "country": "LVA", **props}


@pytest.mark.parametrize("a,b", SAME)
def test_legal_form_quotes_case_and_diacritics_aside_it_is_one_name(a, b):
    assert same_name(a, b, "LVA")
    assert demotion_reason(_node(a, registered_as="40003069867"), _node(b)) is None


@pytest.mark.parametrize("a,b", DIFFERENT)
def test_names_apart_by_more_than_their_form_are_proposed(a, b):
    assert not same_name(a, b, "LVA")
    confidence, details = review_cap(_node(a), _node(b), 0.99)
    assert confidence == NAMES_DIFFER_CONFIDENCE < AUTO
    assert details["names_differ"] is True


@pytest.mark.parametrize("a,a_ids,b,b_ids", CONFLICTING)
def test_a_vat_and_a_register_number_that_disagree_are_two_companies(a, a_ids, b, b_ids):
    assert demotion_reason(_node(a, **a_ids), _node(b, **b_ids)) == "identifier_conflict"


@pytest.mark.asyncio
@pytest.mark.parametrize("a,a_ids,b,b_ids", CONFLICTING)
async def test_the_rule_skips_an_identifier_conflict(a, a_ids, b, b_ids):
    rule = FuzzyNameSameCountry()
    d = await rule.resolve(Entity("Company", "A", _node(a, **a_ids)),
                           Candidate(Entity("Company", "B", _node(b, **b_ids)),
                                     {"jw_similarity": 1.0}))
    assert d.action == "noop"
    assert d.details["skipped"] == "hard_id_conflict"


def test_a_form_is_only_a_form_in_its_own_country():
    """"SL", "SP", "AB" and "SC" are forms in Spain, Slovenia, Sweden and
    Romania. In Latvia they are part of the name."""
    assert name_key("SIA SC GRUPA", "LVA") == ("SCGRUPA", frozenset({"SIA"}))
    assert name_key("AB Grupa SIA", "LVA") == ("ABGRUPA", frozenset({"SIA"}))
    assert name_key("SC GRUPA SRL", "ROU") == ("GRUPA", frozenset({"SC", "SRL"}))
    assert name_key("Nova natura OÜ", "EST") == ("NOVANATURA", frozenset({"OU"}))
    # Initials only join into a form at the end of a name.
    assert name_key("A B Logistics", "SWE") == ("ABLOGISTICS", frozenset())


@pytest.mark.parametrize("a,b,country", [
    ("Quirón Prevención, S. L. U.", "QUIRÓN PREVENCIÓN S.L.U", "ESP"),
    ("Hiberus Tecnologías de la Información, S. L.",
     "HIBERUS TECNOLOGÍAS DE LA INFORMACIÓN S.L.", "ESP"),
    ("Telefonica Soluciones de Informatica S.A.U", "TELEFONICA SOLUCIONES DE INFORMATICA S.A.",
     "ESP"),
    ("P.P.H.U. Specjał Sp. zo.o.", "P.P.H.U. Specjał Sp. z. o.o.", "POL"),
    ("CT ALFA Sp. z .o.o.", "CT ALFA Sp. z o.o.", "POL"),
    ("J. Chodacki, A.Misztal Medica Sp.j.", 'J.CHODACKI,A.MISZTAL "MEDICA" SPÓŁKA JAWNA', "POL"),
    ("Medicus Spółka z ograniczoną odpowiedzialnością Spółka komandytowo- akcyjna",
     "Medicus Sp. z o.o. S.K.A.", "POL"),
    ("TPF Utilities NV", "TPF-Utilities S.A.", "BEL"),
    ("Berufsförderungswerk der Bauindustrie e. V.", "Berufsförderungswerk der Bauindustrie e.V.",
     "DEU"),
    ("BERLIN-CHEMIE Aktiengesellschaft", "Berlin-Chemie AG", "DEU"),
    ("ATOS IT SOLUTIONS AND SERVICES IBERIA, S.L.", "ATOS IT SOLUTIONS AND SERVICES IBERIA, S. L",
     "ESP"),
    ("THERMO FISHER DIAGNOSTICS, S.L.U", "THERMO FISHER DIAGNOSTICS S L U", "ESP"),
    ("TAKEDA FARMACEUTICA ESPAÑA, S.A.,", "TAKEDA FARMACEUTICA ESPAÑA, S,A,", "ESP"),
    ("STROJÍRNA OSLAVANY, spol. s r.o.", "Strojírna Oslavany, spol. s.r.o.", "CZE"),
    ("PLICHTA Sp. z o.o. Sp. kom.", "Plichta Sp. z o.o. Sp. k.", "POL"),
    ("FBG Fassler u. Bader Großküchentechnik GmbH", "FBG Fassler u. Bader Grossküchentechnik GmbH",
     "AUT"),
])
def test_spellings_of_one_form_are_one_form(a, b, country):
    """Initials written apart, dots in odd places, a Belgian form in Dutch
    and in French, the single-member S.A.U. of an S.A. (shared, 2026-11-23:
    pairs of one firm that would otherwise be demoted)."""
    assert same_name(a, b, country)


@pytest.mark.parametrize("a,b,country", [
    ("KONKRET Sp. z o.o., Sp. K.", "Konkret Sp. z o.o.", "POL"),
    ("Matthäi Bauunternehmen GmbH", "Matthäi Bauunternehmen GmbH & Co. KG", "DEU"),
    ("FG Holdings, LLC", "FG Holdings Ltd", "USA"),
    ("SARL CARS DELGRANGE", "SAS CAR DELGRANGE", "FRA"),
])
def test_two_legal_forms_are_two_legal_persons(a, b, country):
    """A limited partnership and its general partner, a GmbH and its GmbH &
    Co. KG: one name, two companies."""
    assert not same_name(a, b, country)


def test_placeholders_that_differ_in_their_lot_are_not_one_name():
    """Notice placeholders, not firms (shared, 2026-11-23). The number
    guard drops lot markers, so it passes them; the name must not."""
    a = {"name": "Los 17 Rahmenvereinbarungspartner 3", "country": "AUT"}
    b = {"name": "Los 40 Rahmenvereinbarungspartner 3", "country": "AUT"}
    assert demotion_reason(a, b) == "names_differ"


def test_the_same_name_is_asserted_whatever_it_scores():
    """J. Chodacki / J.CHODACKI scores 0.93 on the normalised names; the
    names are one name, which is what the score only approximates."""
    a = _node("J. Chodacki, A.Misztal Medica Sp.j.", country="POL", vat="PL6921008620")
    b = _node('J.CHODACKI,A.MISZTAL "MEDICA" SPÓŁKA JAWNA', country="POL", lei="2594X")
    confidence, _ = review_cap(a, b, 0.93)
    assert confidence == AUTO


# ── a bare name next to a firm of a group ───────────────────────────

PIERRE_FABRE = [
    {"name": "pierre fabre"}, {"name": "PIERRE FABRE SA", "lei": "969500JTOO1CD097BI59"},
    {"name": "Pierre Fabre Médicament", "lei": "969500ZZ6G6FQAMVA826"},
    {"name": "PIERRE FABRE DERMO-COSMETIQUE", "lei": "9695002RHFDWTBT9EU72"},
]


def test_a_bare_name_is_one_without_form_or_identifier():
    bare = {"name": "pierre fabre", "country": "FRA"}
    formed = {"name": "PIERRE FABRE SA", "country": "FRA", "lei": "969500JTOO1CD097BI59"}
    assert bare_side(bare, formed) is bare
    assert bare_side(formed, bare) is bare
    assert bare_side({**bare, "vat": "FR12345678901"}, formed) is None
    assert bare_side({"name": "PIERRE FABRE SAS", "country": "FRA"}, formed) is None


def test_a_bare_brand_several_firms_carry_is_ambiguous():
    """Shared, 2026-11-23: TED's "pierre fabre" supplying a hospital was
    asserted the holding PIERRE FABRE SA, one of seven Pierre Fabre firms."""
    bare = {"name": "pierre fabre", "country": "FRA"}
    formed = {"name": "PIERRE FABRE SA", "country": "FRA"}
    assert ambiguous_name(bare, formed, PIERRE_FABRE) == "ambiguous_bare_name"
    assert demotion_reason(bare, formed, ambiguity="ambiguous_bare_name") == "ambiguous_bare_name"


def test_how_notices_write_one_firm_is_no_evidence_of_another():
    """Relatives without an identifier, and what follows a legal form, are
    one firm written many ways (shared, 2026-11-23)."""
    bare = {"name": "MAN Truck & Bus Deutschland", "country": "DEU"}
    formed = {"name": "MAN Truck- & Bus Deutschland GmbH", "country": "DEU"}
    relatives = [
        {"name": "MAN Truck & Bus Deutschland GmbH - Verkauf Rostock"},
        {"name": "MAN Truck & Bus Deutschland GmbH - Region Süd", "vat": "DE129472468"},
        {"name": "MAN Truck & Bus Deutschland GmbH Standort Gr", "lei": "529900ABC"},
    ]
    assert ambiguous_name(bare, formed, relatives) is None


def test_a_name_firms_with_different_identifiers_carry_is_ambiguous():
    """Shared, 2026-11-23: seven "C.M.T. S.R.L." with seven LEIs; TED's
    one supplying a Lombard utility was asserted the one in Latina."""
    a = {"name": "C.M.T. SRL", "country": "ITA"}
    b = {"name": "C.M.T. SRL", "country": "ITA", "lei": "894500NU3ETCM0G61916"}
    relatives = [b, {"name": "C.M.T. S.R.L.", "lei": "815600F499BE312B1833"},
                 {"name": "CMT S.R.L.", "lei": "815600C1B55435266D13"}]
    assert ambiguous_name(a, b, relatives) == "homonym_firms"
    assert demotion_reason(a, b, ambiguity="homonym_firms") == "homonym_firms"


def test_one_firm_under_two_kinds_of_identifier_is_not_two_firms():
    a = {"name": "DECO MED S.R.L.", "country": "ITA"}
    b = {"name": "DECO MED S.R.L.", "country": "ITA", "vat": "IT00742230279"}
    relatives = [b, {"name": "DECO MED S.R.L.", "lei": "8156001F5AB980F09161"}, a]
    assert ambiguous_name(a, b, relatives) is None


def test_a_bare_name_only_its_own_firm_carries_is_not():
    bare = {"name": "CLECE FS", "country": "ESP"}
    formed = {"name": "CLECE FS S.A", "country": "ESP"}
    relatives = [bare, formed, {"name": "Clece FS, S.A.", "vat": "ESA80364243"},
                 {"name": "CLECE FS"}]
    assert ambiguous_name(bare, formed, relatives) is None
    assert demotion_reason(bare, formed) is None


@pytest.mark.asyncio
async def test_find_candidates_marks_a_bare_brand_from_its_relatives():
    rule = FuzzyNameSameCountry()
    entity = Entity("Company", "A", {"name": "pierre fabre", "country": "FRA",
                                     "name_clean": "pierrefabre"})
    other = {"gmr_id": "B", "name": "PIERRE FABRE SA", "country": "FRA"}
    driver = _fake_driver([{"node": other, "score": 9.0, "key": "B",
                            "relatives": PIERRE_FABRE}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(entity)
    assert out[0].context["ambiguous_name"] == "ambiguous_bare_name"
    d = await rule.resolve(entity, out[0])
    assert d.confidence < AUTO


@pytest.mark.asyncio
async def test_unread_relatives_fail_closed():
    """A pair whose relatives the store did not return is proposed."""
    rule = FuzzyNameSameCountry()
    entity = Entity("Company", "A", {"name": "CLECE FS", "country": "ESP"})
    other = {"gmr_id": "B", "name": "CLECE FS S.A", "country": "ESP"}
    driver = _fake_driver([{"node": other, "score": 9.0}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(entity)
    assert out[0].context["ambiguous_name"] == "relatives_unread"


@pytest.mark.parametrize("a,b", [
    ("Sanrosan, S. A.", "Sanrosan, S.A"),
    ("TECNOAMBIENTE, S.L.U.", "TECNOAMBIENTE, SLU"),
    ("Softronic Aktiebolag", "Softronic AB"),
])
def test_one_word_in_either_spelling_rests_on_one_token(a, b):
    """ "S. A." survives _normalise where "SA" does not, so one spelling
    reads as two words. Either order is one uncorroborated word (prod
    asserted these one way round on 2026-11-23 and the demotion scan,
    reading the other, demoted them)."""
    for x, y in ((a, b), (b, a)):
        confidence, details = review_cap(_node(x, country="ESP"), _node(y, country="ESP"), 1.0)
        assert confidence == SINGLE_TOKEN_CONFIDENCE < AUTO
        assert details["single_token_match"] is True
        assert demotion_reason(_node(x, country="ESP"), _node(y, country="ESP")) == "single_token"
