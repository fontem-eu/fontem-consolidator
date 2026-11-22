"""Fuzzy-name guard: names that carry different numbers name different bodies.

Jaro-Winkler scores "SECTORUL 2 AL MUNICIPIULUI BUCURESTI" against
"SECTORUL 6 ..." at 0.978: one character apart. The Recovery Fund load of
2026-11-22 asserted 10 such pairs among the 73 it produced, and on the
shared graph 312 fuzzy edges failed this guard, 39 of a sample of 40 being
different bodies (housing communities at different house numbers, Prague
districts, Bucharest sectors, numbered special-purpose companies).
"""
from unittest.mock import AsyncMock, patch

import pytest

from src.consolidator.rules.base import Entity
from src.consolidator.rules.company.fuzzy import (
    FuzzyNameSameCountry,
    _numbers,
    _numbers_agree,
)
from tests.unit.test_fuzzy_name import _fake_driver


@pytest.mark.parametrize("a,b", [
    ("SECTORUL 2 AL MUNICIPIULUI BUCURESTI", "SECTORUL 6 AL MUNICIPIULUI BUCUREŞTI"),
    ('UAB "GG LTU S2"', 'UAB "GG LTU S22"'),
    ('UAB "GG LTU S1"', 'UAB "GG LTU S10"'),
    ("Tapa vald Tapa linn Lembitu pst 15 korteriühistu",
     "Tapa vald Tapa linn Lembitu pst 16 korteriühistu"),
    ("Městská část Praha 10", "Městská část Praha 1"),
    ("AGRUPAMENTO DE ESCOLAS N 2 DE BEJA", "AGRUPAMENTO DE ESCOLAS N 1 DE BEJA"),
    ("1 Wojskowy Szpital Kliniczny z Polikliniką SP ZOZ",
     "10 WOJSKOWY SZPITAL KLINICZNY Z POLIKLINIKĄ SP ZOZ"),
    ("ORG-0046", "ORG-0064"),
    # An enumerator with a space after the dot is part of the name.
    ("5. mateřská škola", "50. mateřská škola"),
    ("2. ScioŠkola Praha - základní škola, s.r.o.", "5. ScioŠkola Praha - základní škola, s.r.o."),
    ('SIA "Rīgas 1. slimnīca"', 'SIA "Rīgas 2. slimnīca"'),
    ("10 WOJSKOWY SZPITAL KLINICZNY Z POLIKLINIKĄ SP ZOZ",
     "4. Wojskowy Szpital Kliniczny z Polikliniką Sp. ZOZ"),
    ("BIEGE ABS 38 PFA 3.6 c/o SSF Ingenieure AG", "BIEGE ABS 38 PFA 3.4 c/o SSF Ingenieure AG"),
    # A number before the legal form is the name's; a prefix form is not a cut.
    ("Ann-Pol Inwestycje 8 Sp. z o.o.", "ANN-POL INWESTYCJE 18 Sp. z o.o."),
    ("Комфорт-828 ЕООД", "КОМФОРТ - 88 ЕООД"),
    ("ENERSUB 2 U.T.E. (ELECTREN, S.A. Y SYNEOX RAIL, S.L.)",
     "ENERSUB 1 U.T.E. (ELECTREN, S.A. Y SYNEOX RAIL, S.L.)"),
    ("Wspólnota Mieszkaniowa przy ul. Częstochowskiej nr 8 w Głuszycy",
     "Wspólnota Mieszkaniowa przy ul. Częstochowskiej nr 4 w Głuszycy"),
])
def test_different_numbers_are_different_bodies(a, b):
    assert not _numbers_agree(a, b)


@pytest.mark.parametrize("a,b", [
    # A lot or part the firm won, glued to its name by the notice: same firm.
    ("TEKNOSERVICE, S.L. Lote 16", "TEKNOSERVICE, S.L. Lote 1"),
    ("Neuca S.A.-cz.1", "NEUCA cz.12"),
    ("Część 2 - ELPIS TRADE SP. Z O.O.", "Część 5 - ELPIS TRADE SP. Z O.O."),
    ("Czesć 2 - ARCHIPLACE SPÓŁKA Z OGRANICZONĄ ODPOWIEDZIALNOŚCIĄ",
     "Czesć 3 - ARCHIPLACE SPÓŁKA Z OGRANICZONĄ ODPOWIEDZIALNOŚCIĄ"),
    ("Wykonawca nr 2: JM Data Sp. z o.o. Sp.k.", "Wykonawca nr 1: JM Data Sp. z o.o. Sp.k."),
    ("fournisseur 1 : theodore maison de peinture", "fournisseur 2 : theodore maison de peinture"),
    ("LOTE 1 - PACSA SERVICIOS URBANOS, S.L.", "LOTE 3 - PACSA SERVICIOS URBANOS, S.L."),
    # Found retracting on shared (2026-11-22): what else notices glue on.
    ("titulaire 3 ARCHEODUNUM", "titulaire 2 ARCHEODUNUM"),
    ("2) A.B.C TRANSPORT-TAXI BERNE", "1) A.B.C TRANSPORT-TAXI BERNE"),
    ("3. ORFIX Zakład Usługowy Bartosz Orfin", "6) ORFIX Zakład Usługowy Bartosz Orfin"),
    ("1.PreZero Service Wschód Sp. z o.o.", "2.PreZero Service Wschód Sp. z o.o."),
    ("1-s.a.s. Maison des Producteurs", "2-s.a.s. Maison des Producteurs"),
    ("LT03 SGS TECNOS SAU", "LT02 SGS TECNOS SAU"),
    ("Classement offre : 10 - MILD BATIMENT", "Classement offre : 4 - MILD BATIMENT"),
    ("1re position: Sogea Nord Hydraulique", "3e position: Sogea Nord Hydraulique"),
    ("vadex - aTTRIBUTAIRE du 2ème rang", "vadex - aTTRIBUTAIRE du 3ème rang"),
    ("Lot D+ Contract 3: Midland Warmer Homes CLG", "Lot D Contract 11: Midland Warmer Homes CLG"),
    ("IMMITIS Sp. z o.o. (Zadanie nr 2)", "IMMITIS Sp. z o.o. (Zadanie nr 25)"),
    ("FARMACOL-LOGISTYKA Sp. z o.o.-zadanie 20", "FARMACOL-LOGISTYKA Sp. z o.o.- zadanie 2"),
    ("Mercator Medical Kft. (szerződéses érték: 621 000 000 HUF)",
     "Mercator Medical Kft. (szerződéses érték: 264 000 000 HUF)"),
    ("MedTronic Italia SpA (70 % fornitura)", "MedTronic Italia SpA (30 % fornitura)"),
    ("Fresenius Medical Care Polska S.A., ul. Krzywa 13, 60-118 Poznań",
     "FRESENIUS MEDICAL CARE POLSKA SA, ul. KRZYWA 13, 0-118 POZNAŃ"),
    ("EL PASO 2000 TECHNOLOGY. S.L.", "EL PASO 2.000 TECHNOLOGY, S.L.U."),
    # Found on prod (2026-11-22): what follows the legal form, registration
    # numbers written into the name, ranks after the word.
    ("Aesculap Chifa  Sp. z o.o. ul. Tysiąclecia 14,64-300 Nowy Tomyśl",
     "Aesculap Chifa Sp. z o.o. ul. Tysiąclecia 64 64-300 Nowy Tomyśl"),
    ("Bialmed Sp. z o.o. ul. M. Konopnickiej 12a 12-2320 Biała Piska",
     "Bialmed sp. z o.o, ul. M. Konopnickiej 11a, 12-230 Biała Piska"),
    ("„Аквахим” АД, ЕИК200984964", "„Аквахим“ АД ЕИК: 200984064"),
    ("Мениджмънт Бизнес Машин ООД, ЕИК 00070892", "„Мениджмънт Бизнес Машин“ ООД, ЕИК 000708921"),
    ("DB Fahrwegdienste GmbH zuzüglich 42 weiterer Auftragnehmer",
     "DB Fahrwegdienste GmbH zuzüglich 41 weiterer Auftragnehmer"),
    ("id formation, titulaire de rang 5, candidat individuel",
     "id Formation, titulaire de rang 1, candidat individuel"),
    ("Bieter 01", "Bieter 1"),
    ("France Telecom (3ème attributaire) Agence Entreprise Nord",
     "France Telecom (2ème attributaire) Agence Entreprise Nord"),
    ("Provence TPMR 2ème Titulaire", "Provence TPMR 3ème titulaire"),
    ("Generazioni Società Cooperativa Sociale ONLUS (2° in graduatoria)",
     "Generazioni Società Cooperativa Sociale ONLUS (3° in graduatoria)"),
    ("Perceel 1 — Truckland Noord-Holland BV", "Perceel 3 — Truckland Noord-Holland BV"),
    ("Sonda W. Makowski i Wspólnicy Spółka Jawna, ul. Poznańska 82B, 62-080",
     "SONDA W.Makowski i Wspólnicy Spółka Jawna ul. Poznańska 62B, 62-080"),
    # One side only adds an address: left to the score.
    ("Sanofi-Aventis Sp. z o.o., ul. Bonifraterska 17, 00-203",
     "Sanofi-Aventis Sp. z o.o., ul. Bonifraterska 17,"),
    # No number on one side, or none at all.
    ("Österreichische Post AG", "Österreichische Post Aktiengesellschaft"),
    ("ADIF 2", "ADMINISTRADOR DE INFRAESTRUCTURAS FERROVIARIAS"),
])
def test_lots_addresses_and_absent_numbers_pass(a, b):
    assert _numbers_agree(a, b)


def test_leading_zeros_are_dropped_but_the_number_kept():
    assert _numbers("ORG-0046") == {"46"}
    assert _numbers("Lote 16 - Acme 3") == {"3"}
    assert _numbers("notifié le 7/03/2012 à TPPL") == _numbers("notifié le 7/3/2012 à TPPL")


@pytest.mark.asyncio
async def test_find_candidates_drops_a_pair_with_different_numbers():
    rule = FuzzyNameSameCountry()
    entity = Entity("Company", "gmr-A",
                    {"name": "SECTORUL 2 AL MUNICIPIULUI BUCURESTI", "country": "ROU"})
    recs = [
        {"node": {"gmr_id": "gmr-B", "name": "SECTORUL 6 AL MUNICIPIULUI BUCUREŞTI",
                  "country": "ROU"}, "score": 9.0},
        {"node": {"gmr_id": "gmr-C", "name": "Sectorul 2 al Municipiului Bucuresti",
                  "country": "ROU"}, "score": 9.0},
    ]
    with patch("src.consolidator.neo4j.client.get_driver",
               AsyncMock(return_value=_fake_driver(recs))):
        out = await rule.find_candidates(entity)
    assert [c.entity.id for c in out] == ["gmr-C"]
