"""The text, folds and free labels an encoder is trained on (ml/)."""
import random

import pytest

from ml import build_label_set, build_name_variants, nif_holders
from ml.folds import component_folds
from src.consolidator.ml.pair_text import pair_text, side_text
from src.consolidator.ml.profile import Profile

ZARYS = Profile(
    name="ZARYS International Group sp. z o.o. sp. k.", country="POL",
    names=("ZARYS International Group sp. z o.o. sp. k.", "Zarys International Group"),
    identifiers={"vat": ["PL6481997718"]}, member_ids=("z1", "z2"), members=2,
    buyers={"b1": 3, "b2": 1}, cpv={"33140000": 4}, nuts={"PL229": 4}, years={"2024": 3, "2021": 1},
    contracts=4, titles=("Dostawa opatrunków",) * 5, cities=("Zabrze",), partners={"m1": 2})
MEDICUS = Profile(name="Medicus Sp. z o.o.", country="POL", member_ids=("m1",),
                  buyers={"b1": 1}, contracts=1, years={"2024": 1})


class TestPairText:
    def test_a_company_reads_name_first_then_what_it_sold(self):
        assert side_text(ZARYS) == (
            "ZARYS International Group sp. z o.o. sp. k. | also Zarys International Group"
            " | seat Zabrze | 4 contracts 2021-2024 | in PL229 | medical equipment/pharma"
            " | Dostawa opatrunków | Dostawa opatrunków | Dostawa opatrunków")

    def test_official_numbers_and_ids_are_never_shown(self):
        text = " ".join(pair_text(ZARYS, MEDICUS))
        assert not any(hidden in text for hidden in ("6481997718", "b1", "z1", "m1"))

    @pytest.mark.parametrize("name, read", [
        ("Aroma Limpa - Limpezas, SA (506645541)", "Aroma Limpa - Limpezas, SA ( )"),
        ("ST. JUDE MEDICAL ESPAÑA, S. A. (A-79658845)", "ST. JUDE MEDICAL ESPAÑA, S. A. ( )"),
        ("Acme Sp. z o.o. NIP 525-272-68-45", "Acme Sp. z o.o. NIP"),
        ("Екострой ЕООД ЕИК176393176", "Екострой ЕООД"),
        ("M i BM Ekspres OOD, office@example.com", "M i BM Ekspres OOD,"),
        ("Route 66 Bau GmbH 2019", "Route 66 Bau GmbH 2019")])
    def test_numbers_and_addresses_typed_into_a_name_are_taken_out(self, name, read):
        assert side_text(Profile(name=name)) == read

    def test_what_the_two_share_is_counted(self):
        assert pair_text(ZARYS, MEDICUS)[0].startswith(
            "shared buyers 1 of 1, shared tenders 0, won together 2 | ZARYS")

    def test_a_side_without_contracts_has_nothing_to_compare(self):
        first, second = pair_text(ZARYS, MEDICUS.without_context())
        assert first.startswith("no contracts to compare | ZARYS")
        assert second == "Medicus Sp. z o.o."


def _pair(a: str, b: str, country: str = "POL", **side) -> dict:
    return {"country": country, "a": {"ref": a, "name": a, **side}, "b": {"ref": b, "name": b}}


class TestComponentFolds:
    def test_pairs_joined_through_a_record_share_a_fold(self):
        chain = [_pair("1", "2"), _pair("3", "2"), _pair("3", "4")]
        others = [_pair(f"a{i}", f"b{i}") for i in range(12)]
        folds = component_folds(chain + others)
        assert len(set(folds[:3])) == 1
        assert set(folds) == {0, 1, 2, 3, 4}

    def test_a_cluster_member_joins_too(self):
        folds = component_folds([_pair("1", "2", member_ids=["1", "9"]), _pair("9", "5")]
                                + [_pair(f"a{i}", f"b{i}") for i in range(8)])
        assert folds[0] == folds[1]

    def test_the_same_number_in_two_countries_is_two_companies(self):
        folds = component_folds([_pair("1", "2"), _pair("1", "2", country="DEU")])
        assert folds[0] != folds[1]


@pytest.mark.parametrize("score, band", [
    (0.0, "0:0.2"), (0.2, "0.2:0.9"), (0.95, None), (1.0, "0.985:1"), (None, None)])
def test_a_pair_falls_in_the_band_of_its_score(score, band):
    bands = build_label_set.parse_bands("0:0.2=0.15,0.2:0.9=0.4,0.985:1=0.2")
    assert build_label_set.band_of(score, bands) == band


class TestNameVariants:
    FIRMS = {"PL1": {"Usługi Leśne Elitelas Sp. z o.o.", "Usługi Leśne Elitelsa Sp. z o.o."},
             "PL9871": {"Usługi Leśne Dębina Sp. z o.o."}}

    def test_two_names_under_one_number_are_a_match(self):
        (a, b, va, vb), = build_name_variants.matches(self.FIRMS, random.Random(1))
        assert {a, b} == self.FIRMS["PL1"]
        assert va == "PL1"
        assert vb == "PL1"

    def test_the_same_name_with_another_form_is_not_drawn(self):
        firms = {"PL1": {"Elitelas Sp. z o.o.", "„ELITELAS” sp.z o.o."}}
        assert not build_name_variants.matches(firms, random.Random(1))

    def test_a_number_mistyped_is_no_second_firm(self):
        firms = {"PL5271011366": {"Biokom Trade Sp. z o.o."},
                 "PL5271041366": {"Biokom Trade Lab Sp. z o.o."}}
        assert not build_name_variants.lookalikes(firms, random.Random(1))

    def test_a_consortium_and_a_name_under_two_numbers_are_left_out(self, tmp_path):
        path = tmp_path / "names.jsonl"
        path.write_text("\n".join(
            f'{{"c": "DEU", "v": "{v}", "n": "{n}"}}' for v, n in (
                ("DE111111111", "Nordbau GmbH"), ("DE222222222", "Nordbau GmbH"),
                ("DE333333333", "ARGE Nordbau / Suedbau"),
                ("DE333333333", "Suedbau GmbH"))), encoding="utf-8")
        firms = build_name_variants.read([str(path)])["DEU"]
        assert firms == {"DE333333333": {"Suedbau GmbH"}}


class TestNifHolders:
    """Pairs from BASE, holders as VIES gives them (2026-12-21)."""
    HOLDERS = {
        "1": "JUVEX V - EQUIPAMENTOS E SERVIÇOS LDA",
        "2": "JUVEX IV - EQUIPAMENTOS E SERVIÇOS LDA",
        "3": "FERREIRA & SOUSA LDA", "4": "FERREIRA & SOUSA LDA",
        "5": "LABORATORIO NACIONAL ENGENHARIA CIVIL",
        "6": "ASSOCIAÇÃO DOS TRABALHADORES DO LABORATORIO NACIONAL DE ENGENHARIA CIVIL",
        "7": "RED HAT PORTUGAL UNIPESSOAL LDA", "8": "ALTRONIX SISTEMAS ELECTRONICOS LDA"}

    @pytest.mark.parametrize("a, b, shown", [
        (("1", "Juvex V - Equipamentos e serviços Lda"),
         ("2", "JUVEX IV - EQUIPAMENTOS, LDA"), True),
        (("3", "Ferreira & Sousa, Lda."), ("4", "Ferreira & Sousa, Ld.ª"), True),
        (("5", "Laboratório Nacional de Engenharia Civil, I.P."),
         ("6", "Laboratório Nacional de Engenharia Civil"), False),  # its staff association's
        (("7", "Altronix"), ("8", "ALTRONIX SISTEMAS ELECTRÓNICOS, LDA"), False),
        (("8", "Altronix"), ("9", "Altronix, Lda"), False),  # 9 is no valid number
    ])
    def test_two_firms_only_when_each_number_is_the_named_firms(self, a, b, shown):
        sides = [{"ref": ref, "name": name} for ref, name in (a, b)]
        assert nif_holders.two_firms(*sides, self.HOLDERS) is shown

    def test_an_invalid_number_or_a_withheld_name_holds_nothing(self, tmp_path):
        path = tmp_path / "vies.jsonl"
        path.write_text('{"nif": "1", "valid": true, "name": "NOS COMUNICAÇÕES S A"}\n'
                        '{"nif": "2", "valid": false, "name": "---"}\n'
                        '{"nif": "3", "valid": true, "name": "---"}\n', encoding="utf-8")
        assert nif_holders.read(str(path)) == {"1": "NOS COMUNICAÇÕES S A"}
