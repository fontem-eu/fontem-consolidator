"""The name lane's judgement, on names taken from real contract winners."""
from src.consolidator.wikidata import names

THRESHOLD = 0.92


def _best(name, labelled):
    return names.best(names.normalise(name), labelled, THRESHOLD)


def test_legal_forms_do_not_count():
    assert _best("Chiesi farmaceutici", [("Q1", "Chiesi Farmaceutici S.p.A.")])[0] == "Q1"
    assert _best("KDB Bank Magyarország Zrt.", [("Q2", "KDB Bank (Magyarország) Zrt.")])[0] == "Q2"


def test_numbers_must_agree():
    # 0.96 by Jaro-Winkler alone.
    assert _best("Hygiene 49", [("Q1", "Hygiene 29")]) is None
    assert _best("Hygiene 49", [("Q1", "Hygiene")]) is None


def test_two_items_that_close_is_no_match():
    assert _best("Rhône", [("Q1", "Rhône"), ("Q2", "Rhône")]) is None


def test_a_weak_runner_up_does_not_block():
    found = _best("Chiesi farmaceutici", [("Q3674566", "Chiesi Farmaceutici S.p.A."),
                                          ("Q113319607", "Biblioteca della Chiesi Farmaceutici")])
    assert found
    assert found[0] == "Q3674566"


def test_one_word_is_capped_below_a_full_name():
    norm = names.normalise("TRAPICO GmbH")
    assert names.score(norm, "Trapico", THRESHOLD) <= 0.93


def test_too_short_to_say_anything():
    assert names.score(names.normalise("GK SA"), "GK", THRESHOLD) == 0.0


def test_distant_names_do_not_match():
    assert _best("sarl florian", [("Q1", "Florian Sokağı")]) is None
    assert _best("Busch GmbH & Co. KG", [("Q1", "Busch-Berg")]) is None


def test_search_words_are_the_longest_three():
    norm = names.normalise("Przedsiębiorstwo Gospodarki Komunalnej i Mieszkaniowej Sp. z o.o.")
    words = names.search_words(norm)
    assert len(words) == 3
    assert all(len(w) >= 3 for w in words)
    assert "PRZEDSIĘBIORSTWO" in words
    assert not names.search_words(names.normalise("A B"))
