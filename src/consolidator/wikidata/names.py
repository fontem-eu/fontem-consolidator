"""Scoring a name against Wikidata labels — the name lane's whole judgement.

Pure. The consolidator's own name normalisation (legal forms in some thirty
languages) and Jaro-Winkler, with its guards, plus two of this lane's own:

  * numbers must agree — "Hygiene 49" is not "Hygiene 29" (0.96 by
    Jaro-Winkler alone, from a real contract winner);
  * one other item scoring as high is no match at all.

Calibrated on 2026-10-11 against 2,583 entities whose register number
already names their item: at THRESHOLD, 98% of the links name the right
item (companies and lobbyists 99%, authorities 91%), and 56% of those
entities get one by name alone.
"""
from __future__ import annotations

import re

from rapidfuzz.distance import JaroWinkler

from src.consolidator.rules.company.fuzzy import (
    SINGLE_TOKEN_CONFIDENCE,
    _normalise,
    _shared_prefix_ok,
)

#: Words asked of the full-text index: the longest three, at least three
#: characters each. Longer words are rarer, so they narrow the search most.
SEARCH_WORDS = 3
MIN_WORD = 3
#: A name shorter than this, once its legal form is gone, says too little.
MIN_NAME = 4

_NUMBERS = re.compile(r"\d+")


def normalise(name: str) -> str:
    return _normalise(name or "")


def search_words(norm: str) -> list[str]:
    words = {w for w in norm.split() if len(w) >= MIN_WORD and w.isalnum()}
    return sorted(words, key=lambda w: (-len(w), w))[:SEARCH_WORDS]


def score(norm: str, label: str, threshold: float) -> float:
    """How well one label matches the entity's normalised name, 0 to 1."""
    other = normalise(label)
    if len(norm) < MIN_NAME or len(other) < MIN_NAME:
        return 0.0
    if _NUMBERS.findall(norm) != _NUMBERS.findall(other):
        return 0.0
    if not _shared_prefix_ok(norm, other, threshold):
        return 0.0
    sim = JaroWinkler.normalized_similarity(norm, other)
    # One word is the whole evidence: the consolidator caps such matches
    # the same way, so a bare "SIEMENS" cannot score like a full name.
    if " " not in norm:
        sim = min(sim, SINGLE_TOKEN_CONFIDENCE)
    return sim


def best(norm: str, labelled: list[tuple[str, str]],
         threshold: float) -> tuple[str, float] | None:
    """The one item whose best label clears ``threshold``, or None.

    None as well when a second item clears it: two plausible items is a
    question, not an answer.
    """
    by_item: dict[str, float] = {}
    for qid, label in labelled:
        by_item[qid] = max(by_item.get(qid, 0.0), score(norm, label, threshold))
    above = sorted(((s, q) for q, s in by_item.items() if s >= threshold), reverse=True)
    if len(above) != 1:
        return None
    s, qid = above[0]
    return qid, s
