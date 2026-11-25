"""Is this company name a joint bid -- a consortium, a temporary association,
several suppliers in one string -- rather than one firm?

A consortium is not its members: it answers to their numbers in notices,
and a buyer who types one member's VAT for it does not make it that member.
The register-number rule (rules/company/register_number.py) declines to
link such a name on a number; model v4 counts the sides of a pair that
name one (ml/features.py, "joint_sides").
"""

import re

from src.consolidator.ml.text import fold

#: Words that make a name a joint bid: a consortium answers to its
#: members' numbers, and a buyer who types one member's VAT for it does not
#: make the consortium that member. TED's "PS "Vanpro un Nordserviss"
#: biedrs SIA "Nordserviss"" carried SIA Vanpro's VAT (shared, 2026-11-23).
_CONSORTIUM_WORDS = frozenset("""
consortium konsortium konsorcijs konsorciumas konsorcjum konsorcium konsorcio
consorzio consorcio consorci groupement arge ute sdruzeni zdruzenie
biedrs biedri lideris partneris pilnsabiedriba personalsabiedriba
momentanee tijdelijke combinatie arbeitsgemeinschaft bietergemeinschaft
raggruppamento agrupamento agrupacion temporanea temporaneo asocierea
spolecniku zastoupena zastoupeny toimittajat
""".split())

#: First words that name a joint bid's form: a Latvian partnership (PS), a
#: Belgian société / association momentanée (SM, AM), tijdelijke
#: handelsvennootschap (THV) or tijdelijke maatschap (TM), an Italian
#: raggruppamento / associazione temporanea (RTI, RTC, ATI).
#: Prod, 2026-11-24: "SM VINCENT PIRONT - HD SYSTEMS - BESIX - WUST" carried
#: Vincent Piront's VAT.
_JOINT_BID_PREFIXES = frozenset({"ps", "sm", "am", "thv", "tm", "rti", "rtc", "ati"})

#: What a joint bid's name lists its members with, after the form: "SM
#: Balteau - Galère", "TM BAM INTERBUILD - GROVEN +". Without one the name
#: is a firm's own ("SM Base, SIA" -- prod, 2026-11-24).
_MEMBER_SEPARATORS = frozenset("-\u2013\u2014/+&")

#: Separators that list several suppliers in one name: a semicolon always
#: ("KPMG & ASSOCIADOS ...; GCI, Gestores ..."), a slash or plus between two
#: names that each carry a legal form ("Rovafysio Oy / Lapin
#: Liikuntaklinikka Oy"). A slash before a trading name stays one firm
#: ("Rauta-Tomi Oy / K-Rauta Kouvola"), and so does a bilingual form
#: ("Bayer SA/NV", "Avanade Belgium SPRL/BVBA"): a part that is only a
#: legal form names no firm.
_LIST_SEPARATOR = re.compile(r"[/+]")

#: Legal forms counted in one name: two joined by a conjunction make it two
#: firms (`SIA X un SIA Y`); two alone are one firm's ("SIA "Skonto Plan Ltd"").
_FORM_WORDS = frozenset("""
sia as uab ab oy oyj ky gmbh ag sro spzoo srl sa sas sarl sprl bv bvba nv cvba
ltd lda kft spa aps
""".split())
_CONJUNCTIONS = frozenset("un and und et ir ja och og en y e i a".split())


def _names_a_firm(part: str) -> bool:
    """A listed part with a legal form and a word of its own."""
    tokens = fold(part).split()
    return (any(t in _FORM_WORDS for t in tokens)
            and any(t not in _FORM_WORDS for t in tokens))



def _conjunction_between_forms(tokens: list[str]) -> bool:
    """`SIA X un SIA Y`: a conjunction after one legal form and before
    another -- not "Kick and Rush SA/NV", whose "and" is the firm's name."""
    forms = [i for i, t in enumerate(tokens) if t in _FORM_WORDS]
    return len(forms) >= 2 and any(
        t in _CONJUNCTIONS for t in tokens[forms[0] + 1:forms[-1]])



def _joint_bid_form(tokens: list[str], name: str) -> bool:
    """A joint-bid form first (SM, THV, PS ...), then its members listed."""
    return (bool(tokens) and tokens[0] in _JOINT_BID_PREFIXES and len(tokens) > 2
            and (any(ch in _MEMBER_SEPARATORS for ch in name)
                 or bool(_CONJUNCTIONS.intersection(tokens[1:]))))



def looks_like_consortium(props: dict) -> bool:
    """A joint bid's name: a consortium word, a joint-bid form as its first
    word, two legal forms joined by a conjunction, or several suppliers
    listed (a semicolon; a slash or plus between names with legal forms)."""
    name = props.get("name") or ""
    tokens = fold(name).split()
    return (bool(_CONSORTIUM_WORDS.intersection(tokens))
            or _joint_bid_form(tokens, name)
            or _conjunction_between_forms(tokens)
            or ";" in name
            or sum(_names_a_firm(part) for part in _LIST_SEPARATOR.split(name)) >= 2)
