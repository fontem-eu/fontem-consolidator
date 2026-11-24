"""Exact register-number match: two Companies one register number names
(gitops#782, Zucman Z15).

A national register loader (Z1's Latvian register, Z2's PL/EE/CZ/SK/CY)
mints companies that carry `registered_as`; GLEIF records carry it too,
with `registered_at` naming the register; TED and VIES carry a VAT that in
some countries IS the register number. Until this rule, `registered_as`
only ever blocked a merge (rules/conflict.py) -- nothing linked on it, so
a register company met its LEI record only through the name rules.

Two lanes find candidates, both through indexes:
- the same number in the same country ((registered_as, country) index);
- a VAT that embeds the number, either way (the vat index, or the
  (registered_as, country) index for the number a VAT embeds).

A pair is the same legal person when, in its country:
- `national_number`: the country's register number is one numbering space
  for every legal person (identifiers.national_register_number: LV, EE,
  CZ, SK, PL's KRS, BE, FI, SE, FR's SIREN, PT) and both carry it;
- `vat_embeds_register`: one's VAT is, by the tax authority's own rule,
  the other's register number (conflict.vat_register_agrees);
- `same_register`: anywhere else, both name the same register
  (`registered_at`, not a GLEIF placeholder) and the same number in it --
  "HRB 12345" exists at many German courts, so a number alone is not
  enough there.

It merges only when nothing says otherwise:
- two different LEIs are two legal entities (GLEIF's sub-funds share an
  umbrella's number; succession is SuccessorLeiMatch's): nothing;
- a fund or a branch often carries its umbrella's or head office's
  number: nothing;
- an annulled LEI record was issued in error: nothing;
- a strong identifier that disagrees (conflict.find_conflict): a flag;
- a number several LEIs carry: a flag on each of its LEI-less pairs, from
  either side;
- a joint bid's name (a consortium word, or two legal forms): a flag;
- two names that share no word (legal forms and generic words aside, a
  GLEIF record's other names included): a flag;
- on the VAT lane, whose number a buyer typed in, names that are not close
  (token-set ratio under VAT_NAME_CLOSENESS against any other name): a
  flag -- a group sibling's VAT keeps the brand. A register number is
  forever one person's, so this is most often a rename ("Lattelecom" is
  "Tet" since 2019) -- but TED's VATs are typed in by buyers, and a VAT
  copied from the wrong supplier looks exactly like a rename. Review it.
"""

import re

from neo4j import AsyncDriver
from rapidfuzz import fuzz

from src.consolidator import identifiers
from src.consolidator.ml.features import fold, parse
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.rules.conflict import (
    conflict_decision,
    find_conflict,
    vat_register_agrees,
)

#: GLEIF entity categories whose register number is often another
#: entity's: a sub-fund's umbrella, a branch's head office.
_BORROWED_NUMBER_KINDS = frozenset({"FUND", "BRANCH"})

#: The country a VAT prefix belongs to (only the prefixes whose VAT embeds
#: a register number reach this, and none of those has an alias).
_ISO3_BY_VAT_PREFIX = {prefix: iso3 for iso3, prefix in identifiers.ISO3_TO_VAT_PREFIX.items()}

#: A flag's confidence: under the 0.97 line the review queue keeps for
#: pairs nothing will merge on its own.
REVIEW_CONFIDENCE = 0.95

#: How close (token-set ratio of the names' cores, any name against any
#: other) a typed-in VAT's name must be to the register's. A buyer who
#: types a group sibling's VAT keeps the brand: "Lonza Sales AG" carried
#: LONZA VERVIERS' Belgian VAT, "SRV Rakennus Oy" its parent SRV Yhtiöt
#: Oyj's (prod, 2026-11-24). 99 of 832 VAT-lane merges fell below 80 there,
#: most of them renames GLEIF records no former name for; those go to
#: review rather than merge.
VAT_NAME_CLOSENESS = 80

#: Words too common in company names to say two names are one firm's.
_GENERIC_WORDS = frozenset("""
group grupa grupe grupp holding holdings international services service
company trading consulting solutions systems management invest investments
capital partners europe european baltic baltics nordic latvia latvija
latvijas lietuva eesti estonia polska poland ceska czech slovakia slovensko
france belgium belgie finland suomi sverige sweden portugal spol
""".split())

_BY_NUMBER = """
MATCH (c:Company)
WHERE c.registered_as IN $forms AND c.country = $country AND c.gmr_id <> $self_id
RETURN c
"""

_BY_VAT = """
MATCH (c:Company)
WHERE c.vat IN $vats AND c.gmr_id <> $self_id
RETURN c
"""


def basis(a: dict, b: dict) -> str | None:
    """Why the register says `a` and `b` are one legal person, or None."""
    if vat_register_agrees(a, b):
        return "vat_embeds_register"
    country = a.get("country")
    if not country or country != b.get("country"):
        return None
    national = identifiers.national_register_number(country, a.get("registered_as"))
    if national is not None:
        if national == identifiers.national_register_number(country, b.get("registered_as")):
            return "national_number"
        return None
    register = a.get("registered_at")
    if (register and register == b.get("registered_at")
            and register not in identifiers.PLACEHOLDER_REGISTERS):
        number = identifiers.canon_registration_number(a.get("registered_as"))
        if number and number == identifiers.canon_registration_number(b.get("registered_as")):
            return "same_register"
    return None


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


def _names(props: dict) -> list[str]:
    aliases = props.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    return [n for n in (props.get("name"), *aliases) if n]


def _words(props: dict) -> set[str]:
    """Distinctive words, and each name's core run together ("4 a" ->
    "4a"), so a name made only of short or generic words still compares."""
    words: set[str] = set()
    for name in _names(props):
        core = parse(name)[1]
        words |= {w for w in core if len(w) >= 3 and w not in _GENERIC_WORDS}
        if core:
            words.add("".join(core))
    return words


def names_share_a_word(a: dict, b: dict) -> bool:
    """The two companies' names (and other names) share a distinctive word."""
    return bool(_words(a) & _words(b))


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


def _core(name: str) -> str:
    return " ".join(parse(name)[1])


def names_close(a: dict, b: dict) -> bool:
    """Some name of `a` and some name of `b` (other names included) are
    close by token-set ratio once legal forms are set aside."""
    return any(fuzz.token_set_ratio(_core(x), _core(y)) >= VAT_NAME_CLOSENESS
               for x in _names(a) for y in _names(b))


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


def _excluded(props: dict) -> str | None:
    if (props.get("entity_kind") or "").upper() in _BORROWED_NUMBER_KINDS:
        return "fund_or_branch"
    if (props.get("registration_status") or "").upper() == "ANNULLED":
        return "annulled_lei"
    return None


def _left_alone(a: dict, b: dict) -> str | None:
    """Why the pair is no business of this rule's, whatever its numbers."""
    excluded = _excluded(a) or _excluded(b)
    if excluded:
        return excluded
    lei_a, lei_b = identifiers.canon_lei(a.get("lei")), identifiers.canon_lei(b.get("lei"))
    if lei_a and lei_b and lei_a != lei_b:
        return "two_leis"
    return None


def _hold(a: dict, b: dict, why: str, leis: int) -> dict | None:
    """Why a pair the register links goes to review rather than merging."""
    if leis > 1:
        # From either side: the LEI record that meets a register company
        # must not merge it when another LEI carries the number too, or the
        # register company joins two LEIs into one cluster.
        return {"ambiguous": "number_on_several_leis"}
    if looks_like_consortium(a) or looks_like_consortium(b):
        return {"consortium": True}
    if not names_share_a_word(a, b):
        return {"names_differ": True}
    if why == "vat_embeds_register" and not names_close(a, b):
        # A VAT a buyer typed in: only a close name vouches for it.
        return {"names_differ": True, "typed_vat": True}
    return None


def _verdict(a: dict, b: dict, why: str | None, leis: int) -> tuple[str, dict]:
    """(action, details) for a pair without a conflicting identifier."""
    if why is None:
        return "noop", {"skipped": "no_shared_register"}
    skipped = _left_alone(a, b)
    if skipped:
        return "noop", {"skipped": skipped}
    hold = _hold(a, b, why, leis)
    return ("flag", hold) if hold else ("merge", {})


def _lookups(props: dict) -> list[tuple[str, dict]]:
    """The index lookups a company's number and VAT call for."""
    lookups = []
    country, number = props.get("country"), props.get("registered_as")
    if number and country:
        lookups.append((_BY_NUMBER, {"forms": identifiers.registered_as_forms(number, country),
                                     "country": country}))
        vats = identifiers.vats_embedding_register(country, number)
        if vats:
            lookups.append((_BY_VAT, {"vats": vats}))
    embedded = identifiers.register_number_in_vat(props.get("vat"))
    iso3 = _ISO3_BY_VAT_PREFIX.get(embedded[0]) if embedded else None
    if iso3:
        lookups.append((_BY_NUMBER, {"forms": identifiers.registered_as_forms(embedded[1], iso3),
                                     "country": iso3}))
    return lookups


class ExactRegisterNumberMatch(Rule):
    name = "exact_register_number_match"
    description = (
        "Two :Company nodes the same national register number names (the "
        "country's nationwide number, a VAT that embeds it, or the same "
        "number in the same register) → merge; funds, branches and two "
        "LEIs are left alone, a disagreeing identifier is flagged."
    )
    entity_types = {"Company"}
    # Below the identifiers that are issued one per entity (LEI/CIK/VAT,
    # 1.0), above GLEIF succession (0.98).
    confidence = 0.99
    action = "merge"

    async def applies(self, entity: Entity) -> bool:
        props = entity.properties
        return bool(props.get("registered_as") and props.get("country")
                    or identifiers.register_number_in_vat(props.get("vat")))

    async def _run(self, driver: AsyncDriver, query: str, **params) -> list[dict]:
        async with driver.session() as session:
            result = await session.run(query, **params)
            return [dict(record["c"]) async for record in result]

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        props = entity.properties
        found: list[dict] = []
        for query, params in _lookups(props):
            found += await self._run(driver, query, self_id=entity.id, **params)

        by_id: dict[str, dict] = {}
        for node in found:
            if node.get("gmr_id") and node["gmr_id"] not in by_id and basis(props, node):
                by_id[node["gmr_id"]] = node
        leis = {identifiers.canon_lei(n.get("lei"))
                for n in [props, *by_id.values()] if not _excluded(n)} - {None}
        return [Candidate(entity=Entity("Company", gid, node),
                          context={"basis": basis(props, node), "leis": len(leis)})
                for gid, node in by_id.items()]

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        a, b = entity.properties, candidate.entity.properties
        details = {"basis": candidate.context.get("basis") or basis(a, b),
                   "registered_as": a.get("registered_as"),
                   "candidate_registered_as": b.get("registered_as")}

        def decide(action: str, **extra) -> Decision:
            confidence = {"merge": self.confidence, "flag": REVIEW_CONFIDENCE}.get(action, 0.0)
            return Decision(
                rule_name=self.name, action=action, source_id=entity.id,
                target_id=candidate.entity.id, confidence=confidence,
                entity_type="Company", details={**details, **extra})

        conflict = find_conflict(entity, candidate)
        if conflict and details["basis"] is not None and not _left_alone(a, b):
            return conflict_decision(
                rule_name=self.name, entity=entity, candidate=candidate,
                confidence=REVIEW_CONFIDENCE, conflict=conflict,
                matched_property="registered_as")
        action, extra = _verdict(a, b, details["basis"], candidate.context.get("leis", 0))
        return decide(action, **extra)
