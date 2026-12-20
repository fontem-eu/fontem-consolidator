"""Fuzzy name rule — flag (:SAME_AS) candidates within the same country when
the normalised names are Jaro-Winkler-similar above the threshold.

Pipeline:
  1. Use the Company.name fulltext index to fetch candidate :Company nodes
     in the same country (cheap retrieval — we still cap to 20).
  2. Normalise both names: upper-case, drop legal-form suffixes (AB, GmbH,
     SAS, LLP, LTD, ...), drop punctuation, collapse whitespace.
  3. Compute Jaro-Winkler similarity on the normalised pair.
  4. Skip if hard identifiers disagree (different valid LEI / CIK / VAT) —
     those pairs are definitely different entities, no point flagging.
     Skip too when the names carry different numbers ("Sector 2" / "Sector
     6"): a number in a name is an identifier, not a typo.
  5. Emit :SAME_AS at the actual similarity score (not clamped) when
     sim >= settings.fuzzy_name_threshold.
  6. Assert (score >= auto_merge_threshold) only when the two names are
     the SAME name -- identical once legal form, punctuation, quotes,
     case and diacritics are set aside (legal_forms.same_name) -- no
     identifier conflicts (VAT against register number included, see
     conflict.vat_register_conflict), no other registered firm the
     name could mean (ambiguous_name: a bare brand of a group, homonym
     firms with their own LEIs), and the record was not just renamed
     (renamed_from: its name links were drawn under a far name). Every
     other pair is capped below the threshold, so it is proposed for
     review, never asserted.

Since 2026-12-20 (owner) the rule takes only the same name: pairs whose
names differ are ml_company_match's, which found more of them with fewer
false proposals (ml/README.md), and settings.fuzzy_propose_names_differ
brings the old path back. Its same-name path stays until a same-name model
matches it: ml_same_name_match runs beside it, ahead of it in the engine.

Why 6 (owner, 2026-11-23: "merged stuff has very low FPR"): Latvia's
register load drew 57 fuzzy assertions on prod and 15 were two companies
-- "A Tehnika" / "AD TEHNIKA", "GP Projects" / "GPT Projects", "M
Holding" / "MF HOLDING", "E-MANAGEMENT" / "VE MANAGEMENT" all score
>= 0.97, and Latvia's register keeps names that close apart on purpose.
What the 42 correct ones differed in was the legal form, quotes, case or
diacritics. The two typo variants among them ("Dobeles neerģija") now
wait for a reviewer, which is the price of the bar.
"""

import re

from loguru import logger
from rapidfuzz.distance import JaroWinkler

from src.config import settings
from src.consolidator import identifiers
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.rules.company.legal_forms import fold, name_key, name_words, same_name
from src.consolidator.rules.conflict import find_conflict

_LUCENE_SPECIAL = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')

# Legal-form tokens to strip before similarity (case-insensitive word-boundary).
# Keep this conservative — stripping too much causes different entities to look
# identical ("Acme AB" vs "Acme Ltd" should still compare as "ACME" = "ACME" → 1.0
# which is the correct call since hard-id conflict detection handles the
# "actually different legal entity" case).
# Alternation order matters — longer patterns FIRST so "S.A.R.L." wins over
# the shorter "S.A" prefix match.
#
# Cyrillic boilerplate is matched case-insensitively with an explicit flag
# block; Python's re only lowercases ASCII unless you opt in to Unicode.
_LEGAL_SUFFIX = re.compile(
    r"(?:"
    # Long forms first — they must win before short tokens like ТОВ / SIA / AS.
    # A missing entry here is NOT cosmetic: the unstripped boilerplate becomes
    # a shared prefix, and Jaro-WINKLER pays a bonus for shared prefixes, so
    # every company in that jurisdiction scores ~0.95 against every other. The
    # Latvian long form was absent and produced 29,204 edges, including
    # AR TEXTIL = ZABBIX at 0.953. `_shared_prefix_ok` is the structural
    # backstop for whatever is still missing from this list.
    r"(?i:ТОВАРИСТВО\s+З\s+ОБМЕЖЕНОЮ\s+ВІДПОВІДАЛЬНІСТЮ)|"       # UA LLC
    r"(?i:ОБЩЕСТВО\s+С\s+ОГРАНИЧЕННОЙ\s+ОТВЕТСТВЕННОСТЬЮ)|"      # RU LLC
    r"(?i:SPÓŁKA\s+Z\s+OGRANICZONĄ\s+ODPOWIEDZIALNOŚCIĄ)|"        # PL LLC long form
    r"(?i:SPÓŁKA\s+AKCYJNA)|"                                      # PL joint-stock
    r"(?i:SABIEDRĪBA\s+AR\s+IEROBEŽOTU\s+ATBILDĪBU)|"             # LV LLC
    r"(?i:AKCIJU\s+SABIEDRĪBA)|"                                   # LV joint-stock
    r"(?i:UŽDAROJI\s+AKCINĖ\s+BENDROVĖ)|"                         # LT LLC
    r"(?i:VIEŠOJI\s+ĮSTAIGA)|"                                     # LT public body
    r"(?i:AKCINĖ\s+BENDROVĖ)|"                                     # LT joint-stock
    r"(?i:SPOLEČNOST\s+S\s+RUČENÍM\s+OMEZENÝM)|"                  # CZ LLC
    r"(?i:AKCIOVÁ\s+SPOLEČNOST)|"                                  # CZ joint-stock
    r"(?i:SPOLOČNOSŤ\s+S\s+RUČENÍM\s+OBMEDZENÝM)|"                # SK LLC
    r"(?i:GESELLSCHAFT\s+MIT\s+BESCHRÄNKTER\s+HAFTUNG)|"          # DE LLC
    r"(?i:AKTIENGESELLSCHAFT)|"                                     # DE joint-stock
    r"(?i:SOCIETÀ\s+A\s+RESPONSABILITÀ\s+LIMITATA)|"              # IT LLC
    r"(?i:SOCIETÀ\s+PER\s+AZIONI)|"                               # IT joint-stock
    r"(?i:SOCIEDAD\s+(?:DE\s+)?RESPONSABILIDAD\s+LIMITADA)|"      # ES LLC
    r"(?i:SOCIEDAD\s+(?:LIMITADA|ANÓNIMA))|"                       # ES short-long
    r"(?i:SOCIEDADE\s+POR\s+QUOTAS)|"                             # PT LLC
    r"(?i:SOCIÉTÉ\s+(?:À|A)\s+RESPONSABILIT(?:É|E)\s+LIMIT(?:É|E)E)|"  # FR LLC
    r"(?i:SOCIÉTÉ\s+PAR\s+ACTIONS\s+SIMPLIFIÉE)|"                 # FR SAS long
    r"(?i:SOCIÉTÉ\s+ANONYME)|"                                     # FR SA long
    r"(?i:KORLÁTOLT\s+FELELŐSSÉGŰ\s+TÁRSASÁG)|"                    # HU LLC
    r"(?i:SOCIETATE\s+CU\s+R(?:Ă|A)SPUNDERE\s+LIMITAT(?:Ă|A))|"   # RO LLC
    r"(?i:БЪЛГАРСКО\s+ДРУЖЕСТВО\s+С\s+ОГРАНИЧЕНА\s+ОТГОВОРНОСТ)|"  # BG LLC
    r"(?i:ДРУЖЕСТВО\s+С\s+ОГРАНИЧЕНА\s+ОТГОВОРНОСТ)|"             # BG LLC (short)
    r"(?i:NAAMLOZE\s+VENNOOTSCHAP)|"                               # NL/BE NV
    r"(?i:BESLOTEN\s+VENNOOTSCHAP)|"                               # NL/BE BV
    r"(?i:OSAÜHING)|"                                               # EE LLC
    r"(?i:AKCIONARSKO\s+DRUŠTVO)|"                                 # RS/HR joint-stock
    r"(?i:DRUŠTVO\s+S\s+OGRANIČENOM\s+ODGOVORNOŠĆU)|"             # HR LLC
    # Short forms — word-boundary anchored
    r"\b(?:"
    # French / Romance
    r"SARL|S\.?A\.?R\.?L\.?|"
    r"S\.?A\.?S\.?|SAS|"
    r"SPRL|SRL|SPA|"
    # English/German/Nordic/Baltic
    r"GMBH|LTDA|LLP|LLC|LTD|"
    r"OYJ|ASA|APS|PLC|PTE|PTY|"
    r"S\.?A\.?|"
    r"AB|AG|AS|BV|INC|KFT|KG|KK|NV|OY|SE|SL|SLU|SP|UG|"
    # Baltic
    r"UAB|SIA|OÜ|"
    # Czech / Slovak
    r"S\.?R\.?O\.?|SRO|A\.?S\.?|"
    # Polish short
    r"SP\.?\s?Z\s?O\.?\s?O\.?|S\.?C\.?|"
    # Cyrillic short (Ukrainian ТОВ, Russian ООО)
    r")\.?\b|"
    r"(?i:\bТОВ\b)|(?i:\bООО\b)"
    r")",
    re.UNICODE,
)
_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def _lucene_sanitize(name: str) -> str:
    return _LUCENE_SPECIAL.sub(" ", name).strip()


def _normalise(name: str) -> str:
    s = name.upper()
    s = _LEGAL_SUFFIX.sub(" ", s)
    s = _PUNCT.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


#: Hard identifiers that corroborate a name match. A record carrying any
#: of them can be checked against its twin by find_conflict; a record
#: carrying none rests entirely on its name.
_HARD_IDENTIFIERS = ("lei", "vat", "cik", "registered_as")

#: Emitted instead of the raw similarity when a match rests on a single
#: shared token and neither side can be corroborated. Sits inside the
#: review band [fuzzy_name_threshold, auto_merge_threshold) and near its
#: floor, so these sort to the front of a queue ordered by ascending
#: confidence — which is where a reviewer should meet them first.
SINGLE_TOKEN_CONFIDENCE = 0.93

#: Emitted instead of the raw similarity when the names are close but not
#: the same name (legal_forms.same_name): a typo, an added or dropped
#: letter or word, another legal form. Inside the review band and below
#: auto_merge_threshold, so the pair is proposed and never asserted.
NAMES_DIFFER_CONFIDENCE = 0.96


def _has_hard_identifier(props: dict) -> bool:
    return any(props.get(k) for k in _HARD_IDENTIFIERS)


def _rests_on_one_token(norm_name: str, a_props: dict, b_props: dict) -> bool:
    """Does this match rest on a single word and nothing else?

    _normalise strips the legal form, so "Siemens AG" and a bare
    "Siemens" both become "SIEMENS" and score 1.0. That is right for
    "ALCON NV" / "ALCON" and wrong for a record that just says
    "Siemens", because Siemens Energy AG and Siemens Healthineers AG
    have been separately listed companies since 2020 and a bare brand
    token cannot tell you which one it meant.

    A hard identifier on both sides settles it — find_conflict already
    rejects the pair if they disagree, so agreement (or one-sided
    presence checked against the other's absence) is corroboration the
    name alone does not provide. With no identifier anywhere, one word
    is the entire evidence.
    """
    if " " in norm_name:
        return False
    return not (_has_hard_identifier(a_props) and _has_hard_identifier(b_props))


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _shared_prefix_ok(a: str, b: str, threshold: float) -> bool:
    """Reject pairs whose similarity rests on shared leading boilerplate.

    `_LEGAL_SUFFIX` is a wordlist, and a wordlist is never complete. When
    it misses a jurisdiction's long legal form, that form survives
    normalisation as a shared prefix on every company in the country — and
    because Jaro-*Winkler* adds a bonus for shared prefixes, the score goes
    UP the longer the boilerplate is. That is how one Latvian company was
    asserted identical to 1,333 others at ~0.95.

    So: when the two names share a long prefix, treat the prefix as
    boilerplate and require what FOLLOWS it to clear the bar on its own.

    A remainder that is empty on either side is the legitimate
    "name" vs "name + qualifier" case ("PI VINDIJA DD" vs
    "PI VINDIJA DD VARAZDIN") and is left to the main score.
    """
    lcp = _common_prefix_len(a, b)
    if lcp < settings.fuzzy_shared_prefix_guard_chars:
        return True
    rest_a, rest_b = a[lcp:].strip(), b[lcp:].strip()
    if not rest_a or not rest_b:
        return True
    return JaroWinkler.normalized_similarity(rest_a, rest_b) >= threshold


#: A lot / part / supplier number that tender notices glue to the supplier's
#: name ("TEKNOSERVICE, S.L. Lote 16", "Neuca S.A.-cz.1", "Część 2 -
#: ELPIS TRADE", "Wykonawca nr 2: JM Data", "fournisseur 1 : …"). It says
#: which part of a tender the firm won, not which firm it is, so it is
#: removed before numbers are compared.
_LOT_MARKER = re.compile(
    r"(?i)\b(?:lot(?:e|to|s)?|los|cz(?:ęść|eść|esc|esć)?|część|czesc|part(?:ie)?|"
    r"wykonawca\s+nr|fournisseur|titulaire|zadanie|pakiet|contract|bieter|perceel|"
    r"classement\s+offre)\b\.?\s*(?:(?:n[º°o]|nr)\.?\s*)?[:#\-–]?\s*\d+",
    re.UNICODE,
)
#: Other things a notice glues to a name that say nothing about which firm
#: it is, all seen on fuzzy pairs of one firm (shared, 2026-11-22):
#: - an enumerator opening the name: "2) TRANSPORTS EUROPEENS GRAND SUD",
#:   "6) ORFIX", "1.PreZero Service", "2-s.a.s. Maison des Producteurs" --
#:   not "N. " with a space: "5. mateřská škola" and "50. mateřská škola"
#:   are two kindergartens;
#: - a lot abbreviation: "LT03 SGS TECNOS SAU";
#: - a rank or position in the award: "1re position: Sogea", "aTTRIBUTAIRE
#:   du 2ème rang";
#: - an amount or share in brackets: "Mercator Medical Kft. (szerződéses
#:   érték: 621 000 000 HUF)", "MedTronic Italia SpA (70 % fornitura)";
#: - a Polish postcode, typos included: "ul. Krzywa 13, 60-118 Poznań" /
#:   "0-118 POZNAŃ", "05-410" / "04-410 Józefów".
_NOISE = re.compile(
    r"(?i)^\s*\d+\s*(?:\)|-(?=\s*\D)|\.(?=[^\s\d]))"
    r"|\blt\s?\d+\b"
    r"|\b\d+\s*(?:ère|ere|er|re|ème|eme|e|nd|rd|th)?\s*(?:position|rang)\b"
    r"|\b(?:rang|rank)\s*n?[°º]?\s*\d+"
    # An award ordinal: "France Telecom (3ème attributaire)", "Provence
    # TPMR 2ème Titulaire", "Generazioni … (2° in graduatoria)".
    r"|\b\d+\s*(?:ère|ere|er|re|ème|eme|e|°|º)?\s*"
    r"(?:attributaire|titulaire|in\s+graduatoria|classée?)\b"
    # A registration number the notice wrote into the name, typos and all:
    # "„Аквахим” АД, ЕИК200984964" / "ЕИК: 200984064", "NIP 527-…".
    r"|(?:\b|(?<=\W))(?:еик|eik|булстат|nip|regon|krs|ičo|ico|dič|dic|cif|nif|"
    r"p\.?\s?iva|vat|btw|kvk|cvr|hrb|hra|oib|uid)\b\.?\s*(?:no\.?|nr\.?|№)?\s*[:#-]?\s*"
    r"[a-z]{0,2}\d[\d\s./-]*\d"
    # "DB Fahrwegdienste GmbH zuzüglich 42 weiterer Auftragnehmer".
    r"|\b\d+\s+(?:weitere[rn]?|other|autres?)\b"
    r"|\([^()]*\d[^()]*(?:%|€|\beur\b|\bhuf\b|\bpln\b|\bczk\b|\bron\b|\bbgn\b|zł)[^()]*\)"
    r"|\b\d{1,2}\s?-\s?\d{3}\b",
    re.UNICODE,
)
#: A thousands separator inside a number: "EL PASO 2.000" is "EL PASO 2000".
_THOUSANDS = re.compile(r"(?<=\d)[.\u00a0 ](?=\d{3}(?!\d))")
_DIGITS = re.compile(r"\d+")
#: A legal form. Whatever a notice writes after it -- a street address, a
#: registration number, "zuzüglich 42 weiterer Auftragnehmer" -- is not the
#: firm's name: "Aesculap Chifa Sp. z o.o. ul. Tysiąclecia 14" and "… 64"
#: are one firm (prod, 2026-11-22). Token-bounded, dots optional.
_LEGAL_FORM = re.compile(
    r"(?i)(?<![\w.])(?:"
    r"sp\.?\s?z\s?o\.?\s?o\.?|spółka\s+akcyjna|spółka\s+z\s+ograniczoną\s+odpowiedzialnością|"
    r"spółka\s+(?:jawna|komandytowa|cywilna|partnerska)|"
    r"sp\.?\s?[kj]\.|s\.?a\.?u?|s\.?l\.?u?|s\.?r\.?l\.?|s\.?p\.?a\.?|s\.?a\.?s\.?u?|"
    r"sarl|eurl|gmbh|mbh|ag|kgaa|kg|e\.v\.|b\.v\.|n\.v\.|ltd\.?|limited|plc|"
    r"s\.?r\.?o\.?|a\.s\.|kft\.?|zrt\.?|nyrt\.?|d\.?o\.?o\.?|d\.d\.|lda\.?|"
    r"oyj?|a/s|aps|asa|ab|ehf|u\.?t\.?e\.?|"
    r"еоод|оод|еад|ад|α\.?ε\.?|ε\.?π\.?ε\.?|ι\.?κ\.?ε\.?"
    r")(?![\w])",
    re.UNICODE,
)
#: A legal form this close to the start is a prefix ("UAB GG LTU S2",
#: "SIA Rīgas 1. slimnīca"), and what follows it IS the name.
_PREFIX_CHARS = 4


def _name_part(name: str) -> str:
    """The name up to and including its first legal form that is not a
    prefix; the whole name when it has none. A number opening the name
    stays: "3. SWIETELSKY Magyarország Kft." / "2. …" are one firm, but
    "2. ScioŠkola Praha s.r.o." / "5. …" are two schools."""
    for match in _LEGAL_FORM.finditer(name):
        if match.start() >= _PREFIX_CHARS:
            return name[:match.end()]
    return name


def _numbers(name: str) -> set[str]:
    """The numbers in a name, leading zeros dropped ("7/03/2012" is
    "7/3/2012"), with what a notice glues to it (lot markers, enumerators,
    ranks, amounts, postcodes, registration numbers, anything after the
    legal form) left out."""
    text = _THOUSANDS.sub("", _name_part(name or ""))
    text = _NOISE.sub(" ", _LOT_MARKER.sub(" ", text))
    return {d.lstrip("0") or "0" for d in _DIGITS.findall(text)}


def _numbers_agree(name_a: str, name_b: str) -> bool:
    """Do two names that both carry numbers carry the same ones?

    Jaro-Winkler cannot tell "SECTORUL 2 AL MUNICIPIULUI BUCURESTI" from
    "SECTORUL 6 …" (0.978), "UAB GG LTU S2" from "… S22", or two housing
    associations at Lembitu pst 15 and 16 (0.992): one character apart is
    near-identical to it, and to a reader those are different bodies. The
    2026-11-22 Recovery Fund load asserted 10 such pairs among 73, and the
    shared graph held 605 fuzzy edges between names with different numbers
    (schools "N 1" / "N 2", hospitals "1" / "10 Wojskowy Szpital").

    A name with no number, or numbers one side only adds to the other
    ("Sanofi-Aventis Sp. z o.o., ul. Bonifraterska 17, 00-203" / "…
    Bonifraterska 17,"), is left to the score.
    """
    na, nb = _numbers(name_a), _numbers(name_b)
    if not na or not nb:
        return True
    return na <= nb or nb <= na


class FuzzyNameSameCountry(Rule):
    name = "fuzzy_name_same_country"
    description = (
        "Full-text candidate fetch + Jaro-Winkler similarity on normalised "
        "names (same country). Flags :SAME_AS above "
        f"{settings.fuzzy_name_threshold}; asserts only the same name (legal form, "
        "punctuation, quotes, case and diacritics aside) that no other registered "
        "firm carries. Pairs with disagreeing hard IDs are skipped."
    )
    entity_types = {"Company"}
    confidence = 0.95  # upper bound; emitted confidence is the actual Jaro-Winkler score
    action = "flag"
    # Canary on 1k Companies showed the band ≥0.97 to be exclusively
    # legal-form-stripped variants ("BAYARD" ↔ "Bayard SAS",
    # "SARL PROJARDIN" ↔ "PROJARDIN") — same entity, different
    # registration form. Below 0.97 the queue starts mixing in
    # parent/subsidiary cases ("Mercedes-Benz Leasing" ↔ "Mercedes-Benz
    # AG") which are NOT mergeable. Auto-merge top tier; flag the rest.
    auto_merge_threshold = 0.97

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    # The retrieval / normalisation / scoring pipeline keeps every
    # intermediate (sanitized, threshold, normalised pair, similarity)
    # readable on one screen; splitting it would just push the locals
    # behind helper boundaries.
    async def find_candidates(self, entity: Entity) -> list[Candidate]:  # pylint: disable=too-many-locals
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable rather than a name
        # already bound at import time.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        sanitized = _lucene_sanitize(entity.properties["name"])
        if not sanitized:
            return []
        async with driver.session() as session:
            try:
                result = await session.run(
                    """
                    CALL db.index.fulltext.queryNodes('company_name_ft', $search_text)
                    YIELD node, score
                    WHERE node.gmr_id <> $self_id
                      AND node.country = $country
                    RETURN node, score
                    LIMIT 20
                    """,
                    search_text=sanitized,
                    self_id=entity.id,
                    country=entity.properties["country"],
                )
                records = [record async for record in result]
            # Ephemeral test DBs may not have the company_name_ft fulltext
            # index — log + treat as "no candidates" rather than aborting.
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("fuzzy_name: fulltext query failed: {}", exc)
                return []

        threshold = settings.fuzzy_name_threshold
        norm_self = _normalise(entity.properties["name"])
        # Too short to discriminate — see settings.fuzzy_min_distinctive_chars.
        if len(norm_self) < settings.fuzzy_min_distinctive_chars:
            return []

        out: list[Candidate] = []
        for rec in records:
            props = dict(rec["node"])
            sim = _similarity_kept(entity.properties, norm_self, props, threshold)
            if sim is None:
                continue
            out.append(
                Candidate(
                    entity=Entity("Company", props["gmr_id"], props),
                    context={"jw_similarity": sim, "raw_score": float(rec["score"])},
                )
            )
        await _mark_ambiguous_names(driver, entity, out)
        await _mark_renamed(driver, entity, out)
        return out

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        # If the two nodes disagree on a canonicalisable hard identifier,
        # they are definitely different entities. Skip without writing.
        if find_conflict(entity, candidate) is not None:
            return Decision(
                rule_name=self.name,
                action="noop",
                source_id=entity.id,
                target_id=candidate.entity.id,
                confidence=0.0,
                entity_type="Company",
                details={
                    "skipped": "hard_id_conflict",
                    "jw_similarity": candidate.context.get("jw_similarity"),
                },
            )
        sim = float(candidate.context.get("jw_similarity", 0.0))
        confidence, details = review_cap(
            entity.properties, candidate.entity.properties, sim,
            ambiguity=candidate.context.get("ambiguous_name"),
            renamed=candidate.context.get("renamed_from"),
        )
        return Decision(
            rule_name=self.name,
            action="flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=confidence,
            entity_type="Company",
            details=details,
        )


def _similarity_kept(entity: dict, norm_self: str, other: dict, threshold: float) -> float | None:
    """The pair's Jaro-Winkler score if the rule takes it on; None if it
    passes it over (too short, a name that differs, other numbers)."""
    norm_other = _normalise(other.get("name") or "")
    if len(norm_other) < settings.fuzzy_min_distinctive_chars:
        return None
    sim = JaroWinkler.normalized_similarity(norm_self, norm_other)
    # The same name needs no score: what the score and the shared-prefix
    # guard stand in for is the question it answers.
    if not same_company_name(entity, other):
        # Names that differ are ml_company_match's (owner, 2026-12-20): it beat
        # this path on every comparison since 2026-11-23.
        if not settings.fuzzy_propose_names_differ:
            return None
        if sim < threshold or not _shared_prefix_ok(norm_self, norm_other, threshold):
            return None
    if not _numbers_agree(entity["name"], other.get("name") or ""):
        return None
    return sim


def same_company_name(a: dict, b: dict) -> bool:
    """legal_forms.same_name in `a`'s country. Lot markers stay part of
    the name here: without them "Los 17 Rahmenvereinbarungspartner 3" and
    "Los 40 Rahmenvereinbarungspartner 3" -- placeholders, not firms --
    read as one name (shared, 2026-11-23)."""
    return same_name(a.get("name") or "", b.get("name") or "", a.get("country"))


def bare_side(a: dict, b: dict) -> dict | None:
    """The side that is a bare name -- no legal form, no hard identifier
    -- when the other carries a legal form; None otherwise. "pierre fabre"
    from a tender notice next to "PIERRE FABRE SA" is one: the notice did
    not say which Pierre Fabre company it meant."""
    country = a.get("country")
    forms_a, forms_b = name_key(a.get("name") or "", country)[1], name_key(
        b.get("name") or "", country)[1]
    if not forms_a and forms_b and not _has_hard_identifier(a):
        return a
    if not forms_b and forms_a and not _has_hard_identifier(b):
        return b
    return None


def _clean(name: str) -> str:
    """What apoc.text.clean makes of a name, near enough: the sink's
    name_clean, used when a node does not carry it."""
    return re.sub(r"[\W_]+", "", fold(name)).lower()


def relatives_prefix(a: dict, b: dict) -> str:
    """The name_clean prefix a pair's relatives are read by: the shorter
    of the two, so a bare name finds the firms that extend it."""
    return min((n.get("name_clean") or _clean(n.get("name") or "") for n in (a, b)), key=len)


#: A pair's relatives: companies in its country whose name_clean starts
#: with relatives_prefix. 50 is plenty to see a second firm. The hint is
#: not optional: left alone the planner seeks the country index and
#: filters every company of the country by prefix (shared, 2026-11-23:
#: 15 s for 100 names; with the hint, milliseconds).
RELATIVES_QUERY = """
UNWIND $rows AS row
CALL (row) {
  MATCH (x:Company)
  USING INDEX x:Company(name_clean)
  WHERE x.name_clean STARTS WITH row.prefix AND x.country = row.country
  WITH x LIMIT 50
  RETURN collect(x {.name, .lei, .vat, .cik, .registered_as}) AS relatives
}
RETURN row.key AS key, relatives
"""

#: The identifiers that tell homonym firms apart, as they are compared.
#: Register-issued only: VAT numbers come mostly from tender notices, and
#: two of them on one name are as often one firm mistyped as two firms
#: (shared, 2026-11-23: Janssen-Cilag Polska PL5222665719 / PL5122665719,
#: Fresenius Kabi CZ25135228 / CZ25135225, a REGON padded into a VAT).
_REGISTER_IDS = (("lei", identifiers.canon_lei), ("cik", identifiers.canon_cik),
                 ("registered_as", identifiers.canon_registration_number))


def _brand_family(bare: dict, formed: dict, relatives: list[dict]) -> bool:
    """A registered relative whose name is the bare name plus more words
    ("Pierre Fabre Médicament") or the bare name under another legal form
    than `formed`'s: the bare record could be that firm."""
    country = formed.get("country")
    words = name_words(bare.get("name") or "", country)[0]
    forms = name_key(formed.get("name") or "", country)[1]
    for rel in relatives:
        rel_words, rel_forms = name_words(
            _name_part(_LOT_MARKER.sub(" ", rel.get("name") or "")), country)
        if rel_words[:len(words)] != words:
            continue
        if len(rel_words) > len(words) or (rel_forms and rel_forms != forms):
            return True
    return False


def _homonym_firms(a: dict, b: dict, relatives: list[dict]) -> bool:
    """Relatives with the pair's very name and form whose register-issued
    identifiers name two firms -- two LEIs, two register numbers: the
    name alone cannot say which of them a record means."""
    country = a.get("country")
    key, forms = name_key(a.get("name") or "", country)
    forms = forms or name_key(b.get("name") or "", country)[1]
    seen: dict[str, set] = {prop: set() for prop, _ in _REGISTER_IDS}
    for rel in relatives:
        rel_key, rel_forms = name_key(_name_part(rel.get("name") or ""), country)
        if rel_key != key or (forms and rel_forms and rel_forms != forms):
            continue
        for prop, canon in _REGISTER_IDS:
            value = canon(rel.get(prop))
            if value:
                seen[prop].add(value)
    return any(len(values) > 1 for values in seen.values())


def ambiguous_name(a: dict, b: dict, relatives: list[dict]) -> str | None:
    """Why the same name may still not be the same firm, from the pair's
    relatives (RELATIVES_QUERY); None when nothing says so.

    - "ambiguous_bare_name": one side is a bare name (bare_side) and a
      registered relative extends it or carries it under another legal
      form. Shared, 2026-11-23: TED's "pierre fabre" supplying a hospital
      was asserted the holding PIERRE FABRE SA, one of six Pierre Fabre
      firms with an LEI.
    - "homonym_firms": firms with different LEIs or register numbers
      carry the name. Shared, 2026-11-23: a "C.M.T. SRL" supplying a
      Lombard utility was asserted the "C.M.T. SRL" of Latina, one of
      seven with an LEI.

    Only relatives carrying a hard identifier are evidence: tender notices
    write one firm many ways ("MAN Truck & Bus Deutschland GmbH - Verkauf
    Rostock", "AXA FRANCE IARD représenté par …"), and what a notice
    writes after the legal form is dropped (_name_part)."""
    registered = [r for r in relatives if _has_hard_identifier(r)]
    bare = bare_side(a, b)
    if bare is not None and _brand_family(bare, b if bare is a else a, registered):
        return "ambiguous_bare_name"
    if _homonym_firms(a, b, registered):
        return "homonym_firms"
    return None


async def read_relatives(session, rows: list[dict]) -> dict[str, list[dict]]:
    """{row key: relatives} for rows of key, prefix (relatives_prefix) and
    country. A row the store did not answer is absent."""
    result = await session.run(RELATIVES_QUERY, rows=rows)
    out: dict[str, list[dict]] = {}
    async for rec in result:
        if rec.get("key") is not None:
            out[rec["key"]] = list(rec.get("relatives") or [])
    return out


#: The links that say what a record was called when they were drawn: this
#: rule's own, made between names it asserts or proposes. Not the ML rule's,
#: which links reordered and abbreviated names on purpose ("Zakład Usług
#: Leśnych Tadeusz Cichoń" / "Tadeusz Cichoń – Zakład Usług Leśnych") and
#: real renames ("Manvia" / "Mota-Engil ATIV"): 2,148 such links on prod,
#: 2026-12-20, nearly all right.
NAME_LINK_METHODS = ("fuzzy_name_same_country",)

#: The names of the companies an entity is linked to by name, either way.
NAME_LINKS_QUERY = """
MATCH (e:Company {gmr_id: $id})-[link:SAME_AS]-(n:Company)
WHERE coalesce(link.method, link.rule) IN $methods AND n.gmr_id <> $id
RETURN DISTINCT n.name AS linked_name
LIMIT 200
"""


def renamed_from(entity: dict, linked_names: list[str]) -> str | None:
    """A name the entity's name links were drawn under and its own name is
    now far from -- not the same name, and too far apart for the rule to
    propose the pair; None when there is none.

    A record found by its VAT number takes the name of the last notice
    that named it, and some notices pair one firm's name with another's
    number. On 2026-12-09 prod's HUS-yhtymä (HUS's VAT, FI15675350) was
    called "Siemens Healthcare" for some hours, and the rule linked it to
    four Siemens Healthcare records; Philips Polska's record (its VAT
    PL5260210955) went through the same, and joined Philips and Siemens
    Healthcare in Poland into one company. Links drawn under the old name
    stay when the name changes, so the next assertion under the new name
    joins two firms.
    """
    for other in linked_names:
        if other and names_far_apart(entity.get("name") or "", other, entity.get("country")):
            return other
    return None


def names_far_apart(name_a: str, name_b: str, country: str | None) -> bool:
    """Too far apart for this rule to propose the pair: not the same name
    (legal_forms.same_name in `country`), and below fuzzy_name_threshold
    once normalised, with the words in either order.

    Word order is no evidence of two firms: Polish sole traders are
    written both ways ("Usługi Leśne Mirosław Świszcz" / "Mirosław Świszcz
    Usługi Leśne"), 8 of 60 far pairs sampled on prod (2026-12-20). Nor is
    a "name" that is only a number ("NL005033019B01" for Elsevier B.V.):
    it says nothing either way. Nor what a notice writes after the legal
    form (_name_part): an address, a branch, "– Partner konsorcjum" --
    4,610 pairs --different-only demoted on 2026-12-20 for that alone."""
    return all(_far(a, b, country) for a, b in (
        (name_a, name_b), (_name_part(name_a), _name_part(name_b))))


def _far(name_a: str, name_b: str, country: str | None) -> bool:
    if same_name(name_a, name_b, country):
        return False
    norm_a, norm_b = _normalise(name_a), _normalise(name_b)
    if _number_like(norm_a) or _number_like(norm_b):
        return False
    threshold = settings.fuzzy_name_threshold
    if JaroWinkler.normalized_similarity(norm_a, norm_b) >= threshold:
        return False
    sorted_a, sorted_b = (" ".join(sorted(n.split())) for n in (norm_a, norm_b))
    return JaroWinkler.normalized_similarity(sorted_a, sorted_b) < threshold


def _number_like(norm_name: str) -> bool:
    """A normalised name that is mostly digits: a VAT or register number
    standing in for the name."""
    chars = [ch for ch in norm_name if ch.isalnum()]
    return bool(chars) and sum(ch.isdigit() for ch in chars) * 2 >= len(chars)


async def _mark_renamed(driver, entity: Entity, candidates: list[Candidate]) -> None:
    """Set context["renamed_from"] (renamed_from's verdict) on each
    candidate with the entity's very name: the ones the rule would
    assert. Fails closed, as _mark_ambiguous_names does: links that could
    not be read are "name_links_unread", and the pair is proposed."""
    pending = [c for c in candidates if same_company_name(entity.properties, c.entity.properties)]
    if not pending:
        return
    try:
        async with driver.session() as session:
            result = await session.run(NAME_LINKS_QUERY, id=entity.id,
                                       methods=list(NAME_LINK_METHODS))
            names = [rec.get("linked_name") async for rec in result]
        verdict = renamed_from(entity.properties, [n for n in names if isinstance(n, str)])
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("fuzzy_name: reading an entity's name links failed: {}", exc)
        verdict = "name_links_unread"
    for c in pending:
        c.context["renamed_from"] = verdict


async def _mark_ambiguous_names(driver, entity: Entity, candidates: list[Candidate]) -> None:
    """Set context["ambiguous_name"] (ambiguous_name's verdict) on each
    candidate with the entity's very name. Fails closed: a pair whose
    relatives could not be read is "relatives_unread", and is proposed."""
    pending = [c for c in candidates if same_company_name(entity.properties, c.entity.properties)]
    if not pending:
        return
    rows = [{"key": c.entity.id, "prefix": relatives_prefix(entity.properties, c.entity.properties),
             "country": entity.properties.get("country")} for c in pending]
    try:
        async with driver.session() as session:
            relatives = await read_relatives(session, rows)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("fuzzy_name: reading a name's relatives failed: {}", exc)
        relatives = {}
    for c in pending:
        rel = relatives.get(c.entity.id)
        c.context["ambiguous_name"] = ("relatives_unread" if rel is None else
                                       ambiguous_name(entity.properties, c.entity.properties, rel))


def review_cap(a: dict, b: dict, sim: float, *,
               ambiguity: str | None = None,
               renamed: str | None = None) -> tuple[float, dict]:
    """The confidence a pair the guards let through is emitted at, and why.

    The engine asserts a flag at or above auto_merge_threshold, so this is
    where a pair is routed to an assertion or to review:
    - names that are not the same name (same_company_name) are capped at
      NAMES_DIFFER_CONFIDENCE, whatever they score;
    - the same name resting on one uncorroborated token, in either
      spelling, is capped at SINGLE_TOKEN_CONFIDENCE (_rests_on_one_token);
    - the same name that more than one firm may carry (`ambiguity`, from
      ambiguous_name) is capped at NAMES_DIFFER_CONFIDENCE;
    - the same name on a record that was just renamed (`renamed`, from
      renamed_from: its name links were drawn under another name) is
      capped at NAMES_DIFFER_CONFIDENCE: its new name may be another
      firm's, written next to its number by a notice;
    - the same name otherwise is asserted: emitted at no less than
      auto_merge_threshold, since what the score approximates is already
      settled ("J. Chodacki, A.Misztal Medica Sp.j." and "J.CHODACKI,
      A.MISZTAL "MEDICA" SPÓŁKA JAWNA" score 0.93).
    A cap is a ceiling, never a floor: a pair scoring below it keeps its
    own score."""
    details: dict = {"jw_similarity": sim}
    if not same_company_name(a, b):
        details["names_differ"] = True
        return min(sim, NAMES_DIFFER_CONFIDENCE), details
    # Either spelling: _normalise strips "SA" but not "S. A.", so
    # "Sanrosan SA" is one word and "Sanrosan, S. A." looks like two. Read
    # one side only and the verdict hangs on which node comes first.
    one = next((n for n in (_normalise(a.get("name") or ""), _normalise(b.get("name") or ""))
                if _rests_on_one_token(n, a, b)), None)
    if one is not None:
        details["single_token_match"] = True
        details["uncorroborated_token"] = one
        return min(sim, SINGLE_TOKEN_CONFIDENCE), details
    if ambiguity:
        details["ambiguous_name"] = ambiguity
        return min(sim, NAMES_DIFFER_CONFIDENCE), details
    if renamed:
        details["renamed_from"] = renamed
        return min(sim, NAMES_DIFFER_CONFIDENCE), details
    return max(sim, FuzzyNameSameCountry.auto_merge_threshold), details


def demotion_reason(a: dict, b: dict, *, ambiguity: str | None = None) -> str | None:
    """Why fuzzy_name_same_country, as it stands, would not assert the
    pair of nodes `a` and `b` (property dicts), or None when it would.

    The rule's own gates in its own order -- country, distinctive length,
    numbers, identifiers, then review_cap -- so demote_fuzzy_names and the
    rule cannot disagree about an assertion. A pair that is not the same
    name is "names_differ" whatever it scores: the rule proposes it at
    best. `ambiguity` is ambiguous_name's verdict on the pair's
    relatives; the caller reads them. review_cap's `renamed` is not asked:
    it is about the links a record stands in, the very ones this judges,
    so an assertion is never demoted for the links beside it.
    """
    name_a, name_b = a.get("name") or "", b.get("name") or ""
    norm_a, norm_b = _normalise(name_a), _normalise(name_b)
    gates = (
        ("country_differs", a.get("country") != b.get("country")),
        ("too_short", min(len(norm_a), len(norm_b)) < settings.fuzzy_min_distinctive_chars),
        ("numbers_differ", not _numbers_agree(name_a, name_b)),
        ("identifier_conflict", find_conflict(
            Entity("Company", "a", a), Candidate(Entity("Company", "b", b), {})) is not None),
    )
    for reason, failed in gates:
        if failed:
            return reason
    sim = JaroWinkler.normalized_similarity(norm_a, norm_b)
    confidence, details = review_cap(a, b, sim, ambiguity=ambiguity)
    if confidence >= FuzzyNameSameCountry.auto_merge_threshold:
        return None
    if details.get("names_differ"):
        return "names_differ"
    return details.get("ambiguous_name") or "single_token"
