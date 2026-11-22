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
"""

import re

from loguru import logger
from rapidfuzz.distance import JaroWinkler

from src.config import settings
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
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
        f"{settings.fuzzy_name_threshold}. Pairs with disagreeing hard IDs are skipped."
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
            norm_other = _normalise(props.get("name") or "")
            if len(norm_other) < settings.fuzzy_min_distinctive_chars:
                continue
            sim = JaroWinkler.normalized_similarity(norm_self, norm_other)
            if sim < threshold:
                continue
            if not _shared_prefix_ok(norm_self, norm_other, threshold):
                continue
            if not _numbers_agree(entity.properties["name"], props.get("name") or ""):
                continue
            out.append(
                Candidate(
                    entity=Entity("Company", props["gmr_id"], props),
                    context={"jw_similarity": sim, "raw_score": float(rec["score"])},
                )
            )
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
        details: dict = {"jw_similarity": sim}
        norm = _normalise(entity.properties.get("name") or "")
        if _rests_on_one_token(norm, entity.properties, candidate.entity.properties):
            # Keep it as a candidate, but not as an auto-merge: the
            # emitted confidence is what the engine compares against
            # auto_merge_threshold, so capping it here routes the pair
            # to review instead of merging it silently.
            details["single_token_match"] = True
            details["uncorroborated_token"] = norm
            return Decision(
                rule_name=self.name,
                action="flag",
                source_id=entity.id,
                target_id=candidate.entity.id,
                confidence=min(sim, SINGLE_TOKEN_CONFIDENCE),
                entity_type="Company",
                details=details,
            )
        return Decision(
            rule_name=self.name,
            action="flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=sim,
            entity_type="Company",
            details=details,
        )
