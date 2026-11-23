"""Authority-entity rules. Authorities are TED buyers (public bodies)."""

import re
import unicodedata

from rapidfuzz.distance import JaroWinkler

from src.config import settings
from src.consolidator.rules.authority import name_gate
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule

_LUCENE_SPECIAL = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')
_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


# A name that IS an EU institution, agency or body — the thing TED
# publishes once per destination country. Anchored at the start on
# purpose: "Ministry of Foreign and European Affairs" (HR, SK) and
# "Ministère des Affaires étrangères et européennes" (FR, LU) mention
# Europe but are national ministries with twins in other countries.
_SUPRANATIONAL_NAME = re.compile(
    r"^(EUROPEAN|COMMISSION EUROPEENNE|PARLEMENT EUROPEEN|"
    r"COUNCIL OF THE EUROPEAN UNION|CONSEIL DE L UNION EUROPEENNE|"
    r"JOINT RESEARCH CENTRE|EU LISA|EEAS|FRONTEX|EUROPOL|EUROJUST|"
    r"CEDEFOP|EUROFOUND|OLAF)\b"
)

# TED gives France's overseas departments and collectivities their own
# country codes; an authority there and one in FRA with the same name is
# one French public body recorded twice.
_FRANCE_AND_OVERSEAS = frozenset({
    "FRA", "GLP", "MTQ", "GUF", "REU", "MYT", "SPM", "BLM", "MAF",
    "WLF", "PYF", "NCL", "ATF",
})


def _ascii_upper(name: str) -> str:
    """Upper-case, accents folded, punctuation to spaces, spaces collapsed."""
    folded = unicodedata.normalize("NFKD", name)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return _SPACES.sub(" ", _PUNCT.sub(" ", folded.upper())).strip()


def _same_body_across_countries(name: str, country_a: str | None, country_b: str | None) -> bool:
    """Whether an exact name match across two countries can only be one
    body: an EU institution, or France and one of its overseas territories.
    Anything else — "Ministry of Foreign Affairs", "Finanstilsynet",
    "Department of Transport", "UM" — is as likely two institutions that
    happen to share a name."""
    if _SUPRANATIONAL_NAME.match(_ascii_upper(name)):
        return True
    return country_a in _FRANCE_AND_OVERSEAS and country_b in _FRANCE_AND_OVERSEAS


def _normalise_authority(name: str) -> str:
    """Authorities have fewer legal-form suffixes than companies; mostly
    public-body words. Lower-case, drop punctuation, collapse spaces."""
    s = name.upper()
    s = _PUNCT.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


class ExactAuthorityIdMatch(Rule):
    name = "exact_authority_id_match"
    description = (
        "Two :Authority nodes share the same authority_id → merge "
        "(usually a no-op; unique constraint guards it)."
    )
    entity_types = {"Authority"}
    confidence = 1.0
    action = "merge"
    # Same logic as the company exact-identifier rules: hard ID
    # collision is deterministic, bypass the global gate.
    force_auto_merge = True

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("authority_id"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable rather than a name
        # already bound at import time.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (a:Authority)
                WHERE a.authority_id = $value AND a.authority_id <> $self_id
                RETURN a
                """,
                value=entity.properties["authority_id"],
                self_id=entity.id,
            )
            records = [record async for record in result]
        out = []
        for rec in records:
            props = dict(rec["a"])
            out.append(
                Candidate(entity=Entity("Authority", props["authority_id"], props), context={})
            )
        return out

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        return Decision(
            rule_name=self.name,
            action="merge",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=self.confidence,
            entity_type="Authority",
            details={},
        )


class ExactNameCountryMatchAuthority(Rule):
    """Two :Authority with one cleaned name in one country: TED's spellings
    of one buyer, or many buyers that share a generic name. Asserted only
    on a matching registry number, the same NUTS-3 region, or a name no
    evidence says is more than one body (name_gate.gate); proposed
    otherwise."""
    name = "exact_name_country_match_authority"
    description = (
        "Two :Authority with the same cleaned name and country → assert "
        ":SAME_AS when the national_id numbers agree, both sit in one NUTS-3 "
        "region, or the name is unique (not generic, and none of the nodes "
        "with it disagree on region or number); otherwise propose."
    )
    entity_types = {"Authority"}
    confidence = 0.95
    action = "merge"

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable rather than a name
        # already bound at import time.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        async with driver.session() as session:
            # apoc.text.clean strips whitespace + punctuation + lowercases so
            # minor typographic variants collapse to an exact match.
            # We match against the sink-materialised ``name_clean``
            # property so the range index on Authority.name_clean
            # answers in O(log N).
            result = await session.run(
                """
                MATCH (a:Authority)
                WHERE a.name_clean = apoc.text.clean($name)
                  AND a.country = $country
                  AND a.authority_id <> $self_id
                RETURN a
                """,
                name=entity.properties["name"],
                country=entity.properties["country"],
                self_id=entity.id,
            )
            records = [record async for record in result]
        others = [dict(rec["a"]) for rec in records]
        # Every node with the name, this one included: what the gate
        # reads to tell one body's spellings from many bodies' one name.
        group = [_evidence(entity.properties)] + [_evidence(p) for p in others]
        return [
            Candidate(
                entity=Entity("Authority", props["authority_id"], props),
                context={"group": group},
            )
            for props in others
        ]

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        group = candidate.context.get("group") or [
            _evidence(entity.properties), _evidence(candidate.entity.properties)]
        reason, hold = name_gate.gate(entity.properties, candidate.entity.properties, group)
        return Decision(
            rule_name=self.name,
            action="merge" if reason else "flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=self.confidence,
            entity_type="Authority",
            details={"assert_reason": reason, "propose_reason": hold,
                     "authorities_with_name": len(group)},
        )


def _evidence(props: dict) -> dict:
    """What the gate reads of a node with the name."""
    return {"nuts": props.get("nuts"), "national_id": props.get("national_id")}


class ExactNameAnyCountryAuthority(Rule):
    """EU-wide bodies (EEAS, DG JRC, eu-LISA, …) show up in TED once per
    contracting-destination country and end up as N duplicate authority
    nodes with the same name but different `country` values.

    Match on apoc.text.clean(name) alone. Only pairs that can only be one
    body — an EU institution, or France and an overseas territory — keep
    the confidence that auto-merges; every other pair is flagged below the
    threshold for a human, because two institutions in different countries
    often share a name.
    """
    name = "exact_name_any_country_authority"
    description = (
        "Two :Authority nodes share the same (cleaned) name across different "
        "countries → flag :SAME_AS for review. Targets EU bodies (EEAS, JRC, "
        "eu-LISA) that TED publishes once per destination country."
    )
    entity_types = {"Authority"}
    confidence = 0.90
    action = "flag"
    # Canary on 1k authorities surfaced 32 of these — every one was a
    # European Commission DG (DG COMM, FPI, INTPA) registered per
    # delegation country — so the rule was promoted to auto-merge at a
    # flat 0.90. The first prod sweep (2026-09-18) showed what 1k
    # authorities could not: about one cross-country pair in ten outside
    # the EU bodies was two different institutions with one name — the
    # Danish, Dutch, Maltese and Norwegian "Ministry of Foreign Affairs",
    # the Belgian and French "Ministère de la Défense", the Irish and UK
    # "Department of Transport", Romania's and Moldova's border police.
    # Those now resolve at REVIEW_CONFIDENCE, under the threshold.
    auto_merge_threshold = 0.90
    review_confidence = 0.80

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable rather than a name
        # already bound at import time.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        async with driver.session() as session:
            # name_clean indexed on Authority — keeps this O(log N).
            result = await session.run(
                """
                MATCH (a:Authority)
                WHERE a.name_clean = apoc.text.clean($name)
                  AND a.authority_id <> $self_id
                  AND coalesce(a.country, "") <> coalesce($country, "")
                RETURN a
                """,
                name=entity.properties["name"],
                country=entity.properties.get("country") or "",
                self_id=entity.id,
            )
            records = [record async for record in result]
        return [
            Candidate(
                entity=Entity("Authority", dict(rec["a"])["authority_id"], dict(rec["a"])),
                context={"cross_country": True},
            )
            for rec in records
        ]

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        source_country = entity.properties.get("country")
        target_country = candidate.entity.properties.get("country")
        same_body = _same_body_across_countries(
            entity.properties.get("name") or "", source_country, target_country,
        )
        return Decision(
            rule_name=self.name,
            action="flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=self.confidence if same_body else self.review_confidence,
            entity_type="Authority",
            details={
                "cross_country": True,
                "source_country": source_country,
                "target_country": target_country,
                "same_body_across_countries": same_body,
            },
        )


class FuzzyNameSameCountryAuthority(Rule):
    name = "fuzzy_name_same_country_authority"
    description = (
        "Full-text candidate fetch + Jaro-Winkler similarity on normalised "
        "names (same country). Flags :SAME_AS above "
        f"{settings.fuzzy_name_threshold}."
    )
    entity_types = {"Authority"}
    confidence = 0.95
    action = "flag"

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable rather than a name
        # already bound at import time.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        sanitized = _LUCENE_SPECIAL.sub(" ", entity.properties["name"]).strip()
        if not sanitized:
            return []
        async with driver.session() as session:
            try:
                result = await session.run(
                    """
                    CALL db.index.fulltext.queryNodes('authority_name_ft', $search_text)
                    YIELD node, score
                    WHERE node.authority_id <> $self_id AND node.country = $country
                    RETURN node, score LIMIT 20
                    """,
                    search_text=sanitized,
                    self_id=entity.id,
                    country=entity.properties["country"],
                )
                records = [record async for record in result]
            # Ephemeral DBs may not have the fulltext index — treat as
            # "no candidates" rather than aborting the rule.
            except Exception:  # pylint: disable=broad-exception-caught
                return []

        threshold = settings.fuzzy_name_threshold
        norm_self = _normalise_authority(entity.properties["name"])
        if not norm_self:
            return []

        out: list[Candidate] = []
        for rec in records:
            props = dict(rec["node"])
            norm_other = _normalise_authority(props.get("name") or "")
            if not norm_other:
                continue
            sim = JaroWinkler.normalized_similarity(norm_self, norm_other)
            if sim < threshold:
                continue
            out.append(
                Candidate(
                    entity=Entity("Authority", props["authority_id"], props),
                    context={"jw_similarity": sim, "raw_score": float(rec["score"])},
                )
            )
        return out

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        sim = float(candidate.context.get("jw_similarity", 0.0))
        return Decision(
            rule_name=self.name,
            action="flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=sim,
            entity_type="Authority",
            details={"jw_similarity": sim},
        )
