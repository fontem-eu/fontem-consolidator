"""A :Company and an :Authority that are one public body.

The Recovery Fund's top-100 lists (Zucman Z0, fontem/gitops#765) name
ministries, regions, municipalities, universities and state companies
as final recipients, and the loader made each a :Company. TED already
holds most of them as an :Authority, so a region's page showed what it
bought and not what the Fund paid it. The same holds for TED itself:
a municipality that wins a contract is a :Company supplier there.

The owner's model (2026-11-22): "a same_as relation between a company
and an authority, in which case the ensemble is considered an
authority". So this rule asserts :SAME_AS across the two labels; the
read side is what treats the class as an Authority.

Match: the same name after apoc.text.clean (the sink-materialised
``name_clean``, indexed on both labels) and the same country. Measured
on shared 2026-11-22: 16,239 pairs, 15,448 companies, 13,297
authorities; a random 40 were all one body (Lejre Kommune, Commune de
Carcassonne, Malmö Universitet, Lesy České republiky, ZUS, Suffolk
County Council, Águas do Algarve, state companies such as Rete
Ferroviaria Italiana that are contracting entities in TED).

What is NOT asserted, only proposed for review:

- a short name, under SHORT_NAME characters once cleaned, that no
  identifier corroborates and no public-body word ("Gmina", "Stadt",
  "Obec", "Kommun", ...) marks. "ALFA SRL", "GM SRL", "FMI SRL" are
  each several unrelated firms in a country, and one of them being a
  contracting entity says nothing about the rest;
- more than MAX_TWINS matches on the other side: a name that common is
  not distinctive enough to stand on its own.

Corroboration is the company's VAT number (national part) or register
number appearing in the authority's national_id, which TED fills
freely ("NIP 9562086885, REGON 871118684", "ORG-31 77 47 56"). A
missing or different number is not taken as a conflict for the same
reason: national_id is often a REGON, a Leitweg-ID or a SIRET where the
company holds a VAT.
"""
from __future__ import annotations

import re

from src.consolidator.identifiers import split_vat
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule

#: Cleaned names shorter than this need an identifier to be asserted.
SHORT_NAME = 12
#: More matches than this on the other side and the pair is only proposed.
MAX_TWINS = 5
#: Fewer digits than this in an identifier and it corroborates nothing.
MIN_ID_DIGITS = 6

_DIGITS = re.compile(r"\d+")
#: What apoc.text.clean drops: anything that is not a letter or a digit,
#: in any script (Община Троян, ΑΝΕΞΑΡΤΗΤΗ ΑΡΧΗ, Gmina Łaszczów).
_CLEAN = re.compile(r"[\W_]+")


def _digits(value: str | None) -> str:
    return "".join(_DIGITS.findall(value or ""))


def _company_ids(props: dict) -> list[str]:
    """The company's numbers an authority's national_id could carry."""
    out = []
    split = split_vat(props.get("vat"))
    if split:
        out.append(_digits(split[1]))
    out.append(_digits(props.get("registered_as")))
    return [d for d in out if len(d) >= MIN_ID_DIGITS]


def corroborated(company: dict, authority: dict) -> bool:
    """Does a company identifier appear in the authority's national_id?"""
    national = _digits(authority.get("national_id"))
    if len(national) < MIN_ID_DIGITS:
        return False
    return any(d in national or national in d for d in _company_ids(company))


#: Words that make even a short name a public body's: "Stadt Verl",
#: "Gmina Manowo", "Obec Psáry", "Občina Ig", "Община Айтос", "Ystad
#: Kommun". A municipality's name is unique in its country; "ALFA SRL"
#: is not.
_PUBLIC_BODY = re.compile(
    r"(?i)\b(?:gmina|powiat|miasto|stadt|gemeinde|landkreis|kreis|markt|"
    r"obec|město|mesto|mestská|městská|občina|obcina|община|δήμος|δημος|"
    r"kommun|kommune|kunta|kaupunki|comune|commune|ville|municipio|"
    r"ayuntamiento|concello|câmara|camara|município|municipiul|comuna|"
    r"orașul|orasul|județul|judetul|county|council|région|region|regione|"
    r"provincia|gemeente|novads|savivaldybė|vald|megye|község|város|"
    r"önkormányzat|ministry|ministerstvo|ministerio|ministère|ministero|"
    r"ministerium|ministerie|universit\w*)\b",
    re.UNICODE,
)


def _clean_len(name: str | None) -> int:
    """Length of the name as apoc.text.clean leaves it, near enough:
    letters and digits of any script."""
    return len(_CLEAN.sub("", (name or "").lower()))


class CompanyAuthorityTwin(Rule):
    name = "exact_name_country_company_authority"
    description = (
        "A :Company and an :Authority with the same cleaned name in the same "
        "country are one public body → assert :SAME_AS across the labels (the "
        "class reads as an Authority). Short names without a corroborating "
        "identifier, and names with more than five twins, are only proposed."
    )
    entity_types = {"Company", "Authority"}
    confidence = 0.95
    action = "merge"

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        other, key = (
            ("Authority", "authority_id") if entity.entity_type == "Company"
            else ("Company", "gmr_id")
        )
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (o:{other})
                WHERE o.name_clean = apoc.text.clean($name)
                  AND o.country = $country
                RETURN o
                LIMIT $limit
                """,
                name=entity.properties["name"],
                country=entity.properties["country"],
                limit=MAX_TWINS + 1,
            )
            records = [record async for record in result]
        twins = len(records)
        return [
            Candidate(
                entity=Entity(other, dict(rec["o"])[key], dict(rec["o"])),
                context={"twins": twins},
            )
            for rec in records
        ]

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        company, authority = (
            (entity.properties, candidate.entity.properties)
            if entity.entity_type == "Company"
            else (candidate.entity.properties, entity.properties)
        )
        is_corroborated = corroborated(company, authority)
        name = entity.properties.get("name")
        short = _clean_len(name) < SHORT_NAME and not _PUBLIC_BODY.search(name or "")
        common = candidate.context.get("twins", 1) > MAX_TWINS
        assert_it = is_corroborated or not (short or common)
        return Decision(
            rule_name=self.name,
            action="merge" if assert_it else "flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=self.confidence,
            entity_type=entity.entity_type,
            target_type=candidate.entity.entity_type,
            details={
                "corroborated": is_corroborated,
                "short_name": short,
                "twins": candidate.context.get("twins", 1),
            },
        )
