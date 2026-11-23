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

Candidates: the same name after apoc.text.clean (the sink-materialised
``name_clean``, indexed on both labels) and the same country.

The owner's bar for anything merged (2026-11-23): "merged stuff has very
low FPR". A pair is asserted only when one of these holds, and proposed
for review otherwise:

1. an identifier corroborates it: the same LEI, or the company's VAT
   number (national part) or register number inside the authority's
   free-text national_id ("NIP 9562086885, REGON 871118684");
2. the locality matches: the same postal code or city on both sides,
   where both carry one;
3. the name is unique on BOTH labels in the country (exactly one
   :Company and one :Authority with it), is not a generic public-body
   template, and is long enough to mean something. A template names a
   kind of body, not one: "Powiatowy Zakład Opieki Zdrowotnej" (the
   county healthcare institution) is many county hospitals, the one
   wrong pair in the 2026-11-22 shared sample. "Gmina Manowo",
   "Szpital Specjalistyczny w Brzozowie", "Ayuntamiento de Getafe" name
   a place and are fine; a name left with no word once the template
   words, legal forms and numbers are taken out is a template.

A missing or different number is not taken as a conflict: TED fills
national_id freely (a REGON, a Leitweg-ID, a SIRET where the company
holds a VAT).
"""
from __future__ import annotations

import re

from src.consolidator.identifiers import normalise_id, split_vat
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule

#: A cleaned name shorter than this is not unique enough on its own
#: ("ALFA SRL", "GM SRL", "FMI SRL"): it needs path 1 or 2, unless it is a
#: kind of body plus its place ("Miasto Konin", "Stadt Stein").
SHORT_NAME = 12
#: Matches read on the other side; more than one already rules out path 3.
MAX_TWINS = 5
#: Fewer digits than this in an identifier and it corroborates nothing.
MIN_ID_DIGITS = 6

_DIGITS = re.compile(r"\d+")
#: What apoc.text.clean drops: anything that is not a letter or a digit,
#: in any script.
_CLEAN = re.compile(r"[\W_]+")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

#: Words that only tie a name together ("de", "la", "und", "sa"). They
#: are part of every template, but name no kind of body: "CSC Vitae SA"
#: holds one and names no place.
_CONNECTIVES = frozenset("""
a al als an and at au aux d da das de dei del della delle dello den der des
di do dos du e el en et for für i im in la las le les lo los na nad of och og
pod pre pri przy s sa se si su the to u um und v ve w we y z za ze zu
""".split())

#: Words that name a KIND of public body, or tie the name together, in
#: the EU languages TED and the Recovery Fund use. A name made only of
#: these (and legal forms) is a template: it fits every county, town or
#: hospital of its kind. Lower-case; inflected forms listed where common.
_TEMPLATE_WORDS = _CONNECTIVES | frozenset("""
gmina gminy gminie miasto miasta miejski miejska miejskie miejskiego miejskiej
powiat powiatu powiatowy powiatowa powiatowe powiatowego powiatowej
wojewódzki wojewódzka wojewódzkie wojewódzkiego wojewódzkiej województwo
samodzielny samodzielna samodzielne publiczny publiczna publiczne publicznego
zakład zakładu zakłady opieki zdrowotnej zdrowotny szpital szpitala szpitalny
rodzinie rodzinny pracy wsparcia dom domu inwestycji środowiska ochrony wody
melioracji nieruchomości transportu komunikacji edukacji oświaty terapii
specjalistyczny specjalistyczna kliniczny kliniczna kliniczne przychodnia
zespół zespołu szkół szkoła szkoły podstawowa podstawowej przedszkole liceum
ośrodek ośrodka centrum pomocy społecznej społeczny kultury sportu rekreacji
urząd urzędu starostwo starostwa przedsiębiorstwo przedsiębiorstwa gospodarki
komunalnej komunalny komunalne mieszkaniowej wodociągów kanalizacji energetyki
cieplnej usług usługowe zarząd zarządu dróg drogowy dróg wodnych biblioteka
publiczna instytut instytutu państwowy państwowa państwowe narodowy narodowa
obec obce obecní obecný obecná obecný město města městská městský městské mestská mestský mesto mestské
nemocnice nemocnica okresní okresná krajská krajský kraj kraja kraje škola
základní základná mateřská materská gymnázium úřad správa správy organizace
příspěvková príspevková organizácia
stadt gemeinde markt landkreis kreis kreisverwaltung der landrat bezirk amt
stadtwerke krankenhaus klinikum klinik schule grundschule gymnasium verwaltung
verband zweckverband kommunal kommunale städtisches städtische
commune ville mairie département departement région region conseil centre
hospitalier hôpital hopital universitaire communauté communaute agglomération
agglomeration syndicat intercommunal établissement etablissement public
office collège college lycée lycee école ecole
ayuntamiento concello ajuntament diputación diputacion provincial consejería
consejeria comunidad hospital universitario servicio salud área area
municipio município câmara camara municipal freguesia junta centro hospitalar
escola escolas agrupamento
comune provincia regione azienda sanitaria locale ospedaliera ospedale unità
unita istituto comprensivo scuola consorzio città citta metropolitana unione
municipiul orașul oraşul orasul județul judeţul judetul comuna consiliul consiliu spitalul
spital județean judeţean judetean clinic municipal școala şcoala scoala liceul primăria primaria
önkormányzat önkormányzata város városi község községi megyei kórház kórháza
iskola általános hivatal polgármesteri
община общинска областна болница училище министерство агенция
δήμος δημος δήμου νομαρχία περιφέρεια περιφερεια νοσοκομείο νοσοκομειο
gemeente provincie waterschap ziekenhuis school stichting
kommune kommun region regionen sygehus sjukhus skola landsting kunta
kaupunki kaupungin sairaala koulu
savivaldybė savivaldybės administracija ligoninė mokykla
novada novads pašvaldība slimnīca skola
vald linn vallavalitsus haigla kool
općina opcina grad županija zupanija bolnica škola skola
občina obcina mestna bolnišnica šola
council county borough district city town municipality hospital school
university authority agency office department ministry service services
public national regional local state trust board
""".split())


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
    """The same LEI, or a company number inside the authority's national_id."""
    lei = normalise_id(company.get("lei"))
    if lei and lei == normalise_id(authority.get("lei")):
        return True
    national = _digits(authority.get("national_id"))
    if len(national) < MIN_ID_DIGITS:
        return False
    return any(d in national or national in d for d in _company_ids(company))


def _place(props: dict) -> tuple[str, str]:
    postal = _CLEAN.sub("", str(props.get("postal_code") or "")).lower()
    city = _CLEAN.sub("", str(props.get("city") or props.get("town") or "")).lower()
    return postal, city


def same_locality(company: dict, authority: dict) -> bool:
    """The same postal code, or the same city, where both sides carry one."""
    (cp, cc), (ap, ac) = _place(company), _place(authority)
    return bool(cp and cp == ap) or bool(cc and cc == ac)


def is_template(name: str | None) -> bool:
    """A name with no word left once template words are taken out: it
    names a kind of body, not one ("Powiatowy Zakład Opieki
    Zdrowotnej"). Legal forms and single letters go too; a two-letter
    word stays, since it can be the place ("Ås kommune")."""
    words = [w for w in _WORD.findall((name or "").lower()) if len(w) > 1]
    return not [w for w in words if w not in _TEMPLATE_WORDS and w not in _LEGAL_WORDS]


#: Legal-form words, so "Miejskie Przedsiębiorstwo Gospodarki Komunalnej
#: Sp. z o.o." reads as the template it is.
_LEGAL_WORDS = frozenset("""
spółka spolka akcyjna ograniczoną ograniczona odpowiedzialnością odpowiedzialnoscia
gmbh mbh kft zrt nyrt srl spa sas sarl eurl ltd limited plc oyj apb aps asa
uab sia ood eood ead lda sau slu ute epe s.r.o
as ab ag bv nv sa sl oy ad kg ou oü sp ks hf
""".split())


def _clean_len(name: str | None) -> int:
    """Length of the name as apoc.text.clean leaves it, near enough."""
    return len(_CLEAN.sub("", (name or "").lower()))


def assert_reason(
    company: dict, authority: dict, companies: int, authorities: int,
) -> str | None:
    """Why the pair may be asserted -- 'identifier', 'locality' or
    'unique_name' -- or None when it may only be proposed. `companies` and
    `authorities` count the nodes of each label with the name and country."""
    if corroborated(company, authority):
        return "identifier"
    if same_locality(company, authority):
        return "locality"
    name = company.get("name") or authority.get("name")
    if companies == 1 and authorities == 1 and not is_template(name) and (
            _clean_len(name) >= SHORT_NAME
            or names_a_place(company.get("name"), authority.get("name"))):
        return "unique_name"
    return None


def names_a_place(*names: str | None) -> bool:
    """A kind of body next to a word of its own in either spelling:
    "Miasto Konin", "Stadt Stein", "Obec Psáry" -- short, but the kind of
    body plus its place. A connective ("de", "sa") is no kind of body, and
    both spellings are read so the verdict does not hang on which one
    comes first ("CSC VITAE, SA" / "CSCVITAE, S. A.")."""
    return any(_names_a_place(n) for n in names if n)


def _names_a_place(name: str) -> bool:
    words = [w for w in _WORD.findall(name.lower()) if len(w) > 1]
    return (any(w in _TEMPLATE_WORDS and w not in _CONNECTIVES for w in words)
            and not is_template(name))


class CompanyAuthorityTwin(Rule):
    name = "exact_name_country_company_authority"
    description = (
        "A :Company and an :Authority with the same cleaned name in the same "
        "country are one public body → assert :SAME_AS across the labels (the "
        "class reads as an Authority), but only when an identifier or the "
        "locality corroborates it, or the name is unique on both labels and "
        "not a public-body template. Otherwise the pair is only proposed."
    )
    entity_types = {"Company", "Authority"}
    confidence = 0.95
    action = "merge"

    async def applies(self, entity: Entity) -> bool:
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        own = "Company" if entity.entity_type == "Company" else "Authority"
        other, key = (
            ("Authority", "authority_id") if own == "Company" else ("Company", "gmr_id")
        )
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(
                f"""
                WITH apoc.text.clean($name) AS clean
                MATCH (o:{other})
                WHERE o.name_clean = clean AND o.country = $country
                WITH clean, collect(o) AS others
                WITH others, COUNT {{
                  MATCH (s:{own}) WHERE s.name_clean = clean AND s.country = $country
                }} AS same_side
                UNWIND others[..$limit] AS o
                RETURN o, size(others) AS twins, same_side
                """,
                name=entity.properties["name"],
                country=entity.properties["country"],
                limit=MAX_TWINS + 1,
            )
            records = [record async for record in result]
        return [
            Candidate(
                entity=Entity(other, dict(rec["o"])[key], dict(rec["o"])),
                context={"twins": rec["twins"], "same_side": rec["same_side"]},
            )
            for rec in records
        ]

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        company, authority = (
            (entity.properties, candidate.entity.properties)
            if entity.entity_type == "Company"
            else (candidate.entity.properties, entity.properties)
        )
        twins = candidate.context.get("twins", 1)
        same_side = candidate.context.get("same_side", 1)
        # Uniqueness is of the pair, whichever side runs: companies and
        # authorities with the name, counted on each label.
        companies, authorities = (
            (same_side, twins) if entity.entity_type == "Company" else (twins, same_side)
        )
        reason = assert_reason(company, authority, companies, authorities)
        return Decision(
            rule_name=self.name,
            action="merge" if reason else "flag",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=self.confidence,
            entity_type=entity.entity_type,
            target_type=candidate.entity.entity_type,
            details={
                "assert_reason": reason,
                "companies_with_name": companies,
                "authorities_with_name": authorities,
            },
        )
