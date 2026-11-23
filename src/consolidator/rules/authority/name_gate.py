"""When two TED buyers with one cleaned name in one country are one body.

TED mints an :Authority per spelling of a buyer's name (the id is a hash
of country and upper-cased name), so one body shows up as many nodes that
differ in a comma, a dash or a missing accent -- "Skarb Państwa Generalny
Dyrektor Dróg Krajowych i Autostrad ... Oddział w Warszawie" has 42 on
prod. exact_name_country_match_authority joins them on the sink's
``name_clean`` (apoc.text.clean: case, punctuation, spaces and accents
gone) and the country.

That is right for a name only one body carries, and wrong for a name many
bodies carry. A random 40 of prod's 25,908 assertions (2026-11-23) were
all one body, but the pairs whose two ends sit in different NUTS-3
regions or carry different registry numbers showed what the sample
could not: "Miejskie Przedsiębiorstwo Wodociągów i Kanalizacji Sp. z
o.o." in three NUTS-3 regions with three NIPs; "Przedsiębiorstwo
Gospodarki Komunalnej"; "Centre Intercommunal d'Action Sociale"; a regional
"Direction Régionale de l'Environnement ..."; "U.O.C. Provveditorato" in
Sicily and Campania; "SAP SRL" in the Marche and Lombardy; and, once the
accents are gone, Håbo and Habo kommun, Gmina Rogóźno and Gmina Rogoźno.

The owner's bar for anything merged (fontem/gitops#765, 2026-11-23) is a
very low false-positive rate, and generic names need an identifier or a
matching locality before they merge. So a pair is asserted only when:

1. **an identifier corroborates it**: the registry numbers in the two free
   text ``national_id`` agree (the same digits, one inside the other, or
   one SIREN behind two SIRETs);
2. **the region matches**: both carry the same NUTS-3 code, the name is
   not generic, and nothing disagrees (numbers both present and
   different);
3. **the name is unique**: not generic, long enough to mean something (or
   a kind of body plus its place, "Gmina Manowo"), no disagreement in the
   pair, and nothing among ALL the nodes with the name says it is more
   than one body -- no two NUTS-3 regions, no two unrelated numbers.

Everything else is proposed for review. A generic name is one with no
word left once the words naming a kind of body or one of its
departments, the legal forms and the numbers are taken out ("Zakład
Gospodarki Komunalnej", "Service informatique", "Zentrale Vergabestelle",
"Ministry of Finance").
"""
from __future__ import annotations

import re

from src.consolidator.rules.company.authority_twin import (
    _CONNECTIVES,
    _LEGAL_WORDS,
    _TEMPLATE_WORDS,
    _WORD,
    SHORT_NAME,
    _clean_len,
)

#: Fewer digits than this and a number corroborates nothing.
MIN_ID_DIGITS = 6
#: One number inside the other counts only from this length: a shorter one
#: turns up inside unrelated long strings (a phone number, a street).
MIN_CONTAINED_DIGITS = 8
#: A 14-digit SIRET (FR) or local-unit REGON (PL) begins with its legal
#: unit's 9 digits; two of them with one stem are one body.
_UNIT_LEN, _STEM_LEN = 14, 9

_DIGITS = re.compile(r"\d+")

#: Words, beyond the Company<->Authority template list, that name a kind of
#: public body, one of its departments or what it does, in the languages
#: TED buyers write. A name made only of these (and of the template words
#: and legal forms) fits many buyers. Lower-case.
_AUTHORITY_WORDS = frozenset("""
service direction directions départemental departemental départementale departementale
régional régionale regionale général générale generale secrétariat secretariat
achats achat marchés marches commande publique publiques action sociale social
intercommunale communal communale environnement aménagement amenagement logement
habitat informatique immobilier patrimoine urbanisme bâtiments batiments
infrastructures routes routière routiere agence mission pôle pole division bureau
unité unite cellule ministère ministere préfecture prefecture gestion moyens
logistique affaires juridiques financières financieres technique techniques travaux
groupement territoire santé sante communes mixte eau assainissement déchets dechets
ordures ménagères menageres collecte traitement énergie energie énergies energies
équipement equipement transports économie economie finances budget électricité
electricite électrique electrique gaz justice administration

amt ämter abteilung referat fachbereich fachdienst dezernat sachgebiet stabsstelle
zentrale zentraler zentrales vergabestelle vergabe beschaffung beschaffungsstelle
einkauf submissionsstelle ausschreibung ausschreibungs ausschreibungsstelle hochbauamt tiefbauamt bauamt baubereich bauverwaltung
bauverwaltungsamt liegenschaftsamt liegenschaften liegenschaftsverwaltung
immobilien immobilienmanagement gebäudemanagement gebäudewirtschaft eigenbetrieb
betrieb regiebetrieb stadtverwaltung gemeindeverwaltung stadtgemeinde ortsgemeinde
verbandsgemeinde samtgemeinde landratsamt bürgermeister bürgermeisteramt magistrat
kreisausschuss dem entsorgung abfallwirtschaft abwasser wasserversorgung
abwasserverband wasserverband schulverband ministerium staatsministerium landesamt
landesbetrieb polizeipräsidium polizei finanzamt finanzministerium finanzen
informationstechnik technik dienstleistungen dienstleistungszentrum innern inneres
justiz kultus bildung umwelt verkehr gesundheit soziales arbeit wirtschaft
landwirtschaft wissenschaft forschung kunst digitales klimaschutz

settore ufficio servizio servizi uoc uos uo dipartimento direzione provveditorato
economato approvvigionamenti acquisti gare appalti contratti centrale committenza
stazione appaltante unica amministrazione comunale provinciale regionale ministero
prefettura utg universitaria territoriale socio sanitario ente agenzia finanze
economia giustizia

dirección direccion subdirección subdireccion secretaría secretaria gerencia
departamento sección seccion unidad mesa contratación contratacion compras órgano
organo gobierno concejalía concejalia ministerio delegación delegacion atención
atencion primaria especializada gestión sanitaria complejo consorcio
mancomunidad instituto empresa pública publica sociedad estatal agencia organismo
autónomo autonomo entidad servei contractació departament salut institut finanzas
hacienda economía justicia

serviço serviços servicos direção direcção direcao geral divisão divisao unidade
saúde saude administração administracao municipalizados entidade ministério
finanças financas

wydział wydzial biuro dział dzial sekcja departament zamówień zamowien publicznych
zakupów zakupow zaopatrzenia administracji gospodarczy gospodarczego technicznego
remontów powiatowych wojewódzkich gminnych miejskich gminny gminna gminne gminnego
gminnej wodociągi kanalizacja oczyszczania oczyszczalnia ścieków odpadów odpadami
utylizacji gospodarowania gospodarka komunalna komunalnych komunalnego mieszkaniowa
mieszkaniowego ciepłownictwa zieleni cmentarzy targowisk zdrowia regionalna
regionalny dyrekcja generalna okręgowy okręgowa rejonowy rejonowa rejonowe agencja
ministerstwo finansów

odbor oddělení správa technické technická technických služby služeb městské domov
zařízení sportovní sociálních sociální péče zakázek veřejných ředitelství silnic
vodovody kanalizace magistrát zdravotnická záchranná služba financí

direcția directia direcţia generală generala serviciul servicii serviciului
compartimentul compartiment achiziții achizitii achiziţii publice administrația
administratia administraţia administrare patrimoniului domeniului asistență
asistenta asistenţă socială sociala protecția protectia protecţia copilului apă apa
canal salubrizare salubritate regia autonomă autonoma județeană judeteana judeţeană
colegiul urgență urgenta urgenţă orășenesc orasenesc pentru din și şi al finanțelor
finantelor

igazgatóság központ intézmény intézet szolgáltató gazdasági ellátó szervezet
beszerzési

afdeling dienst inkoop aanbesteding centrale omgevingsdienst veiligheidsregio regio
administratie

förvaltning forvaltning upphandling upphandlingsenhet inköp avdelning enhet kontor
hankintapalvelut hankinta palvelut keskus teknisk tekniska nämnd nämnden

γενικό γενικο διεύθυνση διευθυνση τμήμα τμημα υπηρεσία υπηρεσια προμηθειών
προμηθειων οικονομικών οικονομικων

division unit directorate procurement purchasing finance financial management
facilities estates property central general health care housing water waste
transport roads highways police fire rescue education works executive
""".split())

_GENERIC_WORDS = _TEMPLATE_WORDS | _AUTHORITY_WORDS


def _words(name: str | None) -> list[str]:
    """Words of two letters or more; digits and single letters are not words."""
    return [w for w in _WORD.findall((name or "").lower()) if len(w) > 1]


def is_generic(name: str | None) -> bool:
    """No word left once the generic words and legal forms are out: the name
    fits many buyers ("Zakład Gospodarki Komunalnej", "Service
    informatique"). An acronym of single letters ("S.A.P.") is generic too:
    it has no word."""
    return not [w for w in _words(name) if w not in _GENERIC_WORDS and w not in _LEGAL_WORDS]


def _names_a_place(name: str | None) -> bool:
    """A kind of body next to a word of its own: "Gmina Kietrz", "Stadt
    Vacha". A connective ("de", "sa") is no kind of body."""
    return (any(w in _GENERIC_WORDS and w not in _CONNECTIVES for w in _words(name))
            and not is_generic(name))


def number(value: object) -> str:
    """The digits of a free-text national_id, or "" when they are too few
    to identify anything ("keine Angabe", "0", "000000")."""
    digits = "".join(_DIGITS.findall(str(value or "")))
    if len(digits) < MIN_ID_DIGITS or len(set(digits)) == 1:
        return ""
    return digits


def same_number(x: str, y: str) -> bool:
    """Two numbers (from `number`) that name one body."""
    if not x or not y:
        return False
    if x == y:
        return True
    shorter, longer = sorted((x, y), key=len)
    if len(shorter) >= MIN_CONTAINED_DIGITS and shorter in longer:
        return True
    return len(x) == len(y) == _UNIT_LEN and x.startswith(y[:_STEM_LEN])


def nuts3(value: object) -> str:
    """The NUTS-3 code a node carries, or "" (missing, coarser than level 3,
    or extra-regio "ZZZ")."""
    code = str(value or "").strip().upper()
    if len(code) < 5 or code.endswith("Z"):
        return ""
    return code[:5]


def _clusters(numbers: list[str]) -> int:
    """How many bodies a list of numbers names: numbers that agree
    (`same_number`) count once."""
    seen: list[list[str]] = []
    for n in numbers:
        for cluster in seen:
            if any(same_number(n, m) for m in cluster):
                cluster.append(n)
                break
        else:
            seen.append([n])
    return len(seen)


def group_evidence(nodes: list[dict]) -> str | None:
    """What says the nodes with one name are more than one body: two NUTS-3
    regions ("regions"), or two numbers that do not agree ("numbers")."""
    if len({nuts3(n.get("nuts")) for n in nodes} - {""}) > 1:
        return "regions"
    if _clusters([x for x in (number(n.get("national_id")) for n in nodes) if x]) > 1:
        return "numbers"
    return None


def _pair_hold(a: dict, b: dict, na: str, nb: str) -> str | None:
    """Why the pair may assert on neither region nor name: the name is
    generic, or the two nodes disagree on region or number."""
    if is_generic(a.get("name")) or is_generic(b.get("name")):
        return "generic_name"
    ra, rb = nuts3(a.get("nuts")), nuts3(b.get("nuts"))
    if ra and rb and ra != rb:
        return "regions_differ"
    if na and nb:
        return "numbers_differ"
    return None


def _name_hold(a: dict, b: dict, group: list[dict]) -> str | None:
    """Why the name alone does not make the pair one body: too short to
    mean something, or its nodes say it is more than one body. Both
    spellings are read, so the verdict does not hang on which node comes
    first."""
    names = [n for n in (a.get("name"), b.get("name")) if n]
    if (_clean_len(names[0] if names else None) < SHORT_NAME
            and not any(_names_a_place(n) for n in names)):
        return "short_name"
    evidence = group_evidence(group)
    return f"name_shared_across_{evidence}" if evidence else None


def gate(a: dict, b: dict, group: list[dict]) -> tuple[str | None, str | None]:
    """(why the pair may be asserted, why it is only proposed): exactly one
    is set. `a` and `b` are the two nodes' properties, `group` every node
    with the name and country (a and b among them)."""
    na, nb = number(a.get("national_id")), number(b.get("national_id"))
    if same_number(na, nb):
        return "identifier", None
    hold = _pair_hold(a, b, na, nb)
    region = nuts3(a.get("nuts"))
    if hold is None and region and region == nuts3(b.get("nuts")):
        return "region", None
    hold = hold or _name_hold(a, b, group)
    return (None, hold) if hold else ("unique_name", None)
