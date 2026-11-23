"""Legal forms per jurisdiction, and a company's name without its form.

fuzzy_name_same_country asserts two companies one only when their names
are the same name: identical once the legal form, punctuation, quotes,
case and diacritics are set aside ("SIA X", "Sabiedrība ar ierobežotu
atbildību "X"", "X, SIA"). Anything less is proposed for review.

What counts as a legal form depends on where the company is registered.
The global wordlist the Jaro-Winkler score uses strips "SL" from
"SL-PRO BALTIC", "SP" from "SP Dundaga", "AB" from "AB Grupa SIA" and
"SC" from "SC GRUPA" -- in Latvia those are part of the name, and with
them stripped different firms read the same (prod, 2026-11-23). So here
a form is only taken off when it is one in the company's country, and
only at either end of the name. A form from elsewhere stays part of the
name ("Nova natura OÜ" is not "SIA Nova natura"), and two names that
carry different forms ("AS Lauku Avīze" / "SIA LAUKU AVĪZE") are not one
name: a joint-stock company and a limited company are two legal persons
until an identifier says otherwise.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

#: Letters NFKD leaves alone, folded by hand.
_FOLD = str.maketrans({
    "Ł": "L", "ł": "l", "Ø": "O", "ø": "o", "Đ": "D", "đ": "d", "Æ": "AE",
    "æ": "ae", "Œ": "OE", "œ": "oe", "ß": "ss", "Þ": "TH", "þ": "th",
    "Ħ": "H", "ħ": "h", "ı": "i",
})


def fold(text: str) -> str:
    """Upper-case with diacritics removed: "Avīze" and "AVIZE" are one word."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_FOLD))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).upper()


def _forms(words: str) -> frozenset[str]:
    return frozenset(fold(w) for w in words.split())


#: The legal forms of each country (alpha-3, as Company.country holds it),
#: written the way they read once dots, slashes and spaces inside them are
#: gone ("S.A." -> SA, "A/S" -> AS) and long forms are abbreviated
#: (_LONG_FORMS).
FORMS_BY_COUNTRY: dict[str, frozenset[str]] = {
    "LVA": _forms("SIA AS IK PS KS ZS"),
    "EST": _forms("OÜ AS MTÜ TÜ UÜ FIE SA"),
    "LTU": _forms("UAB AB VŠĮ MB IĮ KB TŪB ŽŪB"),
    "POL": _forms("SPZOO SA SPJ SPK SPP SKA SC"),
    "DEU": _forms("GMBH AG KG OHG UG EV EG KGAA SE GMBHCOKG GBR EK MBH"),
    "AUT": _forms("GMBH GESMBH AG KG OG EU EV SE GMBHCOKG"),
    "CHE": _forms("AG GMBH SA SARL SAGL"),
    "LIE": _forms("AG GMBH"),
    "FRA": _forms("SA SAS SASU SARL EURL SNC SCI SCA SCS SCOP SEM GIE SE SELARL SELAS SCP"),
    "ITA": _forms("SPA SRL SRLS SNC SAS SAPA SCARL SCRL SOCCOOP SCPA ONLUS"),
    "ESP": _forms("SA SL SLU SAU SLL SLNE SCOOP COOP SRL AIE SME MP"),
    "PRT": _forms("SA LDA UNIPESSOAL CRL"),
    "NLD": _forms("BV NV VOF CV"),
    "BEL": _forms("BV NV SA SRL SC SCRL CVBA BVBA SPRL VZW ASBL CV COMMV SCS VOF SNC"),
    "LUX": _forms("SA SARL SARLS SCS SCA SECS ASBL SE SCSP"),
    "ROU": _forms("SRL SA SC SNC SCS PFA II IF"),
    "BGR": _forms("OOD EOOD AD EAD ET SD KD ООД ЕООД АД ЕАД ЕТ СД КД"),
    "CZE": _forms("SRO AS VOS KS ZS OPS ZU"),
    "SVK": _forms("SRO AS VOS KS"),
    "HUN": _forms("KFT ZRT NYRT BT KKT RT"),
    "HRV": _forms("DOO DD JDOO"),
    "SVN": _forms("DOO DD SP DNO KD"),
    "SRB": _forms("DOO AD"),
    "GRC": _forms("AE EPE IKE OE EE ΑΕ ΕΠΕ ΙΚΕ ΟΕ ΕΕ"),
    "CYP": _forms("LTD LIMITED PLC"),
    "MLT": _forms("LTD LIMITED PLC"),
    "SWE": _forms("AB HB KB PUBL"),
    "FIN": _forms("OY OYJ AB ABP KY AY TMI"),
    "DNK": _forms("AS APS IS PS AMBA SMBA IVS KS"),
    "NOR": _forms("AS ASA ANS DA SA BA ENK NUF"),
    "ISL": _forms("EHF HF SF"),
    "IRL": _forms("LTD LIMITED PLC DAC CLG UC ULC TEORANTA"),
    "GBR": _forms("LTD LIMITED PLC LLP LP CIC"),
    "USA": _forms("INC LLC CORP CORPORATION INCORPORATED LTD LP LLP"),
    "UKR": _forms("ТОВ ПАТ ПРАТ АТ"),
    "RUS": _forms("ООО ОАО ЗАО АО ПАО"),
}
#: A country without a list of its own: forms no language uses as a word.
GENERIC_FORMS = _forms("LTD LIMITED PLC LLC LLP INC CORP GMBH AG SA SAS SARL SRL SPA BV NV")

#: Two spellings of one form where a country has both: Belgium's Dutch
#: and French names (NV = SA, BV = SRL) and its pre-2019 forms,
#: Switzerland's German and French
#: (AG = SA, GmbH = Sàrl), Finland's Finnish and Swedish (Oy = Ab), and
#: the single-member variant of a form (S.A.U. is an S.A. with one
#: shareholder, EOOD an OOD). An empty value is a status, not a form --
#: Spain's "S.M.E." (state-owned) and "M.P." (in-house provider) -- and
#: is taken off without counting.
FORM_ALIASES: dict[str, dict[str, str]] = {
    # The 2019 company code made every BVBA/SPRL a BV/SRL and every
    # CVBA/SCRL a CV/SC; records keep both spellings.
    "BEL": {"SA": "NV", "SRL": "BV", "SPRL": "BV", "BVBA": "BV", "SC": "CV", "SCRL": "CV",
            "CVBA": "CV", "ASBL": "VZW", "SCS": "COMMV", "SNC": "VOF"},
    "CHE": {"SA": "AG", "SARL": "GMBH", "SAGL": "GMBH"},
    "FIN": {"AB": "OY", "ABP": "OYJ"},
    "ESP": {"SAU": "SA", "SLU": "SL", "SME": "", "MP": ""},
    "FRA": {"SASU": "SAS"},
    "BGR": {"EOOD": "OOD", "EAD": "AD", "ЕООД": "ООД", "ЕАД": "АД"},
    "PRT": {"UNIPESSOAL": "LDA"},
}

#: Long forms and their abbreviation, matched on folded text, longest
#: first. Words may be split by spaces, hyphens or apostrophes.
_LONG_FORMS: tuple[tuple[str, str], ...] = (
    ("Sabiedrība ar ierobežotu atbildību", "SIA"), ("Akciju sabiedrība", "AS"),
    ("Individuālais komersants", "IK"), ("Zemnieku saimniecība", "ZS"),
    ("Pilnsabiedrība", "PS"), ("Komandītsabiedrība", "KS"),
    ("Osaühing", "OÜ"), ("Aktsiaselts", "AS"), ("Mittetulundusühing", "MTÜ"),
    ("Sihtasutus", "SA"), ("Täisühing", "TÜ"), ("Usaldusühing", "UÜ"),
    ("Füüsilisest isikust ettevõtja", "FIE"),
    ("Uždaroji akcinė bendrovė", "UAB"), ("Akcinė bendrovė", "AB"),
    ("Viešoji įstaiga", "VŠĮ"), ("Mažoji bendrija", "MB"), ("Individuali įmonė", "IĮ"),
    ("Kooperatinė bendrovė", "KB"), ("Žemės ūkio bendrovė", "ŽŪB"),
    ("Tikroji ūkinė bendrija", "TŪB"),
    ("Spółka z ograniczoną odpowiedzialnością", "SPZOO"), ("Spółka akcyjna", "SA"),
    ("Spółka komandytowo-akcyjna", "SKA"), ("Spółka komandytowa", "SPK"),
    ("Spółka jawna", "SPJ"), ("Spółka partnerska", "SPP"), ("Spółka cywilna", "SC"),
    ("Gesellschaft mit beschränkter Haftung", "GMBH"), ("Aktiengesellschaft", "AG"),
    ("Kommanditgesellschaft auf Aktien", "KGAA"), ("Kommanditgesellschaft", "KG"),
    ("Offene Handelsgesellschaft", "OHG"), ("Offene Gesellschaft", "OG"),
    ("Eingetragener Verein", "EV"), ("Eingetragene Genossenschaft", "EG"),
    ("Unternehmergesellschaft (haftungsbeschränkt)", "UG"),
    ("Unternehmergesellschaft", "UG"), ("UG (haftungsbeschränkt)", "UG"),
    ("Società a responsabilità limitata semplificata", "SRLS"),
    ("Società a responsabilità limitata", "SRL"), ("Società per azioni", "SPA"),
    ("Società in nome collettivo", "SNC"), ("Società in accomandita semplice", "SAS"),
    ("Società cooperativa", "SOCCOOP"), ("Soc. coop.", "SOCCOOP"),
    ("Sociedad de responsabilidad limitada", "SL"), ("Sociedad limitada unipersonal", "SLU"),
    ("Sociedad limitada", "SL"), ("Sociedad anónima unipersonal", "SAU"),
    ("Sociedad anónima", "SA"), ("Sociedad cooperativa", "SCOOP"),
    ("Sociedade por quotas", "LDA"), ("Sociedade anónima", "SA"), ("Limitada", "LDA"),
    ("Société à responsabilité limitée", "SARL"),
    ("Société par actions simplifiée unipersonnelle", "SASU"),
    ("Société par actions simplifiée", "SAS"), ("Société anonyme", "SA"),
    ("Société en nom collectif", "SNC"), ("Société civile immobilière", "SCI"),
    ("Entreprise unipersonnelle à responsabilité limitée", "EURL"),
    ("Société privée à responsabilité limitée", "SPRL"),
    ("Société coopérative à responsabilité limitée", "SCRL"),
    ("Société en commandite simple", "SCS"), ("Groupement d'intérêt économique", "GIE"),
    ("Association sans but lucratif", "ASBL"),
    ("Naamloze vennootschap", "NV"),
    ("Besloten vennootschap met beperkte aansprakelijkheid", "BVBA"),
    ("Besloten vennootschap", "BV"), ("Vennootschap onder firma", "VOF"),
    ("Commanditaire vennootschap", "CV"),
    ("Coöperatieve vennootschap met beperkte aansprakelijkheid", "CVBA"),
    ("Vereniging zonder winstoogmerk", "VZW"),
    ("Societate cu răspundere limitată", "SRL"), ("Societate pe acțiuni", "SA"),
    ("Еднолично дружество с ограничена отговорност", "ЕООД"),
    ("Дружество с ограничена отговорност", "ООД"),
    ("Еднолично акционерно дружество", "ЕАД"), ("Акционерно дружество", "АД"),
    ("Едноличен търговец", "ЕТ"),
    ("Společnost s ručením omezeným", "SRO"), ("Akciová společnost", "AS"),
    ("Veřejná obchodní společnost", "VOS"), ("Komanditní společnost", "KS"),
    ("Obecně prospěšná společnost", "OPS"), ("Zapsaný spolek", "ZS"),
    ("Zapsaný ústav", "ZU"),
    ("Spoločnosť s ručením obmedzeným", "SRO"), ("Akciová spoločnosť", "AS"),
    ("Verejná obchodná spoločnosť", "VOS"), ("Komanditná spoločnosť", "KS"),
    ("Korlátolt felelősségű társaság", "KFT"),
    ("Zártkörűen működő részvénytársaság", "ZRT"),
    ("Nyilvánosan működő részvénytársaság", "NYRT"), ("Betéti társaság", "BT"),
    ("Közkereseti társaság", "KKT"), ("Részvénytársaság", "RT"),
    ("Jednostavno društvo s ograničenom odgovornošću", "JDOO"),
    ("Društvo s ograničenom odgovornošću", "DOO"), ("Dioničko društvo", "DD"),
    ("Družba z omejeno odgovornostjo", "DOO"), ("Delniška družba", "DD"),
    ("Akcionarsko društvo", "AD"),
    ("Ανώνυμη Εταιρεία", "ΑΕ"), ("Εταιρεία Περιορισμένης Ευθύνης", "ΕΠΕ"),
    ("Ιδιωτική Κεφαλαιουχική Εταιρεία", "ΙΚΕ"), ("Ομόρρυθμη Εταιρεία", "ΟΕ"),
    ("Ετερόρρυθμη Εταιρεία", "ΕΕ"),
    ("Aktiebolaget", "AB"), ("Aktiebolag", "AB"), ("Handelsbolag", "HB"),
    ("Kommanditbolag", "KB"), ("Julkinen osakeyhtiö", "OYJ"), ("Osakeyhtiö", "OY"),
    ("Kommandiittiyhtiö", "KY"), ("Avoin yhtiö", "AY"), ("Toiminimi", "TMI"),
    ("Anpartsselskab", "APS"), ("Aktieselskabet", "AS"), ("Aktieselskab", "AS"),
    ("Allmennaksjeselskap", "ASA"), ("Aksjeselskap", "AS"),
    ("Andelsselskab med begrænset ansvar", "AMBA"),
    ("Public limited company", "PLC"), ("Limited liability partnership", "LLP"),
    ("Limited liability company", "LLC"), ("Limited partnership", "LP"),
    ("Designated activity company", "DAC"), ("Company limited by guarantee", "CLG"),
    ("Unlimited company", "UC"), ("Limited", "LTD"), ("Incorporated", "INC"),
    ("Corporation", "CORP"),
    ("Товариство з обмеженою відповідальністю", "ТОВ"),
    ("Общество с ограниченной ответственностью", "ООО"),
)
#: Short forms written across several tokens ("Sp. z o.o.", "spol. s r.o.",
#: "d. o. o.", "GmbH & Co. KG"); a form inside ONE token loses its dots
#: and slashes on its own.
_SPLIT_FORMS: tuple[tuple[str, str], ...] = (
    (r"SP\.?\s*Z[\s.]*O[\s.]*O\.?", "SPZOO"),
    (r"SP\.\s*([JKP])\.?", r"SP\1"),
    (r"SP\.?\s*KOM\.?", "SPK"),
    (r"SPOL\.?\s*S[\s.]*R[\s.]*O\.?", "SRO"),
    (r"S\.\s*R\.\s*O\.?", "SRO"),
    (r"D\.\s*O\.\s*O\.?", "DOO"),
    (r"D\.\s*D\.?", "DD"),
    (r"GMBH\s*(?:&|\+|UND)\s*CO\.?\s*KG", "GMBHCOKG"),
)
_SEP = r"[\s'’`\-–]+"
#: Initials written apart, "S. A.", "S. L. U.", "e. V.", or without the
#: last dot, "S.A.U": joined, so a form spelled that way is one token like
#: "S.A." is.
_INITIALS = re.compile(
    r"(?<![\w.])(?:[^\W\d_]\.\s*){2,}(?:[^\W\d_](?![\w.]))?", re.UNICODE)
#: Single letters closing a name, however they are separated: "S. L",
#: "S L", "S,A,". Only at the end, where a legal form stands; in the
#: middle, "A B Logistics" would turn into a Swedish AB.
_TRAILING_INITIALS = re.compile(
    r"(?<![\w.])((?:[^\W\d_][\s.,]+){1,3}[^\W\d_])[\s.,]*$", re.UNICODE)


def _phrase(text: str) -> re.Pattern:
    words = [re.escape(w) for w in re.split(r"[\s\-]+", fold(text)) if w]
    return re.compile(r"(?<!\w)" + _SEP.join(words) + r"(?!\w)", re.UNICODE)


_LONG = tuple(
    (_phrase(text), fold(abbrev))
    for text, abbrev in sorted(_LONG_FORMS, key=lambda f: -len(f[0]))
)
_SPLIT = tuple(
    (re.compile(r"(?<!\w)" + rx + r"(?!\w)", re.UNICODE), abbrev) for rx, abbrev in _SPLIT_FORMS
)
_TOKENS = re.compile(r"[\s,;()\[\]]+")
_NOT_WORD = re.compile(r"[\W_]+", re.UNICODE)


def forms_of(country: str | None) -> frozenset[str]:
    """The legal forms registered in a country; the generic few elsewhere."""
    return FORMS_BY_COUNTRY.get((country or "").upper(), GENERIC_FORMS)


def name_key(name: str, country: str | None) -> tuple[str, frozenset[str]]:
    """(the name without its legal form, the forms taken off).

    The key is the name folded (case, diacritics), with long forms
    abbreviated, the country's forms removed from either end, and every
    space, quote and punctuation mark dropped, so "A. PUNDURA
    KONSULTĀCIJU CENTRS, SIA" and "SIA “A.Pundura konsultāciju centrs”"
    both read APUNDURAKONSULTACIJUCENTRS. A form in the middle of the name
    is part of it.
    """
    words, forms = name_words(name, country)
    return "".join(words), forms


@lru_cache(maxsize=65_536)
def name_words(name: str, country: str | None) -> tuple[tuple[str, ...], frozenset[str]]:
    """name_key before its words are joined: (the words, the forms)."""
    text = fold(name or "")
    for rx, abbrev in _LONG:
        text = rx.sub(f" {abbrev} ", text)
    for rx, abbrev in _SPLIT:
        text = rx.sub(f" {abbrev} ", text)
    text = _INITIALS.sub(lambda m: " " + _NOT_WORD.sub("", m.group(0)) + " ", text)
    text = _TRAILING_INITIALS.sub(lambda m: " " + _NOT_WORD.sub("", m.group(1)), text.strip())
    words = [w for w in (_NOT_WORD.sub("", t) for t in _TOKENS.split(text)) if w]
    allowed = forms_of(country)
    aliases = FORM_ALIASES.get((country or "").upper(), {})
    taken: set[str] = set()
    while words and words[0] in allowed:
        taken.add(aliases.get(words[0], words[0]))
        words.pop(0)
    while words and words[-1] in allowed:
        taken.add(aliases.get(words[-1], words[-1]))
        words.pop()
    return tuple(words), frozenset(taken - {""})


def same_name(a: str, b: str, country: str | None) -> bool:
    """Are these one name, legal form aside? Both keys must be equal and
    non-empty, and the forms must agree where both names carry one."""
    key_a, forms_a = name_key(a or "", country)
    key_b, forms_b = name_key(b or "", country)
    if not key_a or key_a != key_b:
        return False
    return not (forms_a and forms_b) or forms_a == forms_b
