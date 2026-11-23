"""Register all rules at import. Call load_all() once at app startup."""

from src.consolidator.rules.authority.basic import (
    ExactAuthorityIdMatch,
    ExactNameAnyCountryAuthority,
    ExactNameCountryMatchAuthority,
    FuzzyNameSameCountryAuthority,
)
from src.consolidator.rules.authority.embedding_similarity import (
    EmbeddingCosineSameAuthority,
)
from src.consolidator.rules.authority.name_embedding import AuthorityNameEmbedding
from src.consolidator.rules.company.authority_twin import CompanyAuthorityTwin
from src.consolidator.rules.company.exact_identifiers import (
    ExactCikMatch,
    ExactLeiMatch,
    ExactVatMatch,
)
from src.consolidator.rules.company.fuzzy import FuzzyNameSameCountry
from src.consolidator.rules.company.ml_match import MlCompanyMatch
from src.consolidator.rules.company.ml_same_name import MlSameNameMatch
from src.consolidator.rules.company.name_country import ExactNameCountryMatch
from src.consolidator.rules.company.register_number import ExactRegisterNumberMatch
from src.consolidator.rules.company.successor import SuccessorLeiMatch
from src.consolidator.rules.gds.node_similarity import (
    GdsNodeSimilarityAuthority,
    GdsNodeSimilarityCompany,
)
from src.consolidator.rules.registry import register
from src.consolidator.wikidata.rule import WikidataLink


# Idempotency flag for the at-startup load — keeping it lowercase
# matches the mutable-cache convention used elsewhere in the package
# (eventlog._log_singleton, neo4j.client._driver).
_loaded = False  # pylint: disable=invalid-name


def load_all() -> None:
    global _loaded  # pylint: disable=global-statement
    if _loaded:
        return
    _loaded = True
    # Company — confidence-ordered via the registry's sort
    register(ExactLeiMatch())
    register(ExactCikMatch())
    register(ExactVatMatch())
    # The national register number (0.99): the country's nationwide number,
    # a VAT that embeds it, or the same number in the same register.
    register(ExactRegisterNumberMatch())
    # Succession consolidation (active + retired LEI → merge, preserve retired
    # in historic_leis). 0.98 confidence — runs after exact-id rules.
    register(SuccessorLeiMatch())
    # Learned matcher (0.96): names + what two companies' contracts share.
    # Off unless settings.ml_match_enabled; see rules/company/ml_match.py.
    register(MlCompanyMatch())
    # Its counterpart for two names that fold to one string, which
    # ml_company_match abstains on. Off unless settings.ml_same_name_enabled.
    register(MlSameNameMatch())
    register(ExactNameCountryMatch())
    register(FuzzyNameSameCountry())
    register(GdsNodeSimilarityCompany())
    # Company <-> Authority: one public body under two labels (the Recovery
    # Fund's recipients, TED's municipalities winning contracts). Asserts
    # :SAME_AS across the labels; see rules/company/authority_twin.py.
    register(CompanyAuthorityTwin())
    # Authority
    # The name vector first (confidence 1.0, tie-broken by insertion order):
    # the cosine rule below compares it. Translating names is not this
    # service's job — fontem-translator publishes TranslateAuthorityName.
    register(AuthorityNameEmbedding())
    register(ExactAuthorityIdMatch())
    register(ExactNameCountryMatchAuthority())
    # Cross-country same-name flag for EU bodies (EEAS, JRC, eu-LISA, …).
    # Confidence 0.90 — runs after same-country exact (0.95) and below fuzzy.
    register(ExactNameAnyCountryAuthority())
    # LaBSE cosine-similarity flag (confidence 0.87). Catches cross-
    # lingual duplicates (e.g. Italian / English names of the same
    # ministry) that string rules miss. Never auto-merges.
    register(EmbeddingCosineSameAuthority())
    register(FuzzyNameSameCountryAuthority())
    register(GdsNodeSimilarityAuthority())
    # Company, Authority, Lobbyist -> their Wikidata item (HAS_WIKI). Off
    # unless settings.wikidata_enabled; see wikidata/rule.py.
    register(WikidataLink())
