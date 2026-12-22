from pydantic_settings import BaseSettings, SettingsConfigDict

# Embedding dimensionality per linguistics backend — mirrors the
# fontem-linguistics catalog (src/domain/catalog.py). Used to keep the
# configured default backend consistent with the Neo4j vector index
# dims (see src/consolidator/neo4j/migrations.py); a backend whose dim
# differs from the index produces vectors the index silently refuses
# to hold, which kills embedding-cosine matching end to end.
EMBEDDING_BACKEND_DIMS: dict[str, int] = {
    "labse-local": 768,
    "minilm-local": 384,
    "mistral-embed": 1024,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONSOLIDATOR_", extra="ignore")

    neo4j_uri: str = "bolt://neo4j.fontem-prod.svc.cluster.local:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # Start flag-only; flip after the decision log has been observed.
    auto_merge_enabled: bool = False

    # Jaro-Winkler similarity on normalised names (uppercase + legal-form
    # suffixes stripped). 0.92 keeps very-close variants while rejecting
    # parent/subsidiary pairs like "SOCOTEC" vs "SOCOTEC CONSTRUCTION" (~0.88).
    fuzzy_name_threshold: float = 0.92
    # The fuzzy rule's proposals for names that differ (typos, added words):
    # retired 2026-12-20 for ml_company_match, which proposes them better.
    # True brings the old path back; its same-name path is unaffected.
    fuzzy_propose_names_differ: bool = False
    # Minimum length of the normalised (legal-form-stripped) name for the
    # fuzzy rule to consider it at all. A 1-3 character remainder like "MBS"
    # or "GK" matches dozens of unrelated companies per country and carries
    # no corroborating field on the procurement-stub side, so it is noise
    # the reviewer can never resolve. Exact-name matching still covers them.
    fuzzy_min_distinctive_chars: int = 4
    # Shared-boilerplate guard. When two normalised names share a common
    # prefix at least this long, that prefix is assumed to be an unstripped
    # legal form or other boilerplate rather than the company identity, and
    # the parts AFTER it must independently clear fuzzy_name_threshold.
    # See rules/company/fuzzy.py for why a wordlist alone is not enough.
    fuzzy_shared_prefix_guard_chars: int = 8
    gds_similarity_threshold: float = 0.7
    # Rule decisions (consolidation.decision_log, origin='rule') older than
    # this are pruned by the sweeper; human decisions are kept. The
    # :SAME_AS_CANDIDATE edge itself carries every rule's latest detection.
    decision_retention_days: int = 180
    gds_top_k: int = 5

    # fontem-linguistics — the name embeddings (translation is
    # fontem-translator's). Deployed as a singleton in the
    # linguistics-service namespace; every environment
    # (including prod) points at the same URL.
    linguistics_url: str = "http://fontem-linguistics.linguistics-service.svc.cluster.local:8080"
    linguistics_enabled: bool = True
    linguistics_timeout_s: float = 60.0
    # Default embedding backend MUST form a working pipeline with the
    # authority_name_embedding_idx vector index (768-d, migrations.py):
    # labse-local is 768-d, so enrichment writes vectors the index can
    # hold and embedding_cosine_authority can compare. A mismatched-dim
    # index silently does NOT index vectors, which is exactly how the
    # embedding-similarity feature shipped dead-on-arrival once. See
    # EMBEDDING_BACKEND_DIMS above and tests/unit/test_config.py, which
    # pins this consistency.
    #
    # LaBSE, self-hosted in linguistics (owner's choice, 2026-09-28): free,
    # multilingual, no key to lose. It was abandoned in July because its
    # weights were "missing from the mirror"; the real cause was the
    # fetch-models init container OOMKilled mid-download and then trusting
    # config.json as proof of a complete snapshot (fontem-linguistics fix).
    linguistics_embedding_backend: str = "labse-local"

    # embedding_cosine_authority rule — flags Authority duplicates whose
    # LaBSE name-embedding cosine is above threshold. Never auto-merges.
    #
    # Calibration history:
    # - First canary (threshold=0.75, top_k=10) over-matched: LaBSE clusters
    #   by institutional role, so "music academy in X" ≈ "music academy in Y"
    #   at ~0.89. Role-lookalike pairs dominated the mid band.
    # - Second pass (current): 0.90 threshold cuts ~75% of the noise; top_k
    #   3 prevents quota-saturation per entity; a minimum Jaro-Winkler on the
    #   raw names forces some token overlap, rejecting pure role matches.
    #   cross-country-only because same-country string duplicates are already
    #   caught by fuzzy_name_same_country_authority.
    embedding_cosine_enabled: bool = True
    embedding_cosine_threshold: float = 0.90
    embedding_cosine_top_k: int = 3
    embedding_cosine_jaro_winkler_min: float = 0.45
    embedding_cosine_cross_country_only: bool = True
    # Homogeneity is enforced query-side: the Cypher WHERE gate on
    # node.name_embedding_encoder = $enc guarantees every compared pair
    # shares the same encoder. We no longer maintain an app-level
    # allowlist — any encoder present in the graph is legitimate for its
    # own siblings, and adding a new encoder (Mistral, MiniLM, ...) no
    # longer needs a config-and-redeploy dance.
    #
    # DEPRECATED — retained for backward-compat only, ignored by the rule.
    # (Was: 'labse@1.0.0-836121a'. When we ran on that whitelist while the
    # linguistics service was actually returning mistral-embed encoder-ids,
    # the rule silently abstained on every Authority for 52 days.)
    embedding_cosine_accepted_encoders: str = ""

    # Learned company matching (rules/company/ml_match.py): the company-match
    # model asserts above its FP0 threshold and flags above FP0.1. Off unless
    # an environment turns it on -- prod renders this chart from main, so the
    # default must be the safe one. Empty model path = the model shipped in
    # src/consolidator/ml/models/.
    ml_match_enabled: bool = False
    ml_match_model_path: str = ""
    # Fulltext hits scored per entity, as the fuzzy rule's 20.
    ml_match_top_k: int = 20
    # Most recent contracts read per company. Must match what the training
    # profiles used (ml/build_*.py MAX_CONTRACTS), or the features drift.
    ml_match_max_contracts: int = 200
    # Cluster-aware matching (model v2, ml/cluster.py): each side read as its
    # SAME_AS cluster -- pooled spellings, contracts and identifiers -- and
    # identifiers checked across both clusters. Off: v1 on single nodes.
    # Separate from ml_match_enabled so an image carrying v2 changes nothing
    # until an environment opts in.
    ml_match_pooling: bool = False
    ml_match_v2_model_path: str = ""
    # Wide context (model v4, ml/context.py): with pooling on, read every
    # company's contracts, titles, procedures, partners, tenders and register
    # facts, and score with v4. Off: v2.
    ml_match_wide: bool = False
    ml_match_v4_model_path: str = ""
    # Learned same-name matching (rules/company/ml_same_name.py): the pairs
    # ml_match abstains on, two names that fold to one string. Off unless an
    # environment turns it on, as above. Empty path = the shipped model.
    ml_same_name_enabled: bool = False
    ml_same_name_model_path: str = ""
    # The pair encoder (src/encoder/, one pod on each prod node's iGPU), asked
    # by ml_company_match about the pairs it found. Shadow: what the encoder
    # would do is recorded (audit.record_shadow) and no decision changes.
    # Empty = not asked; prod renders this chart from main.
    ml_encoder_url: str = ""
    ml_encoder_timeout_s: float = 3.0
    # Either model decides (owner, 2026-12-22): assert if the trees or the
    # encoder is past its automatic line, propose if either is past its
    # candidate line. Off: shadow, as above.
    ml_encoder_decides: bool = False

    # Wikidata linking: HAS_WIKI from Company / Authority / Lobbyist to the
    # item they are (gitops docs/roadmap/wikidata-enrichment.md).
    #
    # Off unless an environment turns it on. Prod renders this chart from
    # main, so a default of True would start linking there on merge.
    wikidata_enabled: bool = False
    # The mirror lives only in prod Virtuoso, so every environment reads it
    # there. Read-only, public reference data: nothing writes through this.
    # Plain http inside the cluster, as for every in-cluster service here:
    # the hop is pod to pod and there is no TLS terminator to speak to.
    wikidata_sparql_url: str = (
        "http://virtuoso.fontem-prod.svc.cluster.local:8890/sparql"  # NOSONAR
    )
    wikidata_timeout_s: float = 10.0
    # The name lane links an entity with no register-number match to the
    # one item in its country whose label matches its name this closely.
    # 0.92: at it, 98% of links named the right item in calibration against
    # register-number ground truth (2026-10-11, wikidata/names.py). Above
    # 1 switches the lane off.
    wikidata_fuzzy_threshold: float = 0.92


settings = Settings()
