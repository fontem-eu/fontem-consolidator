"""Cluster-aware matching: pooled profiles, the cross-cluster identifier check,
the v2 features, and ml_company_match's pooled path.

The cases are the ones prod showed (2026-11-24): clusters that already hold two
LEIs or VATs, a node with no contracts whose cluster has some, a candidate that
is already a member.
"""

# protected-access: the tests drive the rule's private retrieval seam.
# pylint: disable=protected-access

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import settings
from src.consolidator.ml.cluster import (MAX_HOPS, MAX_MEMBERS, cluster_conflict,
                                         load_cluster_profiles, member_identifiers, pooled)
from src.consolidator.ml.features import (CLUSTER_FEATURES, FEATURES_V2, best_names,
                                          in_domain_v2, pair_features_v2)
from src.consolidator.ml.profile import Profile
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.ml import model as ml_model
from src.consolidator.rules.company.ml_match import (SEARCH_SPELLINGS, V2_PATH, MlCompanyMatch,
                                                     _variant)

CLOSEST, SPLIT = _variant(ml_model.load(V2_PATH))

ROW = {"buyer": "b1", "buyer_contracts": 9, "nuts": "PL911", "cpv": "33696500",
       "year": "2025", "value": 1000.0}


def test_identifiers_are_canonical_and_deduplicated():
    ids = member_identifiers([{"lei": "529900t8bm49aursdo55", "vat": "PL 525-219-17-81"},
                              {"lei": "529900T8BM49AURSDO55", "vat": "PL5252191781"},
                              {"registered_as": "HRB 1"}])
    assert ids == {"lei": ["529900T8BM49AURSDO55"], "vat": ["PL5252191781"],
                   "registered_as": ["HRB1"]}


def test_a_cluster_pools_spellings_contracts_and_members():
    p = pooled("POL", [{"gmr_id": "a", "name": "Aesculap Chifa Sp. z o.o."},
                       {"gmr_id": "b", "name": "AESCULAP CHIFA SP Z O O"},
                       {"gmr_id": "c", "name": "Aesculap Chifa Sp. z o.o."}], [ROW, ROW])
    assert p.name == "Aesculap Chifa Sp. z o.o."  # the node's own spelling first
    assert p.spellings == ("Aesculap Chifa Sp. z o.o.", "AESCULAP CHIFA SP Z O O")
    assert p.members == 3
    assert p.member_ids == ("a", "b", "c")
    assert p.contracts == 2
    assert p.buyers == {"b1": 2}
    assert Profile.from_json(p.to_json()) == p


def test_a_single_node_profile_keeps_its_v1_shape():
    assert set(Profile("x").to_json()) == {"name", "country", "buyers", "buyer_contracts",
                                           "nuts", "cpv", "years", "value_median", "contracts"}
    assert Profile("x").spellings == ("x",)


def _p(**ids):
    return Profile("x", identifiers={k: list(v) for k, v in ids.items()})


@pytest.mark.parametrize("a,b,conflict", [
    (_p(lei=["L1"]), _p(lei=["L2"]), "lei"),
    (_p(lei=["L1", "L2"]), _p(lei=["L2"]), None),             # a cluster already holding both
    (_p(vat=["V1"], registered_as=["R1"]), _p(vat=["V1"], registered_as=["R2"]), None),
    (_p(registered_as=["R1"]), _p(registered_as=["R2"]), "registered_as"),
    (_p(lei=["L1"]), _p(vat=["V1"]), None),                   # nothing comparable
])
def test_identifiers_are_compared_across_clusters(a, b, conflict):
    got = cluster_conflict(a, b)
    assert (got[0] if got else None) == conflict


class _Result:
    def __init__(self, records):
        self._records = records

    def __aiter__(self):
        self._it = iter(self._records)  # pylint: disable=attribute-defined-outside-init
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


@pytest.mark.asyncio
async def test_cluster_read_is_bounded_and_pools_each_row():
    session = AsyncMock()
    session.run = AsyncMock(return_value=_Result([{
        "id": "a", "country": "POL", "contracts": [ROW],
        "members": [{"gmr_id": "a", "name": "Acme"},
                    {"gmr_id": "b", "name": "ACME SA", "lei": "529900T8BM49AURSDO55"}],
    }]))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    got = await load_cluster_profiles(driver, None, ["a"], max_contracts=7)
    assert session.run.call_args.kwargs == {"ids": ["a"], "max_contracts": 7,
                                            "max_hops": MAX_HOPS, "max_members": MAX_MEMBERS}
    assert got["a"].members == 2
    assert got["a"].contracts == 1
    assert await load_cluster_profiles(driver, None, [], max_contracts=7) == {}


def test_v2_compares_the_closest_spellings():
    cluster = Profile("NIRCO, SL", names=("NIRCO, SL", "Nirco Sociedad Limitada"), members=2)
    assert best_names(cluster, Profile("Nirco S.L.")) == ("NIRCO, SL", "Nirco S.L.")
    x = dict(zip(FEATURES_V2, pair_features_v2(cluster, Profile("Nirco S.L."))))
    assert len(FEATURES_V2) == len(pair_features_v2(cluster, Profile("y")))
    assert x["members_max"] == pytest.approx(math.log1p(2))
    assert x["members_min"] == pytest.approx(math.log1p(1))
    assert set(CLUSTER_FEATURES) <= set(FEATURES_V2)


def test_v2_domain_is_judged_on_the_closest_spellings():
    cluster = Profile("Medtronic", names=("Medtronic", "Medtronic Portugal, Lda"), members=2)
    assert in_domain_v2(cluster, Profile("MEDTRONIC PORTUGAL, UNIPESSOAL, LDA"), 80)
    assert not in_domain_v2(cluster, Profile("medtronic portugal lda"), 80)  # the same name


@pytest.fixture(name="pooling")
def _pooling(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", True)
    monkeypatch.setattr(settings, "ml_match_pooling", True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("pooling")
async def test_pooled_candidates_search_every_spelling_and_skip_members():
    me = Entity("Company", "me", {"gmr_id": "me", "name": "Euroimmun Polska Sp. z o.o.",
                                  "country": "POL"})
    mine = pooled("POL", [{"gmr_id": "me", "name": "Euroimmun Polska Sp. z o.o."},
                          {"gmr_id": "m2", "name": "EUROIMMUN POLSKA SPÓŁKA Z O.O."}], [ROW] * 3)
    hits = [{"gmr_id": "m2", "name": "EUROIMMUN POLSKA SPÓŁKA Z O.O."},  # already a member
            {"gmr_id": "t", "name": '"EUROIMMNUN POLSKA" Sp. z o.o.'},
            {"gmr_id": "x", "name": "Euroimmun Polska Sp z o o Oddział Wrocław",
             "lei": "549300ICP32QH9HJFZ73"}]
    theirs = {"t": pooled("POL", [{"gmr_id": "t", "name": hits[1]["name"]}], [ROW]),
              "x": pooled("POL", [{"gmr_id": "x", "name": hits[2]["name"],
                                 "lei": "549300ICP32QH9HJFZ73"}], [ROW])}
    mine = Profile(**{**mine.__dict__, "identifiers": {"lei": ["529900T8BM49AURSDO55"]}})
    loader = AsyncMock(side_effect=[{"me": mine}, theirs])
    search = AsyncMock(return_value=hits)
    with patch.object(MlCompanyMatch, "_search", search), \
            patch("src.consolidator.rules.company.ml_match.load_cluster_profiles", loader), \
            patch("src.consolidator.neo4j.client.get_driver", AsyncMock()):
        candidates = {c.entity.id: c for c in await MlCompanyMatch().find_candidates(me)}
    # Searched under each spelling when names are judged on the closest pair,
    # under its own alone otherwise.
    assert search.await_count == (min(SEARCH_SPELLINGS, 2) if CLOSEST else 1)
    assert "m2" not in candidates
    assert candidates["t"].context["ml_regime"] == ("context_pooled" if SPLIT else "context")
    assert candidates["x"].context["ml_cluster_conflict"] == "lei"


@pytest.mark.asyncio
@pytest.mark.usefixtures("pooling")
async def test_a_cluster_identifier_conflict_is_never_matched():
    me = Entity("Company", "me", {"gmr_id": "me", "name": "x", "country": "POL"})
    target = Entity("Company", "t", {"gmr_id": "t", "name": "y", "country": "POL"})
    candidate = Candidate(entity=target,
                          context={"ml_probability": 0.99999, "ml_regime": "context",
                                   "ml_cluster_sizes": [2, 1], "ml_cluster_conflict": "lei"})
    decision = await MlCompanyMatch().resolve(me, candidate)
    assert decision.action == "noop"
    assert decision.details["skipped"] == "cluster_id_conflict"
    assert decision.details["ml_model"] == "company-match/2"


def test_v2_evaluator_reproduces_scikit_learn():
    golden = json.loads((Path(__file__).with_name("fixtures")
                         / "company_match_v2_golden.json").read_text())["rows"]
    model = ml_model.load(V2_PATH)
    assert list(model.features) == FEATURES_V2
    assert len(golden) >= 100
    for row in golden:
        x = [math.nan if v is None else v for v in row["x"]]
        assert model.probability(x) == pytest.approx(row["p"], abs=1e-9)


def test_shipped_v2_is_the_released_one():
    manifest = Path(__file__).parents[2] / "ml" / "releases" / "company-match-v2.json"
    files = {f["file"]: f for f in json.loads(manifest.read_text())["files"]}
    assert files[V2_PATH.name]["sha256"] == hashlib.sha256(V2_PATH.read_bytes()).hexdigest()
    for dataset in ml_model.load(V2_PATH).meta["training"]["datasets"]:
        assert files[dataset["file"]]["sha256"] == dataset["sha256"]


def test_both_comparisons_put_the_closest_spelling_beside_the_own_one():
    from src.consolidator.ml.features import (  # pylint: disable=import-outside-toplevel
        CLOSEST_FEATURES, FEATURES_V3, pair_features_v3)
    cluster = Profile("Afry Infrastructure", names=("Afry Infrastructure", "ÅF Infrastructure AB"),
                      members=2)
    x = dict(zip(FEATURES_V3, pair_features_v3(cluster, Profile("ÅF-Infrastructure AB"))))
    assert len(FEATURES_V3) == len(FEATURES_V2) + len(CLOSEST_FEATURES)
    assert x["best_n_tset"] > x["n_tset"]  # the closest spelling is ÅF's, not Afry's
