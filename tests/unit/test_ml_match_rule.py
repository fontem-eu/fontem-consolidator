"""MlCompanyMatch: retrieval gates, thresholds per regime, the identifier veto.

Neo4j and the profile read are faked; the shipped model scores the pairs,
so these tests also pin that the rule and the model agree on features.
"""

# protected-access: the tests drive the rule's private retrieval seam.
# pylint: disable=protected-access

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import settings
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.profile import Profile, from_contracts
from src.consolidator.rules.base import Candidate, Entity
from src.consolidator.rules.company.ml_match import MlCompanyMatch
from src.consolidator.rules.loader import load_all
from src.consolidator.rules.registry import list_rules

MODEL = ml_model.load(ml_model.DEFAULT_PATH)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", True)


def _entity(gid="me", name="Euroimmun Polska Sp. z o.o.", **props):
    return Entity("Company", gid, {"gmr_id": gid, "name": name, "country": "POL", **props})


def _contracts(n, buyer="b1", nuts="PL911", cpv="33696500"):
    return [{"buyer": buyer, "buyer_contracts": 40, "nuts": nuts, "cpv": cpv,
             "year": "2025", "value": 50000} for _ in range(n)]


@pytest.mark.asyncio
async def test_off_unless_enabled(monkeypatch):
    monkeypatch.setattr(settings, "ml_match_enabled", False)
    assert not await MlCompanyMatch().applies(_entity())


@pytest.mark.asyncio
async def test_applies_to_named_companies_with_a_country():
    rule = MlCompanyMatch()
    assert await rule.applies(_entity())
    assert not await rule.applies(Entity("Company", "x", {"name": "Acme"}))


@pytest.mark.asyncio
async def test_search_lowercases_so_lucene_operators_are_words():
    session = AsyncMock()
    result = MagicMock()
    result.__aiter__.return_value = iter([])
    session.run = AsyncMock(return_value=result)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        await MlCompanyMatch()._search(_entity(name="Smith AND Jones OR Partners"))
    assert session.run.call_args.kwargs["text"] == "smith and jones or partners"
    assert session.run.call_args.kwargs["limit"] == settings.ml_match_top_k


@pytest.mark.asyncio
async def test_candidates_skip_identical_and_dissimilar_names_and_score_the_rest():
    me = _entity()
    hits = [
        {"gmr_id": "same", "name": "EUROIMMUN POLSKA SP. Z O.O.", "country": "POL"},  # same name
        {"gmr_id": "far", "name": "Polska Grupa Zbrojeniowa", "country": "POL"},  # dissimilar
        {"gmr_id": "near", "name": '"EUROIMMNUN POLSKA" Sp. z o.o.', "country": "POL"},
    ]
    profiles = {
        "me": from_contracts(me.properties["name"], "POL", _contracts(6)),
        "near": from_contracts(hits[2]["name"], "POL", _contracts(4)),
    }
    loader = AsyncMock(return_value=profiles)
    rule = MlCompanyMatch()
    with patch.object(MlCompanyMatch, "_search", AsyncMock(return_value=hits)), \
            patch("src.consolidator.rules.company.ml_match.load_profiles", loader), \
            patch("src.consolidator.neo4j.client.get_driver", AsyncMock()):
        candidates = await rule.find_candidates(me)
    assert [c.entity.id for c in candidates] == ["near"]
    assert loader.call_args.args[2] == ["me", "near"]  # only in-domain hits are read
    assert loader.call_args.kwargs["max_contracts"] == settings.ml_match_max_contracts
    ctx = candidates[0].context
    assert ctx["ml_regime"] == "context"
    assert 0.0 <= ctx["ml_probability"] <= 1.0


@pytest.mark.asyncio
async def test_a_company_without_contracts_is_scored_on_names():
    me = _entity()
    hit = {"gmr_id": "gleif", "name": "EUROIMMUN Polska Spółka z o.o.", "country": "POL"}
    profiles = {"gleif": Profile(hit["name"], "POL")}  # GLEIF: no contracts, me: not loaded
    with patch.object(MlCompanyMatch, "_search", AsyncMock(return_value=[hit])), \
            patch("src.consolidator.rules.company.ml_match.load_profiles",
                  AsyncMock(return_value=profiles)), \
            patch("src.consolidator.neo4j.client.get_driver", AsyncMock()):
        (candidate,) = await MlCompanyMatch().find_candidates(me)
    assert candidate.context["ml_regime"] == "name_only"


def _candidate(p, regime="context", **props):
    target = Entity("Company", "them", {"gmr_id": "them", "name": "x", "country": "POL", **props})
    return Candidate(entity=target, context={"ml_probability": p, "ml_regime": regime})


@pytest.mark.parametrize("regime", ["context", "name_only"])
@pytest.mark.asyncio
async def test_thresholds_decide_per_regime(regime):
    th = MODEL.thresholds[regime]
    rule = MlCompanyMatch()
    above_auto = await rule.resolve(_entity(), _candidate(th.auto + 1e-6, regime))
    between = await rule.resolve(_entity(), _candidate((th.auto + th.candidate) / 2, regime))
    at_candidate = await rule.resolve(_entity(), _candidate(th.candidate, regime))
    assert above_auto.action == "merge"
    assert above_auto.details["ml_threshold"] == th.auto
    assert between.action == "flag"
    assert between.confidence == pytest.approx((th.auto + th.candidate) / 2)
    assert at_candidate.action == "noop"  # strictly above, as calibrated
    assert above_auto.details["ml_model"] == "company-match/1"


@pytest.mark.asyncio
async def test_a_hard_identifier_conflict_is_never_matched():
    me = _entity(vat="PL5252344078")
    decision = await MlCompanyMatch().resolve(me, _candidate(0.99999, vat="PL1132853869"))
    assert decision.action == "noop"
    assert decision.details["skipped"] == "hard_id_conflict"


def test_registered_between_identifier_rules_and_name_rules():
    load_all()
    names = [r.name for r in list_rules()]
    assert names.index("successor_lei_match") < names.index("ml_company_match")
    assert names.index("ml_company_match") < names.index("exact_name_country_match")
    rule = next(r for r in list_rules() if r.name == "ml_company_match")
    # It asserts through the global auto-merge gate, never around it.
    assert not rule.force_auto_merge
