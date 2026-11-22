"""Company <-> Authority twins: one public body under two labels.

What this pins: the rule looks up the other label by cleaned name and
country from either side; a long name, or any name an identifier
corroborates, is asserted across the labels; a short uncorroborated
name, or one with too many twins, is only proposed; and the action
layer addresses each end by its own label and key, so the candidate,
the AssertSameAs IRIs, the settled check, the mark and the correction
all land on the two real nodes.
"""
# pylint: disable=protected-access
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consolidator import actions
from src.consolidator.rules.base import Candidate, Decision, Entity
from src.consolidator.rules.company import authority_twin as at
from src.consolidator.rules.company.authority_twin import CompanyAuthorityTwin
from tests.unit.test_fuzzy_name import _fake_driver


def _company(name="Lejre Kommune", **props):
    return Entity("Company", "c-1", {"gmr_id": "c-1", "name": name, "country": "DNK", **props})


def _authority(name="Lejre Kommune", **props):
    return Entity("Authority", "a-1",
                  {"authority_id": "a-1", "name": name, "country": "DNK", **props})


# ── identifiers ───────────────────────────────────────────────────────


@pytest.mark.parametrize("company,national_id", [
    ({"vat": "RO326768"}, "RO326768"),
    ({"vat": "PL9562086885"}, "NIP 9562086885, REGON 871118684"),
    ({"registered_as": "31774756"}, "ORG-31 77 47 56"),
    ({"vat": "IT01008081000"}, "01008081000"),
])
def test_a_company_number_inside_the_national_id_corroborates(company, national_id):
    assert at.corroborated(company, {"national_id": national_id})


@pytest.mark.parametrize("company,national_id", [
    ({"vat": "PL9562086885"}, "PL714"),          # too short to mean anything
    ({}, "29188548"),                             # nothing on the company side
    ({"vat": "DK29188548"}, None),
    ({"vat": "DK11111111"}, "29188548"),          # a different number
])
def test_otherwise_nothing_is_corroborated(company, national_id):
    assert not at.corroborated(company, {"national_id": national_id})


# ── find_candidates ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_company_looks_for_authorities_and_an_authority_for_companies():
    rule = CompanyAuthorityTwin()
    driver = _fake_driver([{"o": {"authority_id": "a-1", "name": "Lejre Kommune",
                                  "country": "DNK"}}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(_company())
    query = driver.session.return_value.__aenter__.return_value.run.await_args.args[0]
    assert "MATCH (o:Authority)" in query and "name_clean = apoc.text.clean($name)" in query
    assert [(c.entity.entity_type, c.entity.id) for c in out] == [("Authority", "a-1")]
    assert out[0].context == {"twins": 1}

    driver = _fake_driver([{"o": {"gmr_id": "c-1", "name": "Lejre Kommune", "country": "DNK"}}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(_authority())
    query = driver.session.return_value.__aenter__.return_value.run.await_args.args[0]
    assert "MATCH (o:Company)" in query
    assert [(c.entity.entity_type, c.entity.id) for c in out] == [("Company", "c-1")]


@pytest.mark.asyncio
async def test_applies_needs_a_name_and_a_country():
    rule = CompanyAuthorityTwin()
    assert await rule.applies(_company())
    assert not await rule.applies(Entity("Company", "x", {"name": "X"}))


# ── resolve ───────────────────────────────────────────────────────────


async def _resolve(entity, other, twins=1):
    return await CompanyAuthorityTwin().resolve(
        entity, Candidate(entity=other, context={"twins": twins}))


@pytest.mark.asyncio
async def test_a_distinctive_name_is_asserted_across_the_labels():
    d = await _resolve(_company(), _authority())
    assert d.action == "merge"
    assert (d.entity_type, d.target_type, d.target_label) == ("Company", "Authority", "Authority")
    assert (d.source_id, d.target_id) == ("c-1", "a-1")


@pytest.mark.asyncio
async def test_from_the_authority_side_the_target_is_the_company():
    d = await _resolve(_authority(), _company())
    assert d.action == "merge" and (d.entity_type, d.target_type) == ("Authority", "Company")


@pytest.mark.asyncio
async def test_a_short_uncorroborated_name_is_only_proposed():
    d = await _resolve(_company("ALFA SRL"), _authority("Alfa srl"))
    assert d.action == "flag" and d.details["short_name"] is True


@pytest.mark.asyncio
async def test_a_short_name_an_identifier_corroborates_is_asserted():
    d = await _resolve(_company("Stimpex", vat="RO326768"),
                       _authority("STIMPEX", national_id="RO326768"))
    assert d.action == "merge" and d.details["corroborated"] is True


@pytest.mark.asyncio
async def test_a_name_with_too_many_twins_is_only_proposed():
    d = await _resolve(_company(), _authority(), twins=at.MAX_TWINS + 1)
    assert d.action == "flag"


# ── the action layer, across labels ───────────────────────────────────


def _cross(action="merge"):
    return Decision(
        rule_name="exact_name_country_company_authority", action=action,
        source_id="c-1", target_id="a-1", confidence=0.95,
        entity_type="Company", details={}, target_type="Authority",
    )


def test_match_pair_addresses_each_end_by_its_own_key():
    q = actions.match_pair("Company", "Authority")
    assert "MATCH (a:Company {gmr_id: $source_id})" in q
    assert "MATCH (b:Authority {authority_id: $target_id})" in q


def test_a_same_label_decision_still_matches_one_label():
    d = Decision("r", "flag", "x", "y", 0.9, "Company", {})
    assert d.target_label == "Company"
    assert "MATCH (b:Company {gmr_id: $target_id})" in actions._match_pair(d)


@pytest.mark.asyncio
async def test_the_assertion_names_a_company_iri_and_an_authority_iri():
    pending: list[dict] = []
    await actions._emit_same_as_event(_cross(), pending)
    row = pending[0]
    assert {row["a_iri"], row["b_iri"]} == {
        "http://data.fontem.eu/id/Company/c-1",
        "http://data.fontem.eu/id/Authority/a-1",
    }
    assert (row["entity_type"], row["target_type"]) == ("Company", "Authority")


def _session_driver():
    session = AsyncMock()
    result = AsyncMock()
    result.single = AsyncMock(return_value={"settled": False, "n": 1, "change": "new"})
    session.run = AsyncMock(return_value=result)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=None)
    driver = MagicMock()
    driver.session = MagicMock(return_value=ctx)
    return driver, session


@pytest.mark.asyncio
async def test_settled_check_and_proposal_match_both_labels():
    driver, session = _session_driver()
    assert not await actions._is_settled(driver, "neo4j", decision=_cross())
    await actions._propose_candidate(driver, "neo4j", decision=_cross("flag"))
    for call in session.run.await_args_list:
        q = call.args[0]
        assert "(a:Company {gmr_id: $source_id})" in q
        assert "(b:Authority {authority_id: $target_id})" in q


@pytest.mark.asyncio
async def test_mark_asserted_groups_by_both_labels():
    driver, session = _session_driver()
    rows = [
        {"entity_type": "Company", "target_type": "Authority", "source_id": "c-1",
         "target_id": "a-1", "method": "m", "confidence": 0.95},
        {"entity_type": "Company", "source_id": "c-2", "target_id": "c-3",
         "method": "m", "confidence": 0.95},
    ]
    assert await actions.mark_asserted(driver, "neo4j", rows) == 2
    queries = [c.args[0] for c in session.run.await_args_list]
    assert any("(b:Authority {authority_id: pair.target_id})" in q for q in queries)
    assert any("(b:Company {gmr_id: pair.target_id})" in q for q in queries)


@pytest.mark.asyncio
async def test_a_correction_across_labels_matches_both_nodes():
    session = AsyncMock()
    with patch.object(actions.audit, "record_review", AsyncMock()):
        await actions.record_correction(session, actions.Correction(
            label="Company", from_id="c-1", to_id="a-1", reviewer="r",
            reason="x", to_label="Authority",
        ))
    q = session.run.await_args.args[0]
    assert "(a:Company {gmr_id: $from})" in q and "(b:Authority {authority_id: $to})" in q
