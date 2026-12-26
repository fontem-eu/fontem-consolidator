"""Company <-> Authority twins: one public body under two labels.

What this pins: the rule looks up the other label by cleaned name and
country from either side; a long name, or any name an identifier
corroborates, is asserted across the labels; a short uncorroborated
name, a generic template, or a name more than one node carries on either
label, is only proposed; and the action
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
                                  "country": "DNK"}, "twins": 1, "same_side": 1}])
    with patch("src.consolidator.neo4j.client.get_driver", AsyncMock(return_value=driver)):
        out = await rule.find_candidates(_company())
    query = driver.session.return_value.__aenter__.return_value.run.await_args.args[0]
    assert "MATCH (o:Authority)" in query
    assert "apoc.text.clean($name) AS clean" in query
    assert [(c.entity.entity_type, c.entity.id) for c in out] == [("Authority", "a-1")]
    assert out[0].context == {"twins": 1, "same_side": 1}
    assert "COUNT {" in query
    assert "MATCH (s:Company)" in query

    driver = _fake_driver([{"o": {"gmr_id": "c-1", "name": "Lejre Kommune", "country": "DNK"},
                            "twins": 1, "same_side": 1}])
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


async def _resolve(entity, other, twins=1, same_side=1):
    return await CompanyAuthorityTwin().resolve(
        entity, Candidate(entity=other, context={"twins": twins, "same_side": same_side}))


@pytest.mark.asyncio
async def test_a_name_unique_on_both_labels_is_asserted_across_them():
    d = await _resolve(_company(), _authority())
    assert d.action == "merge"
    assert d.details["assert_reason"] == "unique_name"
    assert (d.entity_type, d.target_type, d.target_label) == ("Company", "Authority", "Authority")
    assert (d.source_id, d.target_id) == ("c-1", "a-1")


@pytest.mark.asyncio
async def test_from_the_authority_side_the_target_is_the_company():
    d = await _resolve(_authority(), _company())
    assert d.action == "merge"
    assert (d.entity_type, d.target_type) == ("Authority", "Company")


@pytest.mark.asyncio
@pytest.mark.parametrize("twins,same_side", [(2, 1), (1, 2), (at.MAX_TWINS + 1, 1)])
async def test_a_name_more_than_one_node_carries_is_only_proposed(twins, same_side):
    d = await _resolve(_company(), _authority(), twins=twins, same_side=same_side)
    assert d.action == "flag"
    assert d.details["assert_reason"] is None


@pytest.mark.asyncio
async def test_uniqueness_is_counted_per_label_whichever_side_runs():
    # Authority side: its own label has 2 (same_side), the companies 1.
    d = await _resolve(_authority(), _company(), twins=1, same_side=2)
    assert d.details["authorities_with_name"] == 2
    assert d.details["companies_with_name"] == 1
    assert d.action == "flag"


@pytest.mark.asyncio
async def test_a_template_is_only_proposed_even_when_unique():
    name = "Powiatowy Zakład Opieki Zdrowotnej"
    d = await _resolve(_company(name, country="POL"), _authority(name, country="POL"))
    assert d.action == "flag"


@pytest.mark.asyncio
async def test_a_template_an_identifier_corroborates_is_asserted():
    name = "Powiatowy Zakład Opieki Zdrowotnej"
    d = await _resolve(_company(name, vat="PL6641000000"),
                       _authority(name, national_id="NIP 664-100-00-00"), twins=3, same_side=4)
    assert d.action == "merge"
    assert d.details["assert_reason"] == "identifier"


@pytest.mark.asyncio
async def test_the_same_postal_code_is_a_locality_match():
    d = await _resolve(_company(postal_code="4000"), _authority(postal_code="4000"),
                       twins=2, same_side=2)
    assert d.action == "merge"
    assert d.details["assert_reason"] == "locality"


@pytest.mark.asyncio
async def test_a_short_uncorroborated_name_is_only_proposed():
    d = await _resolve(_company("ALFA SRL"), _authority("Alfa srl"))
    assert d.action == "flag"


@pytest.mark.asyncio
async def test_a_short_name_with_a_body_and_a_place_is_asserted_when_unique():
    d = await _resolve(_company("Miasto Konin", country="POL"),
                       _authority("MIASTO KONIN", country="POL"))
    assert d.action == "merge"
    assert d.details["assert_reason"] == "unique_name"


@pytest.mark.asyncio
@pytest.mark.parametrize("company, authority", [
    ("CSC VITAE, SA", "CSCVITAE, S. A."),
    ("CSCVITAE, S. A.", "CSC VITAE, SA"),
    ("Casa de Lima", "CASA DE LIMA"),
])
async def test_a_connective_is_no_place(company, authority):
    """ "sa" and "de" tie a name together; they name no kind of body, so
    a short name holding one is proposed, whichever spelling comes first."""
    d = await _resolve(_company(company, country="ESP"), _authority(authority, country="ESP"))
    assert d.action == "flag"


@pytest.mark.asyncio
async def test_a_kind_of_body_in_either_spelling_names_a_place():
    d = await _resolve(_company("MIASTOKONIN", country="POL"),
                       _authority("Miasto Konin", country="POL"))
    assert d.action == "merge"
    assert d.details["assert_reason"] == "unique_name"


@pytest.mark.asyncio
async def test_a_short_name_an_identifier_corroborates_is_asserted():
    d = await _resolve(_company("Stimpex", vat="RO326768"),
                       _authority("STIMPEX", national_id="RO326768"), twins=2)
    assert d.action == "merge"
    assert d.details["assert_reason"] == "identifier"


@pytest.mark.asyncio
async def test_the_same_lei_corroborates():
    d = await _resolve(_company("ALFA SRL", lei="815600AAAA"),
                       _authority("Alfa srl", lei="815600aaaa"))
    assert d.action == "merge"
    assert d.details["assert_reason"] == "identifier"


@pytest.mark.parametrize("name", [
    "Powiatowy Zakład Opieki Zdrowotnej",
    "Miejskie Przedsiębiorstwo Gospodarki Komunalnej Sp. z o.o.",
    "Szpital Wojewódzki",
    "Ayuntamiento de",
    "Hospital Universitario",
    "Azienda Sanitaria Locale",
    "Obecní úřad",
    "Powiatowe Centrum Pomocy Rodzinie",
])
def test_templates(name):
    assert at.is_template(name)


@pytest.mark.parametrize("name", [
    "Gmina Manowo",
    "Szpital Specjalistyczny w Brzozowie",
    "Ayuntamiento de Getafe",
    "Ministry of Finance",
    "Lejre Kommune",
    "Statutární město České Budějovice",
    "Община Троян",
    "Regione Lombardia",
    "ÅS KOMMUNE",
    "SOLA KOMMUNE",
    "JUDEŢUL IAŞI",
])
def test_names_with_a_place_or_a_subject_are_not_templates(name):
    assert not at.is_template(name)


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
    assert "(a:Company {gmr_id: $from})" in q
    assert "(b:Authority {authority_id: $to})" in q
