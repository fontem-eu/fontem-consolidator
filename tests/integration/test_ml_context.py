"""The wide context read (ml/context.py) against a real Neo4j.

One cluster (A, B) with contracts carrying titles, procedures, tender counts and
flags, a partner awarded the same contract, a lost bid, a NUTS-3 seat, a
Wikidata item and a listing; the read must pool all of it.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from src.consolidator.ml.context import load_wide_profiles

_SEED = """
CREATE (a:Company {gmr_id: 'A', name: 'Euroblue Ltd', country: 'IRL', legal_form: 'MNQ7',
                   postal_code: 'T12 T266', city: 'Cork'})
CREATE (b:Company {gmr_id: 'B', name: 'EUROBLUE LIMITED', country: 'IRL', vat: 'IE3410573PH'})
CREATE (p:Company {gmr_id: 'P', name: 'Nitrofert', country: 'IRL'})
CREATE (a)-[:SAME_AS {method: 'fuzzy_name_same_country'}]->(b)
CREATE (n3:NUTSRegion {code: 'IE053'}), (n0:NUTSRegion {code: 'IE'})
CREATE (a)-[:LOCATED_IN]->(n3), (b)-[:LOCATED_IN]->(n0)
CREATE (a)-[:HAS_WIKI]->(:WikidataItem {qid: 'Q123'})
CREATE (b)-[:LISTED_AS]->(:Listing {isin: 'IE0000000001'})
CREATE (buyer:Authority {authority_id: 'rail'})
CREATE (k1:Contract {contract_key: 'k1', title: 'Supply of AdBlue', procedure_type: 'open',
                     tenders_received: 3, is_framework: true, eu_funded: false,
                     is_single_bidder: false, publication_date: '2025-02-01', value_eur: 1000.0,
                     cpv: '24000000', nuts: 'IE061'})
CREATE (k2:Contract {contract_key: 'k2', title: 'Urea deliveries', procedure_type: 'open',
                     tenders_received: 1, is_framework: false, is_single_bidder: true,
                     publication_date: '2024-02-01', value_eur: 100000.0, cpv: '24000000'})
CREATE (k3:Contract {contract_key: 'k3', title: 'Fuel', publication_date: '2023-01-01'})
CREATE (buyer)-[:AWARDED]->(k1), (buyer)-[:AWARDED]->(k2)
CREATE (k1)-[:AWARDED_TO]->(b), (k1)-[:AWARDED_TO]->(p), (k2)-[:AWARDED_TO]->(a)
CREATE (a)-[:BID_ON]->(k3)
"""


@pytest_asyncio.fixture(name="seeded")
async def _seeded(driver):
    async with driver.session() as s:
        await s.run(_SEED)
    return driver


@pytest.mark.asyncio
async def test_the_wide_read_pools_a_cluster_in_full(seeded):
    p = (await load_wide_profiles(seeded, "neo4j", ["A"], max_contracts=200))["A"]
    assert set(p.member_ids) == {"A", "B"}
    assert p.contracts == 2
    assert set(p.titles) == {"Supply of AdBlue", "Urea deliveries"}
    assert p.procedures == {"open": 2}
    assert p.tenders_median == 2.0
    assert p.framework_share == 0.5
    assert p.single_bidder_share == 0.5
    assert p.partners == {"P": 1}  # the other winner of k1; B is the cluster itself
    assert set(p.tenders) == {"k1", "k2", "k3"}  # won and lost
    assert p.seats == ("IE053",)  # the country-level LOCATED_IN is not a seat
    assert p.wiki == ("Q123",)
    assert p.listings == ("IE0000000001",)
    assert p.postal_codes == ("T12 T266",)
    assert p.cities == ("Cork",)
    assert p.legal_form_codes == ("MNQ7",)
    assert p.identifiers == {"vat": ["IE3410573PH"]}


@pytest.mark.asyncio
async def test_a_single_node_read_keeps_to_the_node(seeded):
    p = (await load_wide_profiles(seeded, "neo4j", ["A"], max_contracts=200, max_hops=0))["A"]
    assert p.member_ids == ("A",)
    assert p.contracts == 1
    assert p.titles == ("Urea deliveries",)
