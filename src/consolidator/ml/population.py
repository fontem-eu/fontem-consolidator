"""Who else bears a name: the population features of the same-name model.

Two nodes with one name are the same company unless another company bears
it too, so the same-name model is told who else does: the OTHER :Company
nodes in the country with the same name_clean -- never the pair itself.

Excluding the pair is what keeps this honest. Training pairs are labelled
by identifiers both sides carry; counted in, a pair's own two register
numbers would make every non-match look like a crowded name and the model
would learn the label from its features. At serving time the pair's own
identifiers never reach the model either: a conflict vetoes it first.

  pop_nodes           log(1 + other nodes bearing the name)
  pop_registered      distinct register-issued identities among them
                      (LEI, else register number, else CIK)
  pop_vats            distinct canonical VATs among them
  pop_with_contracts  log(1 + those of them that won a contract)

The same read serves training (ml/build_same_name.py) and the rule.
"""

from __future__ import annotations

import math

from neo4j import AsyncDriver

from src.consolidator import identifiers

POPULATION_FEATURES = ["pop_nodes", "pop_registered", "pop_vats", "pop_with_contracts"]

# The index hint matters: without it the planner may scan the country.
# 500 namesakes is far past where the count stops informing anything.
_QUERY = """
UNWIND $rows AS row
CALL (row) {
  MATCH (o:Company)
  USING INDEX o:Company(name_clean)
  WHERE o.name_clean = coalesce(row.clean, apoc.text.clean(row.name))
    AND o.country = row.country AND NOT o.gmr_id IN row.exclude
  WITH o LIMIT 500
  RETURN collect(o {.lei, .registered_as, .cik, .vat,
                    contracts: EXISTS { (o)<-[:AWARDED_TO]-() }}) AS others
}
RETURN row.key AS key, others
"""


def summarise(others: list[dict]) -> list[float]:
    """The four population features from the other nodes' identifiers."""
    registered = set()
    for o in others:
        ident = (identifiers.canon_lei(o.get("lei"))
                 or identifiers.canon_registration_number(o.get("registered_as"))
                 or identifiers.canon_cik(o.get("cik")))
        if ident:
            registered.add(ident)
    vats = {v for v in (identifiers.canon_vat(o.get("vat")) for o in others) if v}
    return [math.log1p(len(others)), float(len(registered)), float(len(vats)),
            math.log1p(sum(1 for o in others if o.get("contracts")))]


async def load_population(driver: AsyncDriver, database: str | None,
                          rows: list[dict]) -> dict[str, list[float]]:
    """Population features per row: {key, name, clean?, country, exclude: [gmr_id]}."""
    if not rows:
        return {}
    kwargs = {"database": database} if database else {}
    async with driver.session(**kwargs) as session:
        result = await session.run(_QUERY, rows=rows)
        return {r["key"]: summarise(list(r["others"])) async for r in result}
