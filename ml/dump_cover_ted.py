"""Read-only: every current TED contract of a country's buyers, as the cover matcher reads it.

usage: NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... python -m ml.dump_cover_ted <out.jsonl>
           [country, default PRT] [first publication month, e.g. 2018-06]

READ_ACCESS sessions, paged by authority_id prefix (256 pages); the
projection is the run-time one (src/consolidator/cover/graph.TED_RETURN).
"""

import asyncio
import json
import os
import sys

from neo4j import READ_ACCESS, AsyncGraphDatabase

from src.consolidator.cover.graph import TED_RETURN

_PAGE = """
MATCH (a:Authority) WHERE a.authority_id STARTS WITH $p AND a.country = $country
MATCH (a)-[:AWARDED]->(k:Contract) WHERE k.is_current = true AND k.source IS NULL
  AND ($since IS NULL OR k.publication_date >= $since)
""" + TED_RETURN


async def dump(out: str, country: str = "PRT", since: str | None = None) -> int:
    """Write one JSON line per contract; returns how many."""
    driver = AsyncGraphDatabase.driver(os.environ["NEO4J_URI"],
                                       auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    n = 0
    try:
        with open(out, "w", encoding="utf-8") as fh:
            async with driver.session(default_access_mode=READ_ACCESS) as session:
                for i in range(256):
                    async for r in await session.run(_PAGE, p=f"{i:02x}", country=country,
                                                     since=since):
                        fh.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
                        n += 1
    finally:
        await driver.close()
    return n


if __name__ == "__main__":
    print("contracts", asyncio.run(dump(*sys.argv[1:4])), file=sys.stderr)
