"""An entity's Wikidata link, and the correction that removes it for good.

    GET  /wikidata/{entity_type}/{entity_id}         the link, or 404
    POST /wikidata/{entity_type}/{entity_id}/reject  never link this item again

A rejection is a human decision in consolidation.decision_log, which is
never pruned. The rule reads it before every link it would draw, so the
item stays off this entity whatever the evidence says later. It lives in
Postgres rather than on the node because lobbyist nodes are deleted and
recreated by graph-replace loads, and an edge would go with them.
"""
from __future__ import annotations

import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator

from src.config import settings
from src.consolidator import audit
from src.consolidator.neo4j.client import get_driver
from src.consolidator.wikidata import links
from src.consolidator.wikidata.rule import REJECTED, WikidataLink

router = APIRouter()

EntityType = Literal["Company", "Authority", "Lobbyist"]

_QID = re.compile(r"^Q\d+$")


class RejectBody(BaseModel):
    qid: str
    reviewer: str
    note: str | None = None

    @field_validator("qid")
    @classmethod
    def _is_qid(cls, value: str) -> str:
        if not _QID.match(value):
            raise ValueError("qid must look like Q123")
        return value


@router.get("/wikidata/{entity_type}/{entity_id}",
            responses={404: {"description": "The entity has no Wikidata link."}})
async def get_link(entity_type: EntityType, entity_id: str):
    driver = await get_driver()
    link = await links.current(driver, settings.neo4j_database, entity_type, entity_id)
    if link is None:
        raise HTTPException(status_code=404, detail="no Wikidata link")
    return {"entity_type": entity_type, "entity_id": entity_id,
            "qid": link.qid, "method": link.method}


@router.post("/wikidata/{entity_type}/{entity_id}/reject")
async def reject(entity_type: EntityType, entity_id: str, body: RejectBody):
    """Record the rejection first: if it cannot be written the request
    fails and the link stays, so the reviewer knows to retry rather than
    seeing it vanish and come back on the next sweep."""
    await audit.record_review(
        decision_type=REJECTED, rule_name=WikidataLink.name,
        entity_type=entity_type, source_id=entity_id, target_id=body.qid,
        reviewer=body.reviewer, review_note=body.note,
    )
    driver = await get_driver()
    link = await links.current(driver, settings.neo4j_database, entity_type, entity_id)
    unlinked = link is not None and link.qid == body.qid
    if unlinked:
        await links.apply(driver, settings.neo4j_database,
                          entity_type=entity_type, entity_id=entity_id, qid=None)
    return {"rejected": body.qid, "unlinked": unlinked}
