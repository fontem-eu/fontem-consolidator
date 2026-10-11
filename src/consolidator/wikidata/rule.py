"""WikidataLink — link an entity to the Wikidata item it is.

One rule, reconciling rather than accumulating. Every evaluation works out
the best link the evidence supports right now and compares it with the
edge already there: a candidate is returned only when the two differ, so
a sweep that changes nothing writes nothing. When the evidence is gone —
an identifier removed, or two items now claiming it — the old link goes.

Evidence, strongest first:

  exact   one item holds one of the entity's register numbers
          (wikidata/ids.py). Two or more items: no link, and no name match
          either — the identifiers already say it is ambiguous.
  name    no register number matched, and the entity is one people read:
          an authority, a lobbyist, a company that won a contract or filed
          something. One item in the entity's country whose label matches
          its name above settings.wikidata_fuzzy_threshold (wikidata/
          names.py); a second item that close is no link.

A reviewer's rejection of an item is permanent (audit.is_rejected): that
item is never linked to that entity again.

If the mirror or Postgres cannot be asked, nothing changes. Unlinking on
a timeout would wipe good links whenever Virtuoso restarts.
"""
from __future__ import annotations

from loguru import logger

from src.config import settings
from src.consolidator import audit
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.wikidata import ids, links, mirror, names

#: What a reviewer's rejection is recorded as, in consolidation.decision_log.
REJECTED = "wikidata_rejected"

WIKIDATA_ITEM = "WikidataItem"


#: The property holding each label's display name.
_NAME = {"Company": "name", "Authority": "name", "Lobbyist": "title"}
#: ... and its country, ISO alpha-3.
_COUNTRY = {"Company": "country", "Authority": "country", "Lobbyist": "detail_country_iso"}

#: What _exact returns when two or more items hold the identifiers.
AMBIGUOUS = ("", "ambiguous")


async def _exact(entity: Entity) -> tuple[str, str] | None:
    """(qid, method) when exactly one item holds the entity's identifiers;
    AMBIGUOUS when several do; None when none does or there are none."""
    pairs = ids.pairs_for(entity.entity_type, entity.properties)
    if not pairs:
        return None
    found = await mirror.items_for(pairs)
    if len(found) > 1:
        return AMBIGUOUS
    if not found:
        return None
    qid, properties = next(iter(found.items()))
    return qid, "exact:" + ",".join(sorted(properties))


async def _by_name(entity: Entity) -> tuple[str, str, float] | None:
    """(qid, method, score) for the one item in the entity's country whose
    label matches its name, or None."""
    threshold = settings.wikidata_fuzzy_threshold
    if threshold > 1:
        return None                     # the name lane is switched off
    norm = names.normalise(entity.properties.get(_NAME.get(entity.entity_type, "name")))
    words = names.search_words(norm)
    if not words:
        return None
    country = await mirror.country_item(
        entity.properties.get(_COUNTRY.get(entity.entity_type, "country")))
    if not country:
        return None
    # An authority may be a place (a municipality is its town's item); a
    # company or a lobby group never is.
    places = entity.entity_type == "Authority"
    match = names.best(norm, await mirror.labelled(words, country, places=places), threshold)
    if match is None:
        return None
    qid, score = match
    return qid, "name", round(score, 4)


async def _best(entity: Entity, driver) -> tuple[str, str, float] | None:
    """The link the evidence supports now: (qid, method, score) or None."""
    exact = await _exact(entity)
    if exact == AMBIGUOUS:
        return None
    if exact:
        return exact[0], exact[1], 1.0
    if not await links.is_active(driver, None, entity.entity_type, entity.id):
        return None
    return await _by_name(entity)


class WikidataLink(Rule):
    name = "wikidata_link"
    description = (
        "Links a Company, Authority or Lobbyist to its Wikidata item through "
        "a shared register number (LEI, VAT, SIREN, IČO, Companies House, "
        "KvK, Belgian enterprise number, OpenCorporates, Transparency "
        "Register), else by name within its country. Writes HAS_WIKI, never "
        "SAME_AS."
    )
    entity_types = {"Company", "Authority", "Lobbyist"}
    # Registry order only (rules run by descending confidence): after every
    # dedup rule, so a run's matching decisions come first.
    confidence = 0.5
    action = "wikilink"

    async def applies(self, entity: Entity) -> bool:
        return settings.wikidata_enabled

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        # Imported lazily so tests patching get_driver see the patch.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        try:
            existing = await links.current(driver, None, entity.entity_type, entity.id)
            best = await _best(entity, driver)
            if best and await audit.is_rejected(
                    decision_type=REJECTED, entity_type=entity.entity_type,
                    source_id=entity.id, target_id=best[0]):
                best = None
        except (mirror.MirrorUnavailable, audit.AuditUnavailable) as exc:
            logger.warning("wikidata_link: {t}/{id} left as it was: {exc}",
                           t=entity.entity_type, id=entity.id, exc=exc)
            return []
        return _reconcile(existing, best)

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        ctx = candidate.context
        unlink = bool(ctx.get("unlink"))
        return Decision(
            rule_name=self.name,
            action="wikilink",
            source_id=entity.id,
            target_id=candidate.entity.id,
            confidence=0.0 if unlink else float(ctx.get("score", 0.0)),
            entity_type=entity.entity_type,
            details={
                "qid": None if unlink else candidate.entity.id,
                "method": ctx.get("method"),
                "previous_qid": ctx.get("previous_qid"),
                "unlink": unlink,
            },
        )


def _reconcile(existing: links.Link | None,
               best: tuple[str, str, float] | None) -> list[Candidate]:
    """The one change that brings the edge in line with the evidence, if any."""
    if best is None:
        if existing is None:
            return []
        return [Candidate(
            entity=Entity(WIKIDATA_ITEM, existing.qid, {}),
            context={"unlink": True, "previous_qid": existing.qid},
        )]
    qid, method, score = best
    if existing is not None and existing.qid == qid and existing.method == method:
        return []
    return [Candidate(
        entity=Entity(WIKIDATA_ITEM, qid, {}),
        context={"method": method, "score": score,
                 "previous_qid": existing.qid if existing else None},
    )]
