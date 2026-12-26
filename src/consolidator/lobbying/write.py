"""Writing a registrant record's links: through the engine's own actions.

As the holder lane's (src/consolidator/holders/write.py): an assertion goes the way
every rule's does (actions.execute, action ``merge`` with ``force_auto_merge``): a pair
already settled (NOT_SAME_AS, a declined or approved proposal) is left alone, a pair
whose SAME_AS classes hold two companies' numbers becomes a proposal (class_conflict),
and the AssertSameAs events go out in one batch before the pairs are marked settled. A
proposal is the :SAME_AS_CANDIDATE the review queue reads (action ``flag``).
"""

from __future__ import annotations

import collections

from neo4j import AsyncDriver

from src.config import settings
from src.consolidator import actions, eventlog
from src.consolidator.lobbying.decide import ASSERT, Decision
from src.consolidator.lobbying.graph import LANE_METHOD
from src.consolidator.rules.base import Decision as RuleDecision

RULE = LANE_METHOD
PRODUCER = "fontem-consolidator-lobbying"


def rule_decision(record_id: str, d: Decision) -> RuleDecision:
    """The engine's decision for one of the lane's."""
    asserted = d.action == ASSERT
    return RuleDecision(
        rule_name=RULE, action="merge" if asserted else "flag", source_id=record_id,
        target_id=d.gmr_id, confidence=round(d.score, 6), entity_type="Company",
        details={"force_auto_merge": True} if asserted else {"rule": RULE})


async def write(driver: AsyncDriver, record_id: str,
                decisions: list[Decision]) -> collections.Counter:
    """Apply one record's decisions; returns what each became."""
    rows: list[dict] = []
    outcomes: collections.Counter = collections.Counter()
    for d in decisions:
        outcome = await actions.execute(driver, settings.neo4j_database,
                                        decision=rule_decision(record_id, d), collect=rows)
        outcomes[outcome] += 1
    if rows:
        await eventlog.emit_assert_same_as_many(rows, producer=PRODUCER)
        await actions.mark_asserted(driver, settings.neo4j_database, rows)
    return outcomes
