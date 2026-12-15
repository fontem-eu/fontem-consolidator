"""Action executors — record consolidation decisions.

Every executor is idempotent. Execution order (enforced by engine): the highest-
confidence rule that produces a non-noop decision wins per candidate pair;
subsequent rules for that pair are skipped.

Where identity lives
--------------------
Neo4j holds the graph and the review workflow. Virtuoso holds identity.
Nothing asserts an equivalence in both, which is the whole reason for
adopting Virtuoso: ``owl:sameAs`` there is closed transitively and
symmetrically by the store, while a ``:SAME_AS`` edge in Neo4j is just an
edge that nothing follows.

  Neo4j  :SAME_AS_CANDIDATE  a rule proposes these might be the same.
                             ``status`` runs pending -> approved |
                             declined and IS the workflow record: it is
                             what stops the rules re-proposing a pair
                             somebody already settled.
         :NOT_SAME_AS        a correction. Permanently blocks the pair.

  Virtuoso  owl:sameAs       the assertion, and the only one. Reached by
                             emitting AssertSameAs; withdrawn by
                             RetractSameAs.

So nothing here merges nodes. Collapsing a duplicate into its canonical
was Neo4j's substitute for reasoning it cannot do: it destroyed the
losing node, baked an identity decision irreversibly into the graph
store, and duplicated a fact Virtuoso already holds properly. Queries
needing graph traversal AND identity federate across the two stores.

A candidate asserts nothing and emits nothing. Only an approved
equivalence — a rule permitted to assert automatically, or a reviewer's
approval — becomes an AssertSameAs.

When settings.auto_merge_enabled is False, a "merge" decision becomes a
proposal instead. **Per-rule override**: a decision carrying
``force_auto_merge: True`` (stamped by the engine when the firing rule
sets ``Rule.force_auto_merge = True``) bypasses that gate. Reserved for
deterministic identifier matches — see ``rules/base.py``.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from neo4j import AsyncDriver

from src.config import settings
from src.consolidator import audit, class_conflict, eventlog, place_check
from src.consolidator.rules.base import Decision
from src.consolidator.wikidata import links as wikidata_links

_ID_KEY_BY_LABEL: dict[str, str] = {
    "Company": "gmr_id",
    "Authority": "authority_id",
    "Contract": "ted_notice_id",
    # Kohesio's own key. Without this entry _id_key falls back to
    # "authority_id" and the write would match nothing, silently.
    "CohesionProject": "disclosure_id",
}

# IRI scheme matches the producers (gmr-virtuoso-sink, gmr-neo4j-sink).
# Used to build the AssertSameAs event payload below.
_IRI_LABEL_BY_TYPE: dict[str, str] = {
    "Company":   "Company",
    "Authority": "Authority",
    "Contract":  "Contract",
    "CohesionProject": "CohesionProject",
}


def _id_key(label: str) -> str:
    return _ID_KEY_BY_LABEL.get(label, "authority_id")


def key_property(label: str) -> str:
    """The property a label's nodes are keyed by: gmr_id, authority_id, ..."""
    return _id_key(label)


def match_pair(
    source_label: str, target_label: str,
    source_param: str = "$source_id", target_param: str = "$target_id",
) -> str:
    """MATCH (a) and (b) by their labels' keys. The two labels differ
    only for the Company <-> Authority rule; everything else pairs
    nodes of one label."""
    return (
        f"MATCH (a:{source_label} {{{_id_key(source_label)}: {source_param}}})\n"
        f"            MATCH (b:{target_label} {{{_id_key(target_label)}: {target_param}}})"
    )


def _match_pair(decision: Decision) -> str:
    return match_pair(decision.entity_type, decision.target_label)


def entity_iri(entity_type: str, entity_id: str) -> str:
    """Stable IRI for an entity, matching the sinks' minting scheme.

    Public because the manual-review endpoint emits AssertSameAs for
    reviewer-approved merges and must mint identical IRIs.
    """
    label = _IRI_LABEL_BY_TYPE.get(entity_type, entity_type)
    return f"http://data.fontem.eu/id/{label}/{entity_id}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scalar(value: object) -> str | None:
    """Neo4j relationship properties hold primitives only; conflict values
    arrive as canonicalised identifier strings but are typed `object`."""
    return None if value is None else str(value)




# Six kwargs: the five-arg executor dispatch contract plus the optional
async def execute(
    driver: AsyncDriver,
    database: str,
    *,
    decision: Decision,
    collect: list[dict] | None = None,
) -> str:
    """Dispatch to the right executor.

    `entity` and `candidate` used to be part of a uniform five-arg
    handler contract. They existed so the merge path could address BOTH
    nodes; nothing merges now, and every remaining executor drives off
    `decision`, which carries the ids. A parameter kept only to preserve
    a shape no handler still has is one more thing to keep true.

    ``collect`` batches the AssertSameAs emits: when a list is passed the
    event is appended rather than written, and the caller emits the whole
    run in one transaction (see eventlog.emit_assert_same_as_many). One
    transaction per run instead of per decision — the difference between
    14.5 and ~2.5 consolidations/sec in prod. Omit it and each event is
    written immediately, which is what the sweeper and any other caller
    outside a retryable request should do.

    Returns the decision_type actually applied (may differ from decision.action
    when auto_merge is disabled or a conflict is detected). "reflag" is a
    rule re-confirming a proposal it had already made, unchanged — what the
    sweeper finds on most pending pairs every rotation. It is counted, not
    recorded (audit.RECORDED_OUTCOMES).
    """
    if decision.action == "merge":
        return await _execute_assert(
            driver, database, decision=decision, collect=collect,
        )

    if decision.action == "link":
        rel_type = decision.details.get("rel_type", "RELATED_TO")
        await _link(driver, database, decision=decision, rel_type=rel_type)
        return "auto_link"

    if decision.action == "flag":
        conflict = bool(decision.details.get("conflict", False))
        change = await _propose_candidate(
            driver, database, decision=decision, conflict=conflict
        )
        return _proposal_outcome(change, conflict=conflict)

    if decision.action == "enrich":
        await _enrich(driver, database, decision=decision)
        return "enrich"

    if decision.action == "wikilink":
        # A link to an external item, not an equivalence: HAS_WIKI, never
        # SAME_AS (see wikidata/links.py for why).
        return await wikidata_links.apply(
            driver, database,
            entity_type=decision.entity_type, entity_id=decision.source_id,
            qid=decision.details.get("qid"),
            method=decision.details.get("method"),
            score=decision.confidence,
        )

    return "noop"


def _proposal_outcome(change: str | None, *, conflict: bool) -> str:
    """The decision type of a proposal, from what _propose_candidate did."""
    if change is None:
        return "noop"
    if change == "unchanged":
        return "reflag"
    return "conflict" if conflict else "flag"


# Same six-kwarg dispatch contract as execute(); see the note there.
async def _execute_assert(
    driver: AsyncDriver,
    database: str,
    *,
    decision: Decision,
    collect: list[dict] | None,
) -> str:
    """A rule allowed to assert automatically: publish the equivalence.

    Nothing is written to Neo4j. An equivalence is a fact about identity,
    and identity lives in Virtuoso — emitting AssertSameAs IS the action.

    This used to collapse the pair with apoc.refactor.mergeNodes,
    destroying the losing node to simulate reasoning Neo4j cannot do. It
    also wrote a :SAME_AS edge duplicating the owl:sameAs Virtuoso
    already holds, and nothing in Neo4j ever followed that edge.

    Unlike the public execute(), this takes only what it uses: it is a
    private helper with one call site, so the uniform five-arg handler
    shape buys nothing here. `entity` and `candidate` described the pair
    only so the merge could address both nodes; the decision carries the
    ids the emit needs.
    """
    # The per-rule force_auto_merge stamp lets deterministic rules
    # (exact LEI/CIK/VAT/authority-id, GLEIF successor) assert even when
    # the global gate is OFF. See rules/base.py:Rule.force_auto_merge.
    forced = bool(decision.details.get("force_auto_merge"))
    if not settings.auto_merge_enabled and not forced:
        # Not allowed to assert on its own — this becomes a proposal, and
        # a proposal publishes nothing.
        change = await _propose_candidate(driver, database, decision=decision)
        return _proposal_outcome(change, conflict=False)

    # Already settled? Then say nothing. The rules are deterministic and
    # nothing is deleted any more, so exact_lei_match finds the same pair
    # on every sweep forever — without this the run re-emits a duplicate
    # AssertSameAs for every deterministic match, every rotation. Merging
    # used to hide that by deleting the duplicate node.
    if await _is_settled(driver, database, decision=decision):
        return "noop"

    # A name rule joining a record without a number to one far from it: a
    # namesake as likely as the firm. Asked before the classes' numbers, so
    # a refused pair is not remembered as accepted.
    if decision.entity_type == decision.target_label == "Company":
        apart = await place_check.far(
            driver, database, decision.rule_name, decision.source_id, decision.target_id)
        if apart:
            return await _propose_clash(
                driver, database, decision, (place_check.PLACES, *apart))

    # The rule compared the two ends. Their classes become one: if those hold
    # two companies' numbers, no likeness of the ends makes them one company.
    if decision.entity_type == decision.target_label == "Company":
        clash = await class_conflict.accept(
            driver, database, decision.source_id, decision.target_id)
        if clash:
            return await _propose_clash(driver, database, decision, clash)

    await _emit_same_as_event(decision, collect)
    return "auto_assert"


async def _propose_clash(
    driver: AsyncDriver, database: str, decision: Decision, clash: tuple[str, str, str],
) -> str:
    """An assertion two classes' numbers forbid, as a proposal that says so."""
    prop, left, right = clash
    flagged = Decision(
        rule_name=decision.rule_name, action="flag", source_id=decision.source_id,
        target_id=decision.target_id, confidence=decision.confidence,
        entity_type=decision.entity_type, target_type=decision.target_type,
        details={**decision.details, "conflict": True, "conflicting_property": prop,
                 "left": left, "right": right})
    change = await _propose_candidate(driver, database, decision=flagged, conflict=True)
    return _proposal_outcome(change, conflict=True)


async def _is_settled(driver: AsyncDriver, database: str, *, decision: Decision) -> bool:
    """True when this pair has already been asserted or ruled out.

    Reads the candidate edge's terminal status and any correction. Both
    live in Neo4j on purpose: the assertion itself is a triple in
    Virtuoso, and checking THAT on every rule evaluation would put a
    cross-store round-trip in the hot path of the sweep.
    """
    async with driver.session(database=database) as session:
        result = await session.run(
            f"""
            {_match_pair(decision)}
            RETURN (
              EXISTS {{ (a)-[:NOT_SAME_AS]-(b) }} OR
              EXISTS {{
                (a)-[d:SAME_AS_CANDIDATE]-(b)
                WHERE d.status IN ['approved', 'declined']
              }}
            ) AS settled
            """,
            source_id=decision.source_id,
            target_id=decision.target_id,
        )
        row = await result.single()
        return bool(row and row["settled"])


async def mark_asserted(driver: AsyncDriver, database: str, rows: list[dict]) -> int:
    """Record that these pairs were asserted, AFTER the events landed.

    Ordering is the point. The event is now the only record an assertion
    exists — Neo4j holds no equivalences — so marking before the emit
    would let a dropped batch look permanently settled and never retry.
    Marking after means a failed emit simply re-derives next sweep.

    The edge is the same :SAME_AS_CANDIDATE the review queue uses, with
    origin='auto' to distinguish a rule that was trusted to assert on its
    own from a pair a human approved.
    """
    by_labels: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (r["entity_type"], r.get("target_type") or r["entity_type"])
        by_labels.setdefault(key, []).append(r)
    marked = 0
    async with driver.session(database=database) as session:
        for (label, target_label), group in by_labels.items():
            result = await session.run(
                f"""
                UNWIND $pairs AS pair
                {match_pair(label, target_label, "pair.source_id", "pair.target_id")}
                WHERE NOT EXISTS {{ (a)-[:NOT_SAME_AS]-(b) }}
                // Undirected, like every read of this edge: B's run must
                // settle the pair A's run proposed, not add a second edge.
                MERGE (a)-[r:SAME_AS_CANDIDATE]-(b)
                SET r.status = 'approved',
                    r.origin = 'auto',
                    r.method = pair.method,
                    r.confidence = pair.confidence,
                    r.decided_at = $now
                RETURN count(r) AS n
                """,
                pairs=[
                    {
                        "source_id": r["source_id"],
                        "target_id": r["target_id"],
                        "method": r["method"],
                        "confidence": r["confidence"],
                    }
                    for r in group
                ],
                now=_now(),
            )
            row = await result.single()
            marked += int(row["n"]) if row else 0
    return marked


async def _emit_same_as_event(
    decision: Decision, collect: list[dict] | None = None,
) -> None:
    """Emit an AssertSameAs event so Virtuoso (and replay-from-zero of
    Neo4j) see the equivalence.

    With ``collect`` the event is queued for the caller to write as one
    batch at the end of the run; without it, it is written immediately.
    Either way failures are absorbed in the eventlog shim — the Neo4j
    write above is the immediate source of truth and a flaky event store
    must not abort consolidation."""
    # Canonical order. owl:sameAs is symmetric, but the sink MERGEs the
    # :SAME_AS edge in the direction the event names, so (A, B) from A's
    # run and (B, A) from B's run became two edges. With several entities
    # swept at once both runs can emit before either marks the pair
    # settled; ordering the pair makes those two events the same event.
    a_iri, b_iri = sorted((
        entity_iri(decision.entity_type, decision.source_id),
        entity_iri(decision.target_label, decision.target_id),
    ))
    if collect is not None:
        collect.append({
            "a_iri": a_iri,
            "b_iri": b_iri,
            "confidence": float(decision.confidence),
            "method": decision.rule_name,
            "rule": decision.rule_name,
            "domain": decision.entity_type.lower(),
            # Not part of the event payload. The run marks these pairs
            # settled AFTER the batch lands, so a lost emit is retried
            # rather than recorded as done — see mark_asserted.
            "entity_type": decision.entity_type,
            "target_type": decision.target_label,
            "source_id": decision.source_id,
            "target_id": decision.target_id,
        })
        return
    await eventlog.emit_assert_same_as(
        a_iri=a_iri,
        b_iri=b_iri,
        confidence=float(decision.confidence),
        method=decision.rule_name,
        rule=decision.rule_name,
        domain=decision.entity_type.lower(),
    )


async def _link(
    driver: AsyncDriver,
    database: str,
    *,
    decision: Decision,
    rel_type: str,
) -> None:
    async with driver.session(database=database) as session:
        await session.run(
            f"""
            {_match_pair(decision)}
            MERGE (a)-[r:`{rel_type}`]->(b)
            SET r.created_by_rule = $rule_name, r.confidence = $confidence, r.created_at = $created_at
            """,
            source_id=decision.source_id,
            target_id=decision.target_id,
            rule_name=decision.rule_name,
            confidence=decision.confidence,
            created_at=_now(),
        )


async def _propose_candidate(
    driver: AsyncDriver,
    database: str,
    *,
    decision: Decision,
    conflict: bool = False,
) -> str | None:  # pylint: disable=too-many-locals
    """Record a proposal on the :SAME_AS_CANDIDATE edge for review.

    This asserts nothing and emits nothing. It says a rule thinks the
    pair might be the same and here is the evidence.

    Returns None when the pair was already settled (corrected, asserted,
    or declined) so the caller records a noop rather than claiming a
    candidate was queued. Otherwise what the proposal did: "new" (this
    rule had not proposed the pair), "changed" (its confidence moved, or
    it newly reports a conflict) or "unchanged" (only the detection date
    was refreshed).

    Schema (Neo4j relationships only allow primitives + arrays of
    primitives, so the per-rule detection list is stored as three
    parallel arrays — readers zip them):
      r.detection_rules       : list[str]   ordered, no duplicates
      r.detection_confidences : list[float] aligned to detection_rules
      r.detection_dates       : list[str]   aligned (ISO timestamps)
      r.confidence            : highest of detection_confidences (summary)
      r.method                : rule_name at the max-confidence index
      r.detected_at           : detected_at at the max-confidence index
      r.status                : "pending" until a reviewer decides, then
                                "approved" or "declined". Both are
                                terminal and are what stop the rules
                                re-proposing the pair forever. On
                                approval the edge is KEPT with
                                status="approved" rather than deleted:
                                it is Neo4j's only record that the pair
                                was settled, since the assertion itself
                                lives in Virtuoso.
      r.conflict              : sticky-once-true (any rule reporting it)
      r.conflict_property     : which identifier disagreed ("lei", "vat",
                                "registered_as", ...) — set with the flag
                                and never cleared, so the reviewer can see
                                WHY a pair is contested instead of just THAT
                                it is. Was silently dropped before, leaving
                                every conflicted edge unexplained.
      r.conflict_left/right   : the two canonical values that disagreed
    """
    details = decision.details or {}
    async with driver.session(database=database) as session:
        result = await session.run(
            f"""
            {_match_pair(decision)}
            // Two ways this pair is already settled and must not be
            // re-proposed, both matched in either direction because
            // neither relationship is directional in meaning.
            //   :NOT_SAME_AS  — a correction; the answer is permanent
            //   status set    — a reviewer already ruled. Without this
            //                   the deterministic rules re-propose it on
            //                   the very next sweep and the queue can
            //                   never be drained.
            //
            // There is deliberately no check for an existing :SAME_AS:
            // Neo4j holds no assertions any more. The candidate's own
            // `status` is the local record of what was decided, which is
            // what lets this run without a cross-store lookup in the hot
            // path of every rule evaluation.
            WHERE NOT EXISTS {{ (a)-[:NOT_SAME_AS]-(b) }}
              AND NOT EXISTS {{
                (a)-[d:SAME_AS_CANDIDATE]-(b)
                WHERE d.status IN ['declined', 'approved']
              }}
            // Undirected: A's run proposes (A, B), B's run finds A and
            // must add its rule to that SAME proposal. A directed MERGE
            // created a second, reverse edge instead -- 10,687 pairs in
            // prod on 2026-09-18, each a duplicate in the review queue.
            MERGE (a)-[r:SAME_AS_CANDIDATE]-(b)
            // What this rule had recorded before, to say whether the
            // proposal changed. Indices of existing entries to KEEP
            // (those that aren't for the rule firing now — that one's
            // about to be replaced/appended).
            WITH r,
              coalesce(r.conflict, false) AS was_conflict,
              [i IN range(0, size(coalesce(r.detection_rules, [])) - 1)
                 WHERE coalesce(r.detection_rules, [])[i] = $rule_name
                 | r.detection_confidences[i]] AS mine_before,
              [i IN range(0, size(coalesce(r.detection_rules, [])) - 1)
                 WHERE coalesce(r.detection_rules, [])[i] <> $rule_name
              ] AS keep
            SET r.detection_rules =
                  [i IN keep | r.detection_rules[i]] + [$rule_name],
                r.detection_confidences =
                  [i IN keep | r.detection_confidences[i]] + [$confidence],
                r.detection_dates =
                  [i IN keep | r.detection_dates[i]] + [$detected_at],
                r.status = coalesce(r.status, 'pending'),
                r.conflict = (coalesce(r.conflict, false) OR $conflict),
                // Keep the first explanation recorded; don't let a later
                // non-conflicting rule blank out why the pair is contested.
                r.conflict_property =
                  coalesce(r.conflict_property, $conflict_property),
                r.conflict_left  = coalesce(r.conflict_left,  $conflict_left),
                r.conflict_right = coalesce(r.conflict_right, $conflict_right)
            // Recompute summary fields from the full (post-update)
            // confidence list. The reduce() walks parallel arrays to
            // find the max-confidence index.
            WITH r, was_conflict, mine_before,
              reduce(best = {{idx: 0, c: -1.0}},
                     i IN range(0, size(r.detection_confidences) - 1) |
                CASE WHEN r.detection_confidences[i] > best.c
                     THEN {{idx: i, c: r.detection_confidences[i]}}
                     ELSE best END
              ).idx AS top_i
            SET r.confidence  = r.detection_confidences[top_i],
                r.method      = r.detection_rules[top_i],
                r.detected_at = r.detection_dates[top_i]
            RETURN CASE
              WHEN size(mine_before) = 0 THEN 'new'
              WHEN mine_before[0] <> $confidence
                   OR ($conflict AND NOT was_conflict) THEN 'changed'
              ELSE 'unchanged'
            END AS change
            """,
            source_id=decision.source_id,
            target_id=decision.target_id,
            confidence=decision.confidence,
            rule_name=decision.rule_name,
            detected_at=_now(),
            conflict=conflict,
            conflict_property=details.get("conflicting_property"),
            conflict_left=_scalar(details.get("left")),
            conflict_right=_scalar(details.get("right")),
        )
        record = await result.single()
        return record["change"] if record is not None else None


async def _enrich(
    driver: AsyncDriver,
    database: str,
    *,
    decision: Decision,
) -> None:
    """Write an entity's own computed matching features back to it: the
    ``{field}_embedding`` vector with its encoder and dimension.

    The encoder identity is required: vectors from different encoders are
    not comparable, and an un-versioned one would be compared silently.
    Translations are not written here any more; fontem-translator publishes
    them as events.
    """
    label = decision.entity_type
    id_key = _id_key(label)
    field = decision.details.get("field") or "name"
    embedding = decision.details.get("embedding")
    encoder = decision.details.get("embedding_encoder")
    if embedding is None:
        return
    if not encoder:
        raise ValueError(
            "_enrich: embedding present but embedding_encoder missing; "
            "refusing to write an un-versioned vector",
        )
    async with driver.session(database=database) as session:
        await session.run(
            f"""
            MATCH (n:{label} {{{id_key}: $id}})
            SET n += $props
            """,
            id=decision.source_id,
            props={f"{field}_embedding": embedding,
                   f"{field}_embedding_encoder": encoder,
                   f"{field}_embedding_dim": len(embedding)},
        )


# ─────────────────────────────────────────────────────────────────────
# Corrections. The Neo4j half of withdrawing a published equivalence,
# shared by POST /same-as/{a}/{b}/correct (one pair, an operator) and
# retract_junk_names (every pair of a junk-named node, a Job). The
# RetractSameAs event itself is the caller's to emit; this records what
# the sink will also record, so Neo4j is right before the sink catches
# up and stays right if the event is ever replayed.
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Correction:
    """One pair an operator or a cleanup has ruled NOT the same.

    `from_id` -> `to_id` is the direction the :NOT_SAME_AS edge takes,
    which must be the (a_iri, b_iri) order of the RetractSameAs emitted
    for it: the sink MERGEs its own edge in that direction, and a
    mismatch would leave two edges for one correction."""

    label: str
    from_id: str
    to_id: str
    reviewer: str
    reason: str
    retracted_method: str | None = None
    #: The `to` node's label when it differs (Company <-> Authority).
    to_label: str | None = None


async def record_correction(session, c: Correction) -> None:
    """Drop the settled candidate, MERGE :NOT_SAME_AS, log the decision.

    The :NOT_SAME_AS edge is permanent and outranks every rule: it blocks
    the pair from being re-asserted or re-proposed, which matters because
    the rule that got it wrong is deterministic and would otherwise reach
    the same conclusion on the next sweep. Idempotent: MERGE on the edge,
    and a second call only refreshes its provenance -- but it does write
    a second decision-log row, so callers that re-run skip pairs already
    carrying the edge (retract_junk_names does, in its read query).
    The decision is logged in Postgres (audit.record_review), not the graph.
    """
    await session.run(
        f"""
        {match_pair(c.label, c.to_label or c.label, "$from", "$to")}
        OPTIONAL MATCH (a)-[c:SAME_AS_CANDIDATE]-(b)
        DELETE c
        WITH a, b
        MERGE (a)-[n:NOT_SAME_AS]->(b)
        SET n.decided_at = $now, n.reviewer = $reviewer,
            n.reason = $reason, n.retracted_method = $method
        """,
        **{
            "from": c.from_id, "to": c.to_id, "now": _now(),
            "reviewer": c.reviewer, "reason": c.reason,
            "method": c.retracted_method,
        },
    )
    await audit.record_review(
        decision_type="manual_correction",
        rule_name=c.retracted_method,
        entity_type=c.label,
        source_id=c.from_id,
        target_id=c.to_id,
        reviewer=c.reviewer,
        review_note=c.reason,
    )
