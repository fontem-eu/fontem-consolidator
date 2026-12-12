"""Score a buyer's candidate pairs and decide: cover, propose, or leave alone.

A BASE procedure is covered by at most one TED procedure: its best-scoring
candidate. That pair is **asserted** (COVERED_BY) when it scores above the
model's ``auto`` threshold — above every certain negative it was calibrated
on — and nothing else is close: the procedure's second-best TED candidate is
below ``candidate``, and no other BASE procedure claims the same TED
procedure above ``candidate`` (a buyer's identical annual contracts tie;
a person decides those). Otherwise, above ``candidate`` it is
**proposed** (COVERED_BY_CANDIDATE) for review. A pair a reviewer declined
is never proposed again, and a BASE contract already covered is left as it
is (a different answer would need the correction path, not a second edge).

Where a register names no procedure (``Register.splits``: France's DECP), the
lots of one TED procedure can come as several groups, and then several of
them claiming it is what a right answer looks like. Those claims stand
together when every two of them are lots of one award: notified within
``_ONE_AWARD_DAYS`` of each other, to different winners or for different
titles. Two years of one contract are neither, and still go to review.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Callable

from src.consolidator.cover.features import Pair, candidates
from src.consolidator.cover.graph import Buyer
from src.consolidator.cover.procedures import BaseProcedure
from src.consolidator.cover.registers import BASE_PT, Register
from src.consolidator.ml import model as ml_model

#: How far apart the lots of one award are notified.
_ONE_AWARD_DAYS = dt.timedelta(days=60)


@dataclass(frozen=True)
class Decision:
    action: str            # "assert" | "propose"
    base_key: str          # one BASE contract
    ted_key: str
    procedure: str         # its BASE procedure
    score: float
    runner_up: float       # the procedure's second-best TED score (0 if none)


def score(pairs: list[Pair], tree_model: ml_model.TreeModel) -> list[float]:
    return [tree_model.probability(p.vector(tree_model.features)) for p in pairs]


def lots_of_one_award(a: BaseProcedure, b: BaseProcedure) -> bool:
    """Two groups of contracts that can both be parts of one TED procedure
    (module doc)."""
    if not a.dates or not b.dates:
        return False
    if abs(a.dates[0] - b.dates[0]) > _ONE_AWARD_DAYS:
        return False
    winners = {w.vat or w.folded for w in a.winners} & {w.vat or w.folded for w in b.winners}
    titles = {t.folded for t in a.titles} & {t.folded for t in b.titles}
    return not winners or not titles


def choose(scored: list[tuple[str, str, float]], auto: float, candidate: float,
           together: Callable[[str, str], bool] | None = None,
           ) -> dict[tuple[str, str], tuple[str, float]]:
    """The rule, on bare (BASE procedure, TED key, score) triples: for each
    BASE procedure its best TED above ``candidate``, as "assert" or
    "propose", with the procedure's runner-up score. ``together`` says
    whether two procedures may both be parts of one TED procedure (never,
    without it)."""
    by_base: dict[str, list[tuple[float, str]]] = {}
    for proc, ted, score_ in scored:
        by_base.setdefault(proc, []).append((score_, ted))
    claims: dict[str, list[str]] = {}  # TED key -> procedures whose best it is, above candidate
    for proc, options in by_base.items():
        options.sort(key=lambda o: (-o[0], o[1]))
        if options[0][0] > candidate:
            claims.setdefault(options[0][1], []).append(proc)
    out: dict[tuple[str, str], tuple[str, float]] = {}
    for proc, options in by_base.items():
        best, ted = options[0]
        runner_up = options[1][0] if len(options) > 1 else 0.0
        if best <= candidate:
            continue
        rivals = [p for p in claims[ted] if p != proc]
        clear = runner_up <= candidate and all(
            together is not None and together(proc, p) for p in rivals)
        out[(proc, ted)] = ("assert" if best > auto and clear else "propose", runner_up)
    return out


def _chosen(buyer: Buyer, pairs: list[Pair], scores: list[float], th,
            register: Register) -> dict[tuple[str, str], tuple[str, float]]:
    by_id = {b.proc_id: b for b in buyer.bases}

    def together(a: str, b: str) -> bool:
        return lots_of_one_award(by_id[a], by_id[b])

    return choose([(p.base.proc_id, p.ted.key, s) for s, p in zip(scores, pairs)],
                  th.auto, th.candidate, together if register.splits else None)


def decide(buyer: Buyer, tree_model: ml_model.TreeModel,
           register: Register = BASE_PT) -> tuple[list[Decision], list[Pair]]:
    pairs = candidates(buyer.teds, buyer.bases)
    scores = score(pairs, tree_model)
    chosen = _chosen(buyer, pairs, scores, tree_model.thresholds["cover"], register)
    out: list[Decision] = []
    for s, p in zip(scores, pairs):
        picked = chosen.get((p.base.proc_id, p.ted.key))
        if picked is None:
            continue
        action, runner_up = picked
        for c in p.base.contracts:
            if c.key in buyer.state.covered_by:
                continue
            status = buyer.state.proposed.get((c.key, p.ted.key))
            if status == "declined" or (action == "propose" and status is not None):
                continue
            out.append(Decision(action, c.key, p.ted.key, p.base.proc_id, s, runner_up))
    return out, pairs
