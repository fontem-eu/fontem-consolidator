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
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.consolidator.cover.features import Pair, candidates
from src.consolidator.cover.graph import Buyer
from src.consolidator.ml import model as ml_model

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml" / "models" / "contract_cover_v1.json"
METHOD = "contract_cover_v1"


@dataclass(frozen=True)
class Decision:
    action: str            # "assert" | "propose"
    base_key: str          # one BASE contract
    ted_key: str
    procedure: str         # its BASE procedure
    score: float
    runner_up: float       # the procedure's second-best TED score (0 if none)


def score(pairs: list[Pair], tree_model: ml_model.TreeModel) -> list[float]:
    return [tree_model.probability(p.vector()) for p in pairs]


def choose(scored: list[tuple[str, str, float]], auto: float,
           candidate: float) -> dict[tuple[str, str], tuple[str, float]]:
    """The rule, on bare (BASE procedure, TED key, score) triples: for each
    BASE procedure its best TED above ``candidate``, as "assert" or
    "propose", with the procedure's runner-up score."""
    by_base: dict[str, list[tuple[float, str]]] = {}
    for proc, ted, score_ in scored:
        by_base.setdefault(proc, []).append((score_, ted))
    claims: dict[str, int] = {}  # TED key -> BASE procedures whose best it is, above candidate
    for options in by_base.values():
        options.sort(key=lambda o: (-o[0], o[1]))
        if options[0][0] > candidate:
            claims[options[0][1]] = claims.get(options[0][1], 0) + 1
    out: dict[tuple[str, str], tuple[str, float]] = {}
    for proc, options in by_base.items():
        best, ted = options[0]
        runner_up = options[1][0] if len(options) > 1 else 0.0
        if best <= candidate:
            continue
        clear = runner_up <= candidate and claims[ted] == 1
        out[(proc, ted)] = ("assert" if best > auto and clear else "propose", runner_up)
    return out


def decide(buyer: Buyer, tree_model: ml_model.TreeModel) -> tuple[list[Decision], list[Pair]]:
    th = tree_model.thresholds["cover"]
    pairs = candidates(buyer.teds, buyer.bases)
    scores = score(pairs, tree_model)
    chosen = choose([(p.base.proc_id, p.ted.key, s) for s, p in zip(scores, pairs)],
                    th.auto, th.candidate)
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
