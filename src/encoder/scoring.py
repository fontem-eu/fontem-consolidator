"""How a pair is scored, and what a request may hold. No numpy, no OpenVINO.

A pair is scored as in training (ml/gpu/train_encoder.py): both orders, the
mean of the two logits. Pairs go to the device in chunks of at most
`max_batch`, sorted by length so a chunk pads little. On the production
iGPUs 4 pairs a chunk ran at 65 pairs/s in 1.5 GiB; 32 a chunk was 4% faster
and took 5 GiB of the node's memory (ml/README.md, "Served on the iGPU").
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

#: Sequences (first segment, second segment) in, one logit each out.
Infer = Callable[[list[tuple[str, str]]], list[float]]

#: A consolidator entity brings its fulltext hits, at most 20 (ml_match_top_k).
MAX_PAIRS = 64
#: pair_text writes a few hundred characters a side; the tokenizer keeps 192
#: tokens of a pair anyway. This bounds the work one request can ask for.
MAX_CHARS = 4000


class BadRequest(ValueError):
    """The request is not a list of text pairs within the limits."""


@dataclass(frozen=True)
class Lines:
    """Above `candidate`: propose; above `auto`: assert (logits, both orders' mean)."""
    candidate: float
    auto: float


@dataclass(frozen=True)
class ModelCard:
    """What the server says about the model with every answer."""
    name: str
    version: str
    lines: dict[str, Lines]

    @property
    def id(self) -> str:
        return f"{self.name}/{self.version}"

    @classmethod
    def from_json(cls, data: dict) -> "ModelCard":
        return cls(name=data["name"], version=str(data["version"]),
                   lines={regime: Lines(float(v["candidate"]), float(v["auto"]))
                          for regime, v in data["lines"].items()})

    def to_json(self) -> dict:
        return {"model": self.id,
                "lines": {r: {"candidate": v.candidate, "auto": v.auto}
                          for r, v in self.lines.items()}}


def score(infer: Infer, pairs: Sequence[tuple[str, str]], max_batch: int) -> list[float]:
    """Mean logit of both orders for every pair, in the order given."""
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = [0.0] * len(pairs)
    for start in range(0, len(order), max_batch):
        idx = order[start:start + max_batch]
        chunk = [pairs[i] for i in idx]
        logits = infer(chunk + [(b, a) for a, b in chunk])
        if len(logits) != 2 * len(chunk):
            raise RuntimeError(f"{len(logits)} logits for {2 * len(chunk)} sequences")
        for j, i in enumerate(idx):
            out[i] = (logits[j] + logits[len(chunk) + j]) / 2
    return out


def parse_pairs(body: bytes) -> list[tuple[str, str]]:
    """`{"pairs": [[first, second], ...]}` -> [(first, second), ...]."""
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadRequest(f"not JSON: {exc}") from exc
    pairs = data.get("pairs") if isinstance(data, dict) else None
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise BadRequest(f'"pairs" must be a list of 1 to {MAX_PAIRS} pairs')
    out = []
    for pair in pairs:
        if not (isinstance(pair, list) and len(pair) == 2
                and all(isinstance(s, str) and 0 < len(s) <= MAX_CHARS for s in pair)):
            raise BadRequest(f"each pair is two non-empty texts of at most {MAX_CHARS} characters")
        out.append((pair[0], pair[1]))
    return out
