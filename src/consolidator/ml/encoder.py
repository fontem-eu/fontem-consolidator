"""The pair encoder's opinion, asked over HTTP (src/encoder/, its own pods).

ml_company_match sends the pairs it found for one entity, as text
(pair_text.py), in one request; the encoder answers with a score a pair and
the lines its scores are read against. The model came with the scores, so
the lines cannot belong to another model.

The encoder is a second opinion, never a dependency: a timeout, a refusal
or an answer that does not fit gives None, the rule goes on as if it had
not asked, and the client stops asking for `pause_s` so that a dead service
costs one timeout a minute, not one an entity.
"""

import time
from dataclasses import dataclass

import httpx
from loguru import logger

from src.config import settings


@dataclass(frozen=True)
class Opinion:
    """Scores in the order of the pairs asked about."""
    model: str
    scores: list[float]
    lines: dict[str, dict[str, float]]
    ms: float


class EncoderClient:
    def __init__(self, url: str, timeout_s: float, *, pause_s: float = 60.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url, self.timeout_s, self.pause_s = url.rstrip("/"), timeout_s, pause_s
        self._transport = transport
        self._paused_until = 0.0

    async def opinion(self, pairs: list[tuple[str, str]]) -> Opinion | None:
        if not pairs or time.monotonic() < self._paused_until:
            return None
        started = time.perf_counter()
        try:
            # A client per call: the sweeper and the API each run their own
            # event loop, and a pooled client belongs to the loop it was made on.
            async with httpx.AsyncClient(base_url=self.url, timeout=self.timeout_s,
                                         transport=self._transport) as http:
                response = await http.post("/score", json={"pairs": [list(p) for p in pairs]})
            response.raise_for_status()
            data = response.json()
            scores = [float(s) for s in data["scores"]]
            if len(scores) != len(pairs):
                raise ValueError(f"{len(scores)} scores for {len(pairs)} pairs")
            return Opinion(model=data["model"], scores=scores, lines=data["lines"],
                           ms=round((time.perf_counter() - started) * 1000, 1))
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._paused_until = time.monotonic() + self.pause_s
            logger.warning("encoder: no opinion ({kind}: {exc}); not asked for {pause:.0f} s",
                           kind=type(exc).__name__, exc=exc, pause=self.pause_s)
            return None


_CLIENTS: dict[str, EncoderClient] = {}


def client() -> EncoderClient | None:
    """The configured client, or None when no encoder is configured."""
    if not settings.ml_encoder_url:
        return None
    if settings.ml_encoder_url not in _CLIENTS:
        _CLIENTS[settings.ml_encoder_url] = EncoderClient(settings.ml_encoder_url,
                                                          settings.ml_encoder_timeout_s)
    return _CLIENTS[settings.ml_encoder_url]
