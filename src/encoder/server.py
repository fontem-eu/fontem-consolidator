"""HTTP in front of the encoder: the standard library, one device, one lock.

    POST /score   {"pairs": [[first, second], ...]}
                  -> {"model": "company-match-encoder/1", "lines": {...},
                      "scores": [mean logit, ...], "ms": 41.2}
    GET  /info    the model card and how it runs
    GET  /healthz the process answers
    GET  /readyz  ...and is not shutting down

The device takes one chunk at a time, so requests queue on a lock; a request
waits at most `queue_timeout_s` for it and is then refused with 503, which
the consolidator treats as "no opinion". Two replicas, one per iGPU, sit
behind the Service.
"""

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.encoder.scoring import BadRequest, Infer, ModelCard, parse_pairs, score

log = logging.getLogger("encoder")

#: Far above a request of MAX_PAIRS pairs of MAX_CHARS characters.
MAX_BODY = 1 << 20


class Busy(RuntimeError):
    """The device was not free within the queue timeout."""


class Encoder:
    """The model behind the lock, and what the server says about it."""

    def __init__(self, infer: Infer, card: ModelCard, *, max_batch: int = 4,
                 queue_timeout_s: float = 5.0, info: dict | None = None) -> None:
        self.infer, self.card, self.max_batch = infer, card, max_batch
        self.queue_timeout_s = queue_timeout_s
        self.info = {**card.to_json(), "max_batch": max_batch, **(info or {})}
        self.ready = True
        self._lock = threading.Lock()

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        # Not `with`: a lock taken by `with` cannot time out.
        if not self._lock.acquire(timeout=self.queue_timeout_s):  # pylint: disable=consider-using-with
            raise Busy(f"device busy for {self.queue_timeout_s} s")
        try:
            return score(self.infer, pairs, self.max_batch)
        finally:
            self._lock.release()


def handler_for(encoder: Encoder) -> type[BaseHTTPRequestHandler]:
    """A request handler class bound to one encoder."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "company-match-encoder"

        def do_GET(self) -> None:  # pylint: disable=invalid-name
            if self.path == "/healthz":
                self._send(200, {"status": "ok"})
            elif self.path == "/readyz":
                self._send(200 if encoder.ready else 503,
                           {"status": "ready" if encoder.ready else "stopping"})
            elif self.path == "/info":
                self._send(200, encoder.info)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # pylint: disable=invalid-name
            if self.path != "/score":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                self._send(413 if length else 411, {"error": f"body of 1 to {MAX_BODY} bytes"})
                return
            started = time.perf_counter()
            try:
                pairs = parse_pairs(self.rfile.read(length))
                scores = encoder.score(pairs)
            except BadRequest as exc:
                self._send(400, {"error": str(exc)})
                return
            except Busy as exc:
                self._send(503, {"error": str(exc)})
                return
            ms = round((time.perf_counter() - started) * 1000, 1)
            log.info("scored %d pairs in %.1f ms", len(pairs), ms)
            self._send(200, {**encoder.card.to_json(), "scores": scores, "ms": ms})

        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args) -> None:  # pylint: disable=redefined-builtin
            # Probes every few seconds would drown the scoring lines.
            pass

    return Handler


def make_server(encoder: Encoder, host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), handler_for(encoder))
    server.daemon_threads = True
    return server


def stop(server: ThreadingHTTPServer, encoder: Encoder) -> None:
    """Refuse readiness, then stop serving. shutdown() waits for serve_forever
    to return, so it must not run on serve_forever's own thread."""
    encoder.ready = False
    threading.Thread(target=server.shutdown, daemon=True).start()
