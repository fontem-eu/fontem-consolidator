"""python -m src.encoder: check the model, compile it, serve it.

Environment: MODEL_DIR (/models/company-match-encoder/v1), MODEL_SHA256
(of model.json; required), DEVICE (GPU), PRECISION (f16), MAX_BATCH (4),
QUEUE_TIMEOUT_S (5), PORT (8080).
"""

import logging
import os
import signal
import time
from pathlib import Path

from src.encoder.runtime import compile_model, read_card
from src.encoder.server import Encoder, make_server, stop

#: Warms the device's kernels for short and long inputs before readiness.
WARM_UP = [("shared buyers 0 of 1, shared tenders 0, won together 0 | Acme Sp. z o.o.",
            "Acme Polska Sp. z o.o. | seat Gdynia | 12 contracts 2019-2024 | " + "dostawa " * 60)]


def main() -> None:  # pragma: no cover  (needs a device; the parts are tested)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("encoder")
    model_dir = Path(os.environ.get("MODEL_DIR", "/models/company-match-encoder/v1"))
    started = time.time()
    card, _ = read_card(model_dir, os.environ.get("MODEL_SHA256", ""))
    infer, info = compile_model(model_dir, os.environ.get("DEVICE", "GPU"),
                                os.environ.get("PRECISION", "f16"))
    encoder = Encoder(infer, card, max_batch=int(os.environ.get("MAX_BATCH", "4")),
                      queue_timeout_s=float(os.environ.get("QUEUE_TIMEOUT_S", "5")), info=info)
    encoder.score(WARM_UP * 4)
    server = make_server(encoder, port=int(os.environ.get("PORT", "8080")))
    # PID 1 ignores SIGTERM without a handler, and the pod would then wait
    # out its grace period before SIGKILL.
    signal.signal(signal.SIGTERM, lambda *_: stop(server, encoder))
    log.info("%s on %s (%s) ready in %.1f s", card.id, info["device_name"], info["precision"],
             time.time() - started)
    server.serve_forever()
    log.info("stopped")


if __name__ == "__main__":
    main()
