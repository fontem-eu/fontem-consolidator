"""The served pair encoder (src/encoder/): how a pair is scored, what a
request may hold, what the HTTP server answers, and the model check that
runs before it listens. The device is faked: the real one is measured by
ml/igpu/bench.py and, after a deploy, by ml/igpu/check_served.py."""
import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest

from src.encoder import __main__ as entry
from src.encoder import runtime
from src.encoder.scoring import MAX_CHARS, MAX_PAIRS, BadRequest, ModelCard, parse_pairs, score
from src.encoder.server import Busy, Encoder, make_server, stop

CARD = {"name": "company-match-encoder", "version": 1,
        "lines": {"context": {"candidate": 7.502, "auto": 7.89},
                  "name_only": {"candidate": 7.597, "auto": 7.971}}}


class FakeDevice:
    """A logit a sequence: the first segment's length minus a tenth of the
    second's, so the two orders differ; every call is kept."""

    def __init__(self):
        self.calls: list[list[tuple[str, str]]] = []

    def __call__(self, seqs):
        self.calls.append(seqs)
        return [len(a) - len(b) / 10 for a, b in seqs]


def _mean(a: str, b: str) -> float:
    return ((len(a) - len(b) / 10) + (len(b) - len(a) / 10)) / 2


class TestScore:
    def test_a_pair_is_the_mean_of_both_orders(self):
        assert score(FakeDevice(), [("abcd", "ab")], 4) == [pytest.approx(_mean("abcd", "ab"))]

    def test_chunks_hold_at_most_max_batch_pairs_sorted_by_length(self):
        device = FakeDevice()
        pairs = [("x" * n, "y") for n in (9, 1, 5, 3, 7)]
        scores = score(device, pairs, 2)
        assert scores == [pytest.approx(_mean(a, b)) for a, b in pairs]   # order kept
        assert [len(c) for c in device.calls] == [4, 4, 2]                # two orders a pair
        assert [a for a, _ in device.calls[0][:2]] == ["x", "xxx"]        # shortest first
        assert device.calls[0][2:] == [(b, a) for a, b in device.calls[0][:2]]

    def test_a_device_answering_the_wrong_count_is_an_error(self):
        with pytest.raises(RuntimeError):
            score(lambda seqs: [0.0], [("a", "b")], 4)


class TestParsePairs:
    def test_pairs_of_texts(self):
        assert parse_pairs(b'{"pairs": [["a", "b"], ["c", "d"]]}') == [("a", "b"), ("c", "d")]

    @pytest.mark.parametrize("body", [
        b"not json", b"\xff", b"[]", b'{"pairs": []}', b'{"pairs": "ab"}',
        json.dumps({"pairs": [["a", "b"]] * (MAX_PAIRS + 1)}).encode(),
        b'{"pairs": [["a"]]}', b'{"pairs": [["a", ""]]}', b'{"pairs": [["a", 3]]}',
        json.dumps({"pairs": [["a", "b" * (MAX_CHARS + 1)]]}).encode(),
    ])
    def test_anything_else_is_refused(self, body):
        with pytest.raises(BadRequest):
            parse_pairs(body)


def test_the_card_names_the_model_and_its_lines():
    card = ModelCard.from_json(CARD)
    assert card.id == "company-match-encoder/1"
    assert card.lines["name_only"].auto == 7.971
    assert card.to_json() == {"model": "company-match-encoder/1", "lines": CARD["lines"]}


@pytest.fixture(name="served")
def _served():
    device = FakeDevice()
    encoder = Encoder(device, ModelCard.from_json(CARD), max_batch=2, queue_timeout_s=0.05,
                      info={"device": "fake"})
    server = make_server(encoder, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", encoder, device
    server.shutdown()
    server.server_close()


def _call(url: str, body: bytes | None = None, headers: dict | None = None) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=body, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


class TestServer:
    def test_score_answers_with_the_model_its_lines_and_a_score_a_pair(self, served):
        url, _, device = served
        status, body = _call(url + "/score", json.dumps({"pairs": [["abcd", "ab"]] * 3}).encode())
        assert status == 200
        assert body["model"] == "company-match-encoder/1"
        assert body["lines"] == CARD["lines"]
        assert body["scores"] == [pytest.approx(_mean("abcd", "ab"))] * 3
        assert body["ms"] >= 0
        assert [len(c) for c in device.calls] == [4, 2]

    def test_probes_and_info(self, served):
        url, encoder, _ = served
        assert _call(url + "/healthz") == (200, {"status": "ok"})
        assert _call(url + "/readyz") == (200, {"status": "ready"})
        status, info = _call(url + "/info")
        assert status == 200
        assert info["device"] == "fake"
        assert info["max_batch"] == 2
        encoder.ready = False
        assert _call(url + "/readyz") == (503, {"status": "stopping"})

    def test_unknown_paths_are_not_found(self, served):
        url, _, _ = served
        assert _call(url + "/nope")[0] == 404
        assert _call(url + "/nope", b"{}")[0] == 404

    def test_a_bad_request_says_why(self, served):
        url, _, _ = served
        status, body = _call(url + "/score", b'{"pairs": []}')
        assert status == 400
        assert "pairs" in body["error"]

    def test_a_body_too_large_is_refused_unread(self, served):
        url, _, _ = served
        status, _ = _call(url + "/score", b"{}", {"Content-Length": str(2 << 20)})
        assert status == 413

    def test_a_busy_device_refuses_rather_than_queue_forever(self, served):
        url, encoder, _ = served
        with encoder._lock:  # pylint: disable=protected-access
            status, body = _call(url + "/score", b'{"pairs": [["a", "b"]]}')
        assert status == 503
        assert "busy" in body["error"]
        with encoder._lock, pytest.raises(Busy):  # pylint: disable=protected-access
            encoder.score([("a", "b")])

    def test_stop_drops_readiness_then_stops_serving(self):
        encoder = Encoder(FakeDevice(), ModelCard.from_json(CARD))
        server = make_server(encoder, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stop(server, encoder)
        thread.join(timeout=5)
        server.server_close()
        assert not encoder.ready
        assert not thread.is_alive()


class TestModelCheck:
    @staticmethod
    def _model_dir(tmp_path):
        files = {"model.xml": b"<net/>", "model.bin": b"\x00" * 64, "tokenizer.json": b"{}"}
        for name, data in files.items():
            (tmp_path / name).write_bytes(data)
        manifest = {**CARD, "files": {n: {"sha256": hashlib.sha256(d).hexdigest()}
                                      for n, d in files.items()}}
        (tmp_path / "model.json").write_text(json.dumps(manifest))
        return tmp_path, runtime.sha256(tmp_path / "model.json")

    def test_a_pinned_directory_gives_its_card(self, tmp_path):
        model_dir, pinned = self._model_dir(tmp_path)
        card, data = runtime.read_card(model_dir, pinned)
        assert card.id == "company-match-encoder/1"
        assert set(data["files"]) == set(runtime.FILES)

    def test_another_manifest_than_the_pinned_one_stops_it(self, tmp_path):
        model_dir, _ = self._model_dir(tmp_path)
        with pytest.raises(runtime.ModelMismatch, match="model.json"):
            runtime.read_card(model_dir, "0" * 64)

    def test_a_changed_weight_file_stops_it(self, tmp_path):
        model_dir, pinned = self._model_dir(tmp_path)
        (model_dir / "model.bin").write_bytes(b"\x01" * 64)
        with pytest.raises(runtime.ModelMismatch, match="model.bin"):
            runtime.read_card(model_dir, pinned)

    def test_nothing_pinned_stops_it(self, tmp_path):
        model_dir, _ = self._model_dir(tmp_path)
        with pytest.raises(runtime.ModelMismatch, match="MODEL_SHA256"):
            runtime.read_card(model_dir, "")


def test_the_warm_up_reads_short_and_long_inputs():
    device = FakeDevice()
    Encoder(device, ModelCard.from_json(CARD)).score(entry.WARM_UP * 4)
    assert [len(c) for c in device.calls] == [8]
    assert len(entry.WARM_UP[0][1]) > 400      # past 192 tokens: truncation is exercised
