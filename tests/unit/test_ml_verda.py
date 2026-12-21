"""The rented GPU is always deleted, and never one that costs too much."""
import pytest

from ml.gpu import verda


class FakeVerda(verda.Verda):
    """Answers from memory; machines go when they are deleted."""

    def __init__(self, machines=()):
        super().__init__("id", "secret")
        self.left, self.calls = list(machines), []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path == "/instance-types":
            return [{"instance_type": "A", "price_per_hour": "1.7"},
                    {"instance_type": "B", "price_per_hour": "2.9"}]
        if path == "/instance-availability":
            return [{"location_code": "FIN-01", "availabilities": ["B"]},
                    {"location_code": "FIN-02", "availabilities": ["B", "A"]}]
        if (method, path) == ("GET", "/instances"):
            return self.left
        if (method, path) == ("PUT", "/instances") and body["action"] == "delete":
            self.left = [m for m in self.left if m["id"] != body["id"]]
        if (method, path) == ("POST", "/instances"):
            self.left.append({**_machine("new"), "ip": "192.0.2.9"})
            return "new"
        if (method, path) == ("POST", "/ssh-keys"):
            return "key"
        return None


def _machine(name, hostname=verda.HOSTNAME):
    return {"id": name, "hostname": hostname, "status": "running", "os_volume_id": f"disk-{name}"}


def test_only_machines_in_stock_and_within_the_price_are_offered():
    assert verda.offers(FakeVerda(), ["B", "A"], max_price=2.0) == [("A", "FIN-02", 1.7)]


def test_the_runs_follow_the_options():
    opts = verda.arguments(["run", "--data", "p.gz", "--out", "d", "--budget", "6",
                            "a=p.gz --model m --epochs 3", "b=p.gz --model n"])
    assert (opts.command, opts.budget) == ("run", 6)
    assert opts.runs == ["a=p.gz --model m --epochs 3", "b=p.gz --model n"]


def test_the_newest_plain_cuda_image_is_taken():
    api = FakeVerda()
    api.call = lambda *_: [{"image_type": n} for n in (
        "26.04.cuda13.4", "24.04.cuda13.4.docker", "24.04.cuda13.0", "24.04.cuda13.4", "24.04")]
    assert verda.image_for(api, "A") == "24.04.cuda13.4"


def test_sweep_deletes_this_scripts_machines_with_their_disks_and_no_other(monkeypatch):
    monkeypatch.setattr(verda.time, "sleep", lambda _: None)
    api = FakeVerda([_machine("m1"), _machine("theirs", hostname="database")])
    verda.sweep(api)
    assert [m["id"] for m in api.left] == ["theirs"]
    (_, _, body), = [c for c in api.calls if c[:2] == ("PUT", "/instances")]
    assert body == {"action": "delete", "id": "m1", "volume_ids": ["disk-m1"],
                    "delete_permanently": True}


def test_a_failed_training_still_deletes_the_machine(monkeypatch, tmp_path):
    api = FakeVerda([{**_machine("m1"), "ip": "192.0.2.1"}])
    monkeypatch.setattr(verda.time, "sleep", lambda _: None)
    monkeypatch.setattr(verda, "image_for", lambda *_: "ubuntu")
    monkeypatch.setattr(verda.Path, "read_text", lambda *_, **__: "ssh-ed25519 KEY")
    monkeypatch.setattr(verda.subprocess, "run", lambda *_, **__: None)

    def broken(*_):
        raise RuntimeError("the machine has no working GPU")
    monkeypatch.setattr(verda, "train", broken)
    opts = type("Opts", (), {"out": tmp_path, "type": "A", "max_price": 2.0, "budget": 2})
    with pytest.raises(RuntimeError):
        verda.run(api, opts)
    assert not api.left


def test_training_reaches_the_machine_just_rented_not_an_older_one(monkeypatch, tmp_path):
    api = FakeVerda([{**_machine("old"), "ip": "192.0.2.1"}])
    monkeypatch.setattr(verda.time, "sleep", lambda _: None)
    monkeypatch.setattr(verda, "image_for", lambda *_: "24.04.cuda13.4")
    monkeypatch.setattr(verda.Path, "read_text", lambda *_, **__: "ssh-ed25519 KEY")
    monkeypatch.setattr(verda.subprocess, "run", lambda *_, **__: None)
    reached = []
    monkeypatch.setattr(verda, "train", lambda ip, *_: reached.append(ip))
    opts = type("Opts", (), {"out": tmp_path, "type": "A", "max_price": 2.0, "budget": 2})
    verda.run(api, opts)
    assert reached == ["192.0.2.9"]
    assert not api.left
    assert ("DELETE", "/ssh-keys/key", None) in api.calls
