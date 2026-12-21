"""Rent one GPU at Verda, train on it, bring the results back, delete it.

usage: VERDA_CLIENT_ID=... VERDA_CLIENT_SECRET=... python ml/gpu/verda.py run
           --data PAIRS.jsonl.gz --out DIR --max-hours 4 --max-price 2.0
           [--type 1RTX6000ADA.10V,1L40S.20V] -- NAME="--model ... --epochs 3" [...]
       ... python ml/gpu/verda.py sweep     delete every machine this script left

Each NAME="..." is one run of train_encoder.py, in order; its scores land in
DIR/NAME/oof.json as soon as it ends. On demand, never spot: a run is not lost
to somebody's higher bid. The machine and its disk are deleted for good
however the script ends, and at --max-hours at the latest; `sweep` is for a
script that was killed. A machine costs until it is deleted, stopped or not.

The credentials are Verda's cloud API ones (console, Credentials, Cloud API),
not an inference key. The machine gets the pairs file and the trainer, and no
credential.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.verda.com/v1"
HOSTNAME = "pair-encoder-training"
SETUP = ("python3 -m venv /root/v && /root/v/bin/pip install -q torch==2.16.0 "
         "transformers==5.27.1 sentencepiece protobuf && /root/v/bin/python -c "
         "'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'")


class Verda:
    """The few calls of Verda's API this needs."""

    def __init__(self, client_id: str, client_secret: str):
        self.secret = {"grant_type": "client_credentials", "client_id": client_id,
                       "client_secret": client_secret}
        self.token, self.until = "", 0.0

    def call(self, method: str, path: str, body: dict | None = None):
        if path != "/oauth2/token" and time.time() > self.until:
            grant = self.call("POST", "/oauth2/token", self.secret)
            self.token, self.until = grant["access_token"], time.time() + grant["expires_in"] - 60
        headers = {"Content-Type": "application/json", "User-Agent": "python"}
        if path != "/oauth2/token":
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(API + path, method=method, headers=headers,
                                         data=json.dumps(body).encode() if body else None)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                text = response.read().decode()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{method} {path}: {exc.code} {exc.read().decode()[:300]}") from exc
        try:
            return json.loads(text) if text else None
        except ValueError:
            return text.strip()  # an id, unquoted

    def machines(self) -> list[dict]:
        return [m for m in self.call("GET", "/instances") if m["hostname"] == HOSTNAME]

    def delete(self, machine: dict) -> None:
        volumes = [v for v in (machine.get("os_volume_id"), *(machine.get("volume_ids") or [])) if v]
        self.call("PUT", "/instances/action", {
            "action": "delete", "id": machine["id"], "volume_ids": sorted(set(volumes)),
            "delete_permanently": True})


def offers(api: Verda, wanted: list[str], max_price: float) -> list[tuple[str, str]]:
    """(instance type, location) in the order wanted, in stock and within the price."""
    price = {t["instance_type"]: float(t["price_per_hour"])
             for t in api.call("GET", "/instance-types")}
    stock = api.call("GET", "/instance-availability")
    return [(kind, place["location_code"]) for kind in wanted for place in stock
            if kind in place["availabilities"] and price[kind] <= max_price]


def image_for(api: Verda, kind: str) -> str:
    names = [i["image_type"] for i in api.call("GET", f"/images?instance_type={kind}")]
    cuda = sorted((n for n in names if n.startswith("ubuntu") and "cuda" in n), reverse=True)
    return cuda[0]


def ssh(key: Path, ip: str, command: str, **how) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *_ssh_options(key), f"root@{ip}", command], check=False, **how)


def _ssh_options(key: Path) -> list[str]:
    return ["-i", str(key), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]


def copy(key: Path, source: str, target: str) -> bool:
    return subprocess.run(["scp", "-r", "-q", *_ssh_options(key), source, target],
                          check=False).returncode == 0


def wait_for(what: str, ready, until: float, every: float = 10):
    while time.time() < until:
        if value := ready():
            return value
        time.sleep(every)
    raise TimeoutError(what)


def train(ip: str, key: Path, opts, deadline: float) -> None:
    """Set the machine up and run every training, fetching each result."""
    wait_for("ssh", lambda: ssh(key, ip, "true").returncode == 0, min(deadline, time.time() + 600))
    here = Path(__file__).with_name("train_encoder.py")
    if not (copy(key, str(here), f"root@{ip}:/root/")
            and copy(key, opts.data, f"root@{ip}:/root/pairs.gz")):
        raise RuntimeError("upload failed")
    if ssh(key, ip, SETUP, timeout=900).returncode:
        raise RuntimeError("the machine has no working GPU")
    for spec in opts.runs:
        name, settings = spec.split("=", 1)
        print(f"== {name}: {settings}", flush=True)
        try:
            code = ssh(key, ip, f"cd /root && /root/v/bin/python train_encoder.py pairs.gz "
                                f"out/{name} {settings} 2>&1",
                       timeout=max(60, deadline - time.time())).returncode
        except subprocess.TimeoutExpired:
            code = -1
        got = copy(key, f"root@{ip}:/root/out/{name}", str(opts.out))
        print(f"== {name}: exit {code}, results {'here' if got else 'MISSING'}", flush=True)
        if time.time() > deadline:
            raise TimeoutError("the time rented is up")


def run(api: Verda, opts) -> None:
    opts.out.mkdir(parents=True, exist_ok=True)
    print("balance", api.call("GET", "/balance"), flush=True)
    found = offers(api, opts.type.split(","), opts.max_price)
    if not found:
        raise SystemExit("none of these machines is free at this price")
    kind, place = found[0]
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(key)],
                       check=True)
        key_id = api.call("POST", "/ssh-keys", {
            "name": HOSTNAME, "key": key.with_suffix(".pub").read_text(encoding="utf-8").strip()})
        start = time.time()
        try:
            machine = api.call("POST", "/instances", {
                "instance_type": kind, "image": image_for(api, kind), "location_code": place,
                "hostname": HOSTNAME, "description": "fine-tuning, deleted when done",
                "ssh_key_ids": [key_id], "contract": "PAY_AS_YOU_GO",
                "os_volume": {"name": HOSTNAME, "size": 100}})
            print(f"{kind} in {place}: {machine}", flush=True)
            up = wait_for("the machine to start", lambda: next(
                (m for m in api.machines() if m["status"] == "running" and m.get("ip")), None),
                start + 1200)
            train(up["ip"], key, opts, start + 3600 * opts.max_hours)
        finally:
            sweep(api)
            api.call("DELETE", f"/ssh-keys/{key_id}")
            print(f"rented for {(time.time() - start) / 3600:.2f} h", flush=True)


def sweep(api: Verda) -> None:
    """Delete this script's machines, and look until they are gone."""
    for _ in range(20):
        left = [m for m in api.machines()
                if m["status"] not in ("deleting", "deleted", "discontinued")]
        if not left:
            print("no machine left", flush=True)
            return
        for machine in left:
            print(f"deleting {machine['id']} ({machine['status']})", flush=True)
            try:
                api.delete(machine)
            except RuntimeError as exc:  # still starting: refused until it is up
                print(exc, flush=True)
        time.sleep(15)
    raise SystemExit("A MACHINE IS STILL RUNNING AND COSTS MONEY: delete it in Verda's console")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    p.add_argument("command", choices=["run", "sweep"])
    p.add_argument("--data")
    p.add_argument("--out", type=Path)
    p.add_argument("--type", default="1RTX6000ADA.10V,1L40S.20V")
    p.add_argument("--max-hours", type=float, default=4)
    p.add_argument("--max-price", type=float, default=2.0)
    p.add_argument("runs", nargs="*")
    opts = p.parse_args()
    api = Verda(os.environ["VERDA_CLIENT_ID"], os.environ["VERDA_CLIENT_SECRET"])
    if opts.command == "sweep":
        sweep(api)
    elif not (opts.data and opts.out and opts.runs):
        sys.exit("run needs --data, --out and at least one NAME=\"settings\"")
    else:
        run(api, opts)


if __name__ == "__main__":
    main()
