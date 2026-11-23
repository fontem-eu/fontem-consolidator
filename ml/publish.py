"""Publish a company-match release: datasets and weights to MinIO, manifest to git.

The bytes live in MinIO (bucket ml-datasets, versioning on, private); git
holds the manifest that names them by sha256, so a model in the repo points
at exactly the data that trained it and anyone with bucket access can check.

usage: MINIO_ENDPOINT=127.0.0.1:19000 MINIO_ACCESS_KEY=... MINIO_SECRET_KEY=... \\
       python -m ml.publish VERSION MANIFEST.json MODEL.json|- DATASET.jsonl.gz [...]
MODEL "-" publishes datasets only (experiment data with no model release).
"""

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

from minio import Minio
from minio.commonconfig import ENABLED
from minio.versioningconfig import VersioningConfig

BUCKET = "ml-datasets"
PREFIX = "company-match"
SOURCES = {
    "base-pt": "BASE contract register bulk files 2024+2025 (base.gov.pt, IMPIC open data); "
               "suppliers with legal-person NIFs only; labels = same NIF",
    "graph": "fontem-shared Neo4j (TED suppliers, GLEIF records); labels = canonical VAT / LEI",
    "graph-split": "fontem-shared Neo4j TED suppliers with >= 4 contracts, contracts split in "
                   "two and one name varied; synthetic positives, training only",
    "base-pt-same-name": "BASE bulk files 2020-2026; one folded name on both sides, each "
                         "company's contracts split in two; labels = same NIF",
    "graph-same-name": "fontem-shared Neo4j, identical name_clean + country; labels = canonical "
                       "VAT / LEI, plus synthetic split positives",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict:
    entry = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            entry["rows"] = sum(1 for _ in fh)
        entry["source"] = SOURCES[path.name.rsplit("-v", 1)[0]]
    return entry


def main() -> None:
    version, manifest_path, model_path, datasets = (
        sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), [Path(p) for p in sys.argv[4:]])
    client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
                   secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
    client.set_bucket_versioning(BUCKET, VersioningConfig(ENABLED))
    paths = ([] if str(model_path) == "-" else [model_path]) + datasets
    files = [describe(p) for p in paths]
    for path, entry in zip(paths, files):
        key = f"{PREFIX}/v{version}/{path.name}"
        client.fput_object(BUCKET, key, str(path), metadata={"sha256": entry["sha256"]})
        entry["object"] = f"s3://{BUCKET}/{key}"
    manifest = {"name": "company-match", "version": version, "files": files,
                "store": "MinIO in fontem-shared (svc/minio:9000), bucket versioning on"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
