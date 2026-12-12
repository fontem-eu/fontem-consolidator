"""Publish a model release (company-match, contract-cover, ...): datasets and weights to MinIO, manifest to git.

The bytes live in MinIO (bucket ml-datasets, versioning on, private); git
holds the manifest that names them by sha256, so a model in the repo points
at exactly the data that trained it and anyone with bucket access can check.

usage: MINIO_ENDPOINT=127.0.0.1:19000 MINIO_ACCESS_KEY=... MINIO_SECRET_KEY=... \\
       python -m ml.publish [--name NAME] VERSION MANIFEST.json MODEL.json|- DATASET.jsonl.gz [...]
MODEL "-" publishes datasets only (experiment data with no model release).
NAME is the model family and the bucket prefix (default company-match).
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
DEFAULT_NAME = "company-match"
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
    "base-pt-pooled": "BASE 2024+2025, SAME_AS clusters simulated by NIF: groups of a company's "
                      "spellings pooled (contracts, spellings); lookalikes found under every "
                      "spelling a group holds; labels = same NIF",
    "graph-pooled": "fontem-shared Neo4j: graph-v1's VAT/LEI pairs re-read as SAME_AS clusters "
                    "(ml/cluster.py), plus asserted clusters split in two (training only)",
    "hand-labels": "fontem-prod Neo4j (read-only), 21 EU countries, ~100 pairs per country per "
                   "round: an anchor (TED supplier with contracts, or GLEIF record) and its "
                   "full-text lookalikes, each side read as its SAME_AS cluster with the wide "
                   "context (ml/context.py); labelled by hand from a dossier "
                   "(ml/build_label_set.py, ml/labelling_brief.md); hidden identifier controls; "
                   "merged by ml/merge_labels.py",
    "graph-auto": "fontem-prod Neo4j (read-only): lookalike pairs of the label-set anchors "
                  "whose identifiers conflict (real VATs > 2 edits apart, two LEIs); "
                  "labels = different; "
                  "train only (the rule vetoes such pairs before it scores)",
    "same-name": "fontem-prod Neo4j (read-only, gmr_id prefix pages) + BASE 2020-2026: names "
                 "that fold to one string; labels = VAT (check digits, > 2 edits apart) / LEI / "
                 "register number / NIF, plus synthetic split positives; population features "
                 "from the serving read",
    "cover-base": "BASE (IMPIC, dados.gov.pt) contratos 2012-2026 through fontem-api's loader "
                  "(ml/build_cover_base.py): the UpsertContract fields + parties; natural "
                  "persons' names included (internal; never shown in the UI)",
    "cover-ted": "fontem-prod Neo4j (read-only): every current TED contract of a Portuguese "
                 "buyer, as the cover matcher reads it (ml/dump_cover_ted.py)",
    "cover-pairs": "every candidate (TED procedure, BASE procedure) pair with its 49 features "
                   "(ml/build_cover_pairs.py over cover-base + cover-ted)",
    "cover-labels": "hand-labelled cases (ml/cover_labelling_brief.md): one TED procedure, up "
                    "to five BASE candidates, the labeller's verdict; rounds 1-2, hidden "
                    "controls marked",
    "cover-decp-fr": "France's DECP (decp-processing's consolidated Parquet on data.gouv.fr, "
                     "2026-12-11) through fontem-api's loader (ml/build_cover_decp.py): the "
                     "UpsertContract fields + parties",
    "cover-ted-fr": "fontem-prod Neo4j (read-only): every current TED contract of a French buyer "
                    "published since 2018-06, as the cover matcher reads it "
                    "(ml/dump_cover_ted.py)",
    "cover-ted-buyers-fr": "TED authority -> SIREN where the contracts published in both settle "
                           "it (fontem-api decp_fr_buyers)",
    "cover-pairs-fr": "every candidate (TED procedure, DECP procedure) pair with its 60 features "
                      "(ml/build_cover_pairs.py --register decp-fr over cover-decp-fr + "
                      "cover-ted-fr)",
    "cover-labels-fr": "hand-labelled cases (ml/cover_labelling_brief_fr.md): one TED procedure, "
                       "up to seven DECP candidates, the labeller's verdict; rounds 1-2, hidden "
                       "controls marked, three verdicts adjudicated",
    "cover-audit-fr": "200 random assertions of the final model, judged blind",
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
    args = sys.argv[1:]
    name = DEFAULT_NAME
    if args[0] == "--name":
        name, args = args[1], args[2:]
    version, manifest_path, model_path, datasets = (
        args[0], Path(args[1]), Path(args[2]), [Path(p) for p in args[3:]])
    client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
                   secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
    client.set_bucket_versioning(BUCKET, VersioningConfig(ENABLED))
    paths = ([] if str(model_path) == "-" else [model_path]) + datasets
    files = [describe(p) for p in paths]
    for path, entry in zip(paths, files):
        key = f"{name}/v{version}/{path.name}"
        client.fput_object(BUCKET, key, str(path), metadata={"sha256": entry["sha256"]})
        entry["object"] = f"s3://{BUCKET}/{key}"
    manifest = {"name": name, "version": version, "files": files,
                "store": "MinIO in fontem-shared (svc/minio:9000), bucket versioning on"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
