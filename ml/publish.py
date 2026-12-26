"""Publish a model release (company-match, contract-cover, ...): datasets and
weights to MinIO, manifest to git.

The bytes live in MinIO (bucket ml-datasets, versioning on, private); git
holds the manifest that names them by sha256, so a model in the repo points
at exactly the data that trained it and anyone with bucket access can check.

usage: MINIO_ENDPOINT=127.0.0.1:19000 MINIO_ACCESS_KEY=... MINIO_SECRET_KEY=... \\
       python -m ml.publish [--name NAME] VERSION MANIFEST.json MODEL.json|- DATASET.jsonl.gz [...]
MODEL "-" publishes datasets only (experiment data with no model release).
NAME is the model family and the bucket prefix (default company-match).
A directory (an encoder's weights, tokenizer and config) is published file by
file under its own name: DIR/model.safetensors, DIR/config.json, ...
"""

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

BUCKET = "ml-datasets"
DEFAULT_NAME = "company-match"
SOURCES = {
    "holder-pool": "fontem-prod stats store + Neo4j (read-only), 2026-12-25: every company holder "
                   "record of info-financière's owners' tables (fontem-api infofin.company_shareholder, "
                   "info-financiere-parser 0.4.0 party company) with its candidate pool "
                   "(the pool of src/consolidator/holders/graph.py, computed over the SQL records "
                   "before they were on the graph; `python -m src.consolidator.holders --dump` "
                   "gives it from the graph since)",
    "holder-cases": "labelling cases of rounds r1-r4 (ml/holder_dossiers.py): a record and the "
                    "six candidates shown, by letter",
    "lobbying-pool": "fontem-prod Neo4j (read-only), 2026-12-26: every EU Transparency Register "
                     "registrant still registered and not a self-employed individual, with its "
                     "candidate pool (`python -m src.consolidator.lobbying --dump`, before the "
                     "registrants' records were on the graph)",
    "lobbying-cases": "labelling cases of round r1 (ml/lobbying_dossiers.py): 1,200 registrants "
                      "drawn by stratum (a candidate of the exact name or not; strata.json in the "
                      "manifest's notes); a registrant and up to six candidates, by letter",
    "lobbying-labels": "hand labels of those cases (ml/lobbying_labelling_brief.md), "
                       "one line a case",
    "lobbying-audit-cases": "held-out audit: 300 registrants a first model asserted a link for, "
                            "never in r1, shown blind as in r1 (the asserted ids alongside); "
                            "not trained on",
    "lobbying-audit-labels": "hand labels of the audit cases, as r1's; the shipped lane asserts "
                             "360 links on them, none wrong",
    "holder-labels": "hand labels of those cases (ml/holder_labelling_brief.md), one line a case "
                     "and labeller (labels-NN, a second labeller labels-NNb)",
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
    "hand-labels-r3": "fontem-prod Neo4j (read-only), round 3 (2026-12-21): pairs drawn by the "
                      "v4 trees' score band in 29 countries (ml/build_label_set.py "
                      "--score-bands; `pool` = the band's pairs not drawn), read as hand-labels; "
                      "labelled by hand from a dossier, hidden identifier controls. 3,272 pairs "
                      "drawn, 960 with a verdict (488 same, 408 different, 64 unsure): DEU POL "
                      "NLD LVA EST CYP complete, ESP GRC CZE SVK partial; the rest unlabelled",
    "register-groups": "fontem-prod Neo4j (read-only): records of the 35 SAME_AS groups that "
                       "joined a company and its partnership (2026-12-21), paired and labelled "
                       "case by case from the registers (VIES, KRS, Handelsregister)",
    "name-variants": "fontem event log: names written beside one real VAT number (same) and "
                     "beside two real VATs more than 2 edits apart (different); consortia and "
                     "ambiguous names dropped, at most 600 of each per country "
                     "(ml/build_name_variants.py); training only",
    "vies-pt": "VIES answers (2026-12-21) for the Portuguese NIFs of the BASE pairs: valid or "
               "not, and the holder's name; ml/nif_holders.py keeps a BASE non-match only when "
               "the register shows two firms",
    "encoder-pairs-labels": "every row an encoder trains on (ml/export_pairs.py over base-pt-v4, "
                            "base-pt-pooled-v4 with vies-pt, hand-labels-v4, hand-labels-r3, "
                            "register-groups): pair text without identifiers (src/consolidator/ml/pair_text.py), "
                            "label, weight, fold by connected records",
    "encoder-pairs-all": "encoder-pairs-labels plus name-variants",
    "encoder-lines-labels": "fontem-prod Neo4j (read-only), 2026-12-22: 360 pairs ml_company_match finds "
                            "(the rule itself, 6,000 random anchors), drawn by the served encoder's "
                            "score band (ml/build_encoder_lines.py); profiles, both models' scores, the "
                            "band's pool size and a verdict by hand (same / different / unsure, with a "
                            "note). The served encoder's lines (model 1.1) come from these",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(paths: list[Path]) -> list[tuple[Path, str]]:
    """(path, name in the release): a file under its own name, a directory's
    files under DIR/FILE."""
    out = []
    for path in paths:
        if path.is_dir():
            out += [(f, f"{path.name}/{f.name}") for f in sorted(path.iterdir()) if f.is_file()]
        else:
            out.append((path, path.name))
    return out


def describe(path: Path, name: str | None = None) -> dict:
    entry = {"file": name or path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            entry["rows"] = sum(1 for _ in fh)
        entry["source"] = SOURCES[path.name.rsplit("-v", 1)[0]]
    return entry


def _bucket():
    """A client for the bucket, created with versioning on if it is missing."""
    # pylint: disable-next=import-outside-toplevel  # not installed where the tests run
    from minio import Minio, commonconfig, versioningconfig

    client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
                   secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
    client.set_bucket_versioning(BUCKET, versioningconfig.VersioningConfig(commonconfig.ENABLED))
    return client


def main() -> None:
    args = sys.argv[1:]
    name = DEFAULT_NAME
    if args[0] == "--name":
        name, args = args[1], args[2:]
    version, manifest_path, model_path, datasets = (
        args[0], Path(args[1]), Path(args[2]), [Path(p) for p in args[3:]])
    client = _bucket()
    paths = files_of(([] if str(model_path) == "-" else [model_path]) + datasets)
    files = [describe(path, file) for path, file in paths]
    for (path, _), entry in zip(paths, files):
        key = f"{name}/v{version}/{entry['file']}"
        client.fput_object(BUCKET, key, str(path), metadata={"sha256": entry["sha256"]})
        entry["object"] = f"s3://{BUCKET}/{key}"
    manifest = {"name": name, "version": version, "files": files,
                "store": "MinIO in fontem-shared (svc/minio:9000), bucket versioning on"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
