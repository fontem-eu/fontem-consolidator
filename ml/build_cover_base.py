"""BASE contracts exactly as the loader emits them, one slim JSON line per contract.

Run it from a fontem-api checkout, with that repository's environment: it
imports the loader (``src.etl.load_base_pt``), so the contract fields are the
``UpsertContract`` payload the sink writes unchanged as graph properties —
the training rows and the run-time read cannot drift apart.

    cd ../fontem-api && .venv/bin/python ../fontem-consolidator/ml/build_cover_base.py \\
        <contratos dir> base_payloads.jsonl.gz [first_year last_year]

The contratos dir holds ``contratosYYYY.zip`` (``python -m src.etl.fetch_base_pt``).
Winners and bidders keep a natural person's real name, which the matcher
reads (as ``private_name``) and never writes.
"""

import gzip
import json
import sys
from pathlib import Path

from src.etl import load_base_pt as loader  # pylint: disable=import-error

KEEP = ("contract_key", "source_id", "source_procedure_id", "title", "value_eur", "publication_date",
        "signed_date", "decision_date", "cpv", "nuts", "procedure_type", "procedure_type_raw",
        "contract_type", "tenders_received", "is_framework", "eu_funded", "base_price_eur",
        "effective_price_eur", "contract_status", "notice_reference", "execution_days")


def main() -> None:
    src, out = Path(sys.argv[1]), sys.argv[2]
    first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2012, 2026)
    n = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for year in range(first, last + 1):
            for rec in loader.records(src / f"contratos{year}.zip"):
                nif, name = loader.buyer(rec)
                found = loader.parties(rec, nif)
                payload = loader.contract_payload(rec, None, found)
                row = {k: payload.get(k) for k in KEEP}
                row.update(year=year, buyer_nif=nif, buyer=name, parties=[
                    {"role": role, "gmr_id": s.gmr_id, "name": s.name, "vat": s.vat,
                     "nif": s.registered_as, "person": s.natural_person}
                    for s, role in found])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            print(year, n, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
