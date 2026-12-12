"""DECP (France) contracts exactly as the loader emits them, one slim JSON line
per contract: build_cover_base's counterpart, same row shape.

Run it from a fontem-api checkout, with that repository's environment: it
imports the loader (``src.etl.load_decp_fr``), so the contract fields are the
``UpsertContract`` payload the sink writes unchanged as graph properties.

    cd ../fontem-api && .venv/bin/python ../fontem-consolidator/ml/build_cover_decp.py \\
        decp.parquet decp_payloads.jsonl.gz

``buyer_nif`` holds the buyer's SIREN, a party's ``vat`` "FR" + its SIREN (or
its foreign VAT), as cover.procedures.supplier_number writes them.
"""

import datetime as dt
import gzip
import json
import sys
from pathlib import Path

# pylint: disable=import-error
from src.etl import decp_fr_contracts, decp_fr_identity, decp_fr_records
from src.etl import load_decp_fr as loader

KEEP = ("contract_key", "source_id", "source_procedure_id", "title", "lot_title", "value_eur",
        "value_low_confidence", "publication_date", "signed_date", "cpv", "nuts",
        "procedure_type", "procedure_type_raw", "contract_type", "tenders_received",
        "is_framework", "framework_id", "execution_days")


def rows(siren: str, versions: list, names: dict[str, str], today: dt.date):
    """One buyer's contracts, as graph properties with their parties."""
    contracts = [decp_fr_contracts.assemble(g) for g in
                 decp_fr_identity.merge(decp_fr_identity.chains(versions))]
    decp_fr_contracts.procedures(contracts)
    for contract in contracts:
        payload = loader.contract_payload(contract, contract.key, "-", today)
        yield {**{k: payload.get(k) for k in KEEP}, "buyer_nif": siren,
               "buyer": contract.row.get("acheteur_nom"), "parties": [
                   {"role": "winner", "gmr_id": loader.company_id(h),
                    "name": names.get(h.siren or "") or loader.company_name(h),
                    "vat": f"FR{h.siren}" if h.siren else h.vat} for h in contract.holders]}


def main() -> None:
    """The whole file, one buyer at a time."""
    src, out = Path(sys.argv[1]), sys.argv[2]
    names = {s.siren: s.name for s in decp_fr_records.suppliers(src) if s.name}
    n = 0
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=5) as fh:
        for siren, versions in decp_fr_records.buyers(src):
            for row in rows(siren, versions, names, dt.date.today()):
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print(n, file=sys.stderr)


if __name__ == "__main__":
    main()
