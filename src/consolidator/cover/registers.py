"""The national registers whose contracts the cover matcher compares with TED.

``base-pt``  Portugal's BASE: a buyer is a NIF, a procedure is the one the
             register names (``idprocedimento``), and one procedure is one
             TED procedure.
``decp-fr``  France's DECP: a buyer is a SIREN, and the register names no
             procedure. Its loader groups the lots notified together under
             one title, so the lots of one TED procedure may come as several
             groups (``splits``), and more than one may be right.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.consolidator.cover.features import FEATURES, FEATURES_V2
from src.consolidator.cover.procedures import nif, siren

_MODELS = Path(__file__).resolve().parent.parent / "ml" / "models"


@dataclass(frozen=True)
class Register:
    """One register: how its buyers are numbered, and the model for it."""
    source: str                                  # Contract.source
    country: str                                 # ISO 3166 alpha-3
    number: Callable[[object], str | None]       # a buyer's number, or None
    model: Path
    method: str                                  # what the edges say decided them
    features: tuple[str, ...]                    # what the model reads, in order
    splits: bool = False                         # several procedures may be one TED's lots


BASE_PT = Register("base-pt", "PRT", nif, _MODELS / "contract_cover_v1.json", "contract_cover_v1",
                   FEATURES)
DECP_FR = Register("decp-fr", "FRA", siren, _MODELS / "contract_cover_fr_v1.json",
                   "contract_cover_fr_v1", FEATURES_V2, splits=True)
REGISTERS = {r.source: r for r in (BASE_PT, DECP_FR)}


def of_contract(contract_key: str) -> Register:
    """The register a contract key belongs to ("decp-fr:..."), BASE when the
    key names none."""
    return REGISTERS.get(str(contract_key).split(":", 1)[0], BASE_PT)
