"""Step 1: receptor structures -- PDB retrieval with a prediction fallback.

Offline: needs network access.  See :mod:`mol2eeg.structures.fetch`.
"""

from __future__ import annotations

from . import fetch
from .fetch import (
    StructureSource,
    check_site_compatibility,
    colabfold_command,
    fetch_pdb,
    fetch_uniprot_sequence,
    resolve_structure,
    verify_pdb_id,
)

__all__ = [
    "StructureSource",
    "check_site_compatibility",
    "colabfold_command",
    "fetch",
    "fetch_pdb",
    "fetch_uniprot_sequence",
    "resolve_structure",
    "verify_pdb_id",
]
