"""Step 1: obtaining a receptor structure -- PDB first, prediction as fallback.

This module only fetches and inspects; it does not prepare files for docking
(that is :mod:`mol2eeg.docking.vina`).  It needs network access and is therefore
part of the **offline** half of the pipeline; nothing downstream of
:mod:`mol2eeg.pharmacology` imports it.

Policy
------
1. Take the highest-resolution *verified* structure from
   ``data/targets.json`` for the requested target and site.
2. If the registry has none, fall back to the route named in the target's
   ``fallback`` block -- ColabFold prediction from the UniProt sequence, or a
   homology model on a named template.

Caveats that matter more than the download
------------------------------------------
A structure is not automatically the right structure.  Two traps are specific
to this project and are checked explicitly by :func:`check_site_compatibility`:

* **Pore state.** HCN1 structures 5U6O/5U6P have a *closed* pore.  Docking an
  open-pore blocker such as ivabradine into them cannot reproduce the
  experimental pose; HCN4 8OFI (open pore, ivabradine resolved) is the correct
  template.
* **Predicted monomers.** A ColabFold model of an HCN subunit has no pore at
  all -- the conduction pathway is formed by four subunits.  Prediction is only
  usable for the cytosolic cyclic-nucleotide-binding domain.

The fallback is a documented degradation, not a silent one: it is recorded in
:class:`StructureSource` and propagates into the docking provenance.
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..pharmacology.registry import StructureRecord, Target, get_target

__all__ = [
    "RCSB_DOWNLOAD_URL",
    "StructureSource",
    "check_site_compatibility",
    "colabfold_command",
    "fetch_pdb",
    "fetch_uniprot_sequence",
    "resolve_structure",
]

#: Template for RCSB structure downloads.
RCSB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb}.cif.gz"

#: Template for RCSB entry metadata (used by :func:`verify_pdb_id`).
RCSB_ENTRY_API = "https://data.rcsb.org/rest/v1/core/entry/{pdb}"

#: Template for UniProt FASTA downloads.
UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"


@dataclass(frozen=True)
class StructureSource:
    """Provenance of the structure a docking run used.

    Attributes
    ----------
    target
        Registry key of the target.
    kind
        ``"experimental"``, ``"predicted"`` or ``"homology"``.
    identifier
        PDB ID, or the UniProt accession for a predicted model.
    path
        Local file, once fetched or built.
    record
        The registry record, for experimental structures.
    warnings
        Everything the caller should know before trusting a docking score
        obtained against this structure.
    """

    target: str
    kind: str
    identifier: str
    path: Path | None = None
    record: StructureRecord | None = None
    warnings: tuple[str, ...] = ()

    @property
    def is_experimental(self) -> bool:
        """True for a real deposited structure."""
        return self.kind == "experimental"


def fetch_pdb(pdb_id: str, out_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Download a structure from RCSB as mmCIF and decompress it.

    Parameters
    ----------
    pdb_id
        Four-character PDB identifier, case-insensitive.
    out_dir
        Directory to write into; created if absent.
    overwrite
        Re-download even if the file is already there.

    Returns
    -------
    pathlib.Path
        Path to the decompressed ``.cif``.

    Raises
    ------
    RuntimeError
        On any network or HTTP failure, with the URL included so the user can
        retry by hand.  The structural half of the pipeline is expected to run
        on a workstation with network access; the rest of the package never
        calls this.
    """
    pdb = pdb_id.strip().upper()
    if len(pdb) != 4:
        raise ValueError(f"PDB identifiers are four characters, got {pdb_id!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{pdb}.cif"
    if target.exists() and not overwrite:
        return target

    url = RCSB_DOWNLOAD_URL.format(pdb=pdb)
    gz_path = out_dir / f"{pdb}.cif.gz"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, gz_path.open("wb") as fh:
            shutil.copyfileobj(response, fh)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"could not download {url}: {exc}") from exc

    with gzip.open(gz_path, "rb") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    gz_path.unlink(missing_ok=True)
    return target


def fetch_uniprot_sequence(accession: str) -> str:
    """Download a UniProt sequence as a bare amino-acid string."""
    url = UNIPROT_FASTA_URL.format(accession=accession.strip())
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            text = response.read().decode("ascii")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"could not download {url}: {exc}") from exc
    return "".join(line.strip() for line in text.splitlines() if not line.startswith(">"))


def verify_pdb_id(pdb_id: str) -> dict[str, object]:
    """Fetch entry metadata from RCSB, to confirm an identifier is real.

    The registry's ``verified`` flags were set by hand; this lets a user
    re-check them, which matters because PDB entries are occasionally
    superseded or obsoleted.
    """
    url = RCSB_ENTRY_API.format(pdb=pdb_id.strip().upper())
    import json

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"could not query {url}: {exc}") from exc


def check_site_compatibility(
    target: Target, record: StructureRecord | None, site: str
) -> tuple[str, ...]:
    """Return warnings about using *record* to dock at *site*.

    This encodes the two traps named in the module docstring plus the generic
    apo/holo caveat, so that a mistake which would otherwise silently produce a
    plausible-looking score becomes a visible message.
    """
    issues: list[str] = []
    if record is None:
        issues.append(
            f"no experimental structure registered for {target.key}; "
            "a predicted or homology model will be used"
        )
        return tuple(issues)

    state = (record.state or "").lower()
    if site == "pore":
        if "closed" in state:
            issues.append(
                f"{record.pdb} has a CLOSED pore ({record.state}). Open-pore "
                "blockers cannot dock to their experimental site in this "
                "structure. Prefer HCN4 8OFI (open pore, ivabradine bound) or "
                "run an induced-fit protocol."
            )
        if record.ligand is None:
            issues.append(
                f"{record.pdb} is apo; the pore cavity may be collapsed relative "
                "to the ligand-bound conformation."
            )
    if record.resolution_a is not None and record.resolution_a > 3.5:
        issues.append(
            f"{record.pdb} is {record.resolution_a} A; side-chain positions in "
            "the binding site are not reliably resolved at this resolution, "
            "which limits what a docking score can mean."
        )
    if record.note:
        issues.append(record.note)
    return tuple(issues)


def resolve_structure(
    target_name: str,
    *,
    site: str = "pore",
    out_dir: str | Path | None = None,
    download: bool = True,
    prefer_holo: bool = True,
) -> StructureSource:
    """Pick (and optionally download) the structure to dock against.

    Parameters
    ----------
    target_name
        Target registry key or display name.
    site
        Which binding site the docking run will target (``"pore"``,
        ``"cnbd"``, ``"central_cavity"``, ...).  Used for the compatibility
        warnings and recorded in the provenance.
    out_dir
        Where to put downloaded files.  Required when ``download`` is true.
    download
        Actually fetch the file.  ``False`` resolves the choice and the warnings
        without touching the network -- which is what the tests do.
    prefer_holo
        Prefer a ligand-bound structure.  Falls back to apo if there is none.

    Returns
    -------
    StructureSource
    """
    target = get_target(target_name)
    if not target.dockable:
        raise ValueError(
            f"{target.display_name} is a composite functional current, not a "
            f"dockable molecular entity. {target.note}"
        )

    record = target.best_structure(ligand_bound=True) if prefer_holo else None
    if record is None:
        record = target.best_structure()
    warnings_ = check_site_compatibility(target, record, site)

    if record is None:
        fb = target.fallback or {}
        accession = str(fb.get("sequence_source", "")).removeprefix("uniprot:")
        note = str(fb.get("note", ""))
        if note:
            warnings_ = (*warnings_, note)
        return StructureSource(
            target=target.key,
            kind="homology" if fb.get("method", "").startswith("homology") else "predicted",
            identifier=accession or (target.uniprot or target.key),
            path=None,
            record=None,
            warnings=warnings_,
        )

    path: Path | None = None
    if download:
        if out_dir is None:
            raise ValueError("out_dir is required when download=True")
        path = fetch_pdb(record.pdb, out_dir)

    return StructureSource(
        target=target.key,
        kind="experimental",
        identifier=record.pdb,
        path=path,
        record=record,
        warnings=warnings_,
    )


def colabfold_command(
    sequence_fasta: str | Path,
    out_dir: str | Path,
    *,
    num_models: int = 5,
    num_recycle: int = 3,
    use_templates: bool = True,
) -> list[str]:
    """Build the ``colabfold_batch`` command line for the fallback route.

    The command is *returned*, not run: structure prediction takes GPU-hours and
    belongs in a job script, not inside a library call.  Run it with
    :func:`run_colabfold` or copy it into your scheduler.
    """
    cmd = [
        "colabfold_batch",
        "--num-models",
        str(num_models),
        "--num-recycle",
        str(num_recycle),
    ]
    if use_templates:
        cmd.append("--templates")
    cmd += [str(sequence_fasta), str(out_dir)]
    return cmd


def run_colabfold(sequence_fasta: str | Path, out_dir: str | Path, **kwargs) -> Path:
    """Run ColabFold, if it is installed.

    Raises
    ------
    FileNotFoundError
        If ``colabfold_batch`` is not on ``PATH``, with installation guidance.
    """
    if shutil.which("colabfold_batch") is None:
        raise FileNotFoundError(
            "colabfold_batch not found on PATH. Install it with "
            "`pip install colabfold[alphafold]`, or use the hosted notebook at "
            "https://github.com/sokrypton/ColabFold and drop the resulting PDB "
            "into your structures directory."
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = colabfold_command(sequence_fasta, out_dir, **kwargs)
    subprocess.run(cmd, check=True)
    return out_dir
