"""Preparing ligands for docking, from the SMILES in the drug registry.

Two routes, tried in order:

1. **Meeko** (``mk_prepare_ligand.py``) -- the preparation tool the AutoDock
   developers recommend for Vina 1.2.  Needs RDKit.
2. **Open Babel** (``obabel``) -- the fallback.  Adequate, but its 3D embedding
   and protonation are cruder; for a flexible ligand such as ivabradine the
   starting conformer matters.

Protonation
-----------
Protonation state is chosen at pH 7.4 by whichever tool is used, and that is a
real source of error rather than a detail.  Ivabradine's tertiary amine is
protonated at physiological pH, and its charge is central to how it blocks the
pore: the HCN4 structure work attributes the block partly to electrostatic
repulsion of the permeating ion. A neutral ivabradine docked into the pore is a
different molecule from the one that acts on the channel.  Check the output.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..pharmacology.registry import get_drug

__all__ = ["available_preparers", "prepare_ligand", "smiles_for"]


def smiles_for(drug: str) -> str:
    """Return the canonical SMILES of a registered drug.

    Raises
    ------
    ValueError
        If the compound is flagged ``dockable: false`` (an ion, for instance) or
        has no SMILES recorded.
    """
    d = get_drug(drug)
    if not d.dockable:
        raise ValueError(
            f"{d.display_name} is not a dockable small molecule "
            f"({d.notes or 'flagged dockable: false in drugs.json'})"
        )
    smi = d.canonical_smiles or d.smiles
    if not smi:
        raise ValueError(f"no SMILES recorded for {d.display_name}")
    return smi


def available_preparers() -> dict[str, str | None]:
    """Which ligand-preparation tools are installed."""
    return {
        "meeko": shutil.which("mk_prepare_ligand.py"),
        "obabel": shutil.which("obabel"),
    }


def prepare_ligand(
    drug: str,
    out_dir: str | Path,
    *,
    ph: float = 7.4,
    n_conformers: int = 1,
    prefer: str = "meeko",
    dry_run: bool = False,
) -> Path:
    """Build a ``.pdbqt`` ligand file from a registered drug's SMILES.

    Parameters
    ----------
    drug
        Registry key.
    out_dir
        Output directory.
    ph
        pH used for protonation-state assignment.
    n_conformers
        Number of starting conformers to generate (Open Babel route).
    prefer
        ``"meeko"`` or ``"obabel"``.
    dry_run
        Write only the intermediate SMILES file and return the intended output
        path, without invoking an external tool.

    Returns
    -------
    pathlib.Path
        Path to the prepared ``.pdbqt``.

    Raises
    ------
    FileNotFoundError
        If neither preparation tool is installed.
    """
    key = get_drug(drug).key
    smi = smiles_for(drug)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smi_path = out_dir / f"{key}.smi"
    smi_path.write_text(f"{smi}\t{key}\n", encoding="utf-8")
    pdbqt_path = out_dir / f"{key}.pdbqt"

    if dry_run:
        return pdbqt_path

    tools = available_preparers()
    order = ["meeko", "obabel"] if prefer == "meeko" else ["obabel", "meeko"]
    for tool in order:
        if tools[tool] is None:
            continue
        if tool == "meeko":
            sdf_path = out_dir / f"{key}.sdf"
            if tools["obabel"] is None:
                raise FileNotFoundError(
                    "Meeko needs a 3D structure; install Open Babel to embed the "
                    "SMILES first, or supply an SDF yourself."
                )
            subprocess.run(
                [
                    "obabel",
                    str(smi_path),
                    "-O",
                    str(sdf_path),
                    "--gen3d",
                    "-p",
                    str(ph),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["mk_prepare_ligand.py", "-i", str(sdf_path), "-o", str(pdbqt_path)],
                check=True,
                capture_output=True,
            )
        else:
            cmd = [
                "obabel",
                str(smi_path),
                "-O",
                str(pdbqt_path),
                "--gen3d",
                "-p",
                str(ph),
                "--partialcharge",
                "gasteiger",
            ]
            if n_conformers > 1:
                cmd += ["--conformer", "--nconf", str(n_conformers), "--score", "energy"]
            subprocess.run(cmd, check=True, capture_output=True)
        return pdbqt_path

    raise FileNotFoundError(
        "no ligand preparation tool found. Install either Meeko "
        "(`pip install meeko`, needs RDKit) or Open Babel "
        "(`conda install -c conda-forge openbabel`)."
    )
