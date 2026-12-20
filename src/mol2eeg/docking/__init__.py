"""Step 2: molecular docking and the calibration of its scores.

Offline: needs AutoDock Vina and a ligand/receptor preparation tool.

Modules
-------
:mod:`~mol2eeg.docking.vina`
    Box derivation, configuration, execution, log parsing.
:mod:`~mol2eeg.docking.calibrate`
    Redocking validation and the affine score-to-free-energy calibration that
    the pharmacology layer requires.
:mod:`~mol2eeg.docking.ligands`
    Ligand preparation from SMILES.
"""

from __future__ import annotations

from . import calibrate, ligands, vina
from .calibrate import ReferencePoint, calibration_report, fit_calibration, redocking_rmsd
from .ligands import prepare_ligand, smiles_for
from .vina import DockingBox, DockingRun, VinaConfig, box_from_ligand, check_tooling, run_vina

__all__ = [
    "DockingBox",
    "DockingRun",
    "ReferencePoint",
    "VinaConfig",
    "box_from_ligand",
    "calibrate",
    "calibration_report",
    "check_tooling",
    "fit_calibration",
    "ligands",
    "prepare_ligand",
    "redocking_rmsd",
    "run_vina",
    "smiles_for",
    "vina",
]
