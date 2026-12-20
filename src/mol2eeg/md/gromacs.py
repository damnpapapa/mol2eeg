r"""Step 3: a short GROMACS run to check that a docked complex is stable.

A Vina pose is a static, rigid-receptor guess.  The cheapest useful test of
whether it means anything is a short molecular-dynamics run: if the ligand
drifts out of the site, or its RMSD never plateaus, the pose was an artefact of
the scoring function and the score should not be propagated into a dose-response
curve.

This module builds the command sequence and the ``.mdp`` files for that run.  It
does **not** attempt to be a general MD front end, and it does not run anything
unless asked, because a membrane-protein simulation is a GPU-day job and
belongs in a scheduler.

What a short run can and cannot tell you
----------------------------------------
Can: whether the pose survives at all; whether the ligand RMSD plateaus; whether
the key contacts seen in the docked pose persist.

Cannot: a binding free energy.  Getting that needs alchemical free-energy
perturbation or umbrella sampling with proper convergence analysis -- orders of
magnitude more sampling than the 10-50 ns envisaged here.  The package never
treats an MD run as an affinity measurement; it treats it as a filter.

Membrane caveat
---------------
HCN and Ca\\ :sub:`v`\\ 3 are polytopic membrane proteins.  A correct setup
needs a lipid bilayer (CHARMM-GUI's Membrane Builder is the practical route),
and the ligand needs parameters from CGenFF, GAFF2 or OpenFF -- the protein
force field does not cover it.  :func:`workflow_commands` emits the sequence for
an already-assembled system and says so in its docstring rather than pretending
to build the membrane.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

__all__ = [
    "MDP_TEMPLATES",
    "MDSettings",
    "run_workflow",
    "stability_verdict",
    "workflow_commands",
    "write_mdp_files",
]


@dataclass(frozen=True)
class MDSettings:
    """Settings for the stability-check protocol.

    Attributes
    ----------
    production_ns
        Length of the production run, nanoseconds.  20 ns is enough to see a
        pose fall apart; it is nowhere near enough to measure anything
        thermodynamic.
    temperature_k
        Reference temperature, K.
    pressure_bar
        Reference pressure, bar.
    timestep_fs
        Integration step, fs.  2 fs with h-bond constraints (LINCS).
    force_field
        Protein force field, for the record.
    water_model
        Water model, for the record.
    n_replicates
        Independent replicates with different velocity seeds.  One replicate
        cannot distinguish "the pose is stable" from "the pose happened not to
        move in this trajectory"; three is the practical minimum.
    """

    production_ns: float = 20.0
    temperature_k: float = 310.15
    pressure_bar: float = 1.0
    timestep_fs: float = 2.0
    force_field: str = "charmm36-jul2022"
    water_model: str = "tip3p"
    n_replicates: int = 3

    @property
    def production_steps(self) -> int:
        """Number of production steps."""
        return round(self.production_ns * 1e6 / self.timestep_fs)


#: Names of the bundled ``.mdp`` templates, in the order they are applied.
MDP_TEMPLATES: tuple[str, ...] = ("em.mdp", "nvt.mdp", "npt.mdp", "md.mdp")


def write_mdp_files(out_dir: str | Path, settings: MDSettings | None = None) -> list[Path]:
    """Copy the bundled ``.mdp`` templates into *out_dir*, substituting settings.

    Returns the written paths in application order.
    """
    settings = settings or MDSettings()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    substitutions = {
        "@NSTEPS@": str(settings.production_steps),
        "@DT_PS@": f"{settings.timestep_fs / 1000.0:.4f}",
        "@TEMP_K@": f"{settings.temperature_k:.2f}",
        "@PRESSURE_BAR@": f"{settings.pressure_bar:.2f}",
    }
    for name in MDP_TEMPLATES:
        text = resources.files("mol2eeg.md.mdp").joinpath(name).read_text(encoding="utf-8")
        for key, value in substitutions.items():
            text = text.replace(key, value)
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def workflow_commands(
    system_gro: str | Path,
    topology_top: str | Path,
    out_dir: str | Path,
    *,
    settings: MDSettings | None = None,
    replicate: int = 0,
    gmx: str = "gmx",
) -> list[list[str]]:
    """Return the GROMACS command sequence for one replicate.

    Assumes *system_gro* and *topology_top* describe an **already assembled**
    system: protein in a lipid bilayer, solvated, neutralised, with ligand
    parameters already in the topology.  Build that with CHARMM-GUI Membrane
    Builder; see ``docs/pipeline.md``.

    Parameters
    ----------
    system_gro, topology_top
        Assembled coordinates and topology.
    out_dir
        Working directory for this replicate.
    settings
        Protocol settings.
    replicate
        Replicate index; used as the velocity-generation seed offset.
    gmx
        GROMACS executable name.

    Returns
    -------
    list of list of str
        Commands in order: minimise, NVT, NPT, production.
    """
    settings = settings or MDSettings()
    out_dir = Path(out_dir)
    gro, top = str(system_gro), str(topology_top)
    seq: list[list[str]] = []
    previous = gro
    for stage in ("em", "nvt", "npt", "md"):
        tpr = str(out_dir / f"{stage}.tpr")
        grompp = [
            gmx,
            "grompp",
            "-f",
            str(out_dir / f"{stage}.mdp"),
            "-c",
            previous,
            "-p",
            top,
            "-o",
            tpr,
            "-maxwarn",
            "1",
        ]
        if stage in {"npt", "md"}:
            grompp += ["-t", str(out_dir / f"{'nvt' if stage == 'npt' else 'npt'}.cpt")]
        if stage != "em":
            grompp += ["-r", previous]
        seq.append(grompp)
        seq.append([gmx, "mdrun", "-deffnm", str(out_dir / stage), "-ntomp", "0", "-pin", "on"])
        previous = str(out_dir / f"{stage}.gro")
    seq.append(
        [
            gmx,
            "rms",
            "-s",
            str(out_dir / "md.tpr"),
            "-f",
            str(out_dir / "md.xtc"),
            "-o",
            str(out_dir / f"ligand_rmsd_rep{replicate}.xvg"),
            "-n",
            str(out_dir / "index.ndx"),
        ]
    )
    return seq


def run_workflow(
    system_gro: str | Path,
    topology_top: str | Path,
    out_dir: str | Path,
    *,
    settings: MDSettings | None = None,
    gmx: str = "gmx",
    dry_run: bool = True,
) -> list[list[str]]:
    """Write the ``.mdp`` files and optionally execute the workflow.

    ``dry_run=True`` -- the default -- writes everything and returns the
    commands without running them.  This is deliberate: a user should see the
    plan before committing GPU time, and the test suite can check the plan
    without a GROMACS installation.

    Raises
    ------
    FileNotFoundError
        If ``dry_run`` is false and GROMACS is not on ``PATH``.
    """
    settings = settings or MDSettings()
    out_dir = Path(out_dir)
    write_mdp_files(out_dir, settings)
    commands = workflow_commands(system_gro, topology_top, out_dir, settings=settings, gmx=gmx)
    if dry_run:
        return commands
    if shutil.which(gmx) is None:
        raise FileNotFoundError(
            f"{gmx!r} not found on PATH. Install GROMACS 2023 or newer "
            "(https://manual.gromacs.org/current/install-guide/), or run the "
            "commands returned by this function on a cluster."
        )
    for cmd in commands:
        subprocess.run(cmd, check=True)
    return commands


def stability_verdict(
    rmsd_nm: list[float],
    *,
    plateau_threshold_nm: float = 0.3,
    drift_threshold_nm: float = 0.5,
    tail_fraction: float = 0.5,
) -> tuple[bool, str]:
    """Judge whether a ligand RMSD trace indicates a stable pose.

    Parameters
    ----------
    rmsd_nm
        Ligand heavy-atom RMSD time series from ``gmx rms``, nm.
    plateau_threshold_nm
        Maximum standard deviation of the tail for the trace to count as
        plateaued.
    drift_threshold_nm
        Maximum mean tail RMSD for the pose to count as retained.
    tail_fraction
        Fraction of the trace treated as the equilibrated tail.

    Returns
    -------
    (bool, str)
        Verdict and a one-line explanation suitable for a provenance record.
    """
    import numpy as np

    x = np.asarray(rmsd_nm, dtype=np.float64)
    if x.size < 10:
        return False, "trace too short to judge"
    tail = x[int(len(x) * (1.0 - tail_fraction)) :]
    mean, sd = float(tail.mean()), float(tail.std())
    if mean > drift_threshold_nm:
        return False, f"ligand drifted: mean tail RMSD {mean:.2f} nm > {drift_threshold_nm} nm"
    if sd > plateau_threshold_nm:
        return False, f"RMSD has not plateaued: tail sd {sd:.2f} nm > {plateau_threshold_nm} nm"
    return True, f"stable: tail RMSD {mean:.2f} +/- {sd:.2f} nm"
