"""Step 2: AutoDock Vina docking -- configuration, execution, parsing.

Like :mod:`mol2eeg.structures.fetch`, this is part of the **offline** half of
the pipeline.  It shells out to external binaries (``vina``, and Open Babel or
Meeko for file preparation); it never runs as part of a simulation.

What this module will and will not do
-------------------------------------
It will build a reproducible configuration, run the search, parse the scores,
and record enough provenance that someone else can repeat the run.  It will
**not** pretend the resulting number is a binding free energy.  Everything that
converts a score into an affinity goes through
:func:`mol2eeg.pharmacology.binding.vina_score_to_dg` with an explicit
calibration, and :mod:`mol2eeg.docking.calibrate` is where that calibration
comes from.

The box
-------
Getting the search box wrong is the most common way to produce a confident
wrong answer, so :func:`box_from_ligand` derives it from the coordinates of a
reference ligand in the holo structure -- the Z944 molecule of Cav3.1 6KZP, the
ivabradine of HCN4 8OFI, the cAMP of HCN1 5U6P.  Hard-coded box centres are
never carried between depositions, because origins and chain naming differ.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DockedPose",
    "DockingBox",
    "DockingRun",
    "VinaConfig",
    "box_from_ligand",
    "check_tooling",
    "extract_ligand_coords",
    "parse_vina_log",
    "run_vina",
    "write_config",
]


@dataclass(frozen=True)
class DockingBox:
    """An axis-aligned search box, in the receptor's own coordinate frame."""

    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float

    @property
    def volume_a3(self) -> float:
        """Box volume in cubic angstrom."""
        return self.size_x * self.size_y * self.size_z

    def as_config(self) -> dict[str, float]:
        """Vina configuration keys for this box."""
        return {
            "center_x": self.center_x,
            "center_y": self.center_y,
            "center_z": self.center_z,
            "size_x": self.size_x,
            "size_y": self.size_y,
            "size_z": self.size_z,
        }


@dataclass(frozen=True)
class VinaConfig:
    """Everything needed to reproduce one Vina run.

    Attributes
    ----------
    receptor
        Prepared receptor, ``.pdbqt``.
    ligand
        Prepared ligand, ``.pdbqt``.
    box
        Search box.
    exhaustiveness
        Vina's search effort.  The default of 8 is Vina's own; 32 or more is
        advisable for a flexible ligand such as ivabradine, whose
        twelve rotatable bonds make the search the limiting factor.
    num_modes
        Maximum number of binding modes to report.
    energy_range
        Report modes within this many kcal/mol of the best.
    seed
        Random seed.  Set it: Vina is stochastic and an unseeded run is not
        reproducible.
    cpu
        Worker threads.
    """

    receptor: Path
    ligand: Path
    box: DockingBox
    exhaustiveness: int = 32
    num_modes: int = 9
    energy_range: float = 3.0
    seed: int = 20260101
    cpu: int | None = None

    def to_lines(self) -> list[str]:
        """Render as Vina configuration-file lines."""
        lines = [
            f"receptor = {self.receptor}",
            f"ligand = {self.ligand}",
        ]
        for key, value in self.box.as_config().items():
            lines.append(f"{key} = {value:.3f}")
        lines += [
            f"exhaustiveness = {self.exhaustiveness}",
            f"num_modes = {self.num_modes}",
            f"energy_range = {self.energy_range}",
            f"seed = {self.seed}",
        ]
        if self.cpu is not None:
            lines.append(f"cpu = {self.cpu}")
        return lines


@dataclass(frozen=True)
class DockedPose:
    """One binding mode reported by Vina."""

    rank: int
    affinity_kcal_mol: float
    rmsd_lb: float
    rmsd_ub: float


@dataclass
class DockingRun:
    """Result of a docking run, with provenance.

    Attributes
    ----------
    config
        The configuration used.
    poses
        Binding modes, best first.
    log_path, output_path
        Where Vina's log and poses were written.
    vina_version
        Version string of the binary used.
    redocking_rmsd_a
        If this was a redocking control, the RMSD of the top pose from the
        crystallographic ligand.  Below ~2 A is the conventional success
        criterion; above it, scores from this receptor/site should not be
        trusted at all.
    """

    config: VinaConfig
    poses: list[DockedPose] = field(default_factory=list)
    log_path: Path | None = None
    output_path: Path | None = None
    vina_version: str = ""
    redocking_rmsd_a: float | None = None

    @property
    def best_score(self) -> float:
        """Vina score of the top pose, kcal/mol."""
        if not self.poses:
            raise ValueError("docking run produced no poses")
        return self.poses[0].affinity_kcal_mol

    @property
    def score_spread(self) -> float:
        """Difference between the best and worst reported mode, kcal/mol.

        A narrow spread across many modes usually means the search found a
        shallow, unconvincing site rather than a real pocket.
        """
        if len(self.poses) < 2:
            return 0.0
        return self.poses[-1].affinity_kcal_mol - self.poses[0].affinity_kcal_mol


def check_tooling() -> dict[str, str | None]:
    """Report which external binaries are available.

    Returns a mapping of tool name to resolved path (or ``None``).  Called by
    the CLI's ``doctor`` command so a user finds out what is missing before
    waiting on a job rather than after.
    """
    tools = ["vina", "obabel", "mk_prepare_ligand.py", "mk_prepare_receptor.py", "gmx"]
    return {t: shutil.which(t) for t in tools}


def extract_ligand_coords(
    structure_path: str | Path, residue_name: str
) -> list[tuple[float, float, float]]:
    """Read HETATM coordinates of a named chemical component.

    Handles both PDB and mmCIF ``atom_site`` records with a minimal parser, so
    no structural-biology dependency is required just to locate a box.

    Parameters
    ----------
    structure_path
        ``.pdb`` or ``.cif`` file.
    residue_name
        Chemical component identifier, e.g. ``"DZR"`` for Z944 in 6KZP.
    """
    path = Path(structure_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    name = residue_name.strip().upper()
    coords: list[tuple[float, float, float]] = []

    if path.suffix.lower() in {".cif", ".mmcif"}:
        header: list[str] = []
        in_loop = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("_atom_site."):
                header.append(stripped.split(".", 1)[1])
                in_loop = True
                continue
            if in_loop:
                if stripped.startswith(("#", "loop_", "_")) or not stripped:
                    if header and coords:
                        break
                    if stripped.startswith(("#", "loop_")):
                        in_loop = False
                        header = []
                    continue
                fields = stripped.split()
                if len(fields) < len(header):
                    continue
                row = dict(zip(header, fields, strict=False))
                if row.get("label_comp_id", "").upper() != name:
                    continue
                try:
                    coords.append(
                        (
                            float(row["Cartn_x"]),
                            float(row["Cartn_y"]),
                            float(row["Cartn_z"]),
                        )
                    )
                except (KeyError, ValueError):
                    continue
    else:
        for line in text.splitlines():
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[17:20].strip().upper() != name:
                continue
            try:
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue

    if not coords:
        raise ValueError(
            f"no atoms of component {residue_name!r} found in {path.name}. "
            "Check the chemical component identifier on the RCSB entry page "
            "(it is often not the common name of the drug)."
        )
    return coords


def box_from_ligand(
    structure_path: str | Path,
    residue_name: str,
    *,
    padding_a: float = 6.0,
    min_size_a: float = 18.0,
) -> DockingBox:
    """Derive a search box from a reference ligand's coordinates.

    Parameters
    ----------
    structure_path
        Holo structure containing the reference ligand.
    residue_name
        Chemical component identifier of that ligand.
    padding_a
        Margin added on every side of the ligand's bounding box, angstrom.
    min_size_a
        Minimum edge length, angstrom.  A box tightly wrapped around a small
        ligand biases the search towards the known pose and makes any
        redocking control meaningless.

    Returns
    -------
    DockingBox
    """
    coords = extract_ligand_coords(structure_path, residue_name)
    xs, ys, zs = zip(*coords, strict=True)
    centre = (
        (min(xs) + max(xs)) / 2.0,
        (min(ys) + max(ys)) / 2.0,
        (min(zs) + max(zs)) / 2.0,
    )
    sizes = tuple(max(float(max(v) - min(v)) + 2.0 * padding_a, min_size_a) for v in (xs, ys, zs))
    return DockingBox(*centre, *sizes)


def write_config(config: VinaConfig, path: str | Path) -> Path:
    """Write a Vina configuration file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(config.to_lines()) + "\n", encoding="utf-8")
    return path


_POSE_RE = re.compile(r"^\s*(\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$")


def parse_vina_log(log_text: str) -> list[DockedPose]:
    """Parse the mode table out of Vina's stdout/log.

    Tolerant of the formatting differences between Vina 1.1.2 and 1.2.x.
    """
    poses: list[DockedPose] = []
    for line in log_text.splitlines():
        match = _POSE_RE.match(line)
        if match:
            rank, aff, lb, ub = match.groups()
            poses.append(DockedPose(int(rank), float(aff), float(lb), float(ub)))
    return sorted(poses, key=lambda p: p.rank)


def run_vina(
    config: VinaConfig,
    out_dir: str | Path,
    *,
    binary: str = "vina",
    dry_run: bool = False,
) -> DockingRun:
    """Run AutoDock Vina.

    Parameters
    ----------
    config
        Run configuration.
    out_dir
        Directory for the config, log and pose files.
    binary
        Name or path of the Vina executable.
    dry_run
        Write the configuration and return an empty run without executing.
        Useful for preparing a batch to submit elsewhere, and for tests.

    Raises
    ------
    FileNotFoundError
        If the binary is not on ``PATH``, with installation guidance.
    subprocess.CalledProcessError
        If Vina exits non-zero.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config.receptor.stem}__{config.ligand.stem}"
    config_path = write_config(config, out_dir / f"{stem}.conf")
    log_path = out_dir / f"{stem}.log"
    pose_path = out_dir / f"{stem}_out.pdbqt"

    if dry_run:
        return DockingRun(config=config, log_path=log_path, output_path=pose_path)

    if shutil.which(binary) is None:
        raise FileNotFoundError(
            f"{binary!r} not found on PATH. Install AutoDock Vina 1.2 from "
            "https://github.com/ccsb-scripps/AutoDock-Vina/releases, or with "
            "`conda install -c conda-forge vina`."
        )

    version = subprocess.run(
        [binary, "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()

    completed = subprocess.run(
        [binary, "--config", str(config_path), "--out", str(pose_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    log_path.write_text(completed.stdout, encoding="utf-8")
    return DockingRun(
        config=config,
        poses=parse_vina_log(completed.stdout),
        log_path=log_path,
        output_path=pose_path,
        vina_version=version,
    )
