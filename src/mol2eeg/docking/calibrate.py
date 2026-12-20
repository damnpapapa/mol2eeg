r"""Step 2b: calibrating docking scores against measured affinities.

This module exists because of one fact: **an AutoDock Vina score is not a
binding free energy.**  It has the same units, it is reported to two decimal
places, and across a diverse set of complexes it correlates with experimental
:math:`\log K_d` at roughly :math:`R^2 = 0.4\text{--}0.5` with systematic
offsets of several kcal/mol.  Feeding a raw score into
:math:`K_d = e^{\Delta G/RT}` therefore misplaces the dose-response curve by one
to two orders of magnitude -- and because the resulting spectrum still *looks*
reasonable, nothing downstream reveals the error.

So the pipeline requires an explicit affine calibration

.. math:: \Delta G_{\mathrm{bind}} = \alpha\, s_{\mathrm{Vina}} + \beta

fitted per target against compounds whose affinity has been measured, and it
reports the fit's RMSE as the honest error bar on anything predicted from it.
With the small reference sets available for these channels (a handful of
compounds each) the RMSE will be around 1 kcal/mol at best, i.e. a factor of
five in :math:`K_d`.  That is the real precision of this step and the docs say so.

Validation before calibration
-----------------------------
:func:`redocking_rmsd` provides the prior question -- can the protocol reproduce
a *known* pose?  The registry marks three redocking controls: cAMP in HCN1
5U6P, ivabradine in HCN4 8OFI, Z944 in Cav3.1 6KZP.  If the top pose is more
than about 2 A from the crystallographic one, the scores from that
receptor/site are not worth calibrating.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..constants import T_PHYSIOLOGICAL
from ..pharmacology.binding import Calibration, kd_to_dg

__all__ = [
    "ReferencePoint",
    "calibration_report",
    "fit_calibration",
    "load_affinities",
    "redocking_rmsd",
    "save_affinities",
]


@dataclass(frozen=True)
class ReferencePoint:
    r"""One compound with both a docking score and a measured affinity.

    Attributes
    ----------
    drug
        Registry key.
    target
        Registry key of the target docked against.
    vina_score
        Best Vina score, kcal/mol.
    measured_kd_m
        Measured :math:`K_d`, :math:`K_i` or IC\\ :sub:`50`, molar.
    source_pdb
        Structure docked against.
    """

    drug: str
    target: str
    vina_score: float
    measured_kd_m: float
    source_pdb: str = ""

    @property
    def measured_dg(self) -> float:
        """Measured affinity expressed as a free energy, kcal/mol."""
        return float(kd_to_dg(self.measured_kd_m, T_PHYSIOLOGICAL))


def fit_calibration(
    points: Sequence[ReferencePoint],
    *,
    target: str = "pooled",
    min_points: int = 3,
) -> Calibration:
    r"""Least-squares fit of :math:`\Delta G = \alpha s + \beta`.

    Parameters
    ----------
    points
        Reference complexes.  At least *min_points* are required; with fewer,
        the fit is not identifiable and a loud failure beats a plausible one.
    target
        Name recorded in the returned calibration.
    min_points
        Minimum number of reference complexes.

    Returns
    -------
    Calibration
        With ``r_squared`` and ``rmse`` populated.  ``rmse`` is the number to
        quote as the uncertainty of any affinity predicted through it.

    Raises
    ------
    ValueError
        If there are too few points, or if every score is identical (a
        degenerate design matrix).
    """
    if len(points) < min_points:
        raise ValueError(
            f"need at least {min_points} reference complexes to fit a calibration, "
            f"got {len(points)}. Dock the known binders for this target first "
            "(see docs/pipeline.md), or use a published calibration."
        )
    scores = np.array([p.vina_score for p in points], dtype=np.float64)
    dgs = np.array([p.measured_dg for p in points], dtype=np.float64)
    if np.ptp(scores) < 1e-9:
        raise ValueError("all Vina scores are identical; cannot fit a slope")

    design = np.column_stack([scores, np.ones_like(scores)])
    coef, *_ = np.linalg.lstsq(design, dgs, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])

    predicted = slope * scores + intercept
    residual = dgs - predicted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((dgs - dgs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = math.sqrt(ss_res / len(points))

    return Calibration(
        slope=slope,
        intercept=intercept,
        r_squared=r2,
        n_points=len(points),
        rmse=rmse,
        target=target,
    )


def calibration_report(calibration: Calibration) -> str:
    """Multi-line human-readable summary, including what the error bar means."""
    lines = [
        f"calibration for {calibration.target}:",
        f"  dG = {calibration.slope:.3f} * vina_score + {calibration.intercept:+.3f} kcal/mol",
        f"  fitted on {calibration.n_points} complexes",
    ]
    if calibration.r_squared is not None:
        lines.append(f"  R^2 = {calibration.r_squared:.3f}")
    if calibration.rmse is not None:
        fold = math.exp(calibration.rmse / (1.987204258640832e-3 * T_PHYSIOLOGICAL))
        lines.append(f"  RMSE = {calibration.rmse:.2f} kcal/mol (a factor of {fold:.1f} in K_d)")
    if calibration.n_points < 5:
        lines.append(
            "  WARNING: fewer than five reference points. Treat the slope as "
            "indicative only; prefer measured potencies where they exist."
        )
    return "\n".join(lines)


def redocking_rmsd(
    docked_coords: NDArray[np.float64],
    reference_coords: NDArray[np.float64],
    *,
    symmetry_groups: Sequence[Sequence[int]] | None = None,
) -> float:
    """Heavy-atom RMSD between a docked pose and a crystallographic one.

    Parameters
    ----------
    docked_coords, reference_coords
        Arrays of shape ``(n_atoms, 3)`` in the same frame and the same atom
        order.
    symmetry_groups
        Optional index groups that are chemically interchangeable (e.g. the two
        oxygens of a carboxylate).  Within each group the assignment minimising
        the RMSD is used -- without this, a chemically identical pose can score
        a spuriously large deviation.

    Returns
    -------
    float
        RMSD in angstrom.  Conventionally, below 2.0 A counts as reproducing
        the experimental pose.
    """
    a = np.asarray(docked_coords, dtype=np.float64)
    b = np.asarray(reference_coords, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(
            f"coordinate arrays must have matching shape (n, 3); got {a.shape} and {b.shape}"
        )

    sq = np.sum((a - b) ** 2, axis=1)
    if symmetry_groups:
        from itertools import permutations

        for group in symmetry_groups:
            idx = list(group)
            if len(idx) < 2:
                continue
            best = min(
                permutations(idx),
                key=lambda perm: float(np.sum((a[list(perm)] - b[idx]) ** 2)),
            )
            sq[idx] = np.sum((a[list(best)] - b[idx]) ** 2, axis=1)

    return float(np.sqrt(np.mean(sq)))


# --------------------------------------------------------------------------
# Persisting docking results
# --------------------------------------------------------------------------


def load_affinities(path: str | Path | None = None) -> Mapping[str, object]:
    """Load the docking-results cache.

    Parameters
    ----------
    path
        File to read.  Defaults to the ``affinities.json`` bundled with the
        package.
    """
    if path is None:
        with (
            resources.files("mol2eeg.data")
            .joinpath("affinities.json")
            .open("r", encoding="utf-8") as fh
        ):
            return json.load(fh)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_affinities(payload: Mapping[str, object], path: str | Path) -> Path:
    """Write a docking-results cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def reference_points_from_cache(
    cache: Mapping[str, object] | None = None,
    *,
    target: str | None = None,
) -> list[ReferencePoint]:
    """Collect reference complexes from the affinity cache.

    Only entries that carry **both** a docking score and a measured affinity are
    returned, because only those can constrain a calibration.
    """
    cache = cache if cache is not None else load_affinities()
    out: list[ReferencePoint] = []
    for entry in cache.get("docking", []):  # type: ignore[union-attr]
        if target is not None and entry.get("target") != target:
            continue
        score = entry.get("vina_score")
        kd = entry.get("measured_kd_M")
        if score is None or kd is None:
            continue
        out.append(
            ReferencePoint(
                drug=entry["drug"],
                target=entry["target"],
                vina_score=float(score),
                measured_kd_m=float(kd),
                source_pdb=entry.get("source_pdb", ""),
            )
        )
    return out
