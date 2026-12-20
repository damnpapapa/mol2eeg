r"""Binding thermodynamics: free energy, dissociation constant, occupancy.

This is the joint between the structural layer (a docking score or an
experimental affinity) and the biophysical layer (a change in gating).  It is
deliberately thin and deliberately explicit, because this is where the largest
and most under-acknowledged errors in structure-to-function pipelines live.

The chain
---------
.. math::

   \Delta G_{\mathrm{bind}}
   \;\xrightarrow{\;K_d = e^{\Delta G / RT}\;}\;
   K_d
   \;\xrightarrow{\;\text{Hill}\;}\;
   \theta([L])
   \;\xrightarrow{\;E_{\max}\;}\;
   \Delta(\text{gating parameter})

Occupancy follows the Hill equation

.. math:: \theta = \frac{[L]^{n}}{[L]^{n} + K_d^{n}}

which for :math:`n = 1` is simple Langmuir binding.  The effect on a gating
parameter is taken to be proportional to occupancy, i.e. a linear
occupancy-effect relationship with no spare receptors.  For channel block that
assumption is reasonable; for allosteric modulation it is a first
approximation (see ``docs/limitations.md``).

A warning about docking scores
------------------------------
An AutoDock Vina score is *not* a binding free energy, despite sharing its
units.  Correlation with experimental :math:`\log K_d` across diverse targets is
typically :math:`R^2 \approx 0.4\text{--}0.5`, and systematic offsets of several
kcal/mol are normal.  :func:`vina_score_to_dg` therefore applies an explicit
affine calibration whose coefficients must come from a target-specific
reference set -- see :mod:`mol2eeg.docking.calibrate`.  Calling it with the
identity calibration is supported but emits a warning, because treating a raw
score as :math:`\Delta G` is the single most common way this kind of pipeline
produces confident nonsense.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..constants import T_PHYSIOLOGICAL, rt

__all__ = [
    "IDENTITY_CALIBRATION",
    "Calibration",
    "dg_to_kd",
    "ic50_to_kd",
    "inhibition",
    "kd_to_dg",
    "mm",
    "nm",
    "occupancy",
    "um",
    "vina_score_to_dg",
]


# --------------------------------------------------------------------------
# Small unit helpers.  Affinities are quoted in uM/nM/mM in the literature but
# every function in this module works in molar, so the conversion is made
# impossible to forget rather than merely documented.
# --------------------------------------------------------------------------


def nm(x: ArrayLike) -> NDArray[np.float64]:
    """Nanomolar -> molar."""
    return np.asarray(x, dtype=np.float64) * 1e-9


def um(x: ArrayLike) -> NDArray[np.float64]:
    """Micromolar -> molar."""
    return np.asarray(x, dtype=np.float64) * 1e-6


def mm(x: ArrayLike) -> NDArray[np.float64]:
    """Millimolar -> molar."""
    return np.asarray(x, dtype=np.float64) * 1e-3


# --------------------------------------------------------------------------
# Free energy <-> dissociation constant
# --------------------------------------------------------------------------


def dg_to_kd(
    dg_kcal_per_mol: ArrayLike, temperature_k: float = T_PHYSIOLOGICAL
) -> NDArray[np.float64]:
    r"""Convert binding free energy to a dissociation constant.

    .. math:: K_d = \exp\!\left(\frac{\Delta G_{\mathrm{bind}}}{RT}\right)

    Parameters
    ----------
    dg_kcal_per_mol
        Binding free energy in kcal/mol.  Negative for favourable binding.
    temperature_k
        Absolute temperature, K.

    Returns
    -------
    numpy.ndarray
        Dissociation constant in **molar**.

    Examples
    --------
    >>> float(dg_to_kd(-8.0))  # doctest: +ELLIPSIS
    2.3...e-06
    """
    dg = np.asarray(dg_kcal_per_mol, dtype=np.float64)
    return np.exp(dg / rt(temperature_k))


def kd_to_dg(kd_molar: ArrayLike, temperature_k: float = T_PHYSIOLOGICAL) -> NDArray[np.float64]:
    r"""Convert a dissociation constant (molar) to :math:`\Delta G` in kcal/mol."""
    kd = np.asarray(kd_molar, dtype=np.float64)
    if np.any(kd <= 0.0):
        raise ValueError("K_d must be strictly positive")
    return rt(temperature_k) * np.log(kd)


def ic50_to_kd(
    ic50_molar: ArrayLike,
    *,
    substrate_conc: float = 0.0,
    km: float = 1.0,
) -> NDArray[np.float64]:
    r"""Cheng-Prusoff correction from an IC\ :sub:`50` to a :math:`K_i`.

    .. math:: K_i = \frac{\mathrm{IC}_{50}}{1 + [S]/K_m}

    For ion-channel block measured in the absence of a competing ligand
    (the usual case here) the correction is the identity, and the default
    arguments make it so.  The function exists to keep that choice visible in
    the data files rather than buried.
    """
    ic50 = np.asarray(ic50_molar, dtype=np.float64)
    return ic50 / (1.0 + substrate_conc / km)


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------


def occupancy(
    concentration_molar: ArrayLike,
    kd_molar: ArrayLike,
    hill: float = 1.0,
) -> NDArray[np.float64]:
    r"""Fractional occupancy from the Hill equation.

    Parameters
    ----------
    concentration_molar
        Free ligand concentration, molar.  Must be >= 0.
    kd_molar
        Dissociation constant (or IC\ :sub:`50`), molar.
    hill
        Hill coefficient.  ``1.0`` gives Langmuir binding.

    Returns
    -------
    numpy.ndarray
        Occupancy in ``[0, 1]``.

    Notes
    -----
    The computation is done in log space so that nanomolar affinities and
    millimolar concentrations can coexist in one array without loss of
    precision, and so ``concentration = 0`` returns exactly ``0``.
    """
    c = np.asarray(concentration_molar, dtype=np.float64)
    kd = np.asarray(kd_molar, dtype=np.float64)
    if np.any(c < 0.0):
        raise ValueError("concentration must be non-negative")
    if np.any(kd <= 0.0):
        raise ValueError("K_d must be strictly positive")
    if hill <= 0.0:
        raise ValueError("Hill coefficient must be positive")

    out = np.zeros(np.broadcast(c, kd).shape, dtype=np.float64)
    positive = np.broadcast_to(c, out.shape) > 0.0
    if not np.any(positive):
        return out
    # theta = 1 / (1 + (Kd/C)^n), evaluated via exp/log to stay in range.
    ratio_log = np.log(np.broadcast_to(kd, out.shape)[positive]) - np.log(
        np.broadcast_to(c, out.shape)[positive]
    )
    out[positive] = 1.0 / (1.0 + np.exp(np.clip(hill * ratio_log, -700.0, 700.0)))
    return out


def inhibition(
    concentration_molar: ArrayLike,
    ic50_molar: ArrayLike,
    hill: float = 1.0,
    e_max: float = 1.0,
) -> NDArray[np.float64]:
    r"""Fractional inhibition, i.e. ``e_max`` times occupancy.

    ``e_max < 1`` encodes a *partial* blocker -- one that cannot abolish the
    current even at saturating concentration.  Ethosuximide is modelled this
    way, because at therapeutic concentrations it reduces rather than
    eliminates thalamic :math:`I_T`.
    """
    if not 0.0 <= e_max <= 1.0:
        raise ValueError("e_max must lie in [0, 1]")
    return e_max * occupancy(concentration_molar, ic50_molar, hill)


# --------------------------------------------------------------------------
# Docking-score calibration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    r"""Affine map from a docking score to a binding free energy.

    .. math:: \Delta G_{\mathrm{bind}} = \alpha \, s_{\mathrm{Vina}} + \beta

    Attributes
    ----------
    slope
        :math:`\alpha`, dimensionless.
    intercept
        :math:`\beta`, kcal/mol.
    r_squared
        Coefficient of determination of the fit that produced the coefficients.
        ``None`` for the identity calibration.
    n_points
        Number of reference complexes used.
    rmse
        Root-mean-square error of the fit, kcal/mol.  This is the honest error
        bar to put on any affinity the pipeline predicts.
    target
        Name of the target the calibration was fitted for.
    """

    slope: float = 1.0
    intercept: float = 0.0
    r_squared: float | None = None
    n_points: int = 0
    rmse: float | None = None
    target: str = "identity"

    def apply(self, score: ArrayLike) -> NDArray[np.float64]:
        """Map a Vina score (kcal/mol) to a calibrated ``Delta G`` (kcal/mol)."""
        return self.slope * np.asarray(score, dtype=np.float64) + self.intercept

    @property
    def is_identity(self) -> bool:
        """True when the calibration performs no correction at all."""
        return self.slope == 1.0 and self.intercept == 0.0 and self.r_squared is None


#: Calibration that passes scores through unchanged.  Using it is explicitly
#: discouraged; see :func:`vina_score_to_dg`.
IDENTITY_CALIBRATION = Calibration()


def vina_score_to_dg(
    score: ArrayLike,
    calibration: Calibration = IDENTITY_CALIBRATION,
) -> NDArray[np.float64]:
    r"""Convert an AutoDock Vina score to a calibrated binding free energy.

    Parameters
    ----------
    score
        Vina score in kcal/mol (negative = predicted favourable).
    calibration
        Target-specific affine calibration from
        :func:`mol2eeg.docking.calibrate.fit_calibration`.

    Warns
    -----
    UserWarning
        If *calibration* is the identity.  A raw Vina score interpreted as
        :math:`\Delta G` typically misestimates :math:`K_d` by one to two orders
        of magnitude, which propagates directly into a wrong dose-response
        curve.
    """
    if calibration.is_identity:
        warnings.warn(
            "Using an identity calibration: the raw Vina score is being treated "
            "as a binding free energy. Vina scores are empirical and typically "
            "misestimate log K_d by 1-2 orders of magnitude. Fit a "
            "target-specific calibration with "
            "mol2eeg.docking.calibrate.fit_calibration() before trusting any "
            "affinity derived this way.",
            UserWarning,
            stacklevel=2,
        )
    return calibration.apply(score)
