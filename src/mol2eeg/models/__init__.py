"""Neural models bridging channel kinetics to a scalp-level signal.

Modules
-------
:mod:`~mol2eeg.models.thalamic`
    Conductance-based TC/nRt pacemaker pair -- where I_h and I_T act.
:mod:`~mol2eeg.models.jansen_rit`
    Jansen-Rit cortical column -- where the EEG signal is generated.
:mod:`~mol2eeg.models.lut`
    Precomputed thalamic response surface and its trilinear interpolator.
"""

from __future__ import annotations

from . import jansen_rit, thalamic
from .jansen_rit import CorticalResult, JansenRitParams, simulate_cortex
from .thalamic import (
    SynapseParams,
    ThalamicParams,
    ThalamicResult,
    default_params,
    ensemble_params,
    simulate_thalamic,
)

__all__ = [
    "CorticalResult",
    "JansenRitParams",
    "SynapseParams",
    "ThalamicParams",
    "ThalamicResult",
    "default_params",
    "ensemble_params",
    "jansen_rit",
    "simulate_cortex",
    "simulate_thalamic",
    "thalamic",
]
