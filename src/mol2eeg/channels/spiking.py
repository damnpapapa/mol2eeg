r"""Fast spike-generating currents: :math:`I_{Na}`, :math:`I_K`, :math:`I_{leak}`.

These are the Traub & Miles (1991) Hodgkin-Huxley rates as adapted by
Destexhe *et al.* (1996) for thalamic cells, with the spike threshold set by a
single shift parameter ``v_t``.  They are not a pharmacological target in this
package -- they exist so that the thalamic model produces real action
potentials, and therefore a real firing rate to hand to the cortical mass
model, rather than a smooth surrogate.

.. math::

   I_{Na} &= \bar{g}_{Na}\, m^3 h\, (V - E_{Na}) \\
   I_K    &= \bar{g}_K\, n^4\, (V - E_K) \\
   I_L    &= \bar{g}_L\, (V - E_L)

References
----------
Traub RD & Miles R (1991) *Neuronal Networks of the Hippocampus*. CUP.
Destexhe A, Bal T, McCormick DA & Sejnowski TJ (1996) *J Neurophysiol* 76:2049-2070.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._gating import safe_exp, vtrap

__all__ = ["SpikingParams", "current_k", "current_leak", "current_na", "k_rates", "na_rates"]


@dataclass(frozen=True)
class SpikingParams:
    """Maximal conductances (mS/cm^2) and reversal potentials (mV)."""

    g_na: float = 90.0
    e_na: float = 50.0
    g_k: float = 10.0
    e_k: float = -100.0
    g_leak: float = 0.05
    e_leak: float = -70.0
    #: Threshold-shift parameter of the Traub-Miles rates, mV.
    v_t: float = -55.0


def na_rates(
    v: ArrayLike, p: SpikingParams
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(alpha_m, beta_m, alpha_h, beta_h)`` in ms^-1."""
    v = np.asarray(v, dtype=np.float64)
    u = v - p.v_t
    alpha_m = 0.32 * vtrap(-(u - 13.0), 4.0)
    beta_m = 0.28 * vtrap(u - 40.0, 5.0)
    alpha_h = 0.128 * safe_exp(-(u - 17.0) / 18.0)
    beta_h = 4.0 / (1.0 + safe_exp(-(u - 40.0) / 5.0))
    return alpha_m, beta_m, alpha_h, beta_h


def k_rates(v: ArrayLike, p: SpikingParams) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(alpha_n, beta_n)`` in ms^-1."""
    v = np.asarray(v, dtype=np.float64)
    u = v - p.v_t
    alpha_n = 0.032 * vtrap(-(u - 15.0), 5.0)
    beta_n = 0.5 * safe_exp(-(u - 10.0) / 40.0)
    return alpha_n, beta_n


def current_na(v: ArrayLike, m: ArrayLike, h: ArrayLike, p: SpikingParams) -> NDArray[np.float64]:
    """Sodium current, uA/cm^2."""
    v = np.asarray(v, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    return p.g_na * m**3 * np.asarray(h, dtype=np.float64) * (v - p.e_na)


def current_k(v: ArrayLike, n: ArrayLike, p: SpikingParams) -> NDArray[np.float64]:
    """Delayed-rectifier potassium current, uA/cm^2."""
    v = np.asarray(v, dtype=np.float64)
    return p.g_k * np.asarray(n, dtype=np.float64) ** 4 * (v - p.e_k)


def current_leak(v: ArrayLike, p: SpikingParams) -> NDArray[np.float64]:
    """Leak current, uA/cm^2."""
    return p.g_leak * (np.asarray(v, dtype=np.float64) - p.e_leak)
