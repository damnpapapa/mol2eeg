"""Numerically safe primitives shared by the channel gating models.

Hodgkin-Huxley rate expressions contain removable singularities of the form
``x / (exp(x / y) - 1)`` and exponentials that overflow for extreme voltages.
Both are handled here once so the channel modules stay readable and so that
every model in the package is stable over the full voltage range a simulation
may transiently visit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Largest exponent argument passed to :func:`numpy.exp`.  ``exp(700)`` is close
#: to the float64 ceiling; clipping there keeps sigmoids saturated rather than
#: ``inf``/``nan`` without perturbing any physiological value.
_EXP_CLIP: float = 700.0


def safe_exp(x: ArrayLike) -> NDArray[np.float64]:
    """``exp(x)`` with the argument clipped to avoid overflow warnings."""
    return np.exp(np.clip(np.asarray(x, dtype=np.float64), -_EXP_CLIP, _EXP_CLIP))


def sigmoid(v: ArrayLike, v_half: ArrayLike, slope: ArrayLike) -> NDArray[np.float64]:
    r"""Boltzmann activation curve.

    .. math:: f(V) = \frac{1}{1 + \exp\!\left(\frac{V - V_{1/2}}{k}\right)}

    A *positive* ``slope`` gives a curve that **increases with
    hyperpolarization** (the HCN / inactivation convention); a *negative*
    ``slope`` gives the usual depolarization-activated curve.

    Parameters
    ----------
    v
        Membrane potential, mV.
    v_half
        Half-activation potential, mV.
    slope
        Slope factor, mV.
    """
    return 1.0 / (1.0 + safe_exp((np.asarray(v, dtype=np.float64) - v_half) / slope))


def vtrap(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    r"""Evaluate :math:`x / (\exp(x/y) - 1)` including the limit at ``x -> 0``.

    The analytic limit is :math:`y - x/2 + O(x^2)`; the series is used whenever
    ``|x/y|`` is small enough that catastrophic cancellation would otherwise
    dominate.  ``numpy.expm1`` is used elsewhere for the same reason.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = x / y
    small = np.abs(z) < 1e-6
    # ``np.where`` evaluates both branches, so the unsafe branch is computed on
    # a sanitised copy of ``z`` to keep the result free of spurious warnings.
    z_safe = np.where(small, 1.0, z)
    safe = x / np.expm1(np.clip(z_safe, -_EXP_CLIP, _EXP_CLIP))
    return np.where(small, y * (1.0 - z / 2.0), safe)


def exponential_euler(
    state: NDArray[np.float64],
    steady_state: NDArray[np.float64],
    tau: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    r"""Advance a first-order gating variable by one step, exactly.

    For :math:`\dot{x} = (x_\infty - x)/\tau` with ``x_inf`` and ``tau`` frozen
    over the step, the exact update is

    .. math:: x(t + \Delta t) = x_\infty + (x(t) - x_\infty)\,e^{-\Delta t/\tau}

    This is unconditionally stable and is what keeps the 40 kHz
    Hodgkin-Huxley integration in :mod:`mol2eeg.models.thalamic` well behaved
    despite the fast sodium gate.
    """
    decay = safe_exp(-dt / tau)
    return steady_state + (state - steady_state) * decay


__all__ = ["exponential_euler", "safe_exp", "sigmoid", "vtrap"]
