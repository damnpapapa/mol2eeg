r"""Step 5b: the cortical column -- the Jansen-Rit neural mass model.

The thalamic model of :mod:`mol2eeg.models.thalamic` produces a *drive*; it does
not produce an EEG.  Scalp EEG is dominated by synchronous post-synaptic
potentials in cortical pyramidal cells, so the drive has to be passed through
a model of cortex.  Jansen & Rit's three-population column is the standard
minimal choice, and it is itself an alpha resonator -- which matters here,
because it means the model reproduces the experimental fact that cortex retains
some alpha even when the thalamic pacemaker is silenced.

The model
---------
Three populations -- pyramidal cells, excitatory interneurons, inhibitory
interneurons -- each converting an incoming firing rate into a post-synaptic
potential through a second-order linear filter

.. math:: h_e(t) = A a t e^{-at}, \qquad h_i(t) = B b t e^{-bt}

and converting potential back to rate through a sigmoid

.. math:: S(v) = \frac{2 e_0}{1 + \exp\!\left(r (v_0 - v)\right)}

As six first-order equations, with :math:`y_0, y_1, y_2` the three
post-synaptic potentials:

.. math::

   \dot{y}_0 &= y_3 \\
   \dot{y}_3 &= A a\, S(y_1 - y_2) - 2 a y_3 - a^2 y_0 \\
   \dot{y}_1 &= y_4 \\
   \dot{y}_4 &= A a \left[p(t) + C_2 S(C_1 y_0)\right] - 2 a y_4 - a^2 y_1 \\
   \dot{y}_2 &= y_5 \\
   \dot{y}_5 &= B b\, C_4 S(C_3 y_0) - 2 b y_5 - b^2 y_2

The simulated EEG is :math:`y_1 - y_2`, the net post-synaptic potential of the
pyramidal population.

The thalamic input
------------------
:math:`p(t)` is the extrinsic drive.  In the original paper it is band-limited
noise representing non-specific input; here it is

.. math:: p(t) = p_0 + \sigma\,\xi(t) + G\,\tilde{d}(t)

where :math:`\tilde{d}(t)` is the mean-subtracted, unit-variance thalamic drive
from :mod:`~mol2eeg.models.thalamic` and :math:`G` the thalamocortical gain in
pulses/s.  This additive-drive coupling is a **phenomenological bridge** between
the two levels, not a derivation; see ``docs/limitations.md``.

Units
-----
This module works in **seconds** (``a`` and ``b`` are s\ :sup:`-1`), unlike the
channel and thalamic modules which work in milliseconds.  ``dt_s`` is the
integration step in seconds.

References
----------
Jansen BH & Rit VG (1995) *Biol Cybern* 73:357-366.
Grimbert F & Faugeras O (2006) *Neural Comput* 18:3052-3068.
David O & Friston KJ (2003) *NeuroImage* 20:1743-1755.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from ..channels._gating import safe_exp

__all__ = [
    "DRIVE_REFERENCE_STD",
    "CorticalResult",
    "JansenRitParams",
    "sigmoid_rate",
    "simulate_cortex",
]


@dataclass(frozen=True)
class JansenRitParams:
    r"""Jansen-Rit parameters, in the units of the original paper.

    Attributes
    ----------
    a_amp, a_rate
        Excitatory PSP amplitude (mV) and rate constant (s^-1).
    b_amp, b_rate
        Inhibitory PSP amplitude (mV) and rate constant (s^-1).
    c
        Global connectivity constant; ``c1..c4`` are fixed fractions of it.
    e0
        Half of the maximum population firing rate, s^-1.
    v0
        Sigmoid midpoint, mV.
    r
        Sigmoid steepness, mV^-1.
    p_mean, p_sigma
        Mean (pulses/s) and standard deviation of the background input.
        ``p_sigma`` is defined as the **per-step** standard deviation at the
        reference step of 1 ms and is rescaled as
        :math:`\\sigma\\sqrt{\\Delta t_{\\mathrm{ref}}/\\Delta t}` at other step
        sizes, so the noise power is step-size invariant while the number keeps
        its intuitive meaning.  Jansen & Rit used a uniform draw over
        120-320 pulses/s, i.e. a per-step standard deviation near 58.
    thalamic_gain
        Gain ``G`` applied to the unit-variance thalamic drive, pulses/s.
        With the defaults the rhythmic drive is somewhat stronger than the
        background noise, so the thalamic rhythm dominates the alpha peak while
        a noise-driven cortical alpha survives when the thalamus is silenced.
    """

    #: Reference integration step at which ``p_sigma`` is defined, seconds.
    SIGMA_REFERENCE_DT_S: ClassVar[float] = 1e-3

    a_amp: float = 3.25
    a_rate: float = 100.0
    b_amp: float = 22.0
    b_rate: float = 50.0
    c: float = 135.0
    e0: float = 2.5
    v0: float = 6.0
    r: float = 0.56
    p_mean: float = 120.0
    p_sigma: float = 30.0
    thalamic_gain: float = 160.0

    @property
    def c1(self) -> float:
        """Pyramidal -> excitatory interneuron connectivity."""
        return self.c

    @property
    def c2(self) -> float:
        """Excitatory interneuron -> pyramidal connectivity."""
        return 0.8 * self.c

    @property
    def c3(self) -> float:
        """Pyramidal -> inhibitory interneuron connectivity."""
        return 0.25 * self.c

    @property
    def c4(self) -> float:
        """Inhibitory interneuron -> pyramidal connectivity."""
        return 0.25 * self.c

    def with_gain(self, gain: float) -> JansenRitParams:
        """Return a copy with a different thalamocortical gain."""
        return replace(self, thalamic_gain=float(gain))


def sigmoid_rate(v: NDArray[np.float64], p: JansenRitParams) -> NDArray[np.float64]:
    r"""Convert a population potential to a firing rate, in s\ :sup:`-1`."""
    return 2.0 * p.e0 / (1.0 + safe_exp(p.r * (p.v0 - v)))


@dataclass
class CorticalResult:
    """Output of :func:`simulate_cortex`.

    Attributes
    ----------
    t_s
        Time axis, seconds, shape ``(T,)``.
    eeg
        Simulated EEG (pyramidal net PSP), mV, shape ``(T, N)``.
    dt_s
        Integration/sampling step, seconds.
    params
        Parameters used.
    """

    t_s: NDArray[np.float64]
    eeg: NDArray[np.float64]
    dt_s: float
    params: JansenRitParams

    @property
    def sampling_rate_hz(self) -> float:
        """Sampling rate of ``eeg``, Hz."""
        return 1.0 / self.dt_s


#: Standard deviation of the thalamic drive in the drug-free condition, in the
#: natural units of :attr:`mol2eeg.models.thalamic.ThalamicResult.drive`
#: (fractional AMPA activation).  Dividing by this fixed reference -- rather
#: than by each column's own standard deviation -- is essential: a drug that
#: *reduces the amplitude* of the thalamic rhythm (any Ca_v3 blocker) must
#: arrive at cortex as a weaker drive, and per-column normalisation would
#: silently erase exactly that effect.  Measured from the calibrated default
#: parameters; see ``scripts/calibrate_thalamic.py``.
DRIVE_REFERENCE_STD: float = 0.117


def _centre_drive(drive: NDArray[np.float64], drive_scale: float) -> NDArray[np.float64]:
    """Mean-subtract each column and divide by the shared scalar *drive_scale*.

    The mean is removed per column because the tonic component of thalamic
    firing is represented separately by ``p_mean``; only the oscillatory part is
    passed through ``thalamic_gain``.  The *scale* is deliberately shared, so
    relative amplitude differences between conditions survive.

    A silent drive (zero variance, e.g. with :math:`I_T` fully blocked) stays
    zero rather than being amplified into noise -- the whole point of that
    condition is that there is nothing rhythmic to pass on.
    """
    d = np.asarray(drive, dtype=np.float64)
    if d.ndim == 1:
        d = d[:, None]
    if drive_scale <= 0.0:
        raise ValueError("drive_scale must be positive")
    return (d - d.mean(axis=0, keepdims=True)) / drive_scale


def simulate_cortex(
    drive: NDArray[np.float64] | None = None,
    *,
    params: JansenRitParams | None = None,
    duration_s: float | None = None,
    dt_s: float = 1e-3,
    drive_dt_s: float = 1e-3,
    discard_s: float = 1.0,
    n_columns: int = 1,
    drive_scale: float | None = None,
    seed: int | None = 0,
) -> CorticalResult:
    """Integrate the Jansen-Rit column, optionally driven by a thalamic signal.

    Parameters
    ----------
    drive
        Thalamic drive, shape ``(T,)`` or ``(T, N)``, sampled at ``drive_dt_s``.
        Each column is mean-subtracted and divided by the **shared** scalar
        ``drive_scale``, so relative amplitude differences between conditions
        are preserved (see :data:`DRIVE_REFERENCE_STD`).
        ``None`` runs the column on background noise only.
    params
        Jansen-Rit parameters.
    duration_s
        Simulated duration.  Defaults to the length of ``drive``; required when
        ``drive`` is ``None``.
    dt_s
        Integration step, s.  1 ms is stable for the default rate constants
        (``a_rate = 100`` s^-1).
    drive_dt_s
        Sampling step of ``drive``, s.  Must equal ``dt_s`` (no resampling is
        performed; resample beforehand if they differ).
    discard_s
        Initial transient discarded, s.
    n_columns
        Number of independent columns when ``drive`` is ``None``.
    drive_scale
        Divisor applied to the centred drive.  Defaults to
        :data:`DRIVE_REFERENCE_STD`, which makes a drug-free drive arrive with
        unit standard deviation and therefore makes ``thalamic_gain`` read
        directly in pulses/s.
    seed
        Seed for the background noise.

    Returns
    -------
    CorticalResult

    Raises
    ------
    ValueError
        If ``drive`` is ``None`` and ``duration_s`` is not given, or if the
        drive sampling step differs from ``dt_s``.
    """
    p = params or JansenRitParams()

    if drive is None:
        if duration_s is None:
            raise ValueError("duration_s is required when no drive is supplied")
        n_total = round(duration_s / dt_s)
        n = int(n_columns)
        drive_n = np.zeros((n_total, n), dtype=np.float64)
    else:
        if not np.isclose(drive_dt_s, dt_s):
            raise ValueError(f"drive_dt_s ({drive_dt_s}) must equal dt_s ({dt_s}); resample first")
        drive_n = _centre_drive(
            np.asarray(drive, dtype=np.float64),
            DRIVE_REFERENCE_STD if drive_scale is None else float(drive_scale),
        )
        n_total = drive_n.shape[0]
        n = drive_n.shape[1]
        if duration_s is not None:
            n_total = min(n_total, round(duration_s / dt_s))
            drive_n = drive_n[:n_total]

    n_discard = round(discard_s / dt_s)
    rng = np.random.default_rng(seed)

    a, b = p.a_rate, p.b_rate
    aa, bb = p.a_amp * a, p.b_amp * b
    a2, b2 = a * a, b * b
    c1, c2, c3, c4 = p.c1, p.c2, p.c3, p.c4

    y0 = np.zeros(n)
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    y3 = np.zeros(n)
    y4 = np.zeros(n)
    y5 = np.zeros(n)

    n_keep = max(0, n_total - n_discard)
    eeg = np.empty((n_keep, n), dtype=np.float64)

    # ``p_sigma`` is the per-step standard deviation at SIGMA_REFERENCE_DT_S;
    # rescaling by sqrt(dt_ref/dt) keeps the noise *power* independent of the
    # integration step while leaving the number itself interpretable.
    noise_scale = p.p_sigma * np.sqrt(p.SIGMA_REFERENCE_DT_S / dt_s)

    for i in range(n_total):
        # Drive index: the discarded transient reuses the start of the drive so
        # the column settles on the same rhythm it will be recorded on.
        d = drive_n[i % drive_n.shape[0]] if drive_n.shape[0] else 0.0

        p_t = p.p_mean + noise_scale * rng.standard_normal(n) + p.thalamic_gain * d

        s_pyr = sigmoid_rate(y1 - y2, p)
        s_exc = sigmoid_rate(c1 * y0, p)
        s_inh = sigmoid_rate(c3 * y0, p)

        dy3 = aa * s_pyr - 2.0 * a * y3 - a2 * y0
        dy4 = aa * (p_t + c2 * s_exc) - 2.0 * a * y4 - a2 * y1
        dy5 = bb * c4 * s_inh - 2.0 * b * y5 - b2 * y2

        y0 = y0 + dt_s * y3
        y1 = y1 + dt_s * y4
        y2 = y2 + dt_s * y5
        y3 = y3 + dt_s * dy3
        y4 = y4 + dt_s * dy4
        y5 = y5 + dt_s * dy5

        if i >= n_discard:
            eeg[i - n_discard] = y1 - y2

    t_s = np.arange(n_keep, dtype=np.float64) * dt_s
    return CorticalResult(t_s=t_s, eeg=eeg, dt_s=dt_s, params=p)
