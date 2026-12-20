r"""Step 5a: the thalamic pacemaker -- a conductance-based TC/nRt pair.

This is the physical substrate the whole package is about.  A thalamocortical
relay cell (TC) and a reticular-nucleus cell (nRt) are reciprocally connected:
TC excites nRt through AMPA receptors, nRt inhibits TC through GABA\
:sub:`A`\ receptors.  That loop is the minimal circuit that produces
spindle-band (7-14 Hz) rhythmicity, and its period is set by exactly the two
currents this package perturbs pharmacologically:

* the GABA\ :sub:`A`\  IPSP hyperpolarises TC, which **de-inactivates**
  :math:`I_T` (Ca\ :sub:`v`\ 3.1).  Recovery from inactivation takes 80-100 ms
  at those potentials -- this is the dominant timer, and it is why the circuit
  lands in the alpha band rather than in delta;
* :math:`I_h` (HCN) provides the depolarising drive that brings TC back towards
  the :math:`I_T` activation range and so sets *how fast* and *how reliably*
  each cycle restarts.

Block :math:`I_T` and the rebound burst disappears: the loop stops oscillating
and the rhythmic drive to cortex collapses.  Block :math:`I_h`, or shift its
activation curve, and the cycle period changes.  Those are the two behaviours
the dose slider in the web demo is showing.

Implementation
--------------
Each cell is a single compartment with :math:`I_{Na}`, :math:`I_K`,
:math:`I_{leak}` plus its low-threshold calcium current, and TC additionally
carries :math:`I_h`.  Synapses use the first-order kinetic scheme of Destexhe
*et al.* (1994), with transmitter release a sigmoid of presynaptic voltage.

Everything is **vectorised over an ensemble of independent pairs**: pass arrays
for ``g_h_scale``, ``h_v_half_shift`` and ``g_t_scale`` and the integrator
advances the whole parameter grid in one pass of NumPy operations.  This is what
makes building the 270-point lookup table for the browser demo a
seconds-to-minutes job rather than an afternoon.

Integration uses exponential Euler for every gating variable and for the
membrane potential (in conductance form,
:math:`V_\infty = \sum g_i E_i / \sum g_i`, :math:`\tau_V = C/\sum g_i`).
That scheme is unconditionally stable for this system and remains accurate at
``dt = 0.025 ms`` despite the fast sodium gate.

References
----------
Destexhe A, Mainen ZF & Sejnowski TJ (1994) *J Comput Neurosci* 1:195-230.
Destexhe A, Bal T, McCormick DA & Sejnowski TJ (1996) *J Neurophysiol* 76:2049-2070.
Bal T, von Krosigk M & McCormick DA (1995) *J Physiol* 483:641-663.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..channels import cav3, hcn, spiking
from ..channels._gating import exponential_euler, safe_exp

__all__ = [
    "SynapseParams",
    "ThalamicParams",
    "ThalamicResult",
    "default_params",
    "simulate_thalamic",
]


@dataclass(frozen=True)
class SynapseParams:
    r"""First-order synaptic kinetics (Destexhe, Mainen & Sejnowski 1994).

    .. math::

       \\frac{ds}{dt} = \\alpha\\,[T](V_{pre})\\,(1 - s) - \\beta\\,s,
       \\qquad
       [T](V) = \\frac{T_{\\max}}{1 + \\exp\\!\\left(-\\frac{V - V_p}{K_p}\\right)}

    Attributes
    ----------
    g_max
        Maximal synaptic conductance, mS/cm^2.
    e_rev
        Reversal potential, mV.
    alpha
        Forward binding rate, mM^-1 ms^-1.
    beta
        Unbinding rate, ms^-1 (decay time constant is ``1/beta``).
    t_max
        Peak transmitter concentration in the cleft, mM.
    v_p, k_p
        Midpoint (mV) and slope (mV) of the release sigmoid.
    """

    g_max: float = 0.1
    e_rev: float = 0.0
    alpha: float = 1.1
    beta: float = 0.19
    t_max: float = 1.0
    v_p: float = 2.0
    k_p: float = 5.0

    def transmitter(self, v_pre: NDArray[np.float64]) -> NDArray[np.float64]:
        """Cleft transmitter concentration (mM) for presynaptic voltage *v_pre*."""
        return self.t_max / (1.0 + safe_exp(-(v_pre - self.v_p) / self.k_p))


#: TC -> nRt excitation.  tau_decay = 1/beta ~ 5.3 ms.
AMPA_DEFAULT = SynapseParams(g_max=0.15, e_rev=0.0, alpha=1.1, beta=0.19)

#: nRt -> TC inhibition.  tau_decay = 1/beta ~ 7.1 ms.  Together with I_T
#: recovery this sets the oscillation period.  The conductance was fixed by the
#: calibration in ``scripts/calibrate_thalamic.py``.
GABA_A_DEFAULT = SynapseParams(g_max=0.36, e_rev=-85.0, alpha=5.0, beta=0.14)


@dataclass(frozen=True)
class ThalamicParams:
    """Full parameter set of the TC/nRt pair.

    The ``*_scale`` / ``*_shift`` fields are the pharmacological handles and are
    the only ones that may be **arrays**: supplying arrays of length ``N``
    simulates ``N`` independent pairs at once.  All other fields are scalars
    shared by the ensemble.
    """

    # --- TC relay cell -----------------------------------------------------
    tc_spiking: spiking.SpikingParams = field(
        default_factory=lambda: spiking.SpikingParams(
            g_na=90.0, e_na=50.0, g_k=10.0, e_k=-100.0, g_leak=0.01, e_leak=-72.0, v_t=-55.0
        )
    )
    tc_cav3: cav3.Cav3Params = field(
        default_factory=lambda: cav3.params_for("Cav3.1_TC", g_max=1.6)
    )
    tc_hcn: hcn.HCNParams = field(default_factory=lambda: hcn.params_for("thalamic"))
    tc_capacitance: float = 1.0
    #: Tonic bias current into TC, uA/cm^2.  Negative = hyperpolarising.  This
    #: stands in for the neuromodulatory tone that sets whether a relay cell is
    #: in tonic-firing or burst mode; it may be an array (see
    #: :attr:`ensemble_size`).
    tc_i_app: ArrayLike = 0.05

    # --- nRt reticular cell ------------------------------------------------
    re_spiking: spiking.SpikingParams = field(
        default_factory=lambda: spiking.SpikingParams(
            g_na=100.0, e_na=50.0, g_k=10.0, e_k=-100.0, g_leak=0.05, e_leak=-77.0, v_t=-55.0
        )
    )
    re_cav3: cav3.Cav3Params = field(default_factory=lambda: cav3.params_for("Cav3.3_RE"))
    re_capacitance: float = 1.0
    re_i_app: float = 0.0

    # --- synapses ----------------------------------------------------------
    ampa: SynapseParams = AMPA_DEFAULT
    gaba_a: SynapseParams = GABA_A_DEFAULT

    # --- pharmacological handles (may be arrays) ---------------------------
    g_h_scale: ArrayLike = 1.0
    h_v_half_shift: ArrayLike = 0.0
    h_tau_scale: ArrayLike = 1.0
    g_t_scale: ArrayLike = 1.0
    t_v_half_h_shift: ArrayLike = 0.0

    # --- circuit handles (also broadcastable; used for calibration) --------
    #: Multiplier on the TC -> nRt AMPA conductance.
    g_ampa_scale: ArrayLike = 1.0
    #: Multiplier on the nRt -> TC GABA_A conductance.
    g_gaba_scale: ArrayLike = 1.0

    #: Standard deviation of the Ornstein-Uhlenbeck current injected into TC,
    #: uA/cm^2.  Small but non-zero: a perfectly noiseless relaxation
    #: oscillator phase-locks unrealistically tightly.
    noise_sigma: float = 0.02
    #: Correlation time of that noise, ms.
    noise_tau: float = 5.0

    #: Names of every field that may be supplied as an array.
    BROADCASTABLE: ClassVar[tuple[str, ...]] = (
        "g_h_scale",
        "h_v_half_shift",
        "h_tau_scale",
        "g_t_scale",
        "t_v_half_h_shift",
        "tc_i_app",
        "g_ampa_scale",
        "g_gaba_scale",
    )

    @property
    def ensemble_size(self) -> int:
        """Number of independent pairs implied by the broadcastable handles."""
        shapes = [np.shape(np.asarray(getattr(self, name))) for name in self.BROADCASTABLE]
        sizes = {s[0] for s in shapes if s}
        if len(sizes) > 1:
            raise ValueError(f"broadcastable handles have inconsistent lengths: {sorted(sizes)}")
        return sizes.pop() if sizes else 1

    def with_modulation(self, modulation) -> ThalamicParams:
        """Return a copy carrying the handles of a :class:`ChannelModulation`."""
        return replace(
            self,
            g_h_scale=modulation.g_h_scale,
            h_v_half_shift=modulation.h_v_half_shift,
            h_tau_scale=modulation.h_tau_scale,
            g_t_scale=modulation.g_t_scale,
            t_v_half_h_shift=modulation.t_v_half_h_shift,
        )


def default_params(**overrides) -> ThalamicParams:
    """Calibrated baseline parameters (drug-free, ~10 Hz).

    See ``scripts/calibrate_thalamic.py`` for how the synaptic conductances and
    the TC bias current were chosen, and ``docs/science.md`` for the resulting
    control spectrum.
    """
    return ThalamicParams(**overrides)


@dataclass
class ThalamicResult:
    """Output of :func:`simulate_thalamic`.

    Attributes
    ----------
    t_ms
        Time axis of the recorded samples, ms, shape ``(T,)``.
    drive
        Thalamocortical drive signal, shape ``(T, N)``: the TC presynaptic
        AMPA activation, i.e. the low-pass-filtered population output that the
        cortical model receives.  Dimensionless, in ``[0, 1]``.
    v_tc, v_re
        Membrane potentials, mV, shape ``(T, N)``.  ``None`` unless requested.
    dt_record_ms
        Sampling interval of the recorded arrays, ms.
    params
        The parameter set used.
    """

    t_ms: NDArray[np.float64]
    drive: NDArray[np.float64]
    dt_record_ms: float
    params: ThalamicParams
    v_tc: NDArray[np.float64] | None = None
    v_re: NDArray[np.float64] | None = None

    @property
    def sampling_rate_hz(self) -> float:
        """Sampling rate of the recorded arrays, Hz."""
        return 1000.0 / self.dt_record_ms

    @property
    def ensemble_size(self) -> int:
        """Number of independent pairs in the result."""
        return int(self.drive.shape[1])


def _broadcast(x: ArrayLike, n: int) -> NDArray[np.float64]:
    """Broadcast a scalar-or-array pharmacological handle to shape ``(n,)``."""
    arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f"cannot broadcast handle of size {arr.size} to {n}")
    return arr.astype(np.float64, copy=True)


def simulate_thalamic(
    params: ThalamicParams | None = None,
    *,
    duration_ms: float = 4000.0,
    dt_ms: float = 0.05,
    record_dt_ms: float = 1.0,
    discard_ms: float = 1500.0,
    record_voltages: bool = False,
    seed: int | None = 0,
    progress: bool = False,
) -> ThalamicResult:
    r"""Integrate the TC/nRt pair (or an ensemble of them).

    Parameters
    ----------
    params
        Parameter set; :func:`default_params` if omitted.
    duration_ms
        Total simulated time **after** ``discard_ms``, ms.
    dt_ms
        Integration step, ms.  0.05 ms (20 kHz) is the calibrated default;
        ``tests/test_models.py`` checks convergence against 0.025 ms.
    record_dt_ms
        Sampling interval of the returned arrays, ms.  Must be a multiple of
        ``dt_ms``.  1 ms (1 kHz) is plenty for a signal band-limited well below
        100 Hz and keeps memory linear in the ensemble size.
    discard_ms
        Initial transient discarded before recording starts, ms.  :math:`I_h`
        has a ~700 ms time constant at hyperpolarised potentials, so 1500 ms is
        about the shortest defensible value.
    record_voltages
        Also return ``v_tc`` and ``v_re``.  Off by default: for a 270-member
        ensemble the voltages are three times the memory of the drive alone.
    seed
        Seed for the Ornstein-Uhlenbeck noise.  ``None`` draws from entropy.

        Note that the noise is drawn once per step for the whole ensemble, so a
        given member's noise realisation depends on the ensemble size and on
        its index.  The *deterministic* dynamics of each member are fully
        independent -- which is what matters for the lookup table -- but
        re-simulating one condition on its own will not reproduce its trace
        bit-for-bit.  Set ``noise_sigma = 0`` when bitwise reproducibility
        across different batch shapes is required.
    progress
        Print a progress line every 10 % of the integration.

    Returns
    -------
    ThalamicResult

    Notes
    -----
    Cost is ``O(duration / dt)`` NumPy calls on arrays of length ``N``, so
    simulating 1 pair and simulating 300 pairs take almost the same wall time.
    Always batch.
    """
    p = params or default_params()
    n = p.ensemble_size

    stride = round(record_dt_ms / dt_ms)
    if stride < 1 or not np.isclose(stride * dt_ms, record_dt_ms):
        raise ValueError(
            f"record_dt_ms ({record_dt_ms}) must be a positive integer multiple of dt_ms ({dt_ms})"
        )

    n_discard = round(discard_ms / dt_ms)
    n_record_steps = round(duration_ms / dt_ms)
    n_samples = n_record_steps // stride

    # --- pharmacologically modulated channel parameters --------------------
    g_h_scale = _broadcast(p.g_h_scale, n)
    h_shift = _broadcast(p.h_v_half_shift, n)
    h_tau_scale = _broadcast(p.h_tau_scale, n)
    g_t_scale = _broadcast(p.g_t_scale, n)
    t_h_shift = _broadcast(p.t_v_half_h_shift, n)
    i_app_tc = _broadcast(p.tc_i_app, n)
    g_ampa_scale = _broadcast(p.g_ampa_scale, n)
    g_gaba_scale = _broadcast(p.g_gaba_scale, n)

    tc_hcn = p.tc_hcn
    tc_cav3 = p.tc_cav3
    re_cav3 = p.re_cav3

    g_h = tc_hcn.g_max * g_h_scale
    v_half_h = tc_hcn.v_half + h_shift
    tau_h_scale_eff = tc_hcn.tau_scale * h_tau_scale
    g_t_tc = tc_cav3.g_max * g_t_scale
    v_half_t_inact = tc_cav3.v_half_h + t_h_shift
    g_ampa_max = p.ampa.g_max * g_ampa_scale
    g_gaba_max = p.gaba_a.g_max * g_gaba_scale

    sp_tc, sp_re = p.tc_spiking, p.re_spiking
    ampa, gaba = p.ampa, p.gaba_a

    # --- state -------------------------------------------------------------
    v_tc = np.full(n, -70.0)
    v_re = np.full(n, -75.0)
    m_tc = np.zeros(n)
    h_na_tc = np.ones(n)
    n_tc = np.zeros(n)
    m_re = np.zeros(n)
    h_na_re = np.ones(n)
    n_re = np.zeros(n)
    mt_tc = np.zeros(n)
    ht_tc = np.ones(n)
    mt_re = np.zeros(n)
    ht_re = np.ones(n)
    mh_tc = np.full(n, 0.1)
    s_ampa = np.zeros(n)
    s_gaba = np.zeros(n)
    noise = np.zeros(n)

    rng = np.random.default_rng(seed)
    noise_decay = float(np.exp(-dt_ms / p.noise_tau))
    noise_amp = p.noise_sigma * float(np.sqrt(1.0 - noise_decay**2))

    # --- recording buffers --------------------------------------------------
    drive_out = np.empty((n_samples, n), dtype=np.float64)
    v_tc_out = np.empty((n_samples, n), dtype=np.float64) if record_voltages else None
    v_re_out = np.empty((n_samples, n), dtype=np.float64) if record_voltages else None

    total_steps = n_discard + n_record_steps
    report_every = max(1, total_steps // 10)
    sample_i = 0

    # Pre-bind for the hot loop.
    exp_euler = exponential_euler
    na_rates = spiking.na_rates
    k_rates = spiking.k_rates
    sigmoid_ = hcn.sigmoid if hasattr(hcn, "sigmoid") else None  # not used; clarity only
    del sigmoid_

    for step in range(total_steps):
        # ---- noise ---------------------------------------------------------
        if p.noise_sigma > 0.0:
            noise = noise * noise_decay + noise_amp * rng.standard_normal(n)

        # ---- TC gating -------------------------------------------------------
        am, bm, ah, bh = na_rates(v_tc, sp_tc)
        an, bn = k_rates(v_tc, sp_tc)
        m_tc = exp_euler(m_tc, am / (am + bm), 1.0 / (am + bm), dt_ms)
        h_na_tc = exp_euler(h_na_tc, ah / (ah + bh), 1.0 / (ah + bh), dt_ms)
        n_tc = exp_euler(n_tc, an / (an + bn), 1.0 / (an + bn), dt_ms)

        mt_inf = 1.0 / (1.0 + safe_exp((v_tc - tc_cav3.v_half_m) / tc_cav3.slope_m))
        ht_inf = 1.0 / (1.0 + safe_exp((v_tc - v_half_t_inact) / tc_cav3.slope_h))
        mt_tc = exp_euler(mt_tc, mt_inf, cav3.tau_m(v_tc, tc_cav3), dt_ms)
        ht_tc = exp_euler(ht_tc, ht_inf, cav3.tau_h(v_tc, tc_cav3), dt_ms)

        mh_inf = 1.0 / (1.0 + safe_exp((v_tc - v_half_h) / tc_hcn.slope))
        tau_mh = tau_h_scale_eff / (
            safe_exp(-14.59 - 0.086 * v_tc) + safe_exp(-1.87 + 0.0701 * v_tc)
        )
        mh_tc = exp_euler(mh_tc, mh_inf, tau_mh, dt_ms)

        # ---- nRt gating ------------------------------------------------------
        am, bm, ah, bh = na_rates(v_re, sp_re)
        an, bn = k_rates(v_re, sp_re)
        m_re = exp_euler(m_re, am / (am + bm), 1.0 / (am + bm), dt_ms)
        h_na_re = exp_euler(h_na_re, ah / (ah + bh), 1.0 / (ah + bh), dt_ms)
        n_re = exp_euler(n_re, an / (an + bn), 1.0 / (an + bn), dt_ms)

        mt_tc_re_inf = 1.0 / (1.0 + safe_exp((v_re - re_cav3.v_half_m) / re_cav3.slope_m))
        ht_re_inf = 1.0 / (1.0 + safe_exp((v_re - re_cav3.v_half_h) / re_cav3.slope_h))
        mt_re = exp_euler(mt_re, mt_tc_re_inf, cav3.tau_m(v_re, re_cav3), dt_ms)
        ht_re = exp_euler(ht_re, ht_re_inf, cav3.tau_h(v_re, re_cav3), dt_ms)

        # ---- synapses --------------------------------------------------------
        t_ampa = ampa.transmitter(v_tc)
        rate_on = ampa.alpha * t_ampa
        s_ampa = exp_euler(
            s_ampa, rate_on / (rate_on + ampa.beta), 1.0 / (rate_on + ampa.beta), dt_ms
        )
        t_gaba = gaba.transmitter(v_re)
        rate_on = gaba.alpha * t_gaba
        s_gaba = exp_euler(
            s_gaba, rate_on / (rate_on + gaba.beta), 1.0 / (rate_on + gaba.beta), dt_ms
        )

        # ---- TC membrane (conductance-form exponential Euler) ----------------
        g_na_tc = sp_tc.g_na * m_tc**3 * h_na_tc
        g_k_tc = sp_tc.g_k * n_tc**4
        g_ca_tc = g_t_tc * mt_tc * mt_tc * ht_tc
        g_ih = g_h * mh_tc
        g_inh = g_gaba_max * s_gaba
        g_sum_tc = sp_tc.g_leak + g_na_tc + g_k_tc + g_ca_tc + g_ih + g_inh
        i_rev_tc = (
            sp_tc.g_leak * sp_tc.e_leak
            + g_na_tc * sp_tc.e_na
            + g_k_tc * sp_tc.e_k
            + g_ca_tc * tc_cav3.e_rev
            + g_ih * tc_hcn.e_rev
            + g_inh * gaba.e_rev
            + i_app_tc
            + noise
        )
        v_inf = i_rev_tc / g_sum_tc
        v_tc = exp_euler(v_tc, v_inf, p.tc_capacitance / g_sum_tc, dt_ms)

        # ---- nRt membrane ------------------------------------------------------
        g_na_re = sp_re.g_na * m_re**3 * h_na_re
        g_k_re = sp_re.g_k * n_re**4
        g_ca_re = re_cav3.g_max * mt_re * mt_re * ht_re
        g_exc = g_ampa_max * s_ampa
        g_sum_re = sp_re.g_leak + g_na_re + g_k_re + g_ca_re + g_exc
        i_rev_re = (
            sp_re.g_leak * sp_re.e_leak
            + g_na_re * sp_re.e_na
            + g_k_re * sp_re.e_k
            + g_ca_re * re_cav3.e_rev
            + g_exc * ampa.e_rev
            + p.re_i_app
        )
        v_re = exp_euler(v_re, i_rev_re / g_sum_re, p.re_capacitance / g_sum_re, dt_ms)

        # ---- record ------------------------------------------------------------
        if step >= n_discard:
            k = step - n_discard
            if k % stride == 0 and sample_i < n_samples:
                drive_out[sample_i] = s_ampa
                if v_tc_out is not None:
                    v_tc_out[sample_i] = v_tc
                    v_re_out[sample_i] = v_re  # type: ignore[index]
                sample_i += 1

        if progress and step % report_every == 0:
            pct = 100.0 * step / total_steps
            print(f"  thalamic: {pct:5.1f}%", flush=True)

    t_ms = np.arange(n_samples, dtype=np.float64) * record_dt_ms
    return ThalamicResult(
        t_ms=t_ms,
        drive=drive_out[:sample_i],
        dt_record_ms=record_dt_ms,
        params=p,
        v_tc=None if v_tc_out is None else v_tc_out[:sample_i],
        v_re=None if v_re_out is None else v_re_out[:sample_i],
    )


def ensemble_params(
    base: ThalamicParams,
    g_h_scale: Sequence[float],
    h_v_half_shift: Sequence[float],
    g_t_scale: Sequence[float],
) -> ThalamicParams:
    """Build a flattened ensemble spanning the Cartesian product of three grids.

    The resulting ``ThalamicParams`` has handles of length
    ``len(g_h_scale) * len(h_v_half_shift) * len(g_t_scale)``, ordered so that
    ``reshape(len(g_h_scale), len(h_v_half_shift), len(g_t_scale))`` recovers the
    grid -- the layout the lookup table and its trilinear interpolator assume.
    """
    gh, dv, gt = np.meshgrid(
        np.asarray(g_h_scale, dtype=np.float64),
        np.asarray(h_v_half_shift, dtype=np.float64),
        np.asarray(g_t_scale, dtype=np.float64),
        indexing="ij",
    )
    return replace(
        base,
        g_h_scale=gh.ravel(),
        h_v_half_shift=dv.ravel(),
        g_t_scale=gt.ravel(),
        h_tau_scale=1.0,
        t_v_half_h_shift=0.0,
    )
