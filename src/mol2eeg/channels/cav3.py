r"""Low-threshold T-type calcium channels (Ca\ :sub:`v`\ 3.x) -- :math:`I_T`.

:math:`I_T` is the current that turns a hyperpolarised thalamic neuron into a
burster.  Below about -70 mV the inactivation gate recovers; a subsequent
depolarisation opens the channel transiently and the resulting
low-threshold calcium spike crowns a high-frequency burst of sodium spikes.
Recovery from inactivation takes roughly 80-100 ms at hyperpolarised
potentials, which is what sets the ~10 Hz period of the spindle/alpha-band
thalamocortical rhythm simulated in :mod:`mol2eeg.models.thalamic`.

Model
-----
Two gates, activation ``m`` (raised to the second power) and inactivation
``h``, after Huguenard & McCormick (1992) for relay cells and
Huguenard & Prince (1992) for reticular cells:

.. math::

   I_T = \bar{g}_T\, m^2 h\, (V - E_{\mathrm{Ca}})

Relay-cell (``"Cav3.1_TC"``) rate functions, :math:`V` in mV, :math:`\tau` in ms:

.. math::

   m_\infty &= \left[1 + \exp\!\left(-\tfrac{V + 59}{6.2}\right)\right]^{-1} \\
   h_\infty &= \left[1 + \exp\!\left(\tfrac{V + 83}{4.0}\right)\right]^{-1} \\
   \tau_m &= 0.13 + \frac{0.22}{\exp\!\left(-\tfrac{V+132}{16.7}\right)
                              + \exp\!\left(\tfrac{V+16.8}{18.2}\right)} \\
   \tau_h &= 8.2 + \frac{56.6 + 0.27\exp\!\left(\tfrac{V+115.2}{5.0}\right)}
                        {1 + \exp\!\left(\tfrac{V+86}{3.2}\right)}

An ohmic driving force with :math:`E_{\mathrm{Ca}} = +120` mV is used rather
than the Goldman-Hodgkin-Katz form of the original papers.  Over the voltage
range a thalamic oscillation visits (-100 to -40 mV) the two differ mainly by a
scale factor that is absorbed into :math:`\bar{g}_T`; the simplification is
noted in ``docs/limitations.md``.

Pharmacology
------------
``g_scale`` is a multiplicative block of the maximal conductance.  Ethosuximide,
Z944, mibefradil and Ni\ :sup:`2+` all act here.  Note that ethosuximide's block
is *state dependent* -- markedly stronger on inactivated channels and on the
persistent component -- so a single ``g_scale`` is an approximation; see
``docs/limitations.md``.

References
----------
Huguenard JR & McCormick DA (1992) *J Neurophysiol* 68:1373-1383.
Huguenard JR & Prince DA (1992) *J Neurosci* 12:3804-3817.
Gomora JC, Daud AN, Weiergraber M & Perez-Reyes E (2001) *Mol Pharmacol* 60:1121-1132.
Zhao Y *et al.* (2019) *Nature* 576:492-497.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._gating import safe_exp, sigmoid

__all__ = [
    "CAV3_SUBTYPES",
    "Cav3Params",
    "current",
    "h_inf",
    "m_inf",
    "params_for",
    "tau_h",
    "tau_m",
    "window_current",
]


@dataclass(frozen=True)
class Cav3Params:
    """Parameters of the :math:`I_T` gating model.

    Attributes
    ----------
    g_max
        Maximal conductance, mS/cm^2.
    e_rev
        Reversal potential, mV (ohmic approximation to the Ca^2+ driving force).
    v_half_m, slope_m
        Activation Boltzmann midpoint (mV) and slope (mV).
    v_half_h, slope_h
        Inactivation Boltzmann midpoint (mV) and slope (mV).
    tau_m_scale, tau_h_scale
        Dimensionless multipliers on the respective time constants.
    g_scale
        Dimensionless multiplier on ``g_max`` (1.0 = no block).
    flavour
        Which rate-function family to use: ``"TC"`` (relay cell, Huguenard &
        McCormick 1992) or ``"RE"`` (reticular cell, Huguenard & Prince 1992).
    """

    g_max: float = 2.0
    e_rev: float = 120.0
    v_half_m: float = -59.0
    slope_m: float = -6.2
    v_half_h: float = -83.0
    slope_h: float = 4.0
    tau_m_scale: float = 1.0
    tau_h_scale: float = 1.0
    g_scale: float = 1.0
    flavour: str = "TC"

    @property
    def g_effective(self) -> float:
        """Conductance after pharmacological block, mS/cm^2."""
        return self.g_max * self.g_scale

    def with_modulation(
        self,
        *,
        g_scale: float | None = None,
        v_half_h_shift: float | None = None,
        tau_h_scale: float | None = None,
    ) -> Cav3Params:
        """Return a copy with pharmacological handles replaced.

        ``v_half_h_shift`` is additive on ``v_half_h``; it is the handle for
        agents that stabilise the inactivated state rather than occlude the
        pore.
        """
        updates: dict[str, object] = {}
        if g_scale is not None:
            updates["g_scale"] = float(g_scale)
        if v_half_h_shift is not None:
            updates["v_half_h"] = float(self.v_half_h + v_half_h_shift)
        if tau_h_scale is not None:
            updates["tau_h_scale"] = float(tau_h_scale)
        return replace(self, **updates)  # type: ignore[arg-type]


#: Subtype presets.  Ca_v3.1 (CACNA1G) dominates thalamocortical relay cells;
#: Ca_v3.2/3.3 dominate the reticular nucleus and inactivate more slowly.
CAV3_SUBTYPES: Mapping[str, dict[str, object]] = {
    "Cav3.1_TC": {
        "g_max": 2.0,
        "v_half_m": -59.0,
        "slope_m": -6.2,
        "v_half_h": -83.0,
        "slope_h": 4.0,
        "flavour": "TC",
    },
    "Cav3.3_RE": {
        "g_max": 1.75,
        "v_half_m": -52.0,
        "slope_m": -7.4,
        "v_half_h": -80.0,
        "slope_h": 5.0,
        "flavour": "RE",
    },
}


def params_for(subtype: str = "Cav3.1_TC", **overrides: object) -> Cav3Params:
    """Build :class:`Cav3Params` for a named subtype."""
    if subtype not in CAV3_SUBTYPES:
        raise KeyError(f"unknown Cav3 subtype {subtype!r}; choose from {sorted(CAV3_SUBTYPES)}")
    spec = dict(CAV3_SUBTYPES[subtype])
    spec.update(overrides)
    return Cav3Params(**spec)  # type: ignore[arg-type]


def m_inf(v: ArrayLike, p: Cav3Params) -> NDArray[np.float64]:
    """Steady-state activation at potential *v* (mV)."""
    return sigmoid(v, p.v_half_m, p.slope_m)


def h_inf(v: ArrayLike, p: Cav3Params) -> NDArray[np.float64]:
    """Steady-state inactivation at potential *v* (mV)."""
    return sigmoid(v, p.v_half_h, p.slope_h)


def tau_m(v: ArrayLike, p: Cav3Params) -> NDArray[np.float64]:
    """Activation time constant at potential *v* (mV), in ms."""
    v = np.asarray(v, dtype=np.float64)
    if p.flavour == "RE":
        base = 1.0 + 0.33 / (safe_exp((v + 27.0) / 10.0) + safe_exp(-(v + 102.0) / 15.0))
    else:
        base = 0.13 + 0.22 / (safe_exp(-(v + 132.0) / 16.7) + safe_exp((v + 16.8) / 18.2))
    return p.tau_m_scale * base


def tau_h(v: ArrayLike, p: Cav3Params) -> NDArray[np.float64]:
    """Inactivation time constant at potential *v* (mV), in ms."""
    v = np.asarray(v, dtype=np.float64)
    if p.flavour == "RE":
        base = 28.3 + 0.33 / (safe_exp((v + 48.0) / 4.0) + safe_exp(-(v + 407.0) / 50.0))
    else:
        base = 8.2 + (56.6 + 0.27 * safe_exp((v + 115.2) / 5.0)) / (
            1.0 + safe_exp((v + 86.0) / 3.2)
        )
    return p.tau_h_scale * base


def current(v: ArrayLike, m: ArrayLike, h: ArrayLike, p: Cav3Params) -> NDArray[np.float64]:
    """Ohmic :math:`I_T` in uA/cm^2."""
    v = np.asarray(v, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    return p.g_effective * m * m * h * (v - p.e_rev)


def window_current(
    p: Cav3Params, v: ArrayLike | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return ``(v, m_inf^2 * h_inf)``: the steady-state "window" availability.

    The overlap of activation and inactivation defines the voltage band in
    which a standing :math:`I_T` flows.  Ethosuximide shrinks this window --
    the effect Gomora *et al.* (2001) singled out as the most drug-sensitive
    component -- so the curve is a useful diagnostic alongside the spectra.
    """
    if v is None:
        v = np.linspace(-110.0, -30.0, 321)
    v = np.asarray(v, dtype=np.float64)
    mi = m_inf(v, p)
    return v, mi * mi * h_inf(v, p)
