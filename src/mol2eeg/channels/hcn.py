r"""Hyperpolarisation-activated cyclic nucleotide-gated (HCN) channels -- :math:`I_h`.

:math:`I_h` is the depolarising "sag" current that lets a thalamocortical relay
neuron escape from hyperpolarisation.  Together with the low-threshold
calcium current of :mod:`mol2eeg.channels.cav3` it forms the ionic substrate of
thalamic rhythmogenesis, and it is the pharmacological entry point of the whole
package: ivabradine plugs the open pore, cyclic AMP binding to the C-terminal
cyclic-nucleotide-binding domain (CNBD) shifts the activation curve towards
depolarised potentials.

Model
-----
A single activation gate with a Boltzmann steady state

.. math::

   m_\infty(V) = \frac{1}{1 + \exp\!\left(\frac{V - V_{1/2}}{k}\right)},
   \qquad
   I_h = \bar{g}_h\, m\, (V - E_h)

and the empirical time constant of Huguenard & McCormick (1992) for
thalamocortical relay cells,

.. math::

   \tau_m(V) = \left[\exp(-14.59 - 0.086\,V) + \exp(-1.87 + 0.0701\,V)\right]^{-1}

with :math:`V` in mV and :math:`\tau_m` in ms.  :math:`\tau_m` peaks near
-75 mV at roughly 1 s and falls to tens of milliseconds at both extremes --
the slowness that makes :math:`I_h` an inter-burst timer rather than a
spike-shaping current.

Pharmacological handles
-----------------------
Three parameters are what the drug layer actually moves:

``g_scale``
    Multiplicative block of the maximal conductance (open-pore blockers:
    ivabradine, ZD7288, zatebradine).
``v_half_shift``
    Additive shift of :math:`V_{1/2}` towards depolarised potentials (cyclic
    nucleotides acting at the CNBD; lamotrigine).
``tau_scale``
    Multiplicative change of activation kinetics.  cAMP accelerates activation
    in addition to shifting :math:`V_{1/2}`; the two effects are kept separate
    so each can be switched off independently.

Isoform defaults
----------------
``HCN_ISOFORMS`` holds per-isoform voltage dependence.  HCN2 activates roughly
20 mV more negative than HCN1 and is the isoform that carries the large cAMP
response (Chen, Wang & Siegelbaum, 2001; Wang, Chen & Siegelbaum, 2001).
Thalamocortical :math:`I_h` is dominated by HCN2 and HCN4, which is why
``"thalamic"`` is the package default rather than any single cloned isoform.

References
----------
Huguenard JR & McCormick DA (1992) *J Neurophysiol* 68:1373-1383.
Chen S, Wang J & Siegelbaum SA (2001) *J Gen Physiol* 117:491-504.
Wang J, Chen S & Siegelbaum SA (2001) *J Gen Physiol* 118:237-250.
Lee C-H & MacKinnon R (2017) *Cell* 168:111-120.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._gating import safe_exp, sigmoid

__all__ = ["HCN_ISOFORMS", "HCNParams", "activation_curve", "current", "m_inf", "tau_m"]


@dataclass(frozen=True)
class HCNParams:
    """Parameters of the :math:`I_h` gating model.

    Attributes
    ----------
    g_max
        Maximal conductance, mS/cm^2.
    e_rev
        Reversal potential, mV.  :math:`I_h` is a mixed Na^+/K^+ current, hence
        a reversal potential between the two equilibria.
    v_half
        Half-activation potential of the *unmodulated* channel, mV.
    slope
        Boltzmann slope factor, mV.  Positive by convention: the curve rises as
        the membrane hyperpolarises.
    tau_scale
        Dimensionless multiplier on :func:`tau_m`.
    g_scale
        Dimensionless multiplier on ``g_max`` (1.0 = no block).
    v_half_shift
        Additive shift of ``v_half``, mV.  Positive = depolarising shift.
    """

    g_max: float = 0.02
    e_rev: float = -43.0
    v_half: float = -75.0
    slope: float = 5.5
    tau_scale: float = 1.0
    g_scale: float = 1.0
    v_half_shift: float = 0.0

    @property
    def g_effective(self) -> float:
        """Conductance after pharmacological block, mS/cm^2."""
        return self.g_max * self.g_scale

    @property
    def v_half_effective(self) -> float:
        """Half-activation potential after modulation, mV."""
        return self.v_half + self.v_half_shift

    def with_modulation(
        self,
        *,
        g_scale: float | None = None,
        v_half_shift: float | None = None,
        tau_scale: float | None = None,
    ) -> HCNParams:
        """Return a copy with the pharmacological handles replaced.

        Only the supplied handles change; the biophysical defaults are kept.
        This is the single entry point used by
        :mod:`mol2eeg.pharmacology.mapping`, so drug effects can never silently
        overwrite a channel's intrinsic parameters.
        """
        updates: dict[str, float] = {}
        if g_scale is not None:
            updates["g_scale"] = float(g_scale)
        if v_half_shift is not None:
            updates["v_half_shift"] = float(v_half_shift)
        if tau_scale is not None:
            updates["tau_scale"] = float(tau_scale)
        return replace(self, **updates)


#: Isoform-specific voltage dependence.  ``camp_max_shift`` is the saturating
#: depolarising shift of :math:`V_{1/2}` produced by cyclic AMP and is consumed
#: by :mod:`mol2eeg.pharmacology.mapping`, not by the gating model itself.
HCN_ISOFORMS: Mapping[str, dict[str, float]] = {
    # Fast, cAMP-insensitive.  V1/2 ~ -70 mV in excised patches.
    "HCN1": {"v_half": -70.0, "slope": 6.0, "tau_scale": 0.3, "camp_max_shift": 4.0},
    # Slow, strongly cAMP-modulated; abundant in thalamic and brainstem nuclei.
    "HCN2": {"v_half": -90.0, "slope": 6.0, "tau_scale": 1.6, "camp_max_shift": 17.0},
    "HCN3": {"v_half": -85.0, "slope": 6.5, "tau_scale": 1.2, "camp_max_shift": 1.0},
    # Slowest isoform; the sinoatrial target of ivabradine, also thalamic.
    "HCN4": {"v_half": -95.0, "slope": 6.5, "tau_scale": 3.0, "camp_max_shift": 15.0},
    # Native thalamocortical I_h: a heteromeric HCN2/HCN4 current whose
    # macroscopic parameters are those fitted by Huguenard & McCormick (1992)
    # in relay cells.  This is the package default.
    "thalamic": {"v_half": -75.0, "slope": 5.5, "tau_scale": 1.0, "camp_max_shift": 12.0},
}


def params_for(isoform: str = "thalamic", **overrides: float) -> HCNParams:
    """Build :class:`HCNParams` for a named isoform.

    Raises
    ------
    KeyError
        If *isoform* is not in :data:`HCN_ISOFORMS`.
    """
    if isoform not in HCN_ISOFORMS:
        raise KeyError(f"unknown HCN isoform {isoform!r}; choose from {sorted(HCN_ISOFORMS)}")
    spec = {k: v for k, v in HCN_ISOFORMS[isoform].items() if k != "camp_max_shift"}
    spec.update(overrides)
    return HCNParams(**spec)  # type: ignore[arg-type]


def m_inf(v: ArrayLike, p: HCNParams) -> NDArray[np.float64]:
    """Steady-state activation of :math:`I_h` at potential *v* (mV)."""
    return sigmoid(v, p.v_half_effective, p.slope)


def tau_m(v: ArrayLike, p: HCNParams) -> NDArray[np.float64]:
    """Activation time constant of :math:`I_h` at potential *v* (mV), in ms."""
    v = np.asarray(v, dtype=np.float64)
    rate = safe_exp(-14.59 - 0.086 * v) + safe_exp(-1.87 + 0.0701 * v)
    return p.tau_scale / rate


def current(v: ArrayLike, m: ArrayLike, p: HCNParams) -> NDArray[np.float64]:
    """Ohmic :math:`I_h` in uA/cm^2 for activation *m* at potential *v* (mV)."""
    v = np.asarray(v, dtype=np.float64)
    return p.g_effective * np.asarray(m, dtype=np.float64) * (v - p.e_rev)


def activation_curve(
    p: HCNParams, v: ArrayLike | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(v, m_inf(v))`` over a voltage range suitable for plotting.

    Used by the web demo and by :mod:`mol2eeg.pharmacology` figures to show how
    a drug moves the activation curve.
    """
    if v is None:
        v = np.linspace(-140.0, -20.0, 241)
    v = np.asarray(v, dtype=np.float64)
    return v, m_inf(v, p)
