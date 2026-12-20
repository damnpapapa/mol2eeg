r"""Step 4 of the pipeline: occupancy :math:`\to` shifted gating parameters.

This module turns a drug and a concentration into a
:class:`ChannelModulation` -- the three numbers the biophysical layer actually
consumes:

================  ==================================================
``g_h_scale``     multiplier on :math:`\bar{g}_h`
``h_v_half_shift``  additive shift of HCN :math:`V_{1/2}` (mV)
``g_t_scale``     multiplier on :math:`\bar{g}_T`
================  ==================================================

(plus two kinetic multipliers that most compounds leave at 1.0).

Composition rules
-----------------
Several effects may hit the same handle, either because one compound has
several actions or because a combination is being simulated.  The rules are:

*Blocks compose multiplicatively.*
    Two blockers at the same site leave
    :math:`(1 - \theta_1 E_1)(1 - \theta_2 E_2)` of the conductance.  This is
    the correct independent-binding result and, unlike adding fractions, it
    cannot drive a conductance negative.

*Shifts compose additively.*
    :math:`\Delta V_{1/2} = \sum_i \theta_i \Delta V_{\max,i}`.  Strictly this
    is only valid for non-competing allosteric sites; two ligands at the same
    CNBD would compete.  The approximation is flagged in
    ``docs/limitations.md``.

*Kinetic multipliers compose multiplicatively.*

The deliberate omission
-----------------------
State-dependent block is **not** represented.  Ethosuximide binds inactivated
Ca\ :sub:`v`\ 3 channels with much higher affinity than resting ones, so its
effective potency depends on the membrane-potential history -- exactly the
quantity the simulation is computing.  Resolving that self-consistently needs a
Markov channel model, which is out of scope; the consequence is that
ethosuximide's effect here is a lower bound during hyperpolarised epochs.  The
same caveat applies to ivabradine, whose block is use-dependent and requires
open channels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..channels.cav3 import Cav3Params
from ..channels.hcn import HCNParams
from .binding import inhibition, occupancy
from .registry import Drug, Effect, get_drug

__all__ = [
    "ChannelModulation",
    "apply_modulation",
    "dose_series",
    "modulation_for_cocktail",
    "modulation_for_dose",
    "modulation_from_effects",
]


@dataclass(frozen=True)
class ChannelModulation:
    r"""The pharmacological state of the two modelled channel populations.

    An instance of this class is the complete interface between the
    pharmacology layer and the biophysics layer.  Nothing else crosses.

    Attributes
    ----------
    g_h_scale
        Multiplier on HCN maximal conductance (1.0 = unblocked).
    h_v_half_shift
        Additive shift of HCN :math:`V_{1/2}`, mV (positive = depolarising).
    h_tau_scale
        Multiplier on HCN activation time constant.
    g_t_scale
        Multiplier on Ca\\ :sub:`v`\\ 3 maximal conductance.
    t_v_half_h_shift
        Additive shift of Ca\\ :sub:`v`\\ 3 inactivation :math:`V_{1/2}`, mV.
    occupancies
        Per-``(target, action)`` fractional occupancy, carried through for
        reporting and for the molecular panel of the web demo.
    confidence
        Weakest confidence grade of the effects that produced this modulation.
    """

    g_h_scale: float = 1.0
    h_v_half_shift: float = 0.0
    h_tau_scale: float = 1.0
    g_t_scale: float = 1.0
    t_v_half_h_shift: float = 0.0
    occupancies: Mapping[str, float] = field(default_factory=dict)
    confidence: str = "high"

    @property
    def is_control(self) -> bool:
        """True when nothing is modulated (the drug-free condition)."""
        return (
            self.g_h_scale == 1.0
            and self.h_v_half_shift == 0.0
            and self.h_tau_scale == 1.0
            and self.g_t_scale == 1.0
            and self.t_v_half_h_shift == 0.0
        )

    def as_dict(self) -> dict[str, float]:
        """Plain-dictionary view of the five gating handles."""
        return {
            "g_h_scale": self.g_h_scale,
            "h_v_half_shift": self.h_v_half_shift,
            "h_tau_scale": self.h_tau_scale,
            "g_t_scale": self.g_t_scale,
            "t_v_half_h_shift": self.t_v_half_h_shift,
        }


def modulation_from_effects(
    effects: Iterable[tuple[Effect, float]],
    confidence: str = "high",
) -> ChannelModulation:
    """Compose a :class:`ChannelModulation` from ``(effect, concentration)`` pairs.

    Parameters
    ----------
    effects
        Pairs of an :class:`~mol2eeg.pharmacology.registry.Effect` and the free
        concentration in **molar** at which it acts.
    confidence
        Confidence grade to attach to the result.
    """
    g_h_scale = 1.0
    g_t_scale = 1.0
    h_shift = 0.0
    t_shift = 0.0
    h_tau = 1.0
    occ: dict[str, float] = {}

    for effect, conc in effects:
        theta = float(occupancy(conc, effect.potency_m, effect.hill))
        occ[f"{effect.target}/{effect.action}"] = theta

        if effect.action == "hcn_block":
            g_h_scale *= 1.0 - float(inhibition(conc, effect.potency_m, effect.hill, effect.e_max))
        elif effect.action == "cav3_block":
            g_t_scale *= 1.0 - float(inhibition(conc, effect.potency_m, effect.hill, effect.e_max))
        elif effect.action == "hcn_vhalf_shift":
            h_shift += theta * effect.e_max
        elif effect.action == "cav3_vhalf_h_shift":
            t_shift += theta * effect.e_max
        elif effect.action == "hcn_tau_scale":
            # e_max is the saturating multiplier; interpolate from 1.0 towards it.
            h_tau *= 1.0 + theta * (effect.e_max - 1.0)
        else:  # pragma: no cover - guarded by Effect.__post_init__
            raise ValueError(f"unhandled action {effect.action!r}")

    return ChannelModulation(
        g_h_scale=g_h_scale,
        h_v_half_shift=h_shift,
        h_tau_scale=h_tau,
        g_t_scale=g_t_scale,
        t_v_half_h_shift=t_shift,
        occupancies=occ,
        confidence=confidence,
    )


def modulation_for_dose(
    drug: str | Drug,
    concentration_m: float,
    *,
    targets: Sequence[str] | None = None,
) -> ChannelModulation:
    """Modulation produced by one drug at one concentration.

    Parameters
    ----------
    drug
        Registry key, display name, alias, or a :class:`Drug` instance.
    concentration_m
        Free concentration at the channel, **molar**.
    targets
        Restrict to effects on these targets.  The default is the functional
        pair used by the thalamic model, ``("thalamic_Ih", "Cav3.1")`` --
        isoform-specific entries are available by naming them explicitly.

    Examples
    --------
    >>> m = modulation_for_dose("ivabradine", 1.2e-6)
    >>> round(m.g_h_scale, 3)
    0.5
    """
    if isinstance(drug, str):
        drug = get_drug(drug)
    if targets is None:
        targets = ("thalamic_Ih", "Cav3.1")
    wanted = set(targets)
    selected = [e for e in drug.effects if e.target in wanted]
    if not selected:
        raise ValueError(
            f"{drug.display_name} has no registered effect on {sorted(wanted)}; "
            f"it acts on {list(drug.targets)}"
        )
    return modulation_from_effects(
        ((e, concentration_m) for e in selected),
        confidence=drug.lowest_confidence(targets),
    )


def modulation_for_cocktail(
    doses: Mapping[str, float],
    *,
    targets: Sequence[str] | None = None,
) -> ChannelModulation:
    """Modulation produced by several drugs applied together.

    Parameters
    ----------
    doses
        Mapping of drug name to free concentration in molar.
    targets
        As in :func:`modulation_for_dose`.

    Notes
    -----
    Composition follows the rules in the module docstring: blocks multiply,
    shifts add.  Competition between two ligands at the *same* site is not
    modelled, so a cocktail of two CNBD agonists will over-predict the shift.
    """
    if targets is None:
        targets = ("thalamic_Ih", "Cav3.1")
    wanted = set(targets)
    pairs: list[tuple[Effect, float]] = []
    grades: list[str] = []
    for name, conc in doses.items():
        drug = get_drug(name)
        selected = [e for e in drug.effects if e.target in wanted]
        if not selected:
            raise ValueError(f"{drug.display_name} has no registered effect on {sorted(wanted)}")
        pairs.extend((e, conc) for e in selected)
        grades.append(drug.lowest_confidence(targets))
    order = {"high": 3, "medium": 2, "low": 1}
    weakest = min(grades, key=lambda g: order[g]) if grades else "high"
    return modulation_from_effects(pairs, confidence=weakest)


def apply_modulation(
    modulation: ChannelModulation,
    hcn: HCNParams,
    cav3: Cav3Params,
) -> tuple[HCNParams, Cav3Params]:
    """Return modulated copies of the two channel parameter sets.

    The originals are frozen dataclasses and are never mutated, so a control
    condition can always be recovered by re-using the inputs.
    """
    hcn_mod = hcn.with_modulation(
        g_scale=modulation.g_h_scale,
        v_half_shift=modulation.h_v_half_shift,
        tau_scale=hcn.tau_scale * modulation.h_tau_scale,
    )
    cav3_mod = cav3.with_modulation(
        g_scale=modulation.g_t_scale,
        v_half_h_shift=modulation.t_v_half_h_shift,
    )
    return hcn_mod, cav3_mod


def dose_series(
    drug: str | Drug,
    concentrations_m: Sequence[float],
    *,
    targets: Sequence[str] | None = None,
) -> list[ChannelModulation]:
    """Vectorised convenience wrapper: one modulation per concentration."""
    return [modulation_for_dose(drug, float(c), targets=targets) for c in concentrations_m]


def logspace_doses(
    low_m: float = 1e-9,
    high_m: float = 1e-2,
    n: int = 41,
) -> np.ndarray:
    """Log-spaced concentration ladder in molar, the usual x-axis for a dose curve."""
    if low_m <= 0.0 or high_m <= low_m:
        raise ValueError("require 0 < low_m < high_m")
    return np.logspace(np.log10(low_m), np.log10(high_m), int(n))
