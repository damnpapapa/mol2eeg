"""Binding thermodynamics, the drug registry, and the mapping to gating.

The layer that answers: *given this compound at this concentration, what has
changed about the channel?*

Modules
-------
:mod:`~mol2eeg.pharmacology.binding`
    Delta-G <-> K_d, Hill occupancy, docking-score calibration.
:mod:`~mol2eeg.pharmacology.registry`
    Loading the bundled ``drugs.json`` / ``targets.json`` with validation.
:mod:`~mol2eeg.pharmacology.mapping`
    Composing occupancies into a :class:`ChannelModulation`.
"""

from __future__ import annotations

from . import binding, mapping, registry
from .binding import Calibration, dg_to_kd, inhibition, kd_to_dg, mm, nm, occupancy, um
from .mapping import (
    ChannelModulation,
    apply_modulation,
    logspace_doses,
    modulation_for_cocktail,
    modulation_for_dose,
)
from .registry import Drug, Effect, Target, available_drugs, available_targets, get_drug, get_target

__all__ = [
    "Calibration",
    "ChannelModulation",
    "Drug",
    "Effect",
    "Target",
    "apply_modulation",
    "available_drugs",
    "available_targets",
    "binding",
    "dg_to_kd",
    "get_drug",
    "get_target",
    "inhibition",
    "kd_to_dg",
    "logspace_doses",
    "mapping",
    "mm",
    "modulation_for_cocktail",
    "modulation_for_dose",
    "nm",
    "occupancy",
    "registry",
    "um",
]
