"""Physical constants and unit conventions used throughout :mod:`mol2eeg`.

Unit conventions
----------------
The package deliberately mixes two unit systems, each idiomatic for its own
layer, and converts explicitly at the boundary:

================  ==========================  =========================
Layer             Time                        Potential / concentration
================  ==========================  =========================
Channel & neuron  milliseconds (ms)           mV, mM, uA/cm^2, mS/cm^2
Neural mass       seconds (s)                 mV, pulses/s
Binding           --                          molar (M), kcal/mol
================  ==========================  =========================

Every public function documents which convention it expects.  Helpers in
:mod:`mol2eeg.pharmacology.binding` convert between molar and the micromolar
figures quoted in the pharmacology literature.
"""

from __future__ import annotations

import math

#: Gas constant in kcal mol^-1 K^-1 (matches the units AutoDock Vina reports).
R_KCAL: float = 1.987204258640832e-3

#: Gas constant in kJ mol^-1 K^-1.
R_KJ: float = 8.31446261815324e-3

#: Physiological temperature used for all Delta-G <-> K_d conversions (K).
#: 310.15 K = 37 degC.  Slice electrophysiology is often done at 34--36 degC;
#: the difference changes K_d by <5 %, well inside the spread of reported
#: affinities, but it can be overridden everywhere it is used.
T_PHYSIOLOGICAL: float = 310.15

#: Room temperature (K), the reference used by most docking scoring functions.
T_ROOM: float = 298.15

#: Faraday constant, C/mol.
FARADAY: float = 96485.33212

#: Conversion helper: 1 M expressed in micromolar.
M_PER_UM: float = 1e-6


def rt(temperature_k: float = T_PHYSIOLOGICAL) -> float:
    """Return ``R * T`` in kcal/mol at *temperature_k*."""
    return R_KCAL * temperature_k


def log10_to_ln(x: float) -> float:
    """Convert a base-10 logarithm to a natural logarithm."""
    return x * math.log(10.0)


__all__ = [
    "FARADAY",
    "M_PER_UM",
    "R_KCAL",
    "R_KJ",
    "T_PHYSIOLOGICAL",
    "T_ROOM",
    "log10_to_ln",
    "rt",
]
