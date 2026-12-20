r"""mol2eeg -- from channel pharmacology to a simulated EEG spectrum.

The alpha rhythm has a physical substrate.  It is paced by a thalamocortical
loop whose timing depends on two ion currents: the hyperpolarisation-activated
cation current :math:`I_h`, carried by HCN channels, and the low-threshold
calcium current :math:`I_T`, carried by Ca\ :sub:`v`\ 3 channels.  Those
channels are proteins with structures and with drugs that bind them.  This
package follows that chain all the way down and back:

.. code-block:: text

    structure  ->  docking  ->  MD  ->  affinity  ->  gating  ->  circuit  ->  spectrum
      PDB /       AutoDock     GROMACS   K_d,        g_h, V1/2,   TC/nRt +     Welch PSD,
      ColabFold   Vina                   occupancy   g_T          cortex       alpha peak

The first three steps are offline: they need external binaries and hours of
compute, and their only output the rest of the chain consumes is a binding free
energy.  Everything from the affinity step onwards runs in milliseconds and
needs nothing but NumPy and SciPy -- which is what makes the interactive demo
possible.

Quick start
-----------
>>> from mol2eeg import simulate                        # doctest: +SKIP
>>> control = simulate(mode="lut")                      # doctest: +SKIP
>>> blocked = simulate("ivabradine", 1e-5, mode="lut")  # doctest: +SKIP
>>> print(control.summary())                            # doctest: +SKIP
>>> print(blocked.summary())                            # doctest: +SKIP

Layers
------
:mod:`mol2eeg.structures`
    Step 1 -- receptor structures (PDB, with a ColabFold fallback).
:mod:`mol2eeg.docking`
    Step 2 -- AutoDock Vina, and the calibration its scores require.
:mod:`mol2eeg.md`
    Step 3 -- a short GROMACS run to test whether a docked pose survives.
:mod:`mol2eeg.pharmacology`
    Step 4 -- :math:`\Delta G \to K_d \to` occupancy :math:`\to` gating shift.
:mod:`mol2eeg.channels`
    Gating models for HCN and Ca\ :sub:`v`\ 3.
:mod:`mol2eeg.models`
    Step 5 -- the thalamic pacemaker and the cortical column.
:mod:`mol2eeg.spectrum`
    Step 6 -- power spectra and alpha-peak extraction.
:mod:`mol2eeg.pipeline`
    The whole chain, in one call.

Honesty
-------
Read ``docs/limitations.md`` before drawing a biological conclusion from
anything this package prints.  The short version: docking scores are not free
energies, state-dependent block is not modelled, the thalamic-to-cortical
coupling is a phenomenological bridge, and the drug concentrations are free
concentrations at the channel rather than plasma levels.  Every affinity in the
registry carries a confidence grade, and
:attr:`mol2eeg.pipeline.Prediction.confidence` propagates the weakest one into
every result.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Amir Bekim"
__license__ = "MIT"

from . import channels, models, pharmacology, spectrum
from .pharmacology import (
    ChannelModulation,
    available_drugs,
    available_targets,
    get_drug,
    get_target,
    logspace_doses,
    modulation_for_dose,
)
from .pipeline import Prediction, SimulationSettings, dose_response, simulate
from .spectrum import find_alpha_peak, welch_psd

__all__ = [
    "ChannelModulation",
    "Prediction",
    "SimulationSettings",
    "__version__",
    "available_drugs",
    "available_targets",
    "channels",
    "dose_response",
    "find_alpha_peak",
    "get_drug",
    "get_target",
    "logspace_doses",
    "models",
    "modulation_for_dose",
    "pharmacology",
    "simulate",
    "spectrum",
    "welch_psd",
]


def __getattr__(name: str):
    """Lazily expose the offline layers.

    ``structures``, ``docking`` and ``md`` are imported on first use so that
    ``import mol2eeg`` stays fast and never touches the network or looks for
    external binaries.
    """
    if name in {"structures", "docking", "md", "pipeline", "cli", "web"}:
        import importlib

        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
