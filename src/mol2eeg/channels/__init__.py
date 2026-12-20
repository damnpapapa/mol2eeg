"""Ion-channel gating models.

Each module exposes a frozen parameter dataclass, steady-state and time-constant
functions, and a current function.  All of them accept array input and are
vectorised over an arbitrary number of independent cells, which is what lets
:mod:`mol2eeg.models.thalamic` simulate a whole parameter grid in a single pass.

Modules
-------
:mod:`~mol2eeg.channels.hcn`
    HCN channels, :math:`I_h` -- the ivabradine / cyclic-nucleotide target.
:mod:`~mol2eeg.channels.cav3`
    T-type calcium channels, :math:`I_T` -- the ethosuximide / Z944 target.
:mod:`~mol2eeg.channels.spiking`
    Hodgkin-Huxley :math:`I_{Na}`, :math:`I_K`, :math:`I_{leak}`.
"""

from __future__ import annotations

from . import cav3, hcn, spiking
from .cav3 import Cav3Params
from .hcn import HCNParams
from .spiking import SpikingParams

__all__ = ["Cav3Params", "HCNParams", "SpikingParams", "cav3", "hcn", "spiking"]
