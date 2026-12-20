"""Power spectra and alpha-peak extraction.

Modules
-------
:mod:`~mol2eeg.spectrum.psd`
    Welch power spectral density and band-power helpers.
:mod:`~mol2eeg.spectrum.peaks`
    Aperiodic (1/f) background fitting and alpha-peak detection.
"""

from __future__ import annotations

from . import peaks, psd
from .peaks import AlphaPeak, AperiodicFit, find_alpha_peak, fit_aperiodic, peak_series
from .psd import BANDS, Spectrum, band_power, relative_band_power, welch_psd

__all__ = [
    "BANDS",
    "AlphaPeak",
    "AperiodicFit",
    "Spectrum",
    "band_power",
    "find_alpha_peak",
    "fit_aperiodic",
    "peak_series",
    "peaks",
    "psd",
    "relative_band_power",
    "welch_psd",
]
