r"""The end-to-end pipeline: a compound and a dose in, an EEG spectrum out.

This module wires the six steps together:

1. structure  -- :mod:`mol2eeg.structures` (PDB, or ColabFold fallback)
2. docking    -- :mod:`mol2eeg.docking` (AutoDock Vina)
3. MD         -- :mod:`mol2eeg.md` (GROMACS stability check)
4. affinity   -- :mod:`mol2eeg.pharmacology` (Delta-G -> K_d -> occupancy -> gating)
5. biophysics -- :mod:`mol2eeg.models` (thalamic pacemaker + cortical column)
6. spectrum   -- :mod:`mol2eeg.spectrum` (Welch PSD, alpha peak)

Steps 1-3 are *offline*.  They need external binaries and network access, they
take hours, and their only output that the rest of the pipeline consumes is a
number: a binding free energy.  So they are run separately (see
``docs/pipeline.md``) and their results land in ``data/affinities.json``, which
is reconciled against the measured potencies in ``data/drugs.json``.  Everything
from step 4 onwards runs in milliseconds-to-seconds with no external
dependencies, which is what makes the interactive demo possible.

Two modes
---------
``mode="full"``
    Integrate the conductance-based thalamic model for this exact condition.
    Seconds per condition.  This is the reference.
``mode="lut"``
    Interpolate the precomputed thalamic response surface
    (:mod:`mol2eeg.models.lut`) and resynthesise the drive.  Milliseconds per
    condition, and what the browser demo uses.  The cortical model is still
    integrated in full.

``tests/test_pipeline.py`` checks that the two modes agree on the alpha peak
frequency to within the spectral resolution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .models.jansen_rit import JansenRitParams, simulate_cortex
from .models.lut import ThalamicFeatures, ThalamicLUT, load_lut, synthesise_drive
from .models.thalamic import ThalamicParams, default_params, simulate_thalamic
from .pharmacology.mapping import (
    ChannelModulation,
    modulation_for_cocktail,
    modulation_for_dose,
)
from .pharmacology.registry import get_drug
from .spectrum.peaks import AlphaPeak, find_alpha_peak
from .spectrum.psd import Spectrum, band_power, welch_psd

__all__ = ["Prediction", "SimulationSettings", "dose_response", "simulate"]

Mode = Literal["full", "lut"]


@dataclass(frozen=True)
class SimulationSettings:
    """Numerical settings shared by both modes.

    Attributes
    ----------
    duration_s
        Length of the analysed EEG segment, seconds.  Longer gives a finer
        spectrum; 16 s with 4 s Welch segments gives 0.25 Hz resolution and
        seven averaged segments.
    thalamic_dt_ms
        Integration step of the thalamic model, ms (``mode="full"`` only).
    thalamic_discard_ms
        Thalamic transient discarded, ms (``mode="full"`` only).
    cortical_dt_s
        Integration step of the cortical column, s.
    cortical_discard_s
        Cortical transient discarded, s.
    nperseg_s
        Welch segment length, seconds.
    search_band_hz
        Band searched for the alpha peak.
    min_prominence_db
        Minimum prominence above the aperiodic background for a peak to count.
    max_bandwidth_hz
        Peaks wider than this are rejected as broad humps rather than rhythms;
        see :func:`mol2eeg.spectrum.peaks.find_alpha_peak`.
    seed
        Base random seed.  The thalamic and cortical models are seeded
        deterministically from it, so a given condition always gives the same
        spectrum.
    """

    duration_s: float = 16.0
    thalamic_dt_ms: float = 0.05
    thalamic_discard_ms: float = 1500.0
    cortical_dt_s: float = 1e-3
    cortical_discard_s: float = 2.0
    nperseg_s: float = 4.0
    search_band_hz: tuple[float, float] = (6.0, 14.0)
    min_prominence_db: float = 1.0
    max_bandwidth_hz: float | None = 5.0
    seed: int = 0


@dataclass
class Prediction:
    """Everything the pipeline computed for one condition.

    Attributes
    ----------
    label
        Human-readable description of the condition.
    concentration_m
        Free concentration(s) used, molar.  A mapping for cocktails.
    modulation
        The gating handles this dose produced.
    features
        Reduced thalamic drive description (always populated, in both modes).
    spectrum
        The EEG power spectral density.
    peak
        The detected alpha peak.
    eeg
        The simulated EEG trace, mV.
    drive
        The thalamic drive trace actually used.
    mode
        Which thalamic path was taken.
    confidence
        Weakest confidence grade of the pharmacology used -- ``"high"``,
        ``"medium"`` or ``"low"``.
    caveats
        Human-readable notes about the weakest links, suitable for printing
        under a figure.
    """

    label: str
    concentration_m: float | Mapping[str, float]
    modulation: ChannelModulation
    features: ThalamicFeatures
    spectrum: Spectrum
    peak: AlphaPeak
    eeg: NDArray[np.float64]
    drive: NDArray[np.float64]
    mode: Mode
    confidence: str = "high"
    caveats: tuple[str, ...] = ()
    settings: SimulationSettings = field(default_factory=SimulationSettings)

    @property
    def alpha_frequency_hz(self) -> float:
        """Alpha peak frequency, or ``nan`` when no peak was detected."""
        return self.peak.frequency_hz if self.peak.found else float("nan")

    @property
    def alpha_power(self) -> float:
        """Integrated power in the alpha search band."""
        return float(self.peak.band_power)

    def band_powers(self) -> dict[str, float]:
        """Integrated power in each canonical EEG band."""
        from .spectrum.psd import BANDS

        return {k: float(band_power(self.spectrum, k)) for k in BANDS}

    def summary(self) -> str:
        """One-line textual summary."""
        if self.peak.found:
            peak_txt = (
                f"alpha {self.peak.frequency_hz:.2f} Hz "
                f"(+{self.peak.prominence_db:.1f} dB, "
                f"FWHM {self.peak.bandwidth_hz:.1f} Hz)"
            )
        else:
            peak_txt = "no alpha peak detected"
        return (
            f"{self.label}: {peak_txt}; band power {self.alpha_power:.3g}; "
            f"g_h x{self.modulation.g_h_scale:.3f}, "
            f"dV1/2 {self.modulation.h_v_half_shift:+.1f} mV, "
            f"g_T x{self.modulation.g_t_scale:.3f} "
            f"[confidence: {self.confidence}]"
        )


def _thalamic_drive_full(
    modulation: ChannelModulation,
    settings: SimulationSettings,
    thalamic_params: ThalamicParams | None,
) -> tuple[NDArray[np.float64], float]:
    """Integrate the conductance-based thalamic model for one condition."""
    base = thalamic_params or default_params()
    params = base.with_modulation(modulation)
    result = simulate_thalamic(
        params,
        duration_ms=settings.duration_s * 1000.0 + settings.cortical_discard_s * 1000.0,
        dt_ms=settings.thalamic_dt_ms,
        discard_ms=settings.thalamic_discard_ms,
        record_dt_ms=settings.cortical_dt_s * 1000.0,
        seed=settings.seed + 1,
    )
    return result.drive[:, 0], result.sampling_rate_hz


def _thalamic_drive_lut(
    modulation: ChannelModulation,
    settings: SimulationSettings,
    lut: ThalamicLUT,
) -> tuple[NDArray[np.float64], float, ThalamicFeatures]:
    """Interpolate the response surface and resynthesise a drive."""
    features = lut.for_modulation(modulation)
    fs = 1.0 / settings.cortical_dt_s
    drive = synthesise_drive(
        features,
        duration_s=settings.duration_s + settings.cortical_discard_s,
        fs_hz=fs,
        seed=settings.seed + 1,
    )
    return drive, fs, features


def simulate(
    drug: str | None = None,
    concentration_m: float = 0.0,
    *,
    cocktail: Mapping[str, float] | None = None,
    modulation: ChannelModulation | None = None,
    mode: Mode = "full",
    settings: SimulationSettings | None = None,
    thalamic_params: ThalamicParams | None = None,
    cortical_params: JansenRitParams | None = None,
    lut: ThalamicLUT | None = None,
    targets: Sequence[str] | None = None,
    label: str | None = None,
) -> Prediction:
    """Run the pipeline for one pharmacological condition.

    Exactly one of *drug*, *cocktail* or *modulation* determines the condition;
    passing none gives the drug-free control.

    Parameters
    ----------
    drug
        Drug name from the registry.
    concentration_m
        Free concentration at the channel, molar.
    cocktail
        Mapping of drug name to concentration, for combinations.
    modulation
        A pre-built :class:`ChannelModulation`, bypassing the pharmacology layer
        entirely.  Useful for exploring gating space directly.
    mode
        ``"full"`` integrates the thalamic model; ``"lut"`` interpolates it.
    settings
        Numerical settings.
    thalamic_params, cortical_params
        Override the calibrated model parameters.
    lut
        Lookup table to use in ``mode="lut"``.  Defaults to the bundled one.
    targets
        Restrict the drug's effects to these targets.
    label
        Override the auto-generated condition label.

    Returns
    -------
    Prediction

    Examples
    --------
    >>> p = simulate("ivabradine", 1e-5, mode="lut")   # doctest: +SKIP
    >>> print(p.summary())                             # doctest: +SKIP
    """
    settings = settings or SimulationSettings()

    n_given = sum(x is not None for x in (drug, cocktail, modulation))
    if n_given > 1:
        raise ValueError("pass at most one of drug=, cocktail=, modulation=")

    caveats: tuple[str, ...] = ()
    conc: float | Mapping[str, float] = concentration_m

    if modulation is not None:
        mod = modulation
        auto_label = "custom modulation"
        conc = float("nan")
    elif cocktail is not None:
        mod = modulation_for_cocktail(cocktail, targets=targets)
        parts = ", ".join(f"{k} {v * 1e6:.3g} uM" for k, v in cocktail.items())
        auto_label = f"cocktail ({parts})"
        conc = dict(cocktail)
        for name in cocktail:
            caveats += get_drug(name).caveats(targets)
    elif drug is not None:
        mod = modulation_for_dose(drug, concentration_m, targets=targets)
        d = get_drug(drug)
        auto_label = f"{d.display_name} {concentration_m * 1e6:.4g} uM"
        caveats = d.caveats(targets)
    else:
        mod = ChannelModulation()
        auto_label = "control (drug-free)"
        conc = 0.0

    # --- step 5: biophysics -------------------------------------------------
    if mode == "lut":
        table = lut if lut is not None else load_lut()
        drive, fs, features = _thalamic_drive_lut(mod, settings, table)
    elif mode == "full":
        drive, fs = _thalamic_drive_full(mod, settings, thalamic_params)
        from .models.lut import extract_features

        features = extract_features(drive, fs)
    else:  # pragma: no cover
        raise ValueError(f"mode must be 'full' or 'lut', got {mode!r}")

    cortex = simulate_cortex(
        drive,
        params=cortical_params or JansenRitParams(),
        dt_s=settings.cortical_dt_s,
        drive_dt_s=1.0 / fs,
        discard_s=settings.cortical_discard_s,
        seed=settings.seed + 2,
    )

    # --- step 6: spectrum ---------------------------------------------------
    nperseg = round(settings.nperseg_s * cortex.sampling_rate_hz)
    spectrum = welch_psd(cortex.eeg[:, 0], cortex.sampling_rate_hz, nperseg=nperseg)
    peak = find_alpha_peak(
        spectrum,
        search_band_hz=settings.search_band_hz,
        min_prominence_db=settings.min_prominence_db,
        max_bandwidth_hz=settings.max_bandwidth_hz,
    )

    return Prediction(
        label=label or auto_label,
        concentration_m=conc,
        modulation=mod,
        features=features,
        spectrum=spectrum,
        peak=peak,
        eeg=cortex.eeg[:, 0],
        drive=np.asarray(drive, dtype=np.float64).ravel(),
        mode=mode,
        confidence=mod.confidence,
        caveats=caveats,
        settings=settings,
    )


def dose_response(
    drug: str,
    concentrations_m: Sequence[float],
    *,
    mode: Mode = "lut",
    include_control: bool = True,
    **kwargs,
) -> list[Prediction]:
    """Run the pipeline across a concentration ladder.

    Parameters
    ----------
    drug
        Drug name.
    concentrations_m
        Concentrations in molar, e.g. from
        :func:`mol2eeg.pharmacology.mapping.logspace_doses`.
    mode
        ``"lut"`` by default -- a dose-response curve is many conditions and the
        interpolated path is three orders of magnitude faster.
    include_control
        Prepend the drug-free condition.
    **kwargs
        Forwarded to :func:`simulate`.

    Returns
    -------
    list of Prediction
        One per concentration, in the order given.
    """
    out: list[Prediction] = []
    if include_control:
        out.append(simulate(mode=mode, **kwargs))
    for c in concentrations_m:
        out.append(simulate(drug, float(c), mode=mode, **kwargs))
    return out
