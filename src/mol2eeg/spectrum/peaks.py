r"""Finding the alpha peak, after removing the aperiodic background.

Reading a peak frequency off the raw PSD argmax is unreliable: an EEG spectrum
is the sum of a broadband aperiodic component (roughly :math:`1/f^\chi`) and a
small number of narrow-band peaks, and when a drug reduces oscillatory power the
argmax can jump to the low-frequency shoulder of the aperiodic part instead of
reporting "no peak".  That failure mode turns a true negative into a confident
wrong answer, so it is worth the extra fitting step.

Method (a deliberately small reimplementation of the FOOOF/specparam idea):

1. Fit :math:`\log_{10} P(f) = b - \chi \log_{10} f` by least squares over the
   fit range, iterating a few times while discarding points more than one
   robust standard deviation **above** the current fit.  Peaks live above the
   background, so trimming from above makes the fit converge on the floor.
2. Subtract the fit to obtain a flattened spectrum.
3. Find the largest local maximum of the flattened spectrum inside the search
   band, refine its location by a three-point parabolic interpolation, and
   estimate its width at half maximum.
4. Report the peak only if its flattened height clears
   ``min_prominence_db``; otherwise return ``found=False``.

The returned :class:`AlphaPeak` therefore distinguishes "the peak moved" from
"there is no longer a peak" -- the two things the dose slider needs to tell
apart.

Reference
---------
Donoghue T *et al.* (2020) Parameterizing neural power spectra into periodic and
aperiodic components. *Nat Neurosci* 23:1655-1665.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .psd import Spectrum, band_power

__all__ = ["AlphaPeak", "AperiodicFit", "find_alpha_peak", "fit_aperiodic", "peak_series"]


@dataclass(frozen=True)
class AperiodicFit:
    r"""Log-log linear fit of the aperiodic background.

    Attributes
    ----------
    offset
        Intercept :math:`b` of :math:`\\log_{10} P = b - \\chi \\log_{10} f`.
    exponent
        Aperiodic exponent :math:`\\chi` (positive for a falling spectrum).
    fit_range_hz
        The frequency range the fit was performed over.
    n_used
        Number of frequency bins surviving the robust trimming.
    """

    offset: float
    exponent: float
    fit_range_hz: tuple[float, float]
    n_used: int

    def evaluate(self, freqs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the fitted background (in linear power) at *freqs*."""
        f = np.asarray(freqs, dtype=np.float64)
        safe = np.where(f > 0, f, np.nan)
        return 10.0 ** (self.offset - self.exponent * np.log10(safe))


@dataclass(frozen=True)
class AlphaPeak:
    """A detected spectral peak.

    Attributes
    ----------
    found
        Whether a peak clearing ``min_prominence_db`` was found at all.  When
        ``False`` every other field is ``nan`` except ``band_power``.
    frequency_hz
        Peak frequency after parabolic refinement.
    power
        PSD value at the peak, in the units of the input spectrum.
    prominence_db
        Height of the peak above the fitted aperiodic background, in dB.
    bandwidth_hz
        Full width at half maximum of the flattened peak, Hz.
    band_power
        Integrated PSD over the search band, reported whether or not a discrete
        peak was found.
    aperiodic
        The background fit used.
    """

    found: bool
    frequency_hz: float
    power: float
    prominence_db: float
    bandwidth_hz: float
    band_power: float
    aperiodic: AperiodicFit | None = None


def fit_aperiodic(
    spectrum: Spectrum,
    *,
    fit_range_hz: tuple[float, float] = (2.0, 45.0),
    exclude_hz: tuple[float, float] | None = None,
    n_iterations: int = 3,
    column: int = 0,
) -> AperiodicFit:
    """Robustly fit the ``1/f`` background of one column of *spectrum*.

    Parameters
    ----------
    spectrum
        Input spectrum.
    fit_range_hz
        Frequency range used for the fit.
    exclude_hz
        Optional band to exclude outright (e.g. the alpha band).  Usually
        unnecessary -- the robust trimming handles peaks -- but useful when a
        peak is very broad.
    n_iterations
        Number of trim-and-refit iterations.
    column
        Which column of a 2-D ``psd`` to fit.
    """
    psd = spectrum.psd if spectrum.psd.ndim == 1 else spectrum.psd[:, column]
    f = spectrum.freqs
    mask = (f >= fit_range_hz[0]) & (f <= fit_range_hz[1]) & (f > 0) & (psd > 0)
    if exclude_hz is not None:
        mask &= ~((f >= exclude_hz[0]) & (f <= exclude_hz[1]))
    if mask.sum() < 4:
        raise ValueError(f"not enough positive PSD bins in {fit_range_hz} Hz to fit a background")

    log_f = np.log10(f[mask])
    log_p = np.log10(psd[mask])
    keep = np.ones_like(log_f, dtype=bool)

    offset, slope = 0.0, 0.0
    for _ in range(max(1, n_iterations)):
        design = np.column_stack([np.ones(keep.sum()), log_f[keep]])
        coef, *_ = np.linalg.lstsq(design, log_p[keep], rcond=None)
        offset, slope = float(coef[0]), float(coef[1])
        residual = log_p - (offset + slope * log_f)
        # Robust scale from the lower half of the residuals: peaks only push up.
        scale = float(np.std(residual[residual <= 0])) if np.any(residual <= 0) else 0.0
        if scale <= 0.0:
            break
        new_keep = residual <= scale
        if new_keep.sum() < 4 or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    return AperiodicFit(
        offset=offset,
        exponent=-slope,
        fit_range_hz=fit_range_hz,
        n_used=int(keep.sum()),
    )


def _parabolic_vertex(
    x: NDArray[np.float64], y: NDArray[np.float64], i: int
) -> tuple[float, float]:
    """Vertex of the parabola through three points centred on index *i*."""
    if i <= 0 or i >= len(x) - 1:
        return float(x[i]), float(y[i])
    y0, y1, y2 = float(y[i - 1]), float(y[i]), float(y[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if denom == 0.0:
        return float(x[i]), y1
    delta = 0.5 * (y0 - y2) / denom
    delta = float(np.clip(delta, -1.0, 1.0))
    step = float(x[i + 1] - x[i])
    return float(x[i]) + delta * step, y1 - 0.25 * (y0 - y2) * delta


def find_alpha_peak(
    spectrum: Spectrum,
    *,
    search_band_hz: tuple[float, float] = (6.0, 14.0),
    fit_range_hz: tuple[float, float] = (2.0, 45.0),
    min_prominence_db: float = 1.0,
    max_bandwidth_hz: float | None = None,
    column: int = 0,
) -> AlphaPeak:
    """Locate the alpha peak of one column of *spectrum*.

    Parameters
    ----------
    spectrum
        Input spectrum.
    search_band_hz
        Where to look for the peak.  Wider than the canonical 8-13 Hz alpha band
        because the whole point of the simulation is that drugs move the peak
        out of it.
    fit_range_hz
        Range for the aperiodic fit.
    min_prominence_db
        Minimum height above the background for a peak to count.  1 dB is
        deliberately permissive; raise it to be strict about what counts as a
        rhythm.
    max_bandwidth_hz
        Reject peaks whose flattened full width at half maximum exceeds this.
        A "peak" as wide as the search band is a broad hump, not a rhythm --
        which is exactly what a fully blocked pacemaker leaves behind -- and
        reporting its apex as an alpha frequency would be misleading.  ``None``
        disables the check.
    column
        Which column of a 2-D ``psd`` to analyse.

    Returns
    -------
    AlphaPeak
    """
    psd = spectrum.psd if spectrum.psd.ndim == 1 else spectrum.psd[:, column]
    f = spectrum.freqs
    bp_all = np.atleast_1d(band_power(spectrum, search_band_hz)).ravel()
    bp = float(bp_all[column if spectrum.psd.ndim > 1 else 0])

    try:
        aper = fit_aperiodic(spectrum, fit_range_hz=fit_range_hz, column=column)
    except ValueError:
        return AlphaPeak(False, np.nan, np.nan, np.nan, np.nan, bp, None)

    background = aper.evaluate(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        flat_db = 10.0 * np.log10(np.where(psd > 0, psd, np.nan) / background)
    flat_db = np.nan_to_num(flat_db, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)

    in_band = (f >= search_band_hz[0]) & (f <= search_band_hz[1])
    if not np.any(in_band):
        return AlphaPeak(False, np.nan, np.nan, np.nan, np.nan, bp, aper)

    idx = np.flatnonzero(in_band)
    local = idx[np.argmax(flat_db[idx])]
    height = float(flat_db[local])
    if not np.isfinite(height) or height < min_prominence_db:
        return AlphaPeak(False, np.nan, np.nan, np.nan, np.nan, bp, aper)

    f_peak, height_refined = _parabolic_vertex(f, flat_db, int(local))

    # FWHM of the flattened peak: walk out to half height on each side.
    half = height_refined / 2.0
    lo = hi = int(local)
    while lo > 0 and flat_db[lo] > half:
        lo -= 1
    while hi < len(f) - 1 and flat_db[hi] > half:
        hi += 1
    bandwidth = float(f[hi] - f[lo])

    if max_bandwidth_hz is not None and bandwidth > max_bandwidth_hz:
        return AlphaPeak(False, np.nan, np.nan, np.nan, bandwidth, bp, aper)

    return AlphaPeak(
        found=True,
        frequency_hz=float(f_peak),
        power=float(psd[local]),
        prominence_db=float(height_refined),
        bandwidth_hz=bandwidth,
        band_power=bp,
        aperiodic=aper,
    )


def peak_series(spectrum: Spectrum, **kwargs) -> list[AlphaPeak]:
    """Run :func:`find_alpha_peak` on every column of a 2-D spectrum."""
    n = 1 if spectrum.psd.ndim == 1 else spectrum.psd.shape[1]
    return [find_alpha_peak(spectrum, column=i, **kwargs) for i in range(n)]
