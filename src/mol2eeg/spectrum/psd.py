r"""Step 6: power spectral density of the simulated EEG.

A thin, dependency-light Welch estimator plus the band-power helpers the rest
of the package needs.  SciPy's :func:`scipy.signal.welch` is used when SciPy is
available (it is a hard dependency, so normally it is); the pure-NumPy fallback
exists so the module can be vendored into the browser-side reference tests and
so the JavaScript implementation in ``web/`` can be checked against something
with no hidden normalisation conventions.

Conventions
-----------
* One-sided spectrum, density scaling (units of signal^2 / Hz).
* Hann window, 50 % overlap, segments detrended by subtracting the mean.
* Input may be ``(T,)`` or ``(T, N)``; the result is ``(F,)`` or ``(F, N)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["BANDS", "Spectrum", "band_power", "relative_band_power", "welch_psd"]

#: Canonical EEG frequency bands, Hz.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass
class Spectrum:
    """A one-sided power spectral density.

    Attributes
    ----------
    freqs
        Frequency axis, Hz, shape ``(F,)``.
    psd
        Power spectral density, shape ``(F,)`` or ``(F, N)``.
    fs
        Sampling rate of the source signal, Hz.
    nperseg
        Welch segment length in samples.
    """

    freqs: NDArray[np.float64]
    psd: NDArray[np.float64]
    fs: float
    nperseg: int

    @property
    def resolution_hz(self) -> float:
        """Frequency resolution of the estimate, Hz."""
        return self.fs / self.nperseg

    def band_power(self, band: str | tuple[float, float]) -> NDArray[np.float64]:
        """Integrated power in a named band or an explicit ``(low, high)`` range."""
        return band_power(self, band)

    def restrict(self, low_hz: float, high_hz: float) -> Spectrum:
        """Return a copy restricted to ``[low_hz, high_hz]``."""
        mask = (self.freqs >= low_hz) & (self.freqs <= high_hz)
        return Spectrum(
            freqs=self.freqs[mask],
            psd=self.psd[mask],
            fs=self.fs,
            nperseg=self.nperseg,
        )


def _welch_numpy(
    x: NDArray[np.float64], fs: float, nperseg: int, noverlap: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pure-NumPy Welch estimator, density-scaled, Hann window."""
    step = nperseg - noverlap
    n_seg = 1 + (x.shape[0] - nperseg) // step
    if n_seg < 1:
        raise ValueError(f"signal of length {x.shape[0]} is shorter than nperseg={nperseg}")
    window = np.hanning(nperseg + 1)[:-1]  # periodic Hann, matches scipy's sym=False
    scale = 1.0 / (fs * np.sum(window**2))

    acc = np.zeros((nperseg // 2 + 1, x.shape[1]), dtype=np.float64)
    for s in range(n_seg):
        seg = x[s * step : s * step + nperseg]
        seg = seg - seg.mean(axis=0, keepdims=True)
        spec = np.fft.rfft(seg * window[:, None], axis=0)
        acc += (spec.real**2 + spec.imag**2) * scale
    acc /= n_seg
    # One-sided: double everything except DC and (for even nperseg) Nyquist.
    acc[1:-1] *= 2.0
    if nperseg % 2:
        acc[-1] *= 2.0
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    return freqs, acc


def welch_psd(
    signal: NDArray[np.float64],
    fs: float,
    *,
    nperseg: int | None = None,
    noverlap: int | None = None,
    use_scipy: bool = True,
) -> Spectrum:
    """Welch power spectral density of *signal*.

    Parameters
    ----------
    signal
        Shape ``(T,)`` or ``(T, N)``.  Columns are treated as independent
        channels/realisations.
    fs
        Sampling rate, Hz.
    nperseg
        Segment length in samples.  Defaults to 4 s worth of samples, capped at
        the signal length -- 4 s gives 0.25 Hz resolution, enough to place an
        alpha peak to within a fraction of a hertz.
    noverlap
        Overlap in samples.  Defaults to ``nperseg // 2``.
    use_scipy
        Use :func:`scipy.signal.welch` if importable.  Set ``False`` to force
        the NumPy path (used by the cross-check test against the JavaScript
        implementation).

    Returns
    -------
    Spectrum
    """
    x = np.asarray(signal, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"signal must be 1-D or 2-D, got shape {x.shape}")

    if nperseg is None:
        nperseg = min(round(4.0 * fs), x.shape[0])
    nperseg = int(min(nperseg, x.shape[0]))
    if noverlap is None:
        noverlap = nperseg // 2
    noverlap = int(min(noverlap, nperseg - 1))

    if use_scipy:
        try:
            from scipy import signal as _sig

            freqs, psd = _sig.welch(
                x,
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
                window="hann",
                detrend="constant",
                scaling="density",
                axis=0,
            )
        except ImportError:  # pragma: no cover - scipy is a hard dependency
            freqs, psd = _welch_numpy(x, fs, nperseg, noverlap)
    else:
        freqs, psd = _welch_numpy(x, fs, nperseg, noverlap)

    psd = np.asarray(psd, dtype=np.float64)
    if squeeze:
        psd = psd[:, 0]
    return Spectrum(freqs=np.asarray(freqs, dtype=np.float64), psd=psd, fs=fs, nperseg=nperseg)


def band_power(spectrum: Spectrum, band: str | tuple[float, float]) -> NDArray[np.float64]:
    """Integrate the PSD over a band using the trapezoidal rule.

    Parameters
    ----------
    spectrum
        A :class:`Spectrum`.
    band
        Either a key of :data:`BANDS` or an explicit ``(low_hz, high_hz)`` pair.
    """
    if isinstance(band, str):
        if band not in BANDS:
            raise KeyError(f"unknown band {band!r}; choose from {sorted(BANDS)}")
        low, high = BANDS[band]
    else:
        low, high = band
    mask = (spectrum.freqs >= low) & (spectrum.freqs <= high)
    if not np.any(mask):
        shape = spectrum.psd.shape[1:] if spectrum.psd.ndim > 1 else ()
        return np.zeros(shape, dtype=np.float64)
    return np.trapezoid(spectrum.psd[mask], spectrum.freqs[mask], axis=0)


def relative_band_power(
    spectrum: Spectrum,
    band: str | tuple[float, float],
    reference: tuple[float, float] = (1.0, 45.0),
) -> NDArray[np.float64]:
    """Band power as a fraction of the power in *reference*."""
    total = band_power(spectrum, reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, band_power(spectrum, band) / total, 0.0)
