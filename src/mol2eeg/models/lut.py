r"""Precomputed thalamic response surface, and its trilinear interpolator.

Integrating a thirteen-state conductance-based pair at 20 kHz takes seconds per
condition.  That is fine for a batch analysis and far too slow for a slider the
user drags.  So the expensive half of the pipeline is tabulated once, over a
grid of the three pharmacological handles, and reduced to a handful of numbers
per grid point:

=================  ==================================================
``f0_hz``          dominant frequency of the thalamic drive
``amplitude``      standard deviation of the drive, natural units
``mean``           time-average of the drive
``h2``, ``h3``     amplitude of the 2nd and 3rd harmonics, relative to
                   the fundamental
``phi2``, ``phi3`` their phases relative to the fundamental, radians
``osc_index``      fraction of 1-60 Hz drive power within +/-1 Hz of
                   ``f0_hz`` or of its first two harmonics -- how
                   rhythmic the drive is at all
=================  ==================================================

From those, a drive waveform is resynthesised as

.. math::

   d(t) = \mathrm{amp}\Big[
       \kappa\,\big(\cos\omega t + h_2\cos(2\omega t + \varphi_2)
                    + h_3\cos(3\omega t + \varphi_3)\big)
       \;+\; \sqrt{1 - \mathrm{osc}}\;\xi(t)\Big]

with :math:`\kappa` chosen so the deterministic part carries a fraction
``osc_index`` of the variance.  Three harmonics are kept because the thalamic
drive is burst-like rather than sinusoidal, and those harmonics are what put
the realistic 20 Hz and 30 Hz shoulders into the simulated spectrum.

The resynthesised drive feeds the same :mod:`~mol2eeg.models.jansen_rit` column
as the full pipeline, so the cortical half is never approximated.  The browser
demo in ``web/`` ships this table as JSON and runs a direct JavaScript port of
the interpolator and the column -- ``tests/test_lut.py`` checks the Python and
JavaScript resyntheses agree.

Build the table with ``python scripts/build_lut.py``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "FEATURE_NAMES",
    "ThalamicFeatures",
    "ThalamicLUT",
    "extract_features",
    "load_lut",
    "synthesise_drive",
]

#: Order of the per-grid-point feature vector.  The JSON file and the
#: JavaScript port both rely on this order.
FEATURE_NAMES: tuple[str, ...] = (
    "f0_hz",
    "amplitude",
    "mean",
    "h2",
    "h3",
    "phi2",
    "phi3",
    "osc_index",
)


@dataclass(frozen=True)
class ThalamicFeatures:
    """Reduced description of one thalamic drive signal."""

    f0_hz: float
    amplitude: float
    mean: float
    h2: float
    h3: float
    phi2: float
    phi3: float
    osc_index: float

    def as_array(self) -> NDArray[np.float64]:
        """Feature vector in :data:`FEATURE_NAMES` order."""
        return np.array([getattr(self, k) for k in FEATURE_NAMES], dtype=np.float64)

    @classmethod
    def from_array(cls, v: Sequence[float]) -> ThalamicFeatures:
        """Inverse of :meth:`as_array`."""
        return cls(**{k: float(x) for k, x in zip(FEATURE_NAMES, v, strict=True)})


def extract_features(
    drive: NDArray[np.float64],
    fs_hz: float,
    *,
    search_band_hz: tuple[float, float] = (3.0, 25.0),
    power_band_hz: tuple[float, float] = (1.0, 60.0),
    peak_halfwidth_hz: float = 1.0,
    min_amplitude: float = 1e-6,
) -> ThalamicFeatures:
    r"""Reduce a thalamic drive trace to a :class:`ThalamicFeatures` record.

    Parameters
    ----------
    drive
        One drive trace, shape ``(T,)``.
    fs_hz
        Sampling rate, Hz.
    search_band_hz
        Band in which the fundamental is sought.
    power_band_hz
        Band used as the denominator of ``osc_index``.
    peak_halfwidth_hz
        Half-width of the windows around ``f0``, ``2*f0`` and ``3*f0`` whose
        summed power is the numerator of ``osc_index``.
    min_amplitude
        Below this standard deviation the drive is treated as silent and a
        zeroed record with ``f0_hz = nan`` is returned.

    Notes
    -----
    Harmonic amplitudes and phases are obtained by direct projection onto
    :math:`e^{-i k \\omega t}` rather than by reading FFT bins, so a
    fundamental that falls between bins is handled without leakage error.
    """
    x = np.asarray(drive, dtype=np.float64).ravel()
    n = x.size
    mean = float(x.mean())
    centred = x - mean
    amplitude = float(centred.std())
    if amplitude < min_amplitude or n < 16:
        return ThalamicFeatures(np.nan, 0.0, mean, 0.0, 0.0, 0.0, 0.0, 0.0)

    window = np.hanning(n)
    spec = np.fft.rfft(centred * window)
    freqs = np.fft.rfftfreq(n, 1.0 / fs_hz)
    power = spec.real**2 + spec.imag**2

    band = (freqs >= search_band_hz[0]) & (freqs <= search_band_hz[1])
    if not np.any(band):
        return ThalamicFeatures(np.nan, amplitude, mean, 0.0, 0.0, 0.0, 0.0, 0.0)
    idx = np.flatnonzero(band)
    peak = idx[int(np.argmax(power[idx]))]

    # Parabolic refinement of the fundamental on the log-power spectrum.
    f0 = float(freqs[peak])
    if 0 < peak < len(freqs) - 1:
        y0, y1, y2 = (float(np.log(max(power[peak + d], 1e-300))) for d in (-1, 0, 1))
        denom = y0 - 2.0 * y1 + y2
        if denom != 0.0:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
            f0 += delta * float(freqs[1] - freqs[0])
    f0 = max(f0, 1e-3)

    # ``osc_index`` counts the fundamental AND its first two harmonics as
    # rhythmic.  The thalamic drive is a burst train, not a sinusoid, so a
    # large part of its periodic power sits at 2*f0 and 3*f0; attributing that
    # to the broadband residual would make the resynthesised drive far noisier
    # than the signal it stands for.
    ref = (freqs >= power_band_hz[0]) & (freqs <= power_band_hz[1])
    near = np.zeros_like(ref)
    for harmonic in (1, 2, 3):
        near |= ref & (np.abs(freqs - harmonic * f0) <= peak_halfwidth_hz)
    denom_p = float(power[ref].sum())
    osc_index = float(power[near].sum() / denom_p) if denom_p > 0 else 0.0
    osc_index = float(np.clip(osc_index, 0.0, 1.0))

    # Direct projection onto the first three harmonics.
    t = np.arange(n, dtype=np.float64) / fs_hz
    coeffs = []
    for k in (1, 2, 3):
        phasor = np.exp(-2j * np.pi * k * f0 * t)
        coeffs.append(2.0 * np.sum(centred * window * phasor) / np.sum(window))
    c1, c2, c3 = coeffs
    a1 = abs(c1)
    if a1 < 1e-12:
        return ThalamicFeatures(f0, amplitude, mean, 0.0, 0.0, 0.0, 0.0, osc_index)
    phi1 = float(np.angle(c1))
    return ThalamicFeatures(
        f0_hz=f0,
        amplitude=amplitude,
        mean=mean,
        h2=float(abs(c2) / a1),
        h3=float(abs(c3) / a1),
        phi2=float(np.angle(c2) - 2.0 * phi1),
        phi3=float(np.angle(c3) - 3.0 * phi1),
        osc_index=osc_index,
    )


def synthesise_drive(
    features: ThalamicFeatures,
    *,
    duration_s: float,
    fs_hz: float = 1000.0,
    seed: int | None = 0,
    noise_bandwidth_hz: float = 60.0,
) -> NDArray[np.float64]:
    """Resynthesise a drive trace from its reduced features.

    The returned signal has standard deviation ``features.amplitude`` and the
    same units as :attr:`mol2eeg.models.thalamic.ThalamicResult.drive`, so it
    can be handed straight to :func:`mol2eeg.models.jansen_rit.simulate_cortex`.

    Parameters
    ----------
    features
        Feature record, typically from :meth:`ThalamicLUT.interpolate`.
    duration_s
        Length of the synthesised trace, seconds.
    fs_hz
        Sampling rate, Hz.  Must match the cortical model's step.
    seed
        Seed for the non-rhythmic component.
    noise_bandwidth_hz
        The non-rhythmic residual is low-passed at this frequency so it stands
        in for broadband thalamic firing rather than for numerical white noise.
    """
    n = round(duration_s * fs_hz)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if features.amplitude <= 0.0 or not np.isfinite(features.f0_hz):
        return np.zeros(n, dtype=np.float64)

    t = np.arange(n, dtype=np.float64) / fs_hz
    w = 2.0 * np.pi * features.f0_hz
    periodic = (
        np.cos(w * t)
        + features.h2 * np.cos(2.0 * w * t + features.phi2)
        + features.h3 * np.cos(3.0 * w * t + features.phi3)
    )
    sd = periodic.std()
    periodic = periodic / sd if sd > 1e-12 else periodic

    osc = float(np.clip(features.osc_index, 0.0, 1.0))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    if noise_bandwidth_hz < fs_hz / 2.0:
        spec = np.fft.rfft(noise)
        spec[np.fft.rfftfreq(n, 1.0 / fs_hz) > noise_bandwidth_hz] = 0.0
        noise = np.fft.irfft(spec, n=n)
        nsd = noise.std()
        noise = noise / nsd if nsd > 1e-12 else noise

    # Split the variance: a fraction ``osc`` rhythmic, the rest broadband.
    signal = np.sqrt(osc) * periodic + np.sqrt(max(0.0, 1.0 - osc)) * noise
    sd = signal.std()
    if sd > 1e-12:
        signal = signal / sd
    return features.amplitude * signal


@dataclass(frozen=True)
class ThalamicLUT:
    """A tabulated thalamic response surface with trilinear interpolation.

    Attributes
    ----------
    g_h_scale, h_v_half_shift, g_t_scale
        The three monotonically increasing grid axes.
    table
        Features, shape ``(len(g_h), len(dv), len(g_t), len(FEATURE_NAMES))``.
    metadata
        Provenance: package version, simulation settings, build timestamp.
    """

    g_h_scale: NDArray[np.float64]
    h_v_half_shift: NDArray[np.float64]
    g_t_scale: NDArray[np.float64]
    table: NDArray[np.float64]
    metadata: Mapping[str, object]

    @property
    def shape(self) -> tuple[int, int, int]:
        """Grid shape ``(n_gh, n_dv, n_gt)``."""
        return self.table.shape[:3]

    def _axis_weights(self, axis: NDArray[np.float64], value: float) -> tuple[int, int, float]:
        """Return ``(i0, i1, w)`` such that ``x ~ (1-w)*axis[i0] + w*axis[i1]``.

        Values outside the grid are clamped to the nearest edge rather than
        extrapolated: the surface is only trustworthy where it was computed.
        """
        if value <= axis[0]:
            return 0, 0, 0.0
        if value >= axis[-1]:
            last = len(axis) - 1
            return last, last, 0.0
        i1 = int(np.searchsorted(axis, value))
        i0 = i1 - 1
        span = axis[i1] - axis[i0]
        w = 0.0 if span == 0 else float((value - axis[i0]) / span)
        return i0, i1, w

    def interpolate(
        self,
        g_h_scale: float,
        h_v_half_shift: float,
        g_t_scale: float,
    ) -> ThalamicFeatures:
        """Trilinearly interpolate the feature vector at one point.

        ``phi2``/``phi3`` are interpolated as unit vectors (circular mean) and
        ``f0_hz`` is interpolated only across grid points where a fundamental
        was actually found -- a plain linear average would otherwise drag the
        frequency towards ``nan`` or towards a silent neighbour.
        """
        ih0, ih1, wh = self._axis_weights(self.g_h_scale, g_h_scale)
        iv0, iv1, wv = self._axis_weights(self.h_v_half_shift, h_v_half_shift)
        it0, it1, wt = self._axis_weights(self.g_t_scale, g_t_scale)

        corners: list[tuple[float, NDArray[np.float64]]] = []
        for i, wi in ((ih0, 1.0 - wh), (ih1, wh)):
            if wi == 0.0 and ih0 != ih1:
                continue
            for j, wj in ((iv0, 1.0 - wv), (iv1, wv)):
                if wj == 0.0 and iv0 != iv1:
                    continue
                for k, wk in ((it0, 1.0 - wt), (it1, wt)):
                    if wk == 0.0 and it0 != it1:
                        continue
                    corners.append((wi * wj * wk, self.table[i, j, k]))
        if not corners:
            corners = [(1.0, self.table[ih0, iv0, it0])]

        total = sum(w for w, _ in corners) or 1.0
        acc = dict.fromkeys(FEATURE_NAMES, 0.0)
        # Phase: accumulate as vectors weighted by harmonic amplitude.
        vec2 = 0j
        vec3 = 0j
        f_weight = 0.0
        f_acc = 0.0
        for w, vals in corners:
            w = w / total
            rec = ThalamicFeatures.from_array(vals)
            for key in ("amplitude", "mean", "h2", "h3", "osc_index"):
                acc[key] += w * getattr(rec, key)
            vec2 += w * rec.h2 * np.exp(1j * rec.phi2)
            vec3 += w * rec.h3 * np.exp(1j * rec.phi3)
            if np.isfinite(rec.f0_hz):
                f_acc += w * rec.f0_hz
                f_weight += w
        acc["f0_hz"] = f_acc / f_weight if f_weight > 0 else float("nan")
        acc["phi2"] = float(np.angle(vec2)) if abs(vec2) > 1e-12 else 0.0
        acc["phi3"] = float(np.angle(vec3)) if abs(vec3) > 1e-12 else 0.0
        return ThalamicFeatures(**acc)

    def for_modulation(self, modulation) -> ThalamicFeatures:
        """Interpolate at the point described by a ``ChannelModulation``."""
        return self.interpolate(
            modulation.g_h_scale, modulation.h_v_half_shift, modulation.g_t_scale
        )

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable representation (the format shipped to the browser)."""
        return {
            "format": "mol2eeg-thalamic-lut/1",
            "feature_names": list(FEATURE_NAMES),
            "axes": {
                "g_h_scale": self.g_h_scale.tolist(),
                "h_v_half_shift": self.h_v_half_shift.tolist(),
                "g_t_scale": self.g_t_scale.tolist(),
            },
            "table": np.where(np.isfinite(self.table), self.table, None).tolist(),
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | Path) -> None:
        """Write the table as JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ThalamicLUT:
        """Inverse of :meth:`to_dict`."""
        fmt = payload.get("format")
        if fmt != "mol2eeg-thalamic-lut/1":
            raise ValueError(f"unsupported LUT format {fmt!r}")
        names = tuple(payload["feature_names"])  # type: ignore[index]
        if names != FEATURE_NAMES:
            raise ValueError(
                f"LUT feature order {names} does not match this version's {FEATURE_NAMES}"
            )
        axes = payload["axes"]  # type: ignore[index]
        table = np.array(
            [
                [
                    [[np.nan if v is None else float(v) for v in cell] for cell in row]
                    for row in plane
                ]
                for plane in payload["table"]
            ],  # type: ignore[index]
            dtype=np.float64,
        )
        return cls(
            g_h_scale=np.asarray(axes["g_h_scale"], dtype=np.float64),  # type: ignore[index]
            h_v_half_shift=np.asarray(axes["h_v_half_shift"], dtype=np.float64),  # type: ignore[index]
            g_t_scale=np.asarray(axes["g_t_scale"], dtype=np.float64),  # type: ignore[index]
            table=table,
            metadata=dict(payload.get("metadata", {})),  # type: ignore[arg-type]
        )

    @classmethod
    def load(cls, path: str | Path) -> ThalamicLUT:
        """Read a table from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def load_lut() -> ThalamicLUT:
    """Load the lookup table bundled with the package (cached).

    Raises
    ------
    FileNotFoundError
        If the package was installed without a built table.  Run
        ``python scripts/build_lut.py`` to generate one.
    """
    resource = resources.files("mol2eeg.data").joinpath("thalamic_lut.json")
    if not resource.is_file():
        raise FileNotFoundError(
            "no bundled thalamic LUT found. Build one with "
            "`python scripts/build_lut.py`, or use pipeline mode 'full' which "
            "does not need it."
        )
    with resource.open("r", encoding="utf-8") as fh:
        return ThalamicLUT.from_dict(json.load(fh))
