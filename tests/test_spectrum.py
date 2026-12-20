"""Power spectra, aperiodic background fitting, and alpha-peak detection."""

from __future__ import annotations

import numpy as np
import pytest

from mol2eeg.spectrum import peaks, psd


def synthetic_eeg(
    *,
    fs: float = 1000.0,
    seconds: float = 24.0,
    peak_hz: float = 10.0,
    peak_amplitude: float = 1.0,
    exponent: float = 1.6,
    seed: int = 0,
) -> np.ndarray:
    """Build a 1/f^chi background plus one narrow-band oscillation.

    Built in the frequency domain so the ground truth -- the peak frequency and
    the aperiodic exponent -- is known exactly.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    amplitude = np.zeros_like(freqs)
    amplitude[1:] = freqs[1:] ** (-exponent / 2.0)
    phase = rng.uniform(0, 2 * np.pi, freqs.size)
    spectrum = amplitude * np.exp(1j * phase)
    signal = np.fft.irfft(spectrum, n=n)
    signal /= signal.std()
    t = np.arange(n) / fs
    envelope = 1.0 + 0.3 * np.sin(2 * np.pi * 0.2 * t)
    return signal + peak_amplitude * envelope * np.sin(2 * np.pi * peak_hz * t)


class TestWelch:
    def test_scipy_and_numpy_paths_agree(self):
        x = synthetic_eeg(seconds=12.0)
        a = psd.welch_psd(x, 1000.0, nperseg=2048, use_scipy=True)
        b = psd.welch_psd(x, 1000.0, nperseg=2048, use_scipy=False)
        assert np.allclose(a.freqs, b.freqs)
        assert np.allclose(a.psd, b.psd, rtol=1e-9, atol=1e-12)

    def test_parseval_like_normalisation(self):
        """Integrating the density must recover the signal variance."""
        rng = np.random.default_rng(1)
        x = rng.standard_normal(60000)
        spectrum = psd.welch_psd(x, 1000.0, nperseg=4096)
        total = np.trapezoid(spectrum.psd, spectrum.freqs)
        assert total == pytest.approx(x.var(), rel=0.05)

    def test_a_pure_tone_lands_in_the_right_bin(self):
        fs, f0 = 1000.0, 12.0
        t = np.arange(int(20 * fs)) / fs
        spectrum = psd.welch_psd(np.sin(2 * np.pi * f0 * t), fs, nperseg=4096)
        assert spectrum.freqs[int(np.argmax(spectrum.psd))] == pytest.approx(f0, abs=0.3)

    def test_shapes_for_one_and_many_channels(self):
        x = synthetic_eeg(seconds=8.0)
        assert psd.welch_psd(x, 1000.0, nperseg=1024).psd.ndim == 1
        two = psd.welch_psd(np.column_stack([x, x]), 1000.0, nperseg=1024)
        assert two.psd.shape[1] == 2
        assert np.allclose(two.psd[:, 0], two.psd[:, 1])

    def test_resolution_reporting(self):
        spectrum = psd.welch_psd(synthetic_eeg(seconds=8.0), 1000.0, nperseg=4000)
        assert spectrum.resolution_hz == pytest.approx(0.25)

    def test_band_power_rejects_unknown_names(self):
        spectrum = psd.welch_psd(synthetic_eeg(seconds=8.0), 1000.0, nperseg=1024)
        with pytest.raises(KeyError, match="unknown band"):
            psd.band_power(spectrum, "epsilon")

    def test_alpha_band_dominates_for_an_alpha_signal(self):
        spectrum = psd.welch_psd(synthetic_eeg(peak_hz=10.0), 1000.0, nperseg=4096)
        powers = {name: float(psd.band_power(spectrum, name)) for name in psd.BANDS}
        assert max(powers, key=powers.get) == "alpha"

    def test_relative_band_power_is_a_fraction(self):
        spectrum = psd.welch_psd(synthetic_eeg(), 1000.0, nperseg=4096)
        rel = float(psd.relative_band_power(spectrum, "alpha"))
        assert 0.0 < rel < 1.0

    def test_restrict_keeps_only_the_requested_range(self):
        spectrum = psd.welch_psd(synthetic_eeg(seconds=8.0), 1000.0, nperseg=1024)
        narrow = spectrum.restrict(8.0, 13.0)
        assert narrow.freqs.min() >= 8.0 and narrow.freqs.max() <= 13.0


class TestAperiodic:
    @pytest.mark.parametrize("exponent", [0.8, 1.5, 2.2])
    def test_exponent_is_recovered_despite_a_peak(self, exponent):
        x = synthetic_eeg(exponent=exponent, peak_amplitude=1.5, seconds=40.0)
        spectrum = psd.welch_psd(x, 1000.0, nperseg=4096)
        fit = peaks.fit_aperiodic(spectrum)
        assert fit.exponent == pytest.approx(exponent, abs=0.35)

    def test_robust_trimming_discards_the_peak(self):
        x = synthetic_eeg(peak_amplitude=4.0, seconds=40.0)
        spectrum = psd.welch_psd(x, 1000.0, nperseg=4096)
        fit = peaks.fit_aperiodic(spectrum)
        background = fit.evaluate(spectrum.freqs)
        at_peak = np.argmin(np.abs(spectrum.freqs - 10.0))
        assert spectrum.psd[at_peak] > 4 * background[at_peak]

    def test_too_few_bins_raises(self):
        spectrum = psd.Spectrum(
            freqs=np.array([1.0, 2.0]), psd=np.array([1.0, 0.5]), fs=10.0, nperseg=4
        )
        with pytest.raises(ValueError, match="not enough positive PSD bins"):
            peaks.fit_aperiodic(spectrum)


class TestAlphaPeak:
    @pytest.mark.parametrize("peak_hz", [8.5, 10.0, 11.7])
    def test_peak_frequency_is_recovered(self, peak_hz):
        spectrum = psd.welch_psd(synthetic_eeg(peak_hz=peak_hz, seconds=40.0), 1000.0, nperseg=4096)
        found = peaks.find_alpha_peak(spectrum)
        assert found.found
        assert found.frequency_hz == pytest.approx(peak_hz, abs=0.3)

    def test_parabolic_refinement_beats_bin_resolution(self):
        """The true peak sits between bins; refinement must still find it."""
        spectrum = psd.welch_psd(synthetic_eeg(peak_hz=10.13, seconds=40.0), 1000.0, nperseg=2048)
        found = peaks.find_alpha_peak(spectrum)
        assert found.found
        assert abs(found.frequency_hz - 10.13) < spectrum.resolution_hz

    def test_no_peak_is_reported_when_there_is_none(self):
        spectrum = psd.welch_psd(
            synthetic_eeg(peak_amplitude=0.0, seconds=40.0), 1000.0, nperseg=4096
        )
        assert not peaks.find_alpha_peak(spectrum, min_prominence_db=3.0).found

    def test_band_power_is_reported_even_without_a_peak(self):
        spectrum = psd.welch_psd(
            synthetic_eeg(peak_amplitude=0.0, seconds=40.0), 1000.0, nperseg=4096
        )
        found = peaks.find_alpha_peak(spectrum, min_prominence_db=3.0)
        assert not found.found
        assert found.band_power > 0.0

    def test_a_broad_hump_is_rejected_by_the_bandwidth_criterion(self):
        """Reject a broad hump rather than report its apex as a frequency.

        This is the failure mode where a flattened spectrum's maximum in a
        dead band would otherwise be published as an alpha peak.
        """
        fs = 1000.0
        freqs = np.linspace(0.25, 50.0, 400)
        background = freqs**-1.5
        hump = 1.0 + 1.2 * np.exp(-0.5 * ((freqs - 10.0) / 6.0) ** 2)
        spectrum = psd.Spectrum(freqs=freqs, psd=background * hump, fs=fs, nperseg=4000)
        assert peaks.find_alpha_peak(spectrum, max_bandwidth_hz=None).found
        assert not peaks.find_alpha_peak(spectrum, max_bandwidth_hz=4.0).found

    def test_a_peak_outside_the_search_band_is_not_reported(self):
        # 3 dB rather than the permissive 1 dB default: at 1 dB a noise
        # fluctuation in an empty band can clear the bar, which is the right
        # behaviour for a detector meant to err towards reporting candidates
        # but not what this test is about.
        spectrum = psd.welch_psd(synthetic_eeg(peak_hz=20.0, seconds=40.0), 1000.0, nperseg=4096)
        found = peaks.find_alpha_peak(spectrum, search_band_hz=(8.0, 13.0), min_prominence_db=3.0)
        assert not found.found

    def test_a_peak_outside_the_search_band_is_found_when_searched_for(self):
        spectrum = psd.welch_psd(synthetic_eeg(peak_hz=20.0, seconds=40.0), 1000.0, nperseg=4096)
        found = peaks.find_alpha_peak(spectrum, search_band_hz=(15.0, 25.0))
        assert found.found
        assert found.frequency_hz == pytest.approx(20.0, abs=0.3)

    def test_prominence_scales_with_peak_amplitude(self):
        proms = []
        for amp in (0.6, 1.2, 2.4):
            spectrum = psd.welch_psd(
                synthetic_eeg(peak_amplitude=amp, seconds=40.0), 1000.0, nperseg=4096
            )
            proms.append(peaks.find_alpha_peak(spectrum).prominence_db)
        assert proms[0] < proms[1] < proms[2]

    def test_peak_series_covers_every_column(self):
        x = synthetic_eeg(peak_hz=9.0, seconds=24.0, seed=0)
        y = synthetic_eeg(peak_hz=11.5, seconds=24.0, seed=1)
        spectrum = psd.welch_psd(np.column_stack([x, y]), 1000.0, nperseg=4096)
        results = peaks.peak_series(spectrum)
        assert len(results) == 2
        assert results[0].frequency_hz < results[1].frequency_hz
