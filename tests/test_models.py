"""The thalamic pacemaker, the cortical column, and the lookup table."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from mol2eeg.models import jansen_rit, lut, thalamic
from mol2eeg.spectrum import find_alpha_peak, welch_psd

#: Standard deviation below which the thalamic drive counts as silent. Three
#: orders of magnitude under the control amplitude of ~0.117; the residual is
#: sub-threshold leakage through the synaptic release sigmoid, not a rhythm.
SILENT_DRIVE_STD = 1e-4


def dominant_frequency(signal: np.ndarray, fs: float, band=(3.0, 25.0)) -> float:
    """Peak frequency of a trace: a power-weighted centroid around the maximum.

    A bare ``argmax`` of the periodogram is quantised to the bin spacing and
    jitters by a bin or two on an irregular rhythm, which makes small but real
    frequency shifts unresolvable. Averaging over a few bins around the peak is
    both more stable and closer to what the eye reads off a spectrum.
    """
    x = np.asarray(signal, dtype=float).ravel()
    x = x - x.mean()
    if x.std() < 1e-12:
        return float("nan")
    power = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / fs)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    fb, pb = freqs[mask], power[mask]
    peak = int(np.argmax(pb))
    lo, hi = max(0, peak - 6), min(len(fb), peak + 7)
    return float((fb[lo:hi] * pb[lo:hi]).sum() / pb[lo:hi].sum())


class TestThalamicStructure:
    def test_ensemble_size_follows_the_handles(self):
        base = thalamic.default_params()
        assert base.ensemble_size == 1
        assert replace(base, g_h_scale=np.ones(7)).ensemble_size == 7

    def test_inconsistent_handle_lengths_are_rejected(self):
        base = thalamic.default_params()
        bad = replace(base, g_h_scale=np.ones(4), g_t_scale=np.ones(5))
        with pytest.raises(ValueError, match="inconsistent lengths"):
            _ = bad.ensemble_size

    def test_ensemble_params_lays_out_the_grid_in_c_order(self):
        base = thalamic.default_params()
        p = thalamic.ensemble_params(base, [0.0, 1.0], [0.0, 10.0, 20.0], [0.5, 1.0])
        assert p.ensemble_size == 12
        gh = np.asarray(p.g_h_scale).reshape(2, 3, 2)
        gt = np.asarray(p.g_t_scale).reshape(2, 3, 2)
        assert np.allclose(gh[0], 0.0) and np.allclose(gh[1], 1.0)
        assert np.allclose(gt[..., 0], 0.5) and np.allclose(gt[..., 1], 1.0)

    def test_record_dt_must_divide_dt(self):
        with pytest.raises(ValueError, match="integer multiple"):
            thalamic.simulate_thalamic(duration_ms=50, dt_ms=0.05, record_dt_ms=0.07)


@pytest.fixture(scope="module")
def ensemble():
    """Control, HCN-blocked, Cav3-blocked and Cav3-abolished, in one pass."""
    base = thalamic.default_params()
    params = replace(
        base,
        g_h_scale=np.array([1.0, 0.0, 1.0, 1.0]),
        g_t_scale=np.array([1.0, 1.0, 0.5, 0.0]),
    )
    # 12 s: the pacemaker is irregular, and a shorter epoch cannot resolve the
    # ~1 Hz frequency shift that blocking I_h produces.
    return thalamic.simulate_thalamic(
        params, duration_ms=12000, dt_ms=0.05, discard_ms=1500, seed=3
    )


@pytest.mark.slow
class TestThalamicBehaviour:
    def test_control_oscillates_in_the_alpha_band(self, ensemble):
        f = dominant_frequency(ensemble.drive[:, 0], ensemble.sampling_rate_hz)
        assert 8.0 <= f <= 12.0, f"control pacemaker at {f:.2f} Hz, expected alpha"

    def test_drive_is_bounded_and_finite(self, ensemble):
        assert np.all(np.isfinite(ensemble.drive))
        assert ensemble.drive.min() >= 0.0 and ensemble.drive.max() <= 1.0

    def test_blocking_i_t_abolishes_the_rhythm(self, ensemble):
        assert ensemble.drive[:, 3].std() < SILENT_DRIVE_STD
        assert ensemble.drive[:, 3].std() < 1e-3 * ensemble.drive[:, 0].std()

    def test_reducing_i_t_weakens_and_slows_the_rhythm(self, ensemble):
        fs = ensemble.sampling_rate_hz
        assert ensemble.drive[:, 2].std() < 0.75 * ensemble.drive[:, 0].std()
        assert dominant_frequency(ensemble.drive[:, 2], fs) < dominant_frequency(
            ensemble.drive[:, 0], fs
        )

    def test_blocking_i_h_slows_the_rhythm_without_killing_it(self, ensemble):
        fs = ensemble.sampling_rate_hz
        control = dominant_frequency(ensemble.drive[:, 0], fs)
        blocked = dominant_frequency(ensemble.drive[:, 1], fs)
        assert blocked < control - 0.3, f"{blocked:.2f} vs {control:.2f} Hz"
        # I_h is a frequency modulator, not the rhythm's generator.
        assert ensemble.drive[:, 1].std() > 0.5 * ensemble.drive[:, 0].std()

    def test_integration_step_is_converged(self):
        """Dt = 0.05 ms must give the same rhythm as the finer dt = 0.025 ms."""
        base = thalamic.default_params()
        coarse = thalamic.simulate_thalamic(
            base, duration_ms=4000, dt_ms=0.05, discard_ms=1500, seed=5
        )
        fine = thalamic.simulate_thalamic(
            base, duration_ms=4000, dt_ms=0.025, discard_ms=1500, seed=5
        )
        f_coarse = dominant_frequency(coarse.drive[:, 0], coarse.sampling_rate_hz)
        f_fine = dominant_frequency(fine.drive[:, 0], fine.sampling_rate_hz)
        assert abs(f_coarse - f_fine) < 0.75, f"{f_coarse:.2f} vs {f_fine:.2f} Hz"

    def test_batching_matches_simulating_one_at_a_time(self):
        """Ensemble members must be dynamically independent.

        Checked with the noise switched off, because the noise stream is drawn
        once per step for the whole ensemble: a member's realisation therefore
        depends on the ensemble's size and on the member's index. The
        deterministic dynamics -- which is what 'independent' has to mean for
        the lookup table to be valid -- must not.
        """
        base = replace(thalamic.default_params(), noise_sigma=0.0)
        pair = replace(base, g_t_scale=np.array([1.0, 0.5]))
        both = thalamic.simulate_thalamic(
            pair, duration_ms=2500, dt_ms=0.05, discard_ms=1500, seed=11
        )
        alone = thalamic.simulate_thalamic(
            replace(base, g_t_scale=0.5),
            duration_ms=2500,
            dt_ms=0.05,
            discard_ms=1500,
            seed=11,
        )
        assert np.allclose(both.drive[:, 1], alone.drive[:, 0], atol=1e-9)

    def test_noise_realisation_depends_on_the_ensemble_but_statistics_do_not(self):
        """Pin the documented consequence of sharing one noise stream."""
        base = thalamic.default_params()
        pair = thalamic.simulate_thalamic(
            replace(base, g_t_scale=np.array([1.0, 1.0])),
            duration_ms=8000,
            dt_ms=0.05,
            discard_ms=1500,
            seed=11,
        )
        # Two identical parameter sets receive different noise, so they do not
        # produce identical traces -- but they must produce the same rhythm.
        assert not np.allclose(pair.drive[:, 0], pair.drive[:, 1])
        fs = pair.sampling_rate_hz
        assert (
            abs(dominant_frequency(pair.drive[:, 0], fs) - dominant_frequency(pair.drive[:, 1], fs))
            < 1.5
        )


class TestJansenRit:
    def test_sigmoid_is_bounded_by_twice_e0(self):
        p = jansen_rit.JansenRitParams()
        v = np.linspace(-60.0, 60.0, 200)
        s = jansen_rit.sigmoid_rate(v, p)
        assert np.all(s >= 0) and np.all(s <= 2 * p.e0 + 1e-12)
        assert jansen_rit.sigmoid_rate(np.array([p.v0]), p)[0] == pytest.approx(p.e0)

    def test_connectivity_fractions(self):
        p = jansen_rit.JansenRitParams(c=135.0)
        assert (p.c1, p.c2, p.c3, p.c4) == (135.0, 108.0, 33.75, 33.75)

    def test_undriven_column_produces_a_finite_signal(self):
        out = jansen_rit.simulate_cortex(None, duration_s=6.0, dt_s=1e-3, discard_s=1.0, seed=1)
        assert out.eeg.shape == (5000, 1)
        assert np.all(np.isfinite(out.eeg))
        assert out.eeg.std() > 0.0

    def test_duration_is_required_without_a_drive(self):
        with pytest.raises(ValueError, match="duration_s is required"):
            jansen_rit.simulate_cortex(None)

    def test_mismatched_drive_step_is_rejected(self):
        with pytest.raises(ValueError, match="must equal dt_s"):
            jansen_rit.simulate_cortex(np.zeros(100), dt_s=1e-3, drive_dt_s=2e-3)

    def test_drive_scale_is_shared_so_amplitude_differences_survive(self):
        """Keep relative drive amplitudes across conditions.

        Per-column normalisation would make a Ca_v3 blocker's amplitude
        reduction vanish before it reached cortex.
        """
        t = np.arange(8000) / 1000.0
        strong = 0.117 * np.sin(2 * np.pi * 10 * t)
        weak = 0.03 * np.sin(2 * np.pi * 10 * t)
        out = jansen_rit.simulate_cortex(
            np.column_stack([strong, weak]), dt_s=1e-3, discard_s=1.0, seed=2
        )
        sp = welch_psd(out.eeg, 1000.0, nperseg=2048)
        from mol2eeg.spectrum.psd import band_power

        power = band_power(sp, "alpha")
        assert power[0] > 1.5 * power[1]

    def test_a_silent_drive_does_not_become_noise(self):
        out = jansen_rit.simulate_cortex(np.zeros(5000), dt_s=1e-3, discard_s=1.0, seed=2)
        assert np.all(np.isfinite(out.eeg))

    def test_an_oscillatory_drive_sets_the_peak_frequency(self):
        t = np.arange(20000) / 1000.0
        for f_drive in (8.0, 11.0):
            drive = 0.117 * np.sin(2 * np.pi * f_drive * t)
            out = jansen_rit.simulate_cortex(drive, dt_s=1e-3, discard_s=2.0, seed=4)
            peak = find_alpha_peak(
                welch_psd(out.eeg[:, 0], 1000.0, nperseg=4096),
                search_band_hz=(5.0, 15.0),
            )
            assert peak.found
            assert abs(peak.frequency_hz - f_drive) < 0.5


class TestLUT:
    def test_extract_features_recovers_a_known_oscillation(self):
        fs = 1000.0
        t = np.arange(int(8 * fs)) / fs
        signal = 0.2 + 0.1 * np.cos(2 * np.pi * 9.4 * t) + 0.04 * np.cos(2 * np.pi * 18.8 * t + 0.7)
        f = lut.extract_features(signal, fs)
        assert f.f0_hz == pytest.approx(9.4, abs=0.05)
        assert f.mean == pytest.approx(0.2, abs=0.01)
        assert f.h2 == pytest.approx(0.4, abs=0.08)
        assert f.osc_index > 0.9

    def test_a_silent_trace_is_reported_as_silent(self):
        f = lut.extract_features(np.zeros(4000), 1000.0)
        assert f.amplitude == 0.0
        assert not np.isfinite(f.f0_hz)

    def test_feature_array_round_trips(self):
        f = lut.ThalamicFeatures(9.0, 0.1, 0.05, 0.3, 0.1, 0.2, -0.4, 0.8)
        assert lut.ThalamicFeatures.from_array(f.as_array()) == f

    def test_synthesis_reproduces_the_requested_frequency_and_amplitude(self):
        f = lut.ThalamicFeatures(10.5, 0.12, 0.0, 0.3, 0.1, 0.0, 0.0, 1.0)
        drive = lut.synthesise_drive(f, duration_s=8.0, fs_hz=1000.0, seed=0)
        assert drive.std() == pytest.approx(0.12, rel=0.02)
        assert dominant_frequency(drive, 1000.0) == pytest.approx(10.5, abs=0.2)

    def test_synthesis_of_a_silent_condition_is_exactly_zero(self):
        f = lut.ThalamicFeatures(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert np.all(lut.synthesise_drive(f, duration_s=2.0) == 0.0)

    def test_bundled_table_loads_and_covers_the_handles(self):
        table = lut.load_lut()
        assert table.shape[0] >= 4 and table.shape[2] >= 3
        assert table.g_h_scale[0] == 0.0 and table.g_h_scale[-1] >= 1.0
        assert table.g_t_scale[0] == 0.0
        assert "built_utc" in table.metadata

    def test_control_point_is_in_the_alpha_band(self):
        f = lut.load_lut().interpolate(1.0, 0.0, 1.0)
        assert 8.0 <= f.f0_hz <= 12.0
        assert f.amplitude > 0.05

    def test_blocking_i_t_interpolates_to_silence(self):
        f = lut.load_lut().interpolate(1.0, 0.0, 0.0)
        assert f.amplitude < 1e-6

    def test_interpolation_clamps_outside_the_grid(self):
        table = lut.load_lut()
        edge = table.interpolate(table.g_h_scale[-1], 0.0, 1.0)
        beyond = table.interpolate(table.g_h_scale[-1] + 5.0, 0.0, 1.0)
        assert beyond.f0_hz == pytest.approx(edge.f0_hz)

    def test_interpolation_is_continuous_along_g_t(self):
        table = lut.load_lut()
        amps = [table.interpolate(1.0, 0.0, g).amplitude for g in np.linspace(0.3, 1.2, 30)]
        assert all(b >= a - 1e-9 for a, b in pairwise(amps))

    def test_serialisation_round_trips(self):
        table = lut.load_lut()
        again = lut.ThalamicLUT.from_dict(table.to_dict())
        assert np.allclose(again.g_h_scale, table.g_h_scale)
        assert np.allclose(
            np.nan_to_num(again.table, nan=-1.0), np.nan_to_num(table.table, nan=-1.0)
        )

    def test_unknown_format_is_rejected(self):
        with pytest.raises(ValueError, match="unsupported LUT format"):
            lut.ThalamicLUT.from_dict({"format": "something-else"})
