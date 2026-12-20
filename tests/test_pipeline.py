"""End-to-end behaviour: whether a dose moves the alpha peak as it should.

These are the tests that would catch a sign error anywhere in the chain, and
they are written as the claims the README makes, so that the documentation
cannot quietly drift away from what the code does.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from mol2eeg import pipeline
from mol2eeg.pharmacology import logspace_doses

FAST = pipeline.SimulationSettings(duration_s=16.0, seed=0)


@pytest.fixture(scope="module")
def control():
    return pipeline.simulate(mode="lut", settings=FAST)


class TestControl:
    def test_control_has_an_alpha_peak(self, control):
        assert control.peak.found
        assert 8.0 <= control.peak.frequency_hz <= 12.0
        assert control.peak.prominence_db > 5.0

    def test_control_modulation_is_the_identity(self, control):
        assert control.modulation.is_control
        assert control.confidence == "high"

    def test_outputs_are_finite_and_shaped(self, control):
        assert np.all(np.isfinite(control.eeg))
        assert control.eeg.size == int(FAST.duration_s / FAST.cortical_dt_s)
        assert control.spectrum.psd.shape == control.spectrum.freqs.shape

    def test_band_powers_cover_the_canonical_bands(self, control):
        bands = control.band_powers()
        assert set(bands) == {"delta", "theta", "alpha", "beta", "gamma"}
        assert all(v >= 0 for v in bands.values())

    def test_summary_mentions_the_peak(self, control):
        assert "alpha" in control.summary()
        assert "confidence" in control.summary()


class TestDrugDirections:
    """Each test states one mechanistic claim the package makes."""

    def test_hcn_block_slows_the_alpha_peak(self, control):
        blocked = pipeline.simulate("ivabradine", 1e-5, mode="lut", settings=FAST)
        assert blocked.peak.found
        assert blocked.peak.frequency_hz < control.peak.frequency_hz - 0.5

    def test_hcn_block_does_not_abolish_the_rhythm(self, control):
        blocked = pipeline.simulate("ivabradine", 1e-4, mode="lut", settings=FAST)
        assert blocked.peak.found
        assert blocked.alpha_power > 0.4 * control.alpha_power

    def test_depolarising_shift_speeds_the_alpha_peak(self, control):
        shifted = pipeline.simulate("camp", 1e-5, mode="lut", settings=FAST)
        assert shifted.peak.found
        assert shifted.peak.frequency_hz > control.peak.frequency_hz

    def test_cav3_block_both_slows_and_weakens(self, control):
        blocked = pipeline.simulate("ethosuximide", 3e-3, mode="lut", settings=FAST)
        assert blocked.peak.found
        assert blocked.peak.frequency_hz < control.peak.frequency_hz
        assert blocked.alpha_power < 0.75 * control.alpha_power

    def test_strong_cav3_block_abolishes_the_peak(self, control):
        """Check the claim that distinguishes I_T from I_h.

        Without the rebound burst there is no rhythm at all, not merely a
        slower one.
        """
        blocked = pipeline.simulate("z944", 1e-6, mode="lut", settings=FAST)
        assert not blocked.peak.found
        assert blocked.alpha_power < 0.35 * control.alpha_power
        assert blocked.features.amplitude < 0.4 * control.features.amplitude

    def test_a_dose_far_below_the_ic50_changes_nothing(self, control):
        tiny = pipeline.simulate("ivabradine", 1e-11, mode="lut", settings=FAST)
        assert tiny.modulation.g_h_scale > 0.999
        assert tiny.peak.frequency_hz == pytest.approx(control.peak.frequency_hz, abs=0.1)

    def test_cocktail_combines_both_mechanisms(self, control):
        both = pipeline.simulate(
            cocktail={"ivabradine": 1e-5, "ethosuximide": 3e-3},
            mode="lut",
            settings=FAST,
        )
        assert both.modulation.g_h_scale < 0.2
        assert both.modulation.g_t_scale < 0.7
        assert both.alpha_power < control.alpha_power


class TestDoseResponse:
    def test_frequency_falls_monotonically_in_trend(self, control):
        doses = logspace_doses(1e-9, 1e-4, 12)
        results = pipeline.dose_response(
            "ivabradine", doses, mode="lut", include_control=False, settings=FAST
        )
        freqs = np.array([r.alpha_frequency_hz for r in results])
        assert np.all(np.isfinite(freqs))
        # Fit a trend rather than demanding strict monotonicity: the surface is
        # sampled from a noisy stochastic simulation.
        slope = np.polyfit(np.log10(doses), freqs, 1)[0]
        assert slope < 0, "blocking I_h should trend towards a slower alpha"
        assert freqs[0] - freqs[-1] > 0.6

    def test_occupancy_rises_monotonically(self):
        doses = logspace_doses(1e-9, 1e-4, 12)
        results = pipeline.dose_response(
            "ivabradine", doses, mode="lut", include_control=False, settings=FAST
        )
        scales = [r.modulation.g_h_scale for r in results]
        assert all(b <= a + 1e-12 for a, b in pairwise(scales))

    def test_power_collapses_with_cav3_block(self, control):
        doses = logspace_doses(1e-9, 1e-5, 10)
        results = pipeline.dose_response(
            "z944", doses, mode="lut", include_control=False, settings=FAST
        )
        powers = [r.alpha_power for r in results]
        assert powers[-1] < 0.4 * powers[0]

    def test_include_control_prepends_the_drug_free_point(self):
        results = pipeline.dose_response("ivabradine", [1e-6], mode="lut", settings=FAST)
        assert len(results) == 2
        assert results[0].modulation.is_control


class TestProvenance:
    def test_confidence_propagates_from_the_registry(self):
        ivabradine = pipeline.simulate("ivabradine", 1e-6, mode="lut", settings=FAST)
        z944 = pipeline.simulate("z944", 1e-7, mode="lut", settings=FAST)
        assert ivabradine.confidence == "medium"
        assert z944.confidence == "low"

    def test_caveats_are_attached(self):
        result = pipeline.simulate("lamotrigine", 1e-4, mode="lut", settings=FAST)
        assert result.caveats
        assert any("sodium" in c.lower() for c in result.caveats)

    def test_conflicting_condition_arguments_are_rejected(self):
        with pytest.raises(ValueError, match="at most one"):
            pipeline.simulate("ivabradine", 1e-6, cocktail={"zd7288": 1e-6})

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="mode must be"):
            pipeline.simulate(mode="magic", settings=FAST)  # type: ignore[arg-type]


@pytest.mark.slow
class TestModeAgreement:
    """The interpolated path must not say something the reference path denies."""

    @pytest.mark.parametrize(
        ("drug", "dose"),
        [(None, 0.0), ("ivabradine", 1e-5), ("ethosuximide", 1e-3)],
    )
    def test_lut_matches_full_within_the_rhythm_s_own_jitter(self, drug, dose):
        settings = pipeline.SimulationSettings(duration_s=12.0, seed=0)
        kwargs = {} if drug is None else {"drug": drug, "concentration_m": dose}
        full = pipeline.simulate(mode="full", settings=settings, **kwargs)
        quick = pipeline.simulate(mode="lut", settings=settings, **kwargs)
        assert full.peak.found == quick.peak.found
        if full.peak.found:
            # The pacemaker is irregular cycle to cycle, so 1.5 Hz is the
            # honest tolerance; a sign error would be far larger than this.
            assert abs(full.peak.frequency_hz - quick.peak.frequency_hz) < 1.5

    def test_full_mode_abolishes_the_rhythm_too(self):
        settings = pipeline.SimulationSettings(duration_s=12.0, seed=0)
        blocked = pipeline.simulate("z944", 1e-6, mode="full", settings=settings)
        assert not blocked.peak.found
