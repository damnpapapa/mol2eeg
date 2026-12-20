"""Gating models: shape, limits and the sign conventions that are easy to flip."""

from __future__ import annotations

import numpy as np
import pytest

from mol2eeg.channels import cav3, hcn, spiking
from mol2eeg.channels._gating import exponential_euler, safe_exp, sigmoid, vtrap


class TestGatingPrimitives:
    def test_vtrap_matches_naive_form_away_from_singularity(self):
        x = np.array([-30.0, -5.0, 5.0, 30.0])
        y = 4.0
        assert np.allclose(vtrap(x, y), x / (np.exp(x / y) - 1.0))

    def test_vtrap_is_finite_at_the_singularity(self):
        assert np.isclose(float(vtrap(0.0, 4.0)), 4.0)
        tiny = float(vtrap(1e-12, 4.0))
        assert np.isfinite(tiny) and np.isclose(tiny, 4.0, atol=1e-6)

    def test_safe_exp_does_not_overflow(self):
        out = safe_exp([-5000.0, 0.0, 5000.0])
        assert np.all(np.isfinite(out))
        assert out[0] == pytest.approx(0.0, abs=1e-300)

    def test_sigmoid_sign_convention(self):
        # Positive slope => activates on HYPERPOLARISATION (the HCN convention).
        assert sigmoid(-100.0, -75.0, 5.5) > 0.9
        assert sigmoid(-50.0, -75.0, 5.5) < 0.1
        assert sigmoid(-75.0, -75.0, 5.5) == pytest.approx(0.5)

    def test_exponential_euler_is_exact_for_constant_coefficients(self):
        x0, x_inf, tau, dt = 0.0, 1.0, 10.0, 2.5
        got = exponential_euler(np.array([x0]), np.array([x_inf]), np.array([tau]), dt)
        expected = x_inf + (x0 - x_inf) * np.exp(-dt / tau)
        assert got[0] == pytest.approx(expected)

    def test_exponential_euler_is_unconditionally_stable(self):
        # A step far larger than tau must still land on the steady state, not
        # overshoot: this is what lets the HH integration use dt = 0.05 ms.
        got = exponential_euler(np.array([5.0]), np.array([1.0]), np.array([0.01]), 1.0)
        assert got[0] == pytest.approx(1.0, abs=1e-9)


class TestHCN:
    def test_activation_increases_with_hyperpolarisation(self):
        p = hcn.params_for("thalamic")
        v = np.linspace(-130.0, -40.0, 60)
        m = hcn.m_inf(v, p)
        assert np.all(np.diff(m) < 0)
        assert m[0] > 0.99 and m[-1] < 0.01

    def test_half_activation_sits_at_v_half(self):
        p = hcn.params_for("thalamic")
        assert hcn.m_inf(p.v_half, p) == pytest.approx(0.5)

    def test_depolarising_shift_moves_the_curve_right(self):
        base = hcn.params_for("thalamic")
        shifted = base.with_modulation(v_half_shift=10.0)
        # At any fixed potential a depolarising shift means MORE activation.
        assert hcn.m_inf(-80.0, shifted) > hcn.m_inf(-80.0, base)
        assert shifted.v_half_effective == pytest.approx(base.v_half + 10.0)

    def test_block_scales_conductance_not_voltage_dependence(self):
        base = hcn.params_for("thalamic")
        blocked = base.with_modulation(g_scale=0.25)
        assert blocked.g_effective == pytest.approx(0.25 * base.g_max)
        assert hcn.m_inf(-90.0, blocked) == pytest.approx(hcn.m_inf(-90.0, base))

    def test_tau_peaks_near_v_half_and_is_slow(self):
        p = hcn.params_for("thalamic")
        v = np.linspace(-130.0, -40.0, 200)
        tau = hcn.tau_m(v, p)
        peak_v = v[int(np.argmax(tau))]
        assert -90.0 < peak_v < -60.0
        # Hundreds of milliseconds: I_h is an inter-burst timer, not a spike gate.
        assert tau.max() > 300.0

    def test_isoform_table_is_self_consistent(self):
        # HCN2 activates more negative than HCN1 and carries the larger cAMP shift.
        assert hcn.HCN_ISOFORMS["HCN2"]["v_half"] < hcn.HCN_ISOFORMS["HCN1"]["v_half"]
        assert (
            hcn.HCN_ISOFORMS["HCN2"]["camp_max_shift"] > hcn.HCN_ISOFORMS["HCN1"]["camp_max_shift"]
        )

    def test_unknown_isoform_raises(self):
        with pytest.raises(KeyError, match="unknown HCN isoform"):
            hcn.params_for("HCN9")

    def test_current_reverses_at_e_rev(self):
        p = hcn.params_for("thalamic")
        assert float(hcn.current(p.e_rev, 1.0, p)) == pytest.approx(0.0)
        assert float(hcn.current(-90.0, 1.0, p)) < 0.0  # inward, depolarising


class TestCav3:
    def test_activation_and_inactivation_have_opposite_slopes(self):
        p = cav3.params_for("Cav3.1_TC")
        v = np.linspace(-110.0, -30.0, 80)
        assert np.all(np.diff(cav3.m_inf(v, p)) > 0)
        assert np.all(np.diff(cav3.h_inf(v, p)) < 0)

    def test_inactivation_recovery_sets_the_alpha_period(self):
        # tau_h at hyperpolarised potentials is the circuit's dominant timer and
        # must land in the 60-120 ms range that puts the rhythm near 10 Hz.
        p = cav3.params_for("Cav3.1_TC")
        tau = float(cav3.tau_h(-85.0, p))
        assert 60.0 < tau < 120.0

    def test_window_current_peaks_between_the_two_midpoints(self):
        p = cav3.params_for("Cav3.1_TC")
        v, window = cav3.window_current(p)
        peak_v = v[int(np.argmax(window))]
        assert p.v_half_h < peak_v < p.v_half_m
        assert window.max() < 0.01  # a small standing current, as it should be

    def test_block_is_multiplicative(self):
        p = cav3.params_for("Cav3.1_TC")
        half = p.with_modulation(g_scale=0.5)
        assert half.g_effective == pytest.approx(0.5 * p.g_max)
        full = float(cav3.current(-60.0, 0.3, 0.4, p))
        assert float(cav3.current(-60.0, 0.3, 0.4, half)) == pytest.approx(0.5 * full)

    def test_reticular_flavour_inactivates_more_slowly(self):
        tc = cav3.params_for("Cav3.1_TC")
        re = cav3.params_for("Cav3.3_RE")
        assert float(cav3.tau_h(-85.0, re)) > float(cav3.tau_h(-85.0, tc))


class TestSpiking:
    def test_rates_are_positive_and_finite_over_a_wide_range(self):
        p = spiking.SpikingParams()
        v = np.linspace(-150.0, 80.0, 500)
        for rate in (*spiking.na_rates(v, p), *spiking.k_rates(v, p)):
            assert np.all(np.isfinite(rate))
            assert np.all(rate >= 0.0)

    def test_sodium_activates_and_inactivates_with_depolarisation(self):
        p = spiking.SpikingParams()
        am_lo, bm_lo, ah_lo, bh_lo = spiking.na_rates(-80.0, p)
        am_hi, bm_hi, ah_hi, bh_hi = spiking.na_rates(0.0, p)
        assert am_hi / (am_hi + bm_hi) > am_lo / (am_lo + bm_lo)
        assert ah_hi / (ah_hi + bh_hi) < ah_lo / (ah_lo + bh_lo)

    def test_leak_reverses_at_e_leak(self):
        p = spiking.SpikingParams()
        assert float(spiking.current_leak(p.e_leak, p)) == pytest.approx(0.0)
