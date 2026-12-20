"""Binding thermodynamics, the registry, and occupancy-to-gating composition."""

from __future__ import annotations

import math
import warnings
from itertools import pairwise

import numpy as np
import pytest

from mol2eeg.channels import cav3, hcn
from mol2eeg.constants import T_PHYSIOLOGICAL, rt
from mol2eeg.pharmacology import binding, mapping, registry


class TestBinding:
    def test_dg_and_kd_round_trip(self):
        for dg in (-4.0, -8.0, -12.5):
            assert float(binding.kd_to_dg(binding.dg_to_kd(dg))) == pytest.approx(dg)

    def test_dg_to_kd_matches_the_closed_form(self):
        dg = -9.3
        assert float(binding.dg_to_kd(dg)) == pytest.approx(math.exp(dg / rt(T_PHYSIOLOGICAL)))

    def test_stronger_binding_means_smaller_kd(self):
        assert float(binding.dg_to_kd(-12.0)) < float(binding.dg_to_kd(-8.0))

    def test_kd_to_dg_rejects_non_positive(self):
        with pytest.raises(ValueError, match="strictly positive"):
            binding.kd_to_dg(0.0)

    def test_occupancy_is_half_at_kd(self):
        assert float(binding.occupancy(1e-6, 1e-6)) == pytest.approx(0.5)

    def test_occupancy_limits(self):
        assert float(binding.occupancy(0.0, 1e-6)) == 0.0
        assert float(binding.occupancy(1.0, 1e-9)) == pytest.approx(1.0, abs=1e-6)

    def test_occupancy_is_monotonic_over_many_decades(self):
        conc = np.logspace(-12, -2, 60)
        theta = binding.occupancy(conc, 1e-6)
        assert np.all(np.diff(theta) > 0)
        assert np.all((theta >= 0) & (theta <= 1))

    def test_hill_coefficient_steepens_the_curve(self):
        shallow = float(binding.occupancy(2e-6, 1e-6, hill=0.5))
        steep = float(binding.occupancy(2e-6, 1e-6, hill=3.0))
        assert steep > shallow

    def test_occupancy_validates_inputs(self):
        with pytest.raises(ValueError, match="non-negative"):
            binding.occupancy(-1.0, 1e-6)
        with pytest.raises(ValueError, match="strictly positive"):
            binding.occupancy(1e-6, 0.0)
        with pytest.raises(ValueError, match="Hill coefficient"):
            binding.occupancy(1e-6, 1e-6, hill=0.0)

    def test_partial_blocker_saturates_below_one(self):
        full = float(binding.inhibition(1.0, 1e-6, 1.0, e_max=1.0))
        partial = float(binding.inhibition(1.0, 1e-6, 1.0, e_max=0.6))
        assert full == pytest.approx(1.0, abs=1e-6)
        assert partial == pytest.approx(0.6, abs=1e-6)

    def test_unit_helpers(self):
        assert float(binding.um(10)) == pytest.approx(1e-5)
        assert float(binding.mm(1)) == pytest.approx(1e-3)
        assert float(binding.nm(500)) == pytest.approx(5e-7)

    def test_identity_calibration_warns(self):
        with pytest.warns(UserWarning, match="identity calibration"):
            binding.vina_score_to_dg(-9.0)

    def test_fitted_calibration_does_not_warn(self):
        cal = binding.Calibration(slope=0.8, intercept=-1.2, r_squared=0.6, n_points=5, rmse=0.9)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = float(binding.vina_score_to_dg(-10.0, cal))
        assert got == pytest.approx(0.8 * -10.0 - 1.2)


class TestRegistry:
    def test_every_drug_loads_and_validates(self):
        drugs = registry.load_drugs()
        assert len(drugs) >= 6
        for drug in drugs.values():
            assert drug.effects
            for effect in drug.effects:
                assert effect.potency_m > 0
                assert effect.confidence in {"high", "medium", "low"}
                assert effect.reference, f"{drug.key} has an uncited potency"

    def test_every_targeted_target_exists(self):
        targets = set(registry.load_targets())
        for drug in registry.load_drugs().values():
            for effect in drug.effects:
                assert effect.target in targets, f"{drug.key} -> unknown {effect.target}"

    def test_lookup_is_tolerant_of_case_and_punctuation(self):
        assert registry.get_drug("Ivabradine").key == "ivabradine"
        assert registry.get_drug("ZD-7288").key == "zd7288"
        assert registry.get_drug("S 16257").key == "ivabradine"

    def test_unknown_name_lists_alternatives(self):
        with pytest.raises(KeyError, match="available"):
            registry.get_drug("aspirin")

    def test_composite_target_is_not_dockable(self):
        assert not registry.get_target("thalamic_Ih").dockable
        assert registry.get_target("Cav3.1").dockable

    def test_structures_carry_provenance(self):
        cav = registry.get_target("Cav3.1")
        best = cav.best_structure(ligand_bound=True)
        assert best is not None and best.pdb == "6KZP"
        assert best.verified and best.doi
        assert cav.redocking_controls()

    def test_lowest_confidence_reports_the_weakest_link(self):
        camp = registry.get_drug("camp")
        assert camp.lowest_confidence(("thalamic_Ih",)) == "low"
        assert camp.lowest_confidence(("HCN2",)) == "high"


class TestMapping:
    def test_zero_dose_is_the_control(self):
        mod = mapping.modulation_for_dose("ivabradine", 0.0)
        assert mod.is_control
        assert mod.g_h_scale == 1.0

    def test_block_at_ic50_halves_the_conductance(self):
        effect = next(
            e for e in registry.get_drug("ivabradine").effects if e.target == "thalamic_Ih"
        )
        mod = mapping.modulation_for_dose("ivabradine", effect.potency_m)
        assert mod.g_h_scale == pytest.approx(0.5, abs=0.02)

    def test_hcn_blocker_leaves_cav3_alone(self):
        mod = mapping.modulation_for_dose("ivabradine", 1e-4)
        assert mod.g_h_scale < 0.05
        assert mod.g_t_scale == 1.0
        assert mod.h_v_half_shift == 0.0

    def test_cav3_blocker_leaves_hcn_alone(self):
        mod = mapping.modulation_for_dose("ethosuximide", 1e-2)
        assert mod.g_t_scale < 0.5
        assert mod.g_h_scale == 1.0

    def test_partial_blocker_cannot_abolish_the_conductance(self):
        # Ethosuximide has e_max 0.6: even at 1 M it leaves 40 % of g_T.
        mod = mapping.modulation_for_dose("ethosuximide", 1.0)
        assert mod.g_t_scale == pytest.approx(0.4, abs=0.01)

    def test_shift_is_positive_and_saturates_at_e_max(self):
        effect = next(
            e
            for e in registry.get_drug("camp").effects
            if e.target == "thalamic_Ih" and e.action == "hcn_vhalf_shift"
        )
        mod = mapping.modulation_for_dose("camp", 1e-2)
        assert mod.h_v_half_shift == pytest.approx(effect.e_max, abs=0.1)

    def test_blocks_compose_multiplicatively_never_negative(self):
        mod = mapping.modulation_for_cocktail({"ivabradine": 1.0, "zd7288": 1.0})
        assert 0.0 <= mod.g_h_scale < 1e-6

    def test_cocktail_combines_orthogonal_targets(self):
        mod = mapping.modulation_for_cocktail({"ivabradine": 1e-5, "ethosuximide": 1e-3})
        assert mod.g_h_scale < 0.2
        assert mod.g_t_scale < 0.7

    def test_cocktail_confidence_is_the_weakest_member(self):
        mod = mapping.modulation_for_cocktail({"ivabradine": 1e-6, "z944": 1e-7})
        assert mod.confidence == "low"

    def test_apply_modulation_does_not_mutate_the_originals(self):
        base_h = hcn.params_for("thalamic")
        base_t = cav3.params_for("Cav3.1_TC")
        mod = mapping.modulation_for_dose("ivabradine", 1e-5)
        new_h, new_t = mapping.apply_modulation(mod, base_h, base_t)
        assert base_h.g_scale == 1.0 and base_t.g_scale == 1.0
        assert new_h.g_scale < 0.2
        assert new_t.g_scale == 1.0

    def test_drug_with_no_effect_on_the_requested_target_raises(self):
        with pytest.raises(ValueError, match="no registered effect"):
            mapping.modulation_for_dose("ivabradine", 1e-6, targets=("Cav3.1",))

    def test_dose_series_is_monotonic_in_block(self):
        doses = mapping.logspace_doses(1e-9, 1e-3, 20)
        scales = [m.g_h_scale for m in mapping.dose_series("ivabradine", doses)]
        assert all(b <= a for a, b in pairwise(scales))

    def test_logspace_doses_validates(self):
        with pytest.raises(ValueError):
            mapping.logspace_doses(0.0, 1e-3)
