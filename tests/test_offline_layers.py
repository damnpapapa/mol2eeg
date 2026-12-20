"""Structures, docking and MD: everything that can be checked without the tools.

None of these tests run Vina, GROMACS or ColabFold, and none of them touch the
network. What they do check is the part that is easy to get silently wrong: the
box derived from a reference ligand, the parsing of Vina's output, the
calibration arithmetic, and the warnings that stop someone docking a pore
blocker into a closed pore.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mol2eeg.docking import calibrate, ligands, vina
from mol2eeg.md import gromacs
from mol2eeg.pharmacology.binding import Calibration
from mol2eeg.structures import fetch

# A three-atom HETATM record in PDB column format, enough to exercise the parser.
MINI_PDB = """\
ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 20.00           C
HETATM    2  C1  DZR A 900       0.000   0.000   0.000  1.00 30.00           C
HETATM    3  C2  DZR A 900       4.000   2.000   0.000  1.00 30.00           C
HETATM    4  C3  DZR A 900       2.000  -2.000   6.000  1.00 30.00           C
END
"""

MINI_CIF = """\
data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
HETATM 1 C1 DZR A 0.000 0.000 0.000
HETATM 2 C2 DZR A 4.000 2.000 0.000
HETATM 3 C3 DZR A 2.000 -2.000 6.000
#
"""

VINA_LOG = """\
Detected 8 CPUs
Reading input ... done.
mode |   affinity | dist from best mode
     | (kcal/mol) | rmsd l.b.| rmsd u.b.
-----+------------+----------+----------
   1       -9.400      0.000      0.000
   2       -8.700      1.823      3.401
   3       -8.100      2.044      4.112
Writing output ... done.
"""


class TestBoxDerivation:
    @pytest.mark.parametrize("suffix,text", [(".pdb", MINI_PDB), (".cif", MINI_CIF)])
    def test_box_is_centred_on_the_reference_ligand(self, tmp_path, suffix, text):
        path = tmp_path / f"ref{suffix}"
        path.write_text(text, encoding="utf-8")
        box = vina.box_from_ligand(path, "DZR", padding_a=6.0, min_size_a=18.0)
        assert box.center_x == pytest.approx(2.0)
        assert box.center_y == pytest.approx(0.0)
        assert box.center_z == pytest.approx(3.0)

    def test_box_respects_padding_and_minimum_size(self, tmp_path):
        path = tmp_path / "ref.pdb"
        path.write_text(MINI_PDB, encoding="utf-8")
        box = vina.box_from_ligand(path, "DZR", padding_a=6.0, min_size_a=18.0)
        # z spans 6 A, plus 2 x 6 A padding = 18 A; x and y are below the floor.
        assert box.size_z == pytest.approx(18.0)
        assert box.size_x == pytest.approx(18.0)
        assert box.volume_a3 > 0

    def test_a_missing_component_says_how_to_find_the_right_id(self, tmp_path):
        path = tmp_path / "ref.pdb"
        path.write_text(MINI_PDB, encoding="utf-8")
        with pytest.raises(ValueError, match="chemical component identifier"):
            vina.box_from_ligand(path, "IVA")

    def test_protein_atoms_are_not_mistaken_for_the_ligand(self, tmp_path):
        path = tmp_path / "ref.pdb"
        path.write_text(MINI_PDB, encoding="utf-8")
        coords = vina.extract_ligand_coords(path, "DZR")
        assert len(coords) == 3
        assert (10.0, 10.0, 10.0) not in coords


class TestVinaPlumbing:
    def test_log_parsing_recovers_every_mode_in_order(self):
        poses = vina.parse_vina_log(VINA_LOG)
        assert [p.rank for p in poses] == [1, 2, 3]
        assert poses[0].affinity_kcal_mol == pytest.approx(-9.4)
        assert poses[1].rmsd_lb == pytest.approx(1.823)

    def test_prose_lines_are_not_parsed_as_poses(self):
        assert vina.parse_vina_log("Reading input ... done.\nDetected 8 CPUs\n") == []

    def test_config_round_trips_through_a_file(self, tmp_path):
        box = vina.DockingBox(1.0, 2.0, 3.0, 20.0, 20.0, 20.0)
        config = vina.VinaConfig(
            receptor=Path("rec.pdbqt"), ligand=Path("lig.pdbqt"), box=box, seed=7
        )
        text = vina.write_config(config, tmp_path / "run.conf").read_text()
        assert "center_x = 1.000" in text
        assert "seed = 7" in text
        assert "exhaustiveness = 32" in text

    def test_dry_run_writes_a_plan_without_a_binary(self, tmp_path):
        box = vina.DockingBox(0.0, 0.0, 0.0, 20.0, 20.0, 20.0)
        config = vina.VinaConfig(
            receptor=tmp_path / "rec.pdbqt", ligand=tmp_path / "lig.pdbqt", box=box
        )
        run = vina.run_vina(config, tmp_path, dry_run=True)
        assert run.poses == []
        assert (tmp_path / "rec__lig.conf").is_file()

    def test_best_score_without_poses_is_an_error_not_a_zero(self):
        box = vina.DockingBox(0.0, 0.0, 0.0, 20.0, 20.0, 20.0)
        run = vina.DockingRun(config=vina.VinaConfig(Path("r"), Path("l"), box))
        with pytest.raises(ValueError, match="no poses"):
            _ = run.best_score

    def test_score_spread_flags_a_shallow_site(self):
        box = vina.DockingBox(0.0, 0.0, 0.0, 20.0, 20.0, 20.0)
        run = vina.DockingRun(
            config=vina.VinaConfig(Path("r"), Path("l"), box),
            poses=vina.parse_vina_log(VINA_LOG),
        )
        assert run.score_spread == pytest.approx(1.3)

    def test_check_tooling_reports_every_binary(self):
        tools = vina.check_tooling()
        assert {"vina", "gmx", "obabel"} <= set(tools)


class TestCalibration:
    @staticmethod
    def points(n=5, slope=0.75, intercept=-1.5):
        scores = np.linspace(-11.0, -6.0, n)
        out = []
        for i, s in enumerate(scores):
            dg = slope * s + intercept
            kd = math.exp(dg / (1.987204258640832e-3 * 310.15))
            out.append(calibrate.ReferencePoint(f"d{i}", "HCN4", float(s), kd))
        return out

    def test_a_perfect_fit_is_recovered(self):
        cal = calibrate.fit_calibration(self.points(), target="HCN4")
        assert cal.slope == pytest.approx(0.75, abs=1e-6)
        assert cal.intercept == pytest.approx(-1.5, abs=1e-6)
        assert cal.r_squared == pytest.approx(1.0, abs=1e-9)
        assert cal.rmse == pytest.approx(0.0, abs=1e-9)
        assert not cal.is_identity

    def test_too_few_points_refuses_rather_than_guesses(self):
        with pytest.raises(ValueError, match="at least 3 reference complexes"):
            calibrate.fit_calibration(self.points(2))

    def test_degenerate_scores_are_rejected(self):
        pts = [calibrate.ReferencePoint(f"d{i}", "T", -9.0, 1e-6) for i in range(4)]
        with pytest.raises(ValueError, match="identical"):
            calibrate.fit_calibration(pts)

    def test_report_translates_rmse_into_a_fold_error(self):
        cal = Calibration(slope=1.0, intercept=0.0, r_squared=0.5, n_points=4, rmse=1.0)
        text = calibrate.calibration_report(cal)
        assert "factor of" in text
        assert "fewer than five reference points" in text

    def test_redocking_rmsd_is_zero_for_an_identical_pose(self):
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        assert calibrate.redocking_rmsd(coords, coords) == pytest.approx(0.0)

    def test_redocking_rmsd_matches_the_definition(self):
        a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
        assert calibrate.redocking_rmsd(a, b) == pytest.approx(math.sqrt(25.0 / 2.0))

    def test_symmetry_groups_resolve_an_equivalent_assignment(self):
        docked = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        reference = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        naive = calibrate.redocking_rmsd(docked, reference)
        corrected = calibrate.redocking_rmsd(docked, reference, symmetry_groups=[[0, 1]])
        assert naive == pytest.approx(2.0)
        assert corrected == pytest.approx(0.0)

    def test_mismatched_shapes_are_rejected(self):
        with pytest.raises(ValueError, match="matching shape"):
            calibrate.redocking_rmsd(np.zeros((3, 3)), np.zeros((4, 3)))

    def test_the_shipped_affinity_cache_is_empty_and_honest(self):
        cache = calibrate.load_affinities()
        assert cache["format"] == "mol2eeg-affinities/1"
        assert cache["docking"] == [], "the released cache must not ship invented scores"
        assert cache["redocking_controls"]

    def test_reference_points_require_both_a_score_and_a_measurement(self):
        cache = {
            "docking": [
                {"drug": "a", "target": "T", "vina_score": -9.0, "measured_kd_M": 1e-6},
                {"drug": "b", "target": "T", "vina_score": -8.0},
                {"drug": "c", "target": "T", "measured_kd_M": 1e-7},
            ]
        }
        pts = calibrate.reference_points_from_cache(cache)
        assert [p.drug for p in pts] == ["a"]


class TestStructureSelection:
    def test_cav3_resolves_to_the_z944_structure(self):
        src = fetch.resolve_structure("Cav3.1", site="central_cavity", download=False)
        assert src.is_experimental and src.identifier == "6KZP"

    def test_closed_pore_hcn1_warns_against_pore_docking(self):
        src = fetch.resolve_structure("HCN1", site="pore", download=False)
        joined = " ".join(src.warnings)
        assert "CLOSED pore" in joined
        assert "8OFI" in joined

    def test_hcn4_is_the_open_pore_template(self):
        src = fetch.resolve_structure("HCN4", site="pore", download=False)
        assert src.identifier == "8OFI"
        assert not any("CLOSED" in w for w in src.warnings)

    def test_low_resolution_is_flagged(self):
        src = fetch.resolve_structure("HCN4", site="pore", download=False)
        assert any("side-chain positions" in w for w in src.warnings)

    def test_a_target_without_a_structure_falls_back_and_says_so(self):
        src = fetch.resolve_structure("HCN2", site="cnbd", download=False)
        assert not src.is_experimental
        assert src.kind in {"predicted", "homology"}
        assert src.identifier == "Q9UL51"
        assert any("no experimental structure" in w for w in src.warnings)

    def test_a_composite_current_cannot_be_docked(self):
        with pytest.raises(ValueError, match="not a dockable molecular entity"):
            fetch.resolve_structure("thalamic_Ih", download=False)

    def test_download_without_a_destination_is_an_error(self):
        with pytest.raises(ValueError, match="out_dir is required"):
            fetch.resolve_structure("Cav3.1", download=True)

    def test_colabfold_command_is_built_not_run(self, tmp_path):
        cmd = fetch.colabfold_command(tmp_path / "seq.fasta", tmp_path / "out")
        assert cmd[0] == "colabfold_batch"
        assert "--templates" in cmd

    def test_bad_pdb_identifier_is_rejected_before_any_request(self, tmp_path):
        with pytest.raises(ValueError, match="four characters"):
            fetch.fetch_pdb("6KZPX", tmp_path)


class TestLigandPreparation:
    def test_smiles_comes_from_the_registry(self):
        assert ligands.smiles_for("ethosuximide") == "CCC1(C)CC(=O)NC1=O"

    def test_an_ion_is_refused(self):
        with pytest.raises(ValueError, match="not a dockable small molecule"):
            ligands.smiles_for("nickel")

    def test_dry_run_writes_the_smiles_and_names_the_output(self, tmp_path):
        out = ligands.prepare_ligand("ivabradine", tmp_path, dry_run=True)
        assert out.name == "ivabradine.pdbqt"
        assert (tmp_path / "ivabradine.smi").read_text().startswith("CO")


class TestMD:
    def test_mdp_templates_are_written_with_settings_substituted(self, tmp_path):
        settings = gromacs.MDSettings(production_ns=5.0, temperature_k=303.15)
        written = gromacs.write_mdp_files(tmp_path, settings)
        assert [p.name for p in written] == list(gromacs.MDP_TEMPLATES)
        md = (tmp_path / "md.mdp").read_text()
        assert f"nsteps          = {settings.production_steps}" in md
        assert "303.15" in md
        assert "@" not in md, "an unsubstituted placeholder survived"

    def test_production_step_count_matches_the_requested_length(self):
        settings = gromacs.MDSettings(production_ns=20.0, timestep_fs=2.0)
        assert settings.production_steps == 10_000_000

    def test_membrane_pressure_coupling_is_semi_isotropic(self, tmp_path):
        gromacs.write_mdp_files(tmp_path)
        for stage in ("npt", "md"):
            assert "semiisotropic" in (tmp_path / f"{stage}.mdp").read_text()

    def test_workflow_is_planned_in_order_and_not_executed(self, tmp_path):
        commands = gromacs.run_workflow("sys.gro", "topol.top", tmp_path, dry_run=True)
        mdps = [c[c.index("-f") + 1] for c in commands if c[1] == "grompp"]
        assert [Path(m).stem for m in mdps] == ["em", "nvt", "npt", "md"]
        assert any(c[1] == "mdrun" for c in commands)
        assert any(c[1] == "rms" for c in commands)
        # Nothing may have been executed: only the .mdp files exist.
        assert not (tmp_path / "md.tpr").exists()

    @pytest.mark.parametrize(
        ("trace", "expected", "reason"),
        [
            (np.full(200, 0.15), True, "stable"),
            (np.linspace(0.1, 1.4, 200), False, "drifted"),
            (np.concatenate([np.full(100, 0.1), np.tile([0.0, 0.8], 50)]), False, "plateau"),
        ],
    )
    def test_stability_verdict(self, trace, expected, reason):
        ok, message = gromacs.stability_verdict(list(trace))
        assert ok is expected
        assert reason in message or ok

    def test_a_short_trace_is_not_judged(self):
        ok, message = gromacs.stability_verdict([0.1, 0.2])
        assert not ok and "too short" in message
