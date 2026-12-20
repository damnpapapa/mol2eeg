"""The command-line interface: parsing, exit codes and output."""

from __future__ import annotations

import json
from itertools import pairwise

import pytest

from mol2eeg import cli


class TestConcentrationParsing:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("10uM", 1e-5),
            ("10 uM", 1e-5),
            ("10\u00b5M", 1e-5),
            ("1mM", 1e-3),
            ("1.5 mM", 1.5e-3),
            ("500nM", 5e-7),
            ("2pM", 2e-12),
            ("0.25M", 0.25),
            ("2.5e-7", 2.5e-7),
            ("0", 0.0),
        ],
    )
    def test_units(self, text, expected):
        assert cli.parse_concentration(text) == pytest.approx(expected)

    def test_garbage_is_rejected(self):
        with pytest.raises(ValueError):
            cli.parse_concentration("a lot")


class TestCommands:
    def test_simulate_control(self, capsys):
        assert cli.main(["simulate", "--mode", "lut", "--duration", "12"]) == 0
        out = capsys.readouterr().out
        assert "control (drug-free)" in out
        assert "band power:" in out
        assert "thalamic drive:" in out

    def test_simulate_a_drug_prints_caveats(self, capsys):
        code = cli.main(["simulate", "--drug", "ivabradine", "--dose", "10uM", "--duration", "12"])
        assert code == 0
        out = capsys.readouterr().out
        assert "Ivabradine" in out
        assert "caveats:" in out
        assert "confidence: medium" in out

    def test_simulate_a_cocktail(self, capsys):
        code = cli.main(
            [
                "simulate",
                "--cocktail",
                "ivabradine=10uM",
                "ethosuximide=1mM",
                "--duration",
                "12",
            ]
        )
        assert code == 0
        assert "cocktail" in capsys.readouterr().out

    def test_malformed_cocktail_entry_is_reported(self):
        with pytest.raises(SystemExit, match="NAME=DOSE"):
            cli.main(["simulate", "--cocktail", "ivabradine"])

    def test_simulate_can_write_a_spectrum(self, tmp_path, capsys):
        out = tmp_path / "psd.txt"
        code = cli.main(["simulate", "--duration", "12", "--save-spectrum", str(out)])
        assert code == 0 and out.is_file()
        header = out.read_text().splitlines()[0]
        assert "frequency_hz" in header

    def test_dose_response_writes_json(self, tmp_path, capsys):
        out = tmp_path / "dr.json"
        code = cli.main(
            [
                "dose-response",
                "--drug",
                "ivabradine",
                "--from",
                "1nM",
                "--to",
                "100uM",
                "-n",
                "5",
                "--duration",
                "12",
                "--out",
                str(out),
            ]
        )
        assert code == 0
        payload = json.loads(out.read_text())
        assert payload["drug"] == "ivabradine"
        assert len(payload["points"]) == 6  # five doses plus the control
        scales = [p["g_h_scale"] for p in payload["points"]]
        assert all(b <= a + 1e-12 for a, b in pairwise(scales))

    def test_list_drugs(self, capsys):
        assert cli.main(["list", "drugs"]) == 0
        out = capsys.readouterr().out
        assert "ivabradine" in out and "thalamic_Ih" in out

    def test_list_targets(self, capsys):
        assert cli.main(["list", "targets"]) == 0
        out = capsys.readouterr().out
        assert "Cav3.1" in out and "structure(s)" in out

    def test_show_prints_citations(self, capsys):
        assert cli.main(["show", "ethosuximide"]) == 0
        out = capsys.readouterr().out
        assert "Gomora" in out
        assert "medium" in out
        assert "cav3_block" in out

    def test_show_an_unknown_drug_exits_non_zero(self, capsys):
        assert cli.main(["show", "aspirin"]) == 2
        assert "error:" in capsys.readouterr().err

    def test_doctor_reports_both_halves(self, capsys):
        assert cli.main(["doctor"]) == 0
        out = capsys.readouterr().out
        assert "simulation layer" in out
        assert "structural layer" in out
        assert "thalamic LUT" in out

    def test_dock_without_a_box_refuses(self, tmp_path, capsys):
        code = cli.main(
            [
                "dock",
                "--drug",
                "ivabradine",
                "--target",
                "HCN4",
                "--out",
                str(tmp_path),
                "--dry-run",
            ]
        )
        assert code == 1
        assert "NOT DERIVED" in capsys.readouterr().out

    def test_export_web(self, tmp_path, capsys):
        assert cli.main(["export-web", "--out", str(tmp_path)]) == 0
        assert (tmp_path / "index.html").is_file()
        assert (tmp_path / "thalamic_lut.json").is_file()
        assert (tmp_path / "drugs.json").is_file()
        assert not (tmp_path / "standalone.html").exists()
        assert "http.server" in capsys.readouterr().out

    def test_export_web_standalone_needs_no_other_file(self, tmp_path):
        assert cli.main(["export-web", "--out", str(tmp_path), "--standalone"]) == 0
        page = (tmp_path / "standalone.html").read_text(encoding="utf-8")
        # No import of the core module and no fetch of the data files: both are
        # inlined, which is what lets the file open from file://.
        assert 'from "./mol2eeg-core.js"' not in page
        assert '"mol2eeg-thalamic-lut/1"' in page
        assert '"mol2eeg-drugs/1"' in page

    def test_version_flag(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--version"])
        assert exc.value.code == 0
        assert "mol2eeg" in capsys.readouterr().out

    def test_a_subcommand_is_required(self):
        with pytest.raises(SystemExit):
            cli.main([])


def test_parser_builds_without_running_anything():
    parser = cli.build_parser()
    args = parser.parse_args(["simulate", "--drug", "camp", "--dose", "1uM"])
    assert args.drug == "camp" and args.mode == "lut"
