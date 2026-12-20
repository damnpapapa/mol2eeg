"""The JavaScript core must agree with the Python it was ported from.

``web/mol2eeg-core.js`` duplicates the lookup-table interpolator, the drive
resynthesis, the Jansen-Rit column, the Welch estimator and the peak finder.
Duplicated numerics drift. These tests run the JavaScript under Node and
compare it against the Python implementation on the same conditions, so a
divergence shows up as a failing test rather than as a browser demo that
quietly disagrees with the package.

Skipped when Node is not installed; marked ``external`` so a minimal CI run can
deselect them.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mol2eeg import pipeline
from mol2eeg.pharmacology.registry import get_drug

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed"),
    pytest.mark.skipif(
        not (WEB_DIR / "mol2eeg-core.js").is_file(),
        reason="web bundle not present (run `mol2eeg export-web --out web/`)",
    ),
]

_HARNESS = r"""
import { readFileSync } from "node:fs";
import * as core from "./mol2eeg-core.js";

const lut = core.makeLut(JSON.parse(readFileSync("./thalamic_lut.json", "utf8")));
const drugs = JSON.parse(readFileSync("./drugs.json", "utf8")).drugs;
const cases = JSON.parse(process.argv[2]);
const out = [];
for (const c of cases) {
  const mod = c.drug
    ? core.modulationFor(drugs[c.drug].effects, c.conc)
    : { gHScale: 1, hVHalfShift: 0, gTScale: 1 };
  const r = core.runPipeline(lut, mod, { seed: 0 });
  out.push({
    label: c.label,
    gHScale: mod.gHScale,
    hVHalfShift: mod.hVHalfShift,
    gTScale: mod.gTScale,
    f0: r.features.f0_hz,
    amplitude: r.features.amplitude,
    found: r.peak.found,
    frequency: r.peak.found ? r.peak.frequencyHz : null,
    bandPower: r.peak.bandPower,
    exponent: r.peak.aperiodic ? r.peak.aperiodic.exponent : null,
  });
}
console.log(JSON.stringify(out));
"""

CASES = [
    {"label": "control", "drug": None, "conc": 0.0},
    {"label": "ivabradine", "drug": "ivabradine", "conc": 1e-5},
    {"label": "ethosuximide", "drug": "ethosuximide", "conc": 1e-3},
    {"label": "z944", "drug": "z944", "conc": 1e-6},
    {"label": "camp", "drug": "camp", "conc": 5e-6},
]


@pytest.fixture(scope="module")
def js_results(tmp_path_factory):
    """Run the JavaScript core once and return its results by label."""
    harness = WEB_DIR / "_parity_harness.mjs"
    harness.write_text(_HARNESS, encoding="utf-8")
    try:
        completed = subprocess.run(
            ["node", harness.name, json.dumps(CASES)],
            cwd=WEB_DIR,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
    finally:
        harness.unlink(missing_ok=True)
    return {r["label"]: r for r in json.loads(completed.stdout)}


@pytest.fixture(scope="module")
def py_results():
    """Run the same conditions through the Python pipeline."""
    settings = pipeline.SimulationSettings(duration_s=16.0, seed=0)
    out = {}
    for case in CASES:
        kwargs = (
            {} if case["drug"] is None else {"drug": case["drug"], "concentration_m": case["conc"]}
        )
        out[case["label"]] = pipeline.simulate(mode="lut", settings=settings, **kwargs)
    return out


@pytest.mark.parametrize("label", [c["label"] for c in CASES])
def test_gating_handles_match(label, js_results, py_results):
    js, py = js_results[label], py_results[label]
    assert js["gHScale"] == pytest.approx(py.modulation.g_h_scale, rel=1e-9, abs=1e-12)
    assert js["gTScale"] == pytest.approx(py.modulation.g_t_scale, rel=1e-9, abs=1e-12)
    assert js["hVHalfShift"] == pytest.approx(py.modulation.h_v_half_shift, abs=1e-9)


@pytest.mark.parametrize("label", [c["label"] for c in CASES])
def test_interpolated_features_match(label, js_results, py_results):
    """Trilinear interpolation, including the circular phase average."""
    js, py = js_results[label], py_results[label]
    assert js["amplitude"] == pytest.approx(py.features.amplitude, rel=1e-9, abs=1e-12)
    if py.features.amplitude > 0:
        assert js["f0"] == pytest.approx(py.features.f0_hz, rel=1e-9)


@pytest.mark.parametrize("label", [c["label"] for c in CASES])
def test_peak_detection_agrees(label, js_results, py_results):
    """Different random streams, so the tolerance is the spectral resolution."""
    js, py = js_results[label], py_results[label]
    assert js["found"] == py.peak.found, f"{label}: disagreement on whether a peak exists"
    if py.peak.found:
        assert js["frequency"] == pytest.approx(py.peak.frequency_hz, abs=0.3)


@pytest.mark.parametrize("label", [c["label"] for c in CASES])
def test_band_power_agrees_within_noise(label, js_results, py_results):
    js, py = js_results[label], py_results[label]
    assert js["bandPower"] == pytest.approx(py.alpha_power, rel=0.35)


_SPECTRUM_HARNESS = r"""
import * as core from "./mol2eeg-core.js";
const input = JSON.parse(process.argv[2]);
const freqs = Float64Array.from(input.freqs);
const psd = Float64Array.from(input.psd);
const fit = core.fitAperiodic(freqs, psd);
const peak = core.findAlphaPeak(freqs, psd, { searchBand: [6, 14] });
console.log(JSON.stringify({
  exponent: fit.exponent,
  offset: fit.offset,
  found: peak.found,
  frequency: peak.found ? peak.frequencyHz : null,
  prominence: peak.found ? peak.prominenceDb : null,
  bandPower: peak.bandPower,
}));
"""


def test_aperiodic_fit_and_peak_agree_on_an_identical_spectrum():
    """Compare the algorithms, not two different noise realisations.

    Both implementations are handed the same analytic spectrum -- a known
    1/f^1.8 background with a known 10.4 Hz peak -- so any disagreement is a
    port error rather than sampling variability.
    """
    import numpy as np

    from mol2eeg.spectrum.peaks import find_alpha_peak, fit_aperiodic
    from mol2eeg.spectrum.psd import Spectrum

    freqs = np.linspace(0.25, 60.0, 240)
    background = 10.0 * freqs**-1.8
    peak = 1.0 + 2.5 * np.exp(-0.5 * ((freqs - 10.4) / 0.8) ** 2)
    psd_values = background * peak
    spectrum = Spectrum(freqs=freqs, psd=psd_values, fs=1000.0, nperseg=4096)

    py_fit = fit_aperiodic(spectrum)
    py_peak = find_alpha_peak(spectrum, search_band_hz=(6.0, 14.0))

    harness = WEB_DIR / "_spectrum_harness.mjs"
    harness.write_text(_SPECTRUM_HARNESS, encoding="utf-8")
    try:
        payload = json.dumps({"freqs": freqs.tolist(), "psd": psd_values.tolist()})
        completed = subprocess.run(
            ["node", harness.name, payload],
            cwd=WEB_DIR,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    finally:
        harness.unlink(missing_ok=True)
    js = json.loads(completed.stdout)

    assert js["exponent"] == pytest.approx(py_fit.exponent, abs=1e-6)
    assert js["offset"] == pytest.approx(py_fit.offset, abs=1e-6)
    assert js["found"] is py_peak.found
    assert js["frequency"] == pytest.approx(py_peak.frequency_hz, abs=1e-6)
    assert js["prominence"] == pytest.approx(py_peak.prominence_db, abs=1e-6)
    assert js["bandPower"] == pytest.approx(py_peak.band_power, rel=1e-9)
    # And the fit must actually recover the ground truth it was given.
    assert py_fit.exponent == pytest.approx(1.8, abs=0.15)
    assert py_peak.frequency_hz == pytest.approx(10.4, abs=0.3)


def test_the_browser_registry_matches_the_package_registry():
    """The trimmed drugs.json served to the page must not have drifted."""
    payload = json.loads((WEB_DIR / "drugs.json").read_text(encoding="utf-8"))
    for key, entry in payload["drugs"].items():
        drug = get_drug(key)
        assert entry["display_name"] == drug.display_name
        wanted = [e for e in drug.effects if e.target in {"thalamic_Ih", "Cav3.1"}]
        assert len(entry["effects"]) == len(wanted)
        for shipped, source in zip(entry["effects"], wanted, strict=True):
            assert shipped["potency_M"] == pytest.approx(source.potency_m)
            assert shipped["e_max"] == pytest.approx(source.e_max)
            assert shipped["confidence"] == source.confidence


def test_the_browser_lut_matches_the_bundled_one():
    from mol2eeg.models.lut import ThalamicLUT, load_lut

    shipped = ThalamicLUT.from_dict(
        json.loads((WEB_DIR / "thalamic_lut.json").read_text(encoding="utf-8"))
    )
    bundled = load_lut()
    assert shipped.shape == bundled.shape
    assert shipped.metadata.get("built_utc") == bundled.metadata.get("built_utc")
