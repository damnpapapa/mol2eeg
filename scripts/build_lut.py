#!/usr/bin/env python3
"""Build the thalamic response lookup table shipped with the package.

Simulates the TC/nRt pair over a grid of the three pharmacological handles --
HCN conductance scale, HCN V-half shift, Ca_v3 conductance scale -- reduces each
drive trace to the features of :mod:`mol2eeg.models.lut`, and writes
``src/mol2eeg/data/thalamic_lut.json``.

The whole grid is simulated as a single vectorised ensemble, so wall time is
roughly that of one long simulation rather than one per grid point.

Usage
-----
::

    python scripts/build_lut.py                 # default grid
    python scripts/build_lut.py --quick         # coarse grid, for testing
    python scripts/build_lut.py --duration 20   # longer traces, finer f0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mol2eeg.models.lut import FEATURE_NAMES, ThalamicLUT, extract_features
from mol2eeg.models.thalamic import (
    default_params,
    ensemble_params,
    simulate_thalamic,
)

#: Default grid.  Chosen to cover full block (0.0) through mild potentiation
#: (1.5x) of each conductance, and the cAMP/lamotrigine range of V-half shifts.
DEFAULT_GRID = {
    "g_h_scale": [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.5],
    "h_v_half_shift": [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0],
    "g_t_scale": [0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.25],
}

QUICK_GRID = {
    "g_h_scale": [0.0, 0.5, 1.0, 1.5],
    "h_v_half_shift": [0.0, 10.0],
    "g_t_scale": [0.0, 0.5, 1.0],
}


def build(
    grid: dict[str, list[float]],
    *,
    duration_ms: float,
    dt_ms: float,
    discard_ms: float,
    seed: int,
    progress: bool,
) -> ThalamicLUT:
    """Simulate the grid and return the assembled table."""
    gh = np.asarray(grid["g_h_scale"], dtype=np.float64)
    dv = np.asarray(grid["h_v_half_shift"], dtype=np.float64)
    gt = np.asarray(grid["g_t_scale"], dtype=np.float64)
    n_total = gh.size * dv.size * gt.size

    base = default_params()
    params = ensemble_params(base, gh, dv, gt)
    assert params.ensemble_size == n_total

    print(
        f"grid {gh.size} x {dv.size} x {gt.size} = {n_total} conditions, "
        f"{duration_ms / 1000:.0f} s each at dt={dt_ms} ms",
        flush=True,
    )
    t0 = time.time()
    result = simulate_thalamic(
        params,
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        discard_ms=discard_ms,
        record_dt_ms=1.0,
        seed=seed,
        progress=progress,
    )
    elapsed = time.time() - t0
    print(f"simulation done in {elapsed:.0f} s", flush=True)

    fs = result.sampling_rate_hz
    features = np.empty((n_total, len(FEATURE_NAMES)), dtype=np.float64)
    for i in range(n_total):
        features[i] = extract_features(result.drive[:, i], fs).as_array()

    table = features.reshape(gh.size, dv.size, gt.size, len(FEATURE_NAMES))

    metadata = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_ms": duration_ms,
        "dt_ms": dt_ms,
        "discard_ms": discard_ms,
        "record_dt_ms": 1.0,
        "seed": seed,
        "simulation_seconds": round(elapsed, 1),
        "n_conditions": n_total,
        "thalamic_defaults": {
            "tc_g_leak": base.tc_spiking.g_leak,
            "tc_e_leak": base.tc_spiking.e_leak,
            "tc_i_app": float(np.asarray(base.tc_i_app).ravel()[0]),
            "tc_g_t": base.tc_cav3.g_max,
            "tc_g_h": base.tc_hcn.g_max,
            "tc_hcn_v_half": base.tc_hcn.v_half,
            "g_ampa": base.ampa.g_max,
            "g_gaba_a": base.gaba_a.g_max,
            "noise_sigma": base.noise_sigma,
        },
    }
    return ThalamicLUT(
        g_h_scale=gh, h_v_half_shift=dv, g_t_scale=gt, table=table, metadata=metadata
    )


def summarise(lut: ThalamicLUT) -> None:
    """Print a readable slice of the table for a sanity check."""
    gh, dv, gt = lut.g_h_scale, lut.h_v_half_shift, lut.g_t_scale
    j = int(np.argmin(np.abs(dv - 0.0)))
    print(f"\nf0 (Hz) at h_v_half_shift = {dv[j]:+.0f} mV")
    print("  g_t\\g_h " + "".join(f"{v:7.2f}" for v in gh))
    for k, t in enumerate(gt):
        row = "".join(
            f"{lut.table[i, j, k, 0]:7.2f}" if np.isfinite(lut.table[i, j, k, 0]) else "    ---"
            for i in range(gh.size)
        )
        print(f"  {t:6.2f}  {row}")
    print(f"\namplitude at h_v_half_shift = {dv[j]:+.0f} mV")
    print("  g_t\\g_h " + "".join(f"{v:7.2f}" for v in gh))
    for k, t in enumerate(gt):
        row = "".join(f"{lut.table[i, j, k, 1]:7.3f}" for i in range(gh.size))
        print(f"  {t:6.2f}  {row}")
    control = lut.interpolate(1.0, 0.0, 1.0)
    print(
        f"\ncontrol point: f0={control.f0_hz:.2f} Hz  amp={control.amplitude:.4f}  "
        f"osc={control.osc_index:.3f}  h2={control.h2:.2f} h3={control.h3:.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="use the coarse test grid")
    ap.add_argument("--duration", type=float, default=16.0, help="trace length, seconds")
    ap.add_argument("--dt", type=float, default=0.05, help="integration step, ms")
    ap.add_argument("--discard", type=float, default=1500.0, help="transient, ms")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "src" / "mol2eeg" / "data" / "thalamic_lut.json",
    )
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)

    lut = build(
        QUICK_GRID if args.quick else DEFAULT_GRID,
        duration_ms=args.duration * 1000.0,
        dt_ms=args.dt,
        discard_ms=args.discard,
        seed=args.seed,
        progress=args.progress,
    )
    summarise(lut)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lut.save(args.out)
    size_kb = args.out.stat().st_size / 1024
    print(f"\nwrote {args.out} ({size_kb:.0f} kB)")

    # Also drop a compact copy next to the web demo.
    web_out = REPO_ROOT / "web" / "thalamic_lut.json"
    if web_out.parent.is_dir():
        web_out.write_text(
            json.dumps(lut.to_dict(), separators=(",", ":")), encoding="utf-8"
        )
        print(f"wrote {web_out} ({web_out.stat().st_size / 1024:.0f} kB, minified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
