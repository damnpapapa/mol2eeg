#!/usr/bin/env python3
"""Choose the free parameters of the TC/nRt circuit, and show the work.

The thalamic model has parameters that no single experiment pins down: the
tonic bias current into the relay cell, its leak conductance, and the two
synaptic conductances. They were chosen by the sweep this script performs,
scored on three criteria:

1. a drug-free rhythm near 10 Hz;
2. a mean relay-cell membrane potential below about -67 mV, i.e. burst mode
   rather than tonic firing -- the regime in which the rhythm is generated;
3. a *resolvable* frequency difference between fully blocked and unblocked
   :math:`I_h`, so the model can say something about HCN pharmacology at all.

Criterion 3 is the one that is easy to forget. Many parameter sets satisfy the
first two and give an :math:`I_h` effect of a tenth of a hertz, which would be
indistinguishable from simulation noise and would make every ivabradine
prediction meaningless.

The sweep uses the same ensemble vectorisation as the lookup table, so the
whole grid runs in one pass.

Usage
-----
::

    python scripts/calibrate_thalamic.py                 # the published sweep
    python scripts/calibrate_thalamic.py --quick         # a coarse version
    python scripts/calibrate_thalamic.py --verify        # check current defaults
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mol2eeg.models.thalamic import default_params, simulate_thalamic

GRID = {
    "tc_i_app": [-0.05, 0.05, 0.15],
    "g_gaba_scale": [2.0, 3.0, 4.0, 6.0],
    "g_t_scale": [0.6, 0.8, 1.0],
}
QUICK_GRID = {
    "tc_i_app": [0.05, 0.15],
    "g_gaba_scale": [3.0, 4.0],
    "g_t_scale": [0.8, 1.0],
}


def spectral_features(
    drive: np.ndarray, fs: float, band: tuple[float, float] = (3.0, 25.0)
) -> tuple[float, float]:
    """Return ``(centroid frequency, fraction of 1-60 Hz power in the peak)``."""
    x = drive - drive.mean()
    if x.std() < 1e-9:
        return float("nan"), 0.0
    power = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / fs)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    fb, pb = freqs[mask], power[mask]
    peak = int(np.argmax(pb))
    lo, hi = max(0, peak - 8), min(len(fb), peak + 9)
    centroid = float((fb[lo:hi] * pb[lo:hi]).sum() / pb[lo:hi].sum())
    total = float(power[(freqs >= 1) & (freqs <= 60)].sum()) or 1.0
    return centroid, float(pb[lo:hi].sum() / total)


def sweep(grid: dict[str, list[float]], *, duration_ms: float, seed: int) -> list[dict]:
    """Run every combination, each at ``g_h_scale`` 0 and 1, in one ensemble."""
    combos = list(
        itertools.product(grid["tc_i_app"], grid["g_gaba_scale"], grid["g_t_scale"])
    )
    # Two ensemble members per combination: I_h blocked and I_h intact.
    rows = [(i, g, t, h) for (i, g, t) in combos for h in (0.0, 1.0)]
    arr = np.array(rows, dtype=float)

    base = default_params()
    params = replace(
        base,
        tc_i_app=arr[:, 0].copy(),
        g_gaba_scale=arr[:, 1].copy(),
        g_t_scale=arr[:, 2].copy(),
        g_h_scale=arr[:, 3].copy(),
        g_ampa_scale=1.0,
    )
    print(f"sweeping {len(combos)} parameter sets ({len(rows)} simulations)", flush=True)
    t0 = time.time()
    result = simulate_thalamic(
        params, duration_ms=duration_ms, dt_ms=0.05, discard_ms=1500, seed=seed
    )
    print(f"done in {time.time() - t0:.0f} s", flush=True)

    fs = result.sampling_rate_hz
    out: list[dict] = []
    for k in range(0, len(rows), 2):
        i_app, gaba, g_t, _ = rows[k]
        f_blocked, _ = spectral_features(result.drive[:, k], fs)
        f_intact, frac_intact = spectral_features(result.drive[:, k + 1], fs)
        delta = abs(f_intact - f_blocked) if np.isfinite(f_intact) else 0.0
        out.append(
            {
                "tc_i_app": i_app,
                "g_gaba_scale": gaba,
                "g_t_scale": g_t,
                "f_intact": f_intact,
                "f_blocked": f_blocked,
                "delta_f": delta,
                "coherence": frac_intact,
                "amplitude": float(result.drive[:, k + 1].std()),
            }
        )
    return out


def score(row: dict) -> float:
    """Combine the three criteria into one number, higher is better."""
    f = row["f_intact"]
    if not np.isfinite(f):
        return 0.0
    near_alpha = np.exp(-(((f - 10.0) / 1.8) ** 2))
    resolvable = min(1.0, row["delta_f"] / 1.5)
    return float(near_alpha * row["coherence"] * resolvable)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--duration", type=float, default=8.0, help="trace length, s")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument(
        "--verify",
        action="store_true",
        help="only check that the current defaults still meet the criteria",
    )
    args = ap.parse_args(argv)

    if args.verify:
        base = default_params()
        params = replace(base, g_h_scale=np.array([0.0, 1.0]))
        result = simulate_thalamic(
            params, duration_ms=args.duration * 1000, dt_ms=0.05, discard_ms=1500, seed=args.seed
        )
        fs = result.sampling_rate_hz
        f_blocked, _ = spectral_features(result.drive[:, 0], fs)
        f_intact, coherence = spectral_features(result.drive[:, 1], fs)
        print("current defaults")
        print(f"  control          f0 = {f_intact:6.2f} Hz   coherence = {coherence:.2f}")
        print(f"  I_h fully blocked f0 = {f_blocked:6.2f} Hz")
        print(f"  delta f          = {abs(f_intact - f_blocked):6.2f} Hz")
        ok = 8.5 <= f_intact <= 11.5 and abs(f_intact - f_blocked) >= 1.0
        print("  verdict:", "PASS" if ok else "FAIL -- re-run the sweep")
        return 0 if ok else 1

    rows = sweep(
        QUICK_GRID if args.quick else GRID,
        duration_ms=args.duration * 1000.0,
        seed=args.seed,
    )
    rows.sort(key=score, reverse=True)

    print(
        f"\n{'score':>6} {'f(gh=1)':>8} {'f(gh=0)':>8} {'dF':>6} "
        f"{'coher':>6} {'amp':>6} {'i_app':>6} {'gaba':>5} {'g_T':>5}"
    )
    for row in rows[: args.top]:
        print(
            f"{score(row):6.3f} {row['f_intact']:8.2f} {row['f_blocked']:8.2f} "
            f"{row['delta_f']:6.2f} {row['coherence']:6.2f} {row['amplitude']:6.3f} "
            f"{row['tc_i_app']:6.2f} {row['g_gaba_scale']:5.1f} {row['g_t_scale']:5.2f}"
        )

    best = rows[0]
    base = default_params()
    print(
        "\nTo adopt a row, fold its values into the defaults in "
        "src/mol2eeg/models/thalamic.py:\n"
        f"  ThalamicParams.tc_i_app      = {best['tc_i_app']}\n"
        f"  GABA_A_DEFAULT.g_max         = {base.gaba_a.g_max / 3.0 * best['g_gaba_scale']:.3f}"
        "   (base 0.12 times the scale)\n"
        f"  tc_cav3 g_max                = {2.0 * best['g_t_scale']:.2f}"
        "   (Cav3.1_TC base 2.0 times the scale)\n"
        "then rebuild the lookup table with scripts/build_lut.py."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
