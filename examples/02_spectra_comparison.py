#!/usr/bin/env python3
"""The whole chain in one figure, for four conditions.

Four rows, one per condition: the HCN activation curve the drug produces, the
thalamic drive it generates, and the EEG spectrum that comes out. This is the
figure that makes the asymmetry between the two currents visible -- blocking
I_h shifts the peak, blocking I_T removes it.

Writes ``examples/output/spectra_comparison.png``.

Run with::

    python examples/02_spectra_comparison.py --mode lut    # seconds
    python examples/02_spectra_comparison.py --mode full   # minutes, reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mol2eeg import simulate
from mol2eeg.channels import hcn
from mol2eeg.pipeline import SimulationSettings

OUT_DIR = Path(__file__).parent / "output"

CONDITIONS = [
    (None, 0.0, "Control", "#5c6e7d"),
    ("ivabradine", 1e-5, "Ivabradine 10 uM", "#0f7f85"),
    ("ethosuximide", 1e-3, "Ethosuximide 1 mM", "#b4651b"),
    ("z944", 1e-6, "Z944 1 uM", "#a93545"),
]


def main(argv: list[str] | None = None) -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["lut", "full"], default="lut")
    args = ap.parse_args(argv)

    settings = SimulationSettings(duration_s=16.0, seed=0)
    base_hcn = hcn.params_for("thalamic")

    fig, axes = plt.subplots(
        len(CONDITIONS), 3, figsize=(12.5, 2.5 * len(CONDITIONS)),
        gridspec_kw={"width_ratios": [1, 1.4, 1.6]},
    )

    control_spectrum = None
    for row, (drug, dose, label, colour) in enumerate(CONDITIONS):
        kwargs = {} if drug is None else {"drug": drug, "concentration_m": dose}
        result = simulate(mode=args.mode, settings=settings, **kwargs)
        print(result.summary())
        if control_spectrum is None:
            control_spectrum = result.spectrum

        # --- gating ---------------------------------------------------------
        ax = axes[row, 0]
        v = np.linspace(-130, -35, 300)
        ax.plot(v, hcn.m_inf(v, base_hcn), color="0.65", ls="--", lw=1.2)
        mod_hcn = base_hcn.with_modulation(
            g_scale=result.modulation.g_h_scale,
            v_half_shift=result.modulation.h_v_half_shift,
        )
        ax.plot(
            v, hcn.m_inf(v, mod_hcn) * result.modulation.g_h_scale, color=colour, lw=2
        )
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel(label, fontsize=9, fontweight="bold")
        if row == 0:
            ax.set_title("HCN activation (scaled by block)", fontsize=9)
        if row == len(CONDITIONS) - 1:
            ax.set_xlabel("membrane potential (mV)")

        # --- thalamic drive --------------------------------------------------
        ax = axes[row, 1]
        n = min(800, result.drive.size)
        t = np.arange(n) / 1000.0
        ax.plot(t, result.drive[-n:] - result.drive.mean(), color=colour, lw=0.9)
        ax.set_ylim(-0.35, 0.35)
        if row == 0:
            ax.set_title("thalamic drive to cortex", fontsize=9)
        if row == len(CONDITIONS) - 1:
            ax.set_xlabel("time (s)")
        f0 = result.features.f0_hz
        rhythmic = np.isfinite(f0) and result.features.amplitude > 1e-4
        ax.text(
            0.98, 0.93,
            f"f0 = {f0:.2f} Hz" if rhythmic else "pacemaker silent",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.35",
        )

        # --- spectrum --------------------------------------------------------
        ax = axes[row, 2]
        s = result.spectrum
        band = (s.freqs >= 1.5) & (s.freqs <= 45)
        ax.axvspan(8, 13, color="#0f7f85", alpha=0.06)
        ax.semilogx(
            control_spectrum.freqs[band], 10 * np.log10(control_spectrum.psd[band]),
            color="0.65", ls="--", lw=1.1,
        )
        ax.semilogx(s.freqs[band], 10 * np.log10(s.psd[band]), color=colour, lw=1.6)
        if result.peak.found:
            ax.plot(
                result.peak.frequency_hz, 10 * np.log10(result.peak.power),
                "o", mfc="none", mec=colour, ms=8, mew=1.6,
            )
            ax.text(
                0.98, 0.93, f"{result.peak.frequency_hz:.2f} Hz",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=colour,
            )
        else:
            ax.text(
                0.98, 0.93, "no alpha peak",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                color="#a93545", fontweight="bold",
            )
        ax.set_xlim(1.5, 45)
        ax.set_ylim(-35, 25)
        # Explicit ticks: matplotlib's log minor labels collide at this width.
        ax.set_xticks([2, 3, 5, 8, 10, 13, 20, 30, 45])
        ax.set_xticklabels(["2", "3", "5", "8", "10", "13", "20", "30", "45"])
        ax.minorticks_off()
        if row == 0:
            ax.set_title("cortical EEG spectrum", fontsize=9)
        if row == len(CONDITIONS) - 1:
            ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("dB")

    for ax in axes.ravel():
        ax.grid(alpha=0.2, lw=0.6)
        ax.set_axisbelow(True)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "spectra_comparison.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
