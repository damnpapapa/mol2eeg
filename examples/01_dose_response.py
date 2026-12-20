#!/usr/bin/env python3
"""Dose-response curves: what each mechanism does to the alpha peak.

Produces ``examples/output/dose_response.png`` with two panels -- alpha peak
frequency and alpha band power against concentration -- for four compounds
spanning the three mechanisms the package models.

Run with::

    python examples/01_dose_response.py

Needs matplotlib: ``pip install "mol2eeg[plot]"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mol2eeg import dose_response, logspace_doses, simulate
from mol2eeg.pipeline import SimulationSettings

OUT_DIR = Path(__file__).parent / "output"

COMPOUNDS = [
    ("ivabradine", "Ivabradine (HCN block)", "#0f7f85"),
    ("ethosuximide", "Ethosuximide (partial Cav3 block)", "#b4651b"),
    ("z944", "Z944 (selective Cav3 block)", "#a93545"),
    ("camp", "cAMP (HCN V1/2 shift)", "#4c6ef5"),
]


def main() -> None:
    import matplotlib.pyplot as plt

    settings = SimulationSettings(duration_s=16.0, seed=0)
    doses = logspace_doses(1e-9, 1e-2, 29)

    control = simulate(mode="lut", settings=settings)
    print(f"control: {control.summary()}\n")

    fig, (ax_f, ax_p) = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)

    for key, label, colour in COMPOUNDS:
        results = dose_response(
            key, doses, mode="lut", include_control=False, settings=settings
        )
        freqs = np.array([r.alpha_frequency_hz for r in results])
        powers = np.array([r.alpha_power for r in results]) / control.alpha_power

        ax_f.plot(doses, freqs, color=colour, lw=2, label=label)
        ax_p.plot(doses, 100 * powers, color=colour, lw=2, label=label)

        # Mark where the rhythm is lost: a gap in the frequency trace carries
        # information that a line through it would hide.
        lost = ~np.isfinite(freqs)
        if lost.any():
            ax_f.scatter(
                doses[lost],
                np.full(lost.sum(), control.peak.frequency_hz),
                marker="x", s=28, color=colour, alpha=0.6,
            )

        found = results[np.argmax(doses >= 1e-5)]
        print(f"{label}\n  at 10 uM: {found.summary()}")

    ax_f.axhline(
        control.peak.frequency_hz, color="0.5", ls="--", lw=1,
        label=f"control, {control.peak.frequency_hz:.2f} Hz",
    )
    ax_f.set_ylabel("alpha peak frequency (Hz)")
    ax_f.set_ylim(6.5, 11.5)
    ax_f.legend(fontsize=8, loc="lower left", framealpha=0.95)
    ax_f.set_title(
        "x = rhythm abolished (no peak above the 1/f background)",
        fontsize=8.5, loc="right",
    )

    ax_p.axhline(100, color="0.5", ls="--", lw=1)
    ax_p.set_xscale("log")
    ax_p.set_xlabel("free concentration at the channel (M)")
    ax_p.set_ylabel("alpha band power (% of control)")
    ax_p.set_ylim(0, 150)

    for ax in (ax_f, ax_p):
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)

    fig.suptitle("Blocking I_T removes the rhythm; blocking I_h only slows it", y=0.98)
    fig.tight_layout()

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "dose_response.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
