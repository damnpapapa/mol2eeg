#!/usr/bin/env python3
"""Map the alpha peak over gating space, without reference to any drug.

Drugs reach only a one-dimensional path through the three-dimensional handle
space. This sweeps the plane spanned by the two conductance scales directly, so
the shape of the surface -- including the threshold below which no rhythm
exists at all -- is visible rather than inferred.

Writes ``examples/output/gating_space.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mol2eeg import ChannelModulation, simulate
from mol2eeg.pipeline import SimulationSettings

OUT_DIR = Path(__file__).parent / "output"


def main() -> None:
    import matplotlib.pyplot as plt

    settings = SimulationSettings(duration_s=12.0, seed=0)
    g_h = np.linspace(0.0, 1.4, 15)
    g_t = np.linspace(0.1, 1.25, 14)

    freq = np.full((g_t.size, g_h.size), np.nan)
    power = np.zeros_like(freq)

    print(f"sweeping {g_h.size * g_t.size} conditions ...")
    for i, t in enumerate(g_t):
        for j, h in enumerate(g_h):
            result = simulate(
                modulation=ChannelModulation(g_h_scale=float(h), g_t_scale=float(t)),
                mode="lut",
                settings=settings,
            )
            if result.peak.found:
                freq[i, j] = result.peak.frequency_hz
            power[i, j] = result.alpha_power
        print(f"  g_T = {t:.2f} done", flush=True)

    fig, (ax_f, ax_p) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    mesh = ax_f.pcolormesh(g_h, g_t, freq, cmap="viridis", shading="nearest")
    fig.colorbar(mesh, ax=ax_f, label="alpha peak (Hz)")
    ax_f.set_title("peak frequency\n(blank = no peak above the 1/f background)", fontsize=10)

    mesh = ax_p.pcolormesh(g_h, g_t, power, cmap="magma", shading="nearest")
    fig.colorbar(mesh, ax=ax_p, label="alpha band power")
    ax_p.set_title("band power", fontsize=10)

    for ax in (ax_f, ax_p):
        ax.set_xlabel(r"$\bar{g}_h$ scale  (HCN block $\rightarrow$)")
        ax.set_ylabel(r"$\bar{g}_T$ scale  (Ca$_v$3 block $\rightarrow$)")
        ax.plot(1.0, 1.0, "w*", ms=14, mec="k", mew=0.8)
        ax.annotate("control", (1.0, 1.0), textcoords="offset points",
                    xytext=(8, -14), color="w", fontsize=9)

    fig.suptitle(
        "The frequency gradient runs along both axes; the cliff runs along one",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "gating_space.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
