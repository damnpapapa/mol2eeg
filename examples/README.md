# Examples

Runnable scripts that reproduce the figures in the documentation. All need
matplotlib (`pip install "mol2eeg[plot]"`); output lands in `examples/output/`.

| Script | What it shows | Runtime |
|---|---|---|
| `01_dose_response.py` | Alpha frequency and power against concentration, four compounds | ~1 min |
| `02_spectra_comparison.py` | The whole chain -- gating, drive, spectrum -- for four conditions | ~30 s (`--mode lut`) |
| `03_gating_space.py` | The alpha peak over the plane of the two conductance scales | ~3 min |

`02_spectra_comparison.py --mode full` runs the conductance-based thalamic
model for each condition instead of interpolating it. It takes minutes rather
than seconds and is the reference the interpolated path is checked against.
