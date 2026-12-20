# Changelog

Loosely following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-19

First release. Everything is new, so the list below is really just an inventory
of what's in it.

### Added

- **Channel gating** (`mol2eeg.channels`): HCN (`I_h`) and Ca_v3 (`I_T`) after
  Huguenard & McCormick (1992), plus Traub-Miles spiking currents. Vectorised
  over an arbitrary ensemble of cells.
- **Pharmacology** (`mol2eeg.pharmacology`): Delta-G to K_d to Hill occupancy
  to gating shift, with explicit composition rules (blocks multiply, shifts
  add). A registry of eight compounds and six targets, each with a citation and
  a confidence grade.
- **Thalamic model** (`mol2eeg.models.thalamic`): a conductance-based TC/nRt
  pair integrated by exponential Euler at 20 kHz, vectorised so a whole
  parameter grid advances in one pass.
- **Cortical model** (`mol2eeg.models.jansen_rit`): a Jansen-Rit column
  operated below its Hopf bifurcation, so that the thalamic drive sets the
  rhythm rather than being ignored by an autonomous oscillator.
- **Lookup table** (`mol2eeg.models.lut`): a precomputed 9x6x7 thalamic
  response surface with trilinear interpolation and harmonic resynthesis,
  reducing a condition from seconds to about 11 ms.
- **Spectral analysis** (`mol2eeg.spectrum`): Welch PSD and an aperiodic-aware
  alpha-peak detector that can report the *absence* of a peak.
- **Offline layers**: PDB retrieval with site-compatibility warnings and a
  ColabFold fallback; AutoDock Vina configuration, box derivation from
  reference-ligand coordinates, log parsing, redocking RMSD and affine score
  calibration; a GROMACS stability-check protocol with `.mdp` templates.
- **`mol2eeg.pipeline`**: the whole chain in one call, with the weakest
  confidence grade and the relevant caveats attached to every result.
- **CLI**: `simulate`, `dose-response`, `list`, `show`, `doctor`, `dock`,
  `export-web`.
- **Browser demo**: a JavaScript port of the fast half, checked against Python
  by `tests/test_web_parity.py`.
- Documentation: `docs/science.md` (derivation), `docs/pipeline.md` (the
  offline protocol), `docs/limitations.md` (what the model cannot do).
- A JOSS paper draft in `paper/`.

### Known limitations

The full list is in `docs/limitations.md`. Short version: docking scores aren't
free energies and need calibrating, state-dependent block isn't modelled,
concentrations are free concentrations at the channel rather than plasma
levels, the thalamus-to-cortex coupling is a bridge rather than a derivation,
and none of it has been checked against a real EEG recording.
