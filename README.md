# mol2eeg

Simulating what happens to the EEG alpha rhythm when you block an ion channel.

[![CI](https://github.com/damnpapapa/mol2eeg/actions/workflows/ci.yml/badge.svg)](https://github.com/damnpapapa/mol2eeg/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

```
structure  ->  docking  ->   MD    ->  affinity  ->  gating  ->  circuit  ->  spectrum
  PDB /       AutoDock      GROMACS      K_d,        g_h, V1/2,   TC/nRt +     Welch PSD,
  ColabFold     Vina                   occupancy       g_T        cortex      alpha peak
  <------------- offline, hours ------------>  <--------- milliseconds --------->
```

## What this is

The alpha rhythm has a cellular explanation that is unusually well worked out.
A thalamocortical relay cell and a reticular-nucleus cell form a loop; the loop
oscillates because the T-type calcium current takes 80-100 ms to recover from
inactivation at hyperpolarised potentials, and because the h-current pulls the
cell back towards threshold afterwards. Both currents have drugs that act on
them and structures in the PDB.

My own work sits at the far end of that chain, on alpha-band EEG, and the
distance between what turns up in a spectrum and what a channel is actually
doing has bothered me for a while. In principle you can go from a binding site
to a spectral peak. In practice nobody has the whole chain in one place: neural
mass models start from abstract gains, thalamic models stop at the membrane
potential, and docking pipelines stop at a score. I wanted to see what it looks
like written out, with the joints visible rather than tucked into somebody's
methods section.

That's what this is. It is not a drug-discovery tool and it has never been
compared against a real EEG recording.

## What it predicts

| Perturbation | Mechanism | Alpha peak | Alpha power |
|---|---|---|---|
| Ivabradine 10 µM | ḡ_h × 0.13 | 10.2 → 8.7 Hz | kept |
| cAMP 5 µM | V½ +11 mV | 10.2 → 10.4 Hz | kept |
| Ethosuximide 1 mM | ḡ_T × 0.63 | 10.2 → 8.5 Hz | 70% of control |
| Z944 1 µM | ḡ_T × 0.13 | gone | 20% of control |

The asymmetry between the two currents is the interesting bit. I_T decides
whether there's a rhythm at all; I_h mostly just sets how fast it runs. Each
row above is asserted by a test in `tests/test_pipeline.py`, so if the model
drifts the tests complain.

## Install

```bash
pip install mol2eeg
```

Only numpy and scipy are needed for the simulation. From a checkout:

```bash
git clone https://github.com/damnpapapa/mol2eeg
cd mol2eeg
pip install -e ".[dev]"
pytest -m "not slow"
```

The structural half (steps 1-3) wants AutoDock Vina, GROMACS, Open Babel or
Meeko, and optionally ColabFold. You don't need any of them to run the
simulation. `mol2eeg doctor` will tell you what's missing and what that stops
you doing.

## Using it

```console
$ mol2eeg simulate --drug ivabradine --dose 10uM
Ivabradine 10 uM: alpha 8.72 Hz (+14.5 dB, FWHM 1.0 Hz); band power 6.06;
g_h x0.129, dV1/2 +0.0 mV, g_T x1.000 [confidence: medium]

band power:
   delta     41.0192
   theta     14.3312
   alpha      6.0607
    beta      4.5119
   gamma      0.6447

thalamic drive:
  f0 = 8.71 Hz, amplitude = 0.1167, oscillatory fraction = 0.47

caveats:
  - Use-dependent open-channel block from the intracellular side; ...
```

Other commands:

```bash
mol2eeg dose-response --drug ethosuximide --from 10uM --to 10mM -n 25
mol2eeg list drugs
mol2eeg show ethosuximide      # potencies, Hill slopes, citations
mol2eeg doctor
mol2eeg export-web --out web/ --standalone
```

From Python:

```python
from mol2eeg import simulate, dose_response, logspace_doses

control = simulate(mode="lut")
blocked = simulate("ivabradine", 1e-5, mode="lut")
print(control.peak.frequency_hz, "->", blocked.peak.frequency_hz)

curve = dose_response("ethosuximide", logspace_doses(1e-6, 1e-2, 25))
```

You can also skip the pharmacology and set the gating parameters yourself,
which is often what you actually want when you're exploring:

```python
from mol2eeg import ChannelModulation, simulate
simulate(modulation=ChannelModulation(g_h_scale=0.3, g_t_scale=0.8))
```

### Browser demo

`web/standalone.html` opens in any browser with nothing else installed. See
[RUNNING.md](RUNNING.md) if you want the multi-file version or want to rebuild
it. The JavaScript in there is a port of the fast half of the Python, and
`tests/test_web_parity.py` runs both on the same input and compares them (it
caught a real bug in the band-power integration while I was writing it).

## How it works

### Pharmacology to gating

`K_d = exp(ΔG/RT)`, then the Hill equation for occupancy. Blocks compose
multiplicatively, so two blockers at one site leave `(1-θ₁E₁)(1-θ₂E₂)` of the
conductance and you can't accidentally end up with a negative one. Shifts add,
which is only really right for non-competing sites.

Exactly three numbers cross into the biophysics:

| | |
|---|---|
| `g_h_scale` | multiplier on ḡ_h, for pore blockers |
| `h_v_half_shift` | shift of HCN V½ in mV, for CNBD agonists and lamotrigine |
| `g_t_scale` | multiplier on ḡ_T, for T-type blockers |

If a mechanism can't be written in those three, it's out of scope rather than
quietly approximated.

### The circuit

TC and nRt cells, one compartment each, AMPA and GABA_A between them. I_h and
I_T follow Huguenard & McCormick (1992); the synapses follow Destexhe et al.
(1994). Integration is exponential Euler at 20 kHz, which is unconditionally
stable and lets the step stay at 0.05 ms despite the sodium gate.

Everything is vectorised over an ensemble, so simulating one condition and
simulating 378 of them take roughly the same wall time. That's what makes the
lookup table cheap to build (87 s for the whole grid).

The cell parameters aren't measured, they're calibrated:
`scripts/calibrate_thalamic.py` sweeps bias current, leak and synaptic
conductances and scores them on landing near 10 Hz in burst mode while keeping
a resolvable dependence on ḡ_h. That last criterion matters more than it
sounds. Plenty of parameter sets give a perfectly nice 10 Hz rhythm and an I_h
effect of a tenth of a hertz, which would make every ivabradine prediction
meaningless.

### Cortex

A Jansen-Rit column, deliberately run below its Hopf bifurcation. Above it (at
p_mean ≥ 200 with the standard parameters) the column settles into a strong
autonomous 10 Hz limit cycle, ignores its input, and every drug effect
vanishes. Took me a while to work out why nothing was happening.

### Reading the spectrum

Welch, then a small version of the FOOOF idea: fit the 1/f background in
log-log space, subtract it, look for a peak above it. A peak has to clear 1 dB
of prominence and be narrower than 5 Hz to count. Without the width criterion
a fully blocked pacemaker leaves a broad hump whose apex gets reported as a
perfectly reasonable-looking alpha frequency, which is worse than reporting
nothing.

### Lookup table

Full integration is seconds per condition, which is fine for batch work and
useless for a slider. So the thalamic half is tabulated over a 9×6×7 grid and
each drive reduced to eight numbers (f0, amplitude, two harmonics with phases,
an oscillatory index). Resynthesis plus the cortical model is about 11 ms. The
cortex is integrated properly in both modes. Rebuild with
`python scripts/build_lut.py`.

## The offline half

Not run for you, and not faked. `src/mol2eeg/data/affinities.json` ships with
an empty docking cache and the simulation uses measured potencies from
`drugs.json` until you fill it in. The protocol is in
[docs/pipeline.md](docs/pipeline.md).

Structures in the registry, all checked against RCSB:

| Target | PDB | State | Res. |
|---|---|---|---|
| HCN1 | 5U6O / 5U6P | apo / cAMP, pore closed | 3.5 Å |
| HCN1 | 6UQF | sensors down | 3.0 Å |
| HCN4 | 8OFI | open pore, ivabradine bound | 3.6 Å |
| Ca_v3.1 | 6KZO / 6KZP | apo / Z944 | 3.3, 3.1 Å |

`resolve_structure()` won't let you quietly dock a pore blocker into 5U6P,
whose pore is shut. It warns and points at 8OFI instead.

One thing worth saying loudly: a Vina score is not a binding free energy. It
has the same units and correlates with log K_d at about R² = 0.4-0.5, which
means feeding a raw score through `K_d = exp(ΔG/RT)` will misplace your
dose-response curve by one or two orders of magnitude while producing output
that looks entirely sensible. `vina_score_to_dg()` warns if you hand it an
identity calibration, and `docking/calibrate.py` fits a per-target affine map
and reports the RMSE as a fold-error in K_d. With the handful of reference
compounds available here that's about 1 kcal/mol, so a factor of five.

## Caveats

[docs/limitations.md](docs/limitations.md) has the full list. The ones that
bite:

- Concentrations are free concentrations at the channel, not plasma levels.
  Ivabradine barely crosses the blood-brain barrier, so its clinical dose tells
  you very little here.
- State-dependent block isn't modelled. Ethosuximide binds inactivated Ca_v3
  much more tightly than resting channels and ivabradine needs open ones, so
  both effects come out too small, and they come out too small exactly during
  the hyperpolarised epochs where the rhythm lives.
- Lamotrigine's main clinical action is sodium-channel block, which isn't here
  at all. Only the dendritic I_h effect from Poolos et al. (2002) is, and that
  was measured in hippocampus.
- The thalamus-to-cortex coupling is a bridge I made up, not a derivation.
- Potencies carry confidence grades and the weakest one propagates into
  `Prediction.confidence`. Look at it.

## Layout

```
src/mol2eeg/
  channels/      HCN and Cav3 gating, HH spiking currents
  pharmacology/  binding, the drug registry, occupancy -> gating
  models/        thalamic pair, Jansen-Rit column, lookup table
  spectrum/      Welch PSD, aperiodic fit, peak detection
  structures/    PDB retrieval and site-compatibility checks
  docking/       Vina wrapper, box derivation, score calibration
  md/            GROMACS protocol and .mdp templates
  data/          the registries and the lookup table
  web/           browser demo and its exporter
scripts/         LUT builder, circuit calibration
examples/        scripts that make the figures
docs/            science.md, pipeline.md, limitations.md, api.md
paper/           JOSS submission
```

## Things I'd like to add

- A Markov channel model so state-dependent block can be done properly. This is
  the biggest gap.
- Cortico-thalamic feedback. The loop here is open, which real ones aren't.
- Populations instead of single cells, with heterogeneous channel densities.
  Partial block of a homogeneous population behaves differently from partial
  block of a heterogeneous one, and that difference probably matters.
- Some comparison against real pharmaco-EEG data. Ivabradine is a hard case
  because of the BBB; a T-type blocker in rodents might be more tractable.

Issues and PRs welcome. See [CONTRIBUTING.md](CONTRIBUTING.md); the main house
rule is that numbers need citations.

## Citing

Cite the JOSS paper (`paper/paper.md`) and `CITATION.cff`. Please also cite the
primary source for whichever potency or structure your result actually depends
on. They're all in `drugs.json` and `targets.json` with DOIs.

## References

- Huguenard & McCormick (1992) *J Neurophysiol* 68:1373 — I_h and I_T gating
- Destexhe, Bal, McCormick & Sejnowski (1996) *J Neurophysiol* 76:2049 — TC/nRt circuit
- Jansen & Rit (1995) *Biol Cybern* 73:357 — the cortical column
- Donoghue et al. (2020) *Nat Neurosci* 23:1655 — periodic vs aperiodic
- Lee & MacKinnon (2017) *Cell* 168:111 — HCN1 structure
- Zhao et al. (2019) *Nature* 576:492 — Ca_v3.1 structures
- Saponaro et al. (2024) *PNAS* 121:e2402259121 — ivabradine bound to HCN4
- Gomora et al. (2001) *Mol Pharmacol* 60:1121 — ethosuximide on T-type channels
- Bucchi et al. (2006) *J Physiol* 572:335 — ivabradine on HCN1/HCN4

## License

MIT.
