---
title: 'mol2eeg: an explicit pipeline from ion-channel pharmacology to simulated EEG spectra'
tags:
  - Python
  - computational neuroscience
  - electrophysiology
  - ion channels
  - pharmacology
  - neural mass model
  - thalamocortical
  - EEG
authors:
  # JOSS asks for an ORCID; add it here once you have the full identifier.
  - name: Amir Bekim
    affiliation: 1
affiliations:
  - name: Institute for Cognitive Neuroscience, HSE University, Moscow, Russia
    index: 1
date: 19 December 2026
bibliography: paper.bib
---

# Summary

`mol2eeg` connects two literatures that rarely share a figure: the structural
pharmacology of ion channels and the spectral analysis of
electroencephalography. It implements the chain from a drug binding a channel,
through a change in that channel's gating parameters, through a
conductance-based thalamocortical circuit, to a power spectrum with a
measurable alpha peak — and it makes every link in that chain a separately
testable module.

The biological target is the thalamocortical alpha rhythm. Its period is set by
the recovery of the low-threshold calcium current $I_T$ (Ca$_\mathrm{v}$3.1)
from inactivation, which takes 80–100 ms at hyperpolarised potentials
[@Huguenard1992], operating inside a reciprocally connected relay/reticular
loop [@Destexhe1996]. The hyperpolarisation-activated cation current $I_h$
(HCN) provides the depolarising drive that restarts each cycle. Both currents
carry well-characterised pharmacology and solved structures, which makes the
rhythm an unusually tractable case for a structure-to-signal model.

The package exposes the whole chain through one call:

```python
from mol2eeg import simulate
control = simulate(mode="lut")
blocked = simulate("ivabradine", 1e-5, mode="lut")
```

and through a command-line interface and a browser demo in which a dose slider
moves the simulated alpha peak in real time.

# Statement of need

Models of EEG rhythms and models of channel pharmacology are usually built and
published separately. Neural mass models such as Jansen–Rit [@Jansen1995]
reproduce alpha-band spectra from abstract gain parameters with no
correspondence to a conductance, let alone a binding site. Conductance-based
thalamic models reproduce burst firing and spindle oscillations [@Destexhe1996]
but typically stop at the membrane potential, without a cortical read-out.
Docking and molecular-dynamics pipelines predict affinities with no onward
physiological consequence. A researcher asking "what would blocking this
channel do to the spectrum?" has to assemble the chain by hand, The joints of that chain, where a docking score becomes a dissociation
constant, where an occupancy becomes a conductance scale, and where a thalamic
firing rate becomes a cortical input, are precisely where the assumptions that
most affect the answer are usually left implicit.

`mol2eeg` makes those joints explicit, inspectable and testable. Three design
decisions follow from that aim.

**Exactly three parameters cross from pharmacology into biophysics.** A
multiplicative scale on $\bar{g}_h$, an additive shift of the HCN half-activation
potential, and a multiplicative scale on $\bar{g}_T$. Composition rules are
stated and enforced: blocks multiply, so two blockers at one site leave
$(1-\theta_1E_1)(1-\theta_2E_2)$ of the conductance and the result cannot go
negative; shifts add. Anything that cannot be expressed in those three handles
is out of scope rather than silently approximated.

**Provenance travels with every number.** Each potency in the bundled registry
carries a citation and one of three confidence grades, and the weakest grade
that contributed to a result is reported with it. The registry distinguishes a
value measured on the stated target from one interpolated across isoforms, and
`Prediction.caveats` returns the sentence explaining the difference.

**The weakest step warns about itself.** An AutoDock Vina score is not a
binding free energy: across diverse complexes it correlates with experimental
$\log K_d$ at roughly $R^2 = 0.4$–$0.5$. Converting a raw score through
$K_d = e^{\Delta G/RT}$ therefore misplaces a dose–response curve by one to two
orders of magnitude while producing an entirely plausible-looking spectrum.
`mol2eeg` requires an explicit affine calibration fitted against measured
affinities, warns when handed the identity, and reports the fit RMSE as a
fold-error in $K_d$. The released package ships an **empty** docking cache and
runs on measured potencies, so no invented number enters a published figure by
default.

Likely users are computational neuroscientists testing mechanistic hypotheses
about pharmacological EEG effects, pharmacologists wanting a physiological
read-out for a channel modulator, and teachers who need a worked example that
spans scales from a binding site to a scalp electrode.

# Implementation

The pipeline has an offline half and an interactive half.

The **offline half** (structure retrieval, docking, molecular dynamics) needs
external programs and produces one number the rest of the chain consumes: a
binding free energy. `mol2eeg.structures` resolves a target to its
highest-resolution verified structure and emits site-compatibility warnings —
most importantly that HCN1 structures 5U6O/5U6P have a closed pore
[@Lee2017] and cannot host an open-pore blocker, for which the ivabradine-bound
HCN4 structure 8OFI [@Saponaro2024] is the correct template. `mol2eeg.docking`
derives search boxes from reference-ligand coordinates (Z944 in Ca$_\mathrm{v}$3.1
6KZP [@Zhao2019]; cAMP in 5U6P), configures and parses Vina [@Eberhardt2021],
and fits the score calibration. `mol2eeg.md` emits a GROMACS [@Abraham2015]
protocol for a short stability check, framed explicitly as a filter on docked
poses rather than a free-energy measurement.

The **interactive half** runs in milliseconds and needs only NumPy
[@Harris2020] and SciPy [@Virtanen2020]. Channel gating follows
@Huguenard1992; the circuit is a single-compartment relay/reticular pair with
AMPA and GABA$_\mathrm{A}$ synapses after @Destexhe1994 and @Destexhe1996,
integrated by exponential Euler at 20 kHz. Its output drives a Jansen–Rit
column [@Jansen1995] operated deliberately below its Hopf bifurcation, so the
column is a driveable resonator rather than an autonomous oscillator that would
ignore its thalamic input. Spectra are estimated by Welch's method; the alpha
peak is extracted after fitting and subtracting the aperiodic $1/f$ background,
following the approach of @Donoghue2020, which lets the package report *no
peak* rather than the apex of a dead band.

Every state variable is an array, so an ensemble of independent parameter sets
advances in a single pass of NumPy operations: a 378-condition grid costs about
the same wall time as one long simulation. That is what makes the precomputed
response surface practical. Interpolating it and resynthesising the thalamic
drive from its first three harmonics takes ~11 ms per condition against several
seconds for the full integration, while the cortical model is integrated in
full in both modes; the two paths agree on the alpha peak to within the
pacemaker's own cycle-to-cycle jitter.

The browser demo is a JavaScript port of the fast half. Because duplicated
numerics drift, a test runs the JavaScript under Node and compares its
aperiodic fit, peak detection and band power against the Python implementation
on identical input. That test found a real divergence during development: the
JavaScript trapezoidal integration was including the segment entering the
integration band.

# Example results

With the calibrated default parameters the drug-free condition gives an alpha
peak at 10.2 Hz. The package reproduces the qualitative asymmetry between the
two currents, and each claim below is asserted by a test:

| Perturbation | Mechanism | Alpha peak | Alpha power |
|---|---|---|---|
| Ivabradine 10 µM | $\bar{g}_h \times 0.13$ | 10.2 → 8.7 Hz | retained |
| cAMP 5 µM | $V_{1/2}$ +11 mV | 10.2 → 10.4 Hz | retained |
| Ethosuximide 1 mM | $\bar{g}_T \times 0.63$ | 10.2 → 8.5 Hz | 70 % of control |
| Z944 1 µM | $\bar{g}_T \times 0.13$ | **no peak** | 20 % of control |

$I_T$ determines whether a rhythm exists; $I_h$ mostly determines how fast it
runs. A pipeline that reported both as "shifts the peak somewhat" would be
concealing the physiology, which is why the peak detector is built to
distinguish a moved peak from an absent one.

# Limitations

`docs/limitations.md` is part of the deliverable rather than an appendix. The
principal constraints: concentrations are free concentrations at the channel
rather than plasma levels; state-dependent block is not modelled, so
ethosuximide and ivabradine — both state-dependent binders — are under-estimated
during the hyperpolarised epochs in which the rhythm lives; lamotrigine's
principal clinical action, sodium-channel block, is absent, and only its
reported $I_h$ upregulation [@Poolos2002] is represented; ethosuximide's
T-type mechanism is itself contested [@Gomora2001]; and the thalamus-to-cortex
coupling is a phenomenological bridge rather than a derivation. The model has
not been validated against human EEG recordings.

# Acknowledgements

This work builds on freely available structural data from the Protein Data
Bank and on the open-source scientific Python ecosystem.

# References
