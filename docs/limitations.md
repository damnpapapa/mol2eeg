# Limitations

Read this before drawing a biological conclusion from anything `mol2eeg`
prints. Every item here is a real constraint on what the output means, ordered
roughly by how likely it is to mislead you.

Where something is enforced in code (a warning, a confidence grade, a refusal)
I've said so, so you can go and check rather than take my word for it.

---

## 1. A docking score is not a binding free energy

AutoDock Vina reports kcal/mol, to two decimal places. It is an empirical
scoring function, not a free-energy calculation. Across diverse complexes its
correlation with experimental $\log K_d$ is around $R^2 = 0.4$–$0.5$, with
systematic offsets of several kcal/mol.

Feeding a raw score into $K_d = e^{\Delta G/RT}$ misplaces the dose–response
curve by one to two orders of magnitude. The resulting spectrum still looks
entirely reasonable, which is what makes this the most dangerous error in the
pipeline.

**Enforcement.** `vina_score_to_dg()` emits a `UserWarning` when handed the
identity calibration. `docking/calibrate.py` fits a per-target affine map
against measured affinities and reports its RMSE. With the small reference sets
available for these channels, expect an RMSE near 1 kcal/mol, which is a
factor of five in $K_d$. `calibration_report()` prints that fold-error explicitly and
warns below five reference points.

**Consequence.** The shipped `affinities.json` contains **no** docking scores.
The simulation runs on *measured* potencies from `drugs.json`. If you populate
the cache and switch to predicted affinities, the uncertainty on every
dose–response curve widens accordingly.

---

## 2. Concentrations are free concentrations at the channel

The dose slider is the concentration available to the binding site, not a
plasma level and not an administered dose. Three things stand between them:

- **Brain penetration.** Ivabradine crosses the blood–brain barrier poorly. Its
  therapeutic plasma concentration says very little about thalamic I_h block.
- **Protein binding.** Only the free fraction binds.
- **Intracellular access.** Ivabradine blocks HCN from the *intracellular* side
  and must cross the membrane first. cAMP is not dosed at all: its
  concentration is set by adenylyl-cyclase tone, so the "dose" axis for it is a
  model of neuromodulatory state, not of a drug.

There's no PK model here at all. Turning a dose in milligrams into a position
on that slider is work this package doesn't do.

---

## 3. State-dependent block is not modelled

Both headline compounds bind preferentially to particular channel states:

- **Ethosuximide** binds inactivated Ca_v3 far more tightly than resting
  channels, and blocks the persistent component most strongly (Gomora *et al.*
  2001).
- **Ivabradine** is a use-dependent open-channel blocker: it needs open
  channels, so its effective potency depends on how much the channel has been
  cycling.

Both are represented by a single multiplicative `g_scale` derived from an
equilibrium occupancy. Resolving this properly needs a Markov channel model
whose state occupancies depend on the membrane-potential trajectory. That's the
quantity the simulation is computing, so the two would have to be solved
together.

The consequence is that both compounds come out too weak during hyperpolarised
epochs, which is exactly when the thalamic rhythm lives. Treat the predicted
effect sizes as lower bounds.

**ZD7288** carries a further caveat: it is essentially irreversible on the
timescale of a slice experiment, which an equilibrium occupancy cannot
represent at all.

---

## 4. Lamotrigine's main action is absent

Lamotrigine's established clinical mechanism is use-dependent **sodium-channel
block**. This package models only the dendritic I_h upregulation reported by
Poolos, Migliore & Johnston (2002), because that is the effect relevant to the
circuit here.

Further caveats on that single effect:

- It was measured in **hippocampal CA1 dendrites**, not in thalamus.
- The paper reports a depolarising shift over a 50–100 µM range; the EC50 and
  shift magnitude used here (100 µM, +8 mV) are **estimates read off that
  range**, not fitted values.

It is graded **low** confidence for these reasons. Do not read a mol2eeg
lamotrigine prediction as a prediction about lamotrigine in a patient.

---

## 5. Ethosuximide's mechanism is genuinely contested

The T-type hypothesis was challenged for a decade. Early slice studies failed
to see block at therapeutic concentrations; Crunelli & Leresche (2002)
summarised the evidence that ethosuximide also reduces a persistent sodium
current and a calcium-activated potassium current in thalamocortical neurons.

Only the T-type component is represented here. If the non-T-type actions carry
a substantial part of its clinical effect, this model attributes to I_T
something that belongs elsewhere.

---

## 6. The thalamus-to-cortex coupling is phenomenological

The TC presynaptic AMPA activation is mean-subtracted, scaled by a fixed
constant, and added to the Jansen–Rit extrinsic input term. That is a
**bridge between levels of description, not a derivation**. In particular:

- The tonic component of thalamic firing is discarded (it is folded into the
  column's `p_mean`), so a drug that changes relay-mode tonic rate without
  changing the rhythm would show no effect.
- `thalamic_gain` is a free parameter, chosen so the rhythmic drive is somewhat
  stronger than the background noise. It is not measured.
- There is no cortico-thalamic feedback. Real thalamocortical loops are closed;
  this one is open.

---

## 7. Single cells stand in for populations

One TC cell and one nRt cell represent populations of thousands. Synchrony
within each population is assumed perfect, which over-states the coherence of
the drive reaching cortex. There's no heterogeneity in channel density either,
which is a real omission: partial block of a homogeneous population behaves
differently from partial block of a heterogeneous one.

---

## 8. Parameter choices that are conventions, not measurements

- **Ohmic $I_T$.** The Goldman–Hodgkin–Katz form of the original papers is
  replaced by an ohmic driving force with $E_{\mathrm{Ca}} = +120$ mV. Over the
  −100 to −40 mV range the model visits, the two differ mainly by a scale
  factor absorbed into $\bar{g}_T$.
- **"Thalamic I_h" is a composite.** Native relay-cell I_h is a heteromeric
  HCN2/HCN4 current. The gating parameters are the macroscopic fit of
  Huguenard & McCormick; the affinities assigned to it are **interpolations
  across cloned isoforms**, graded medium at best. `targets.json` marks it
  `is_composite` and `resolve_structure()` refuses to dock against it.
- **Circuit parameters were calibrated, not measured.** The TC bias current,
  leak conductance and synaptic conductances were chosen by a grid sweep to put
  the control rhythm near 10 Hz. They are one of several parameter sets that
  would do so, and the magnitude of the I_h frequency effect depends on which
  one you pick.

---

## 9. Structural caveats

- **Pore state.** HCN1 5U6O/5U6P have a *closed* pore. Docking an open-pore
  blocker into them cannot reproduce the experimental pose.
  `check_site_compatibility()` emits this warning and names HCN4 8OFI instead.
- **Resolution.** Every structure in the registry is 3.0–3.6 Å. Side-chain
  positions in the binding site are not reliably resolved at that resolution,
  which bounds what any docking score against them can mean. Flagged
  automatically above 3.5 Å.
- **Species.** The ivabradine-bound HCN4 structure (8OFI) is **rabbit**. The
  pharmacology is quoted for human and mouse constructs.
- **Predicted models have no pore.** A ColabFold model of an HCN subunit is a
  monomer; the conduction pathway is formed by four subunits. The fallback is
  usable for the cytosolic CNBD and not for pore docking. The registry says so
  in each `fallback` block.
- **Protonation.** Ivabradine's tertiary amine is protonated at physiological
  pH, and its charge is central to its block mechanism. A neutral ivabradine
  docked into the pore is a different molecule. `ligands.py` documents this;
  it cannot check it for you.

---

## 10. What a short MD run can and cannot tell you

The protocol in `md/` is a **filter**, not a measurement. It can tell you
whether a docked pose survives, whether the ligand RMSD plateaus, and whether
the contacts persist. It can't give you a binding free energy. That needs
alchemical free-energy perturbation or umbrella sampling, orders of magnitude
more sampling than the 10–50 ns here.

`stability_verdict()` returns a boolean and a sentence; nothing in the package
converts an MD result into an affinity.

Three replicates are the documented minimum. One trajectory cannot distinguish
"the pose is stable" from "the pose happened not to move this time".

---

## 11. Numerical caveats

- **The lookup table is clamped, not extrapolated**, outside its grid. Asking
  for `g_h_scale = 5.0` returns the edge value.
- **The rhythm switches on sharply** between `g_t_scale` 0.15 and 0.30: below
  that threshold there is no rebound burst at all. Linear interpolation across
  that gap is coarse, and a dose–response curve through it will look steeper
  and more angular than the underlying biophysics.
- **Dose–response curves are not perfectly monotonic.** The surface is sampled
  from a stochastic simulation; near saturation, interpolation noise can produce
  small non-monotonicities. `test_frequency_falls_monotonically_in_trend` fits a
  trend rather than demanding strict ordering, for this reason.
- **`mode="lut"` and `mode="full"` agree to about 1.5 Hz**, which is the
  cycle-to-cycle jitter of the pacemaker, not an error bar on the model.

---

## 12. What this isn't

Not a model of consciousness, attention or anything else that happens to
correlate with alpha power. Not a drug-discovery tool: a shift in a simulated
peak is no evidence that a compound does anything in a person. And it has never
been compared against human EEG. Doing that properly would be a research
project, not a package feature.

What it is, is an end-to-end chain from gating parameters to a spectral feature
where you can see every assumption.

---

## Something missing?

If one of these is understated, or I've left one out, please open an issue. A
limitation that's written down costs a paragraph. One that isn't costs
somebody's conclusion.
