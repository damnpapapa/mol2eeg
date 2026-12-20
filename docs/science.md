# The model, from the binding site to the scalp

This derives what the package computes and says where each number came from.
Its companion is [`limitations.md`](limitations.md), which covers what the
model can't do. Both are worth reading before you draw a conclusion.

---

## 1. Why the alpha rhythm has an ion-channel explanation at all

Scalp EEG in the 8–13 Hz band is dominated by synchronous post-synaptic
potentials in cortical pyramidal cells. Cortex can produce alpha-band activity
on its own, but the rhythm's timing in the awake, eyes-closed state is strongly
shaped by thalamic input, and thalamic rhythmicity has a known cellular basis.

A thalamocortical relay (TC) neuron held below about −70 mV is a burster rather
than a tonic firer. Two currents account for it:

- **I_T**, the low-threshold calcium current of Ca_v3.1. Its inactivation gate
  `h` recovers on hyperpolarisation. A depolarisation that follows recovery
  opens the channel transiently and produces a **low-threshold calcium spike**
  crowned by a burst of sodium spikes.
- **I_h**, the hyperpolarisation-activated cation current of HCN channels. It
  is a depolarising current that *increases* as the cell hyperpolarises, so it
  opposes hyperpolarisation and brings the membrane back towards the I_T
  activation range.

A single TC cell with these two currents oscillates, but slowly: I_h activation
has a time constant of several hundred milliseconds at hyperpolarised
potentials, which places the rhythm in the delta band. The spindle/alpha band
requires a second cell.

In the **TC–nRt loop**, the relay cell excites a reticular-nucleus (nRt) cell
through AMPA receptors, and the nRt cell inhibits the relay cell through
GABA_A receptors. The IPSP hyperpolarises TC, de-inactivating I_T; recovery
takes 80–100 ms at those potentials; the rebound burst then re-excites nRt and
the cycle repeats. That recovery time is what sets the period near 100 ms, and so the rhythm near
10 Hz.

This gives the asymmetry the package reports:

- I_T sets **whether** the loop oscillates and **how strongly**.
- I_h sets **how quickly** each cycle restarts, and so modulates the frequency.

---

## 2. Gating equations

### 2.1 I_h (HCN), relay cell

One activation gate with a Boltzmann steady state:

$$
m_\infty(V) = \frac{1}{1 + \exp\!\left(\dfrac{V - V_{1/2}}{k}\right)},
\qquad V_{1/2} = -75\ \mathrm{mV},\quad k = +5.5\ \mathrm{mV}
$$

The positive slope is the convention that makes the curve rise as the membrane
hyperpolarises. Get this sign wrong and every drug effect in the package
inverts, so `tests/test_channels.py::test_sigmoid_sign_convention` pins it.

The time constant is the empirical fit of Huguenard & McCormick (1992):

$$
\tau_m(V) = \Big[\exp(-14.59 - 0.086\,V) + \exp(-1.87 + 0.0701\,V)\Big]^{-1}
$$

with $V$ in mV and $\tau_m$ in ms. It peaks near −75 mV at roughly 750 ms.

$$I_h = \bar{g}_h\, m\, (V - E_h), \qquad E_h = -43\ \mathrm{mV}$$

### 2.2 I_T (Ca_v3.1), relay cell

$$I_T = \bar{g}_T\, m^2 h\, (V - E_{\mathrm{Ca}}), \qquad E_{\mathrm{Ca}} = +120\ \mathrm{mV}$$

$$
m_\infty = \Big[1 + \exp\!\big(-\tfrac{V + 59}{6.2}\big)\Big]^{-1},
\qquad
h_\infty = \Big[1 + \exp\!\big(\tfrac{V + 83}{4.0}\big)\Big]^{-1}
$$

$$
\tau_m = 0.13 + \frac{0.22}{\exp\!\big(-\tfrac{V+132}{16.7}\big) + \exp\!\big(\tfrac{V+16.8}{18.2}\big)}
$$

$$
\tau_h = 8.2 + \frac{56.6 + 0.27\exp\!\big(\tfrac{V+115.2}{5.0}\big)}{1 + \exp\!\big(\tfrac{V+86}{3.2}\big)}
$$

At −85 mV, $\tau_h \approx 80$ ms. That one number is the clock of the whole
model, which is why `test_inactivation_recovery_sets_the_alpha_period` asserts
it stays between 60 and 120 ms.

The **window current**, $m_\infty^2 h_\infty$, is the standing I_T in the
overlap of activation and inactivation. It peaks near −72 mV at about
8 × 10⁻⁴. Small, but comparable to the leak conductance, and it's the component
Gomora *et al.* (2001) found most sensitive to ethosuximide.

### 2.3 Spiking currents

Traub & Miles (1991) rates as adapted by Destexhe *et al.* (1996), with a
threshold-shift parameter $V_T = -55$ mV. These are not drug targets here; they
exist so the model emits real action potentials and therefore a real firing
rate to pass to cortex.

---

## 3. From a dose to a gating parameter

### 3.1 Free energy to occupancy

$$
K_d = \exp\!\left(\frac{\Delta G_{\mathrm{bind}}}{RT}\right),
\qquad
\theta = \frac{[L]^{n_H}}{[L]^{n_H} + K_d^{n_H}}
$$

at $T = 310.15$ K. Occupancy is computed in log space so nanomolar affinities
and millimolar concentrations can coexist in one array without loss of
precision.

### 3.2 Occupancy to gating

Exactly three handles cross from pharmacology into biophysics:

| Handle | Rule | Mechanism |
|---|---|---|
| `g_h_scale` | $\prod_i (1 - \theta_i E_{\max,i})$ | open-pore HCN block |
| `h_v_half_shift` | $\sum_i \theta_i \Delta V_{\max,i}$ | CNBD agonism, lamotrigine |
| `g_t_scale` | $\prod_i (1 - \theta_i E_{\max,i})$ | Ca_v3 block |

Blocks multiply: two independent blockers at one site leave
$(1-\theta_1E_1)(1-\theta_2E_2)$ of the conductance. That's the correct
independent-binding result, and unlike adding fractions it can't drive a
conductance negative.

Shifts add. Strictly that's only valid for non-competing allosteric sites: two
ligands at one CNBD would compete, and the sum would over-predict.

$E_{\max} < 1$ means a partial blocker. Ethosuximide is modelled with
$E_{\max} = 0.6$, so 40 % of I_T survives even at saturating concentration.

### 3.3 The pharmacology actually used

| Compound | Target | Action | Potency | $E_{\max}$ | Grade | Source |
|---|---|---|---|---|---|---|
| Ivabradine | HCN4 | block | 0.5 µM | 1.0 | high | Bucchi *et al.* 2006 |
| Ivabradine | HCN1 | block | 2.0 µM | 1.0 | high | Bucchi *et al.* 2006 |
| Ivabradine | thalamic I_h | block | 1.2 µM | 1.0 | **medium** | geometric mean of the two above |
| ZD7288 | thalamic I_h | block | 1.5 µM | 1.0 | medium | BoSmith *et al.* 1993 |
| cAMP | HCN2 | V½ shift | 0.5 µM | +17 mV | high | Wang *et al.* 2001 |
| cAMP | HCN1 | V½ shift | 0.5 µM | +4 mV | high | Chen *et al.* 2001 |
| cAMP | thalamic I_h | V½ shift | 0.5 µM | +12 mV | **medium** | interpolated between isoforms |
| Lamotrigine | thalamic I_h | V½ shift | 100 µM | +8 mV | **low** | Poolos *et al.* 2002, hippocampal |
| Ethosuximide | Ca_v3.1 | block | 0.6 mM | 0.6 | medium | Gomora *et al.* 2001 |
| Z944 | Ca_v3.1 | block | 0.15 µM | 1.0 | **low** | Tringham *et al.* 2012, approximate |
| Mibefradil | Ca_v3.1 | block | 1 µM | 1.0 | low | order of magnitude |
| Ni²⁺ | Ca_v3.1 | block | 250 µM | 1.0 | medium | Lee *et al.* 1999 |

The grades aren't decoration. `Prediction.confidence` reports the weakest one
that contributed and `Drug.caveats()` gives the sentence explaining why.

---

## 4. The circuit

### 4.1 Composition

Two single-compartment cells:

| | TC relay | nRt reticular |
|---|---|---|
| $\bar{g}_{Na}$ | 90 | 100 mS/cm² |
| $\bar{g}_K$ | 10 | 10 mS/cm² |
| $\bar{g}_L$ ($E_L$) | 0.01 (−72 mV) | 0.05 (−77 mV) |
| low-threshold Ca | $\bar{g}_T = 1.6$ (Ca_v3.1) | $\bar{g}_{Ts} = 1.75$ (Ca_v3.3-like) |
| $\bar{g}_h$ | 0.02 | — |
| bias current | +0.05 µA/cm² | 0 |

Synapses follow the first-order scheme of Destexhe *et al.* (1994), with
transmitter release a sigmoid of presynaptic voltage:

$$
\frac{ds}{dt} = \alpha\,[T](V_{\text{pre}})\,(1-s) - \beta s,
\qquad
[T](V) = \frac{T_{\max}}{1 + \exp\!\big(-\tfrac{V - 2}{5}\big)}
$$

TC → nRt AMPA: $\bar{g} = 0.15$ mS/cm², $\beta = 0.19$ ms⁻¹ ($\tau \approx 5.3$ ms).
nRt → TC GABA_A: $\bar{g} = 0.36$ mS/cm², $\beta = 0.14$ ms⁻¹ ($\tau \approx 7.1$ ms),
$E_{\mathrm{GABA}} = -85$ mV.

A small Ornstein–Uhlenbeck current ($\sigma = 0.02$ µA/cm², $\tau = 5$ ms) goes
into TC, because a perfectly noiseless relaxation oscillator phase-locks far
more tightly than a real one does.

### 4.2 Integration

Exponential Euler on every gating variable,

$$x(t+\Delta t) = x_\infty + \big(x(t) - x_\infty\big)e^{-\Delta t/\tau},$$

and on the membrane potential in conductance form,

$$V_\infty = \frac{\sum_i g_i E_i}{\sum_i g_i},\qquad \tau_V = \frac{C}{\sum_i g_i}.$$

This is unconditionally stable. The default step is 0.05 ms (20 kHz);
`test_integration_step_is_converged` checks that halving it moves the rhythm by
less than 0.75 Hz.

Every state variable is an array, so an ensemble of independent pairs advances
in one pass of NumPy operations. The 378-condition lookup table takes 87 s,
about the same as a single long run.

### 4.3 Calibration

The circuit's free parameters were chosen by a swept grid
(`scripts/calibrate_thalamic.py`), scored on three criteria: a control peak
near 10 Hz, a burst-mode mean membrane potential below −67 mV, and a resolvable
frequency difference between $\bar{g}_h = 0$ and $\bar{g}_h = 1$. The chosen
point:

| Condition | Drive frequency |
|---|---|
| control | 10.2 Hz |
| $\bar{g}_h \to 0$ | 8.6 Hz |
| $\bar{g}_T \to 0.5$ | 7.9 Hz |
| $\bar{g}_T \to 0$ | silent |

---

## 5. The cortical column

Jansen & Rit (1995), standard parameters: $A = 3.25$ mV, $a = 100$ s⁻¹,
$B = 22$ mV, $b = 50$ s⁻¹, $C = 135$, $e_0 = 2.5$ s⁻¹, $v_0 = 6$ mV,
$r = 0.56$ mV⁻¹.

$$
\dot{y}_3 = Aa\,S(y_1 - y_2) - 2a y_3 - a^2 y_0,\quad
\dot{y}_4 = Aa\big[p(t) + C_2 S(C_1 y_0)\big] - 2a y_4 - a^2 y_1,\quad
\dot{y}_5 = BbC_4 S(C_3 y_0) - 2b y_5 - b^2 y_2
$$

with $S(v) = 2e_0 / [1 + \exp(r(v_0 - v))]$ and the EEG read out as $y_1 - y_2$.

The extrinsic input is

$$p(t) = p_0 + \sigma\,\xi(t) + G\,\tilde{d}(t)$$

with $p_0 = 120$, $\sigma = 30$ pulses/s and $G = 160$ pulses/s.

Two choices here matter more than they look.

First, the column runs below its Hopf bifurcation. At $p_0 = 120$ it's a damped
resonator driven by its input rather than an autonomous oscillator. At
$p_0 \ge 200$ the standard model settles into a near-deterministic 10 Hz limit
cycle with about 45 dB of prominence, ignores the thalamic drive entirely, and
every drug effect disappears. The whole claim here is that the thalamus sets
the rhythm, which requires a cortex that can be driven.

Second, the drive is scaled by a shared constant rather than per condition. It
is divided by a fixed reference (the control standard deviation, 0.117), never
by its own. Normalising each condition to unit variance would erase precisely
what a Ca_v3 blocker does, which is deliver a weaker rhythm to cortex.
`test_drive_scale_is_shared_so_amplitude_differences_survive` guards against
that.

---

## 6. Reading the spectrum

Welch PSD: Hann window, 4 s segments, 50 % overlap, constant detrend, density
scaling, one-sided. With a 16 s epoch this gives 0.25 Hz resolution over seven
averaged segments.

Then a small reimplementation of the FOOOF idea (Donoghue *et al.* 2020):

1. Fit $\log_{10} P(f) = b - \chi\log_{10} f$ over 2–45 Hz, iterating three
   times while discarding points more than one robust standard deviation
   **above** the current fit. Peaks live above the background, so trimming from
   above converges on the floor.
2. Subtract the fit to flatten the spectrum.
3. Take the largest local maximum in 6–14 Hz, refine it by three-point
   parabolic interpolation, and measure its width at half maximum.
4. Report it only if its prominence clears 1 dB **and** its FWHM is under 5 Hz.

The bandwidth criterion is what lets the package say "no alpha peak". Without
it a fully blocked pacemaker leaves a broad hump whose apex gets reported as a
perfectly plausible alpha frequency, turning a true negative into a confident
wrong answer.

---

## 7. The lookup table

Integrating the conductance-based model takes seconds per condition. For a
slider that is unusable, so the thalamic half is tabulated over a
9 × 6 × 7 grid of `(g_h_scale, h_v_half_shift, g_t_scale)` and each drive trace
reduced to eight numbers: $f_0$, amplitude, mean, the relative amplitudes and
phases of the second and third harmonics, and an oscillatory index.

The drive is resynthesised as

$$
d(t) = \mathrm{amp}\left[\sqrt{\mathrm{osc}}\;\hat{u}(t)
  + \sqrt{1-\mathrm{osc}}\;\xi(t)\right],
\quad
u(t) = \cos\omega t + h_2\cos(2\omega t + \varphi_2) + h_3\cos(3\omega t + \varphi_3)
$$

Three harmonics are kept because the thalamic drive is a burst train rather
than a sinusoid, and those harmonics are what put the 20 Hz and 30 Hz shoulders
into the simulated spectrum. The oscillatory index counts power near $f_0$,
$2f_0$ and $3f_0$ as rhythmic for the same reason: push harmonic power into the
broadband residual and the resynthesised drive comes out far noisier than the
signal it stands for.

The cortical half is never approximated; it's integrated in full either way.
`TestModeAgreement` checks the two paths agree on the alpha peak to within
1.5 Hz, which is the cycle-to-cycle jitter of the pacemaker itself.

---

## References

Bucchi A, Tognati A, Milanesi R, Baruscotti M & DiFrancesco D (2006)
*J Physiol* **572**:335–346.

Chen S, Wang J & Siegelbaum SA (2001) *J Gen Physiol* **117**:491–504.

Destexhe A, Mainen ZF & Sejnowski TJ (1994) *J Comput Neurosci* **1**:195–230.

Destexhe A, Bal T, McCormick DA & Sejnowski TJ (1996) *J Neurophysiol*
**76**:2049–2070.

Donoghue T, Haller M, Peterson EJ *et al.* (2020) *Nat Neurosci* **23**:1655–1665.

Gomora JC, Daud AN, Weiergräber M & Perez-Reyes E (2001) *Mol Pharmacol*
**60**:1121–1132.

Huguenard JR & McCormick DA (1992) *J Neurophysiol* **68**:1373–1383.

Huguenard JR & Prince DA (1992) *J Neurosci* **12**:3804–3817.

Jansen BH & Rit VG (1995) *Biol Cybern* **73**:357–366.

Lee C-H & MacKinnon R (2017) *Cell* **168**:111–120.

Poolos NP, Migliore M & Johnston D (2002) *Nat Neurosci* **5**:767–774.

Saponaro A, Krumbach JH, Chaves-Sanjuan A *et al.* (2024) *PNAS*
**121**:e2402259121.

Traub RD & Miles R (1991) *Neuronal Networks of the Hippocampus*. Cambridge
University Press.

Wang J, Chen S & Siegelbaum SA (2001) *J Gen Physiol* **118**:237–250.

Zhao Y, Huang G, Wu Q *et al.* (2019) *Nature* **576**:492–497.
