# mol2eeg

Simulating what happens to the EEG alpha rhythm when you block an ion channel.

Move a dose slider, watch the alpha peak move. The chain in between is written
out rather than assumed, and each link is a module you can read and test on its
own.

```
structure  ->  docking  ->   MD    ->  affinity  ->  gating  ->  circuit  ->  spectrum
  <------------- offline, hours ------------>  <--------- milliseconds --------->
```

## Start here

| | |
|---|---|
| [The model](science.md) | The equations, the parameters, and where they came from |
| [Offline pipeline](pipeline.md) | Structures, docking, MD, and the traps in each |
| [Limitations](limitations.md) | What it can't do. Worth reading first |
| [API reference](api.md) | Map of the package |

## Thirty seconds

```bash
pip install mol2eeg
mol2eeg simulate --drug ivabradine --dose 10uM
```

```python
from mol2eeg import simulate

control = simulate(mode="lut")
blocked = simulate("ivabradine", 1e-5, mode="lut")
print(control.peak.frequency_hz, "->", blocked.peak.frequency_hz)
# 10.22 -> 8.72
```

## What it predicts

| Perturbation | Mechanism | Alpha peak | Alpha power |
|---|---|---|---|
| HCN block (ivabradine) | ↓ ḡ_h | 10.2 → 8.7 Hz | retained |
| HCN V½ shift (cAMP) | V½ +11 mV | 10.2 → 10.4 Hz | retained |
| Partial Ca_v3 block (ethosuximide) | ↓ ḡ_T | 10.2 → 8.5 Hz | 70 % of control |
| Strong Ca_v3 block (Z944) | ↓↓ ḡ_T | **no peak** | 20 % of control |

I_T decides whether there's a rhythm; I_h mostly decides how fast it runs.

## Numbers have sources

Every potency in the registry carries a citation and a confidence grade, and
the weakest grade that contributed comes back with the result:

```console
$ mol2eeg show ethosuximide
Ethosuximide  [ethosuximide]
  aliases: ESM, ETX, Zarontin
  class:   T-type calcium blocker (state dependent, partial)
  effects:
    Cav3.1         cav3_block         potency    0.6 mM  nH 1.00  Emax 0.6  [medium]
      Gomora, Daud, Weiergraber & Perez-Reyes (2001) Mol Pharmacol 60:1121-1132 ...
```
