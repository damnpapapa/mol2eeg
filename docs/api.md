# API reference

Full docstrings live in the source; this is the map. Every public function
documents its units, because the package mixes milliseconds (channels, circuit)
with seconds (neural mass) and molar (binding) deliberately.

## The one call you probably want

::: mol2eeg.pipeline.simulate

```python
from mol2eeg import simulate
result = simulate("ivabradine", 1e-5, mode="lut")
```

Returns a `Prediction` carrying:

| Attribute | What it is |
|---|---|
| `peak` | `AlphaPeak`: `found`, `frequency_hz`, `prominence_db`, `bandwidth_hz`, `band_power` |
| `modulation` | the three gating handles the dose produced |
| `features` | the reduced thalamic drive: `f0_hz`, `amplitude`, harmonics, `osc_index` |
| `spectrum` | `Spectrum`: `freqs`, `psd`, `fs`, `resolution_hz` |
| `eeg`, `drive` | the traces, mV and arbitrary units |
| `confidence` | weakest grade among the potencies used |
| `caveats` | the sentences explaining why |

`Prediction.summary()` renders all of it in one line;
`Prediction.band_powers()` gives delta through gamma.

## Layer by layer

### `mol2eeg.channels`

| Module | Key objects |
|---|---|
| `hcn` | `HCNParams`, `params_for`, `m_inf`, `tau_m`, `current`, `activation_curve`, `HCN_ISOFORMS` |
| `cav3` | `Cav3Params`, `params_for`, `m_inf`, `h_inf`, `tau_m`, `tau_h`, `current`, `window_current` |
| `spiking` | `SpikingParams`, `na_rates`, `k_rates`, `current_na`, `current_k`, `current_leak` |

Parameter objects are frozen dataclasses. Pharmacology reaches them only
through `with_modulation`, so a drug can never overwrite a biophysical default.

### `mol2eeg.pharmacology`

| Module | Key objects |
|---|---|
| `binding` | `dg_to_kd`, `kd_to_dg`, `occupancy`, `inhibition`, `Calibration`, `vina_score_to_dg`, `nm`/`um`/`mm` |
| `registry` | `Drug`, `Effect`, `Target`, `get_drug`, `get_target`, `available_drugs`, `available_targets` |
| `mapping` | `ChannelModulation`, `modulation_for_dose`, `modulation_for_cocktail`, `apply_modulation`, `logspace_doses` |

`ChannelModulation` is the *entire* interface between pharmacology and
biophysics: five numbers, three of which anything in the registry can move.

### `mol2eeg.models`

| Module | Key objects |
|---|---|
| `thalamic` | `ThalamicParams`, `SynapseParams`, `simulate_thalamic`, `default_params`, `ensemble_params` |
| `jansen_rit` | `JansenRitParams`, `simulate_cortex`, `sigmoid_rate`, `DRIVE_REFERENCE_STD` |
| `lut` | `ThalamicLUT`, `ThalamicFeatures`, `extract_features`, `synthesise_drive`, `load_lut` |

`ThalamicParams` fields listed in `BROADCASTABLE` may be arrays; supplying
arrays of length *N* simulates *N* independent pairs in one pass. Use
`ensemble_params` to build a Cartesian grid in the layout the lookup table
expects.

### `mol2eeg.spectrum`

| Module | Key objects |
|---|---|
| `psd` | `Spectrum`, `welch_psd`, `band_power`, `relative_band_power`, `BANDS` |
| `peaks` | `AlphaPeak`, `AperiodicFit`, `fit_aperiodic`, `find_alpha_peak`, `peak_series` |

`find_alpha_peak` returns `found=False` rather than guessing: a peak must clear
`min_prominence_db` above the fitted background *and* be narrower than
`max_bandwidth_hz`.

### `mol2eeg.structures`, `mol2eeg.docking`, `mol2eeg.md`

Offline. Imported lazily, so `import mol2eeg` never touches the network or
looks for a binary.

| Module | Key objects |
|---|---|
| `structures.fetch` | `resolve_structure`, `StructureSource`, `fetch_pdb`, `verify_pdb_id`, `check_site_compatibility`, `colabfold_command` |
| `docking.vina` | `DockingBox`, `VinaConfig`, `DockingRun`, `box_from_ligand`, `run_vina`, `parse_vina_log`, `check_tooling` |
| `docking.calibrate` | `ReferencePoint`, `fit_calibration`, `calibration_report`, `redocking_rmsd`, `load_affinities` |
| `docking.ligands` | `smiles_for`, `prepare_ligand`, `available_preparers` |
| `md.gromacs` | `MDSettings`, `write_mdp_files`, `workflow_commands`, `run_workflow`, `stability_verdict` |

Functions that would launch an expensive job take `dry_run` and default to
returning the plan.

## Command line

```
mol2eeg simulate       [--drug NAME --dose 10uM | --cocktail A=1uM B=1mM]
                       [--mode lut|full] [--duration S] [--save-spectrum PATH]
mol2eeg dose-response  --drug NAME [--from 1nM --to 10mM -n 21] [--out PATH]
mol2eeg list           drugs|targets
mol2eeg show           NAME
mol2eeg doctor
mol2eeg dock           --drug NAME --target NAME --out DIR
                       [--ligand-component ID] [--dry-run]
mol2eeg export-web     [--out DIR]
```

`parse_concentration` accepts `10uM`, `1.5 mM`, `500nM`, `2.5e-7` (bare numbers
are molar).

## Building documentation

```bash
pip install "mol2eeg[docs]"
mkdocs serve
```
