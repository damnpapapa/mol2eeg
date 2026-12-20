# Running the offline half: structure, docking, MD

Steps 1–3 need external programs, network access and hours of compute. The
simulation doesn't depend on any of it: the package ships with measured
potencies and runs on those. This is for when you want predicted affinities
instead, for a new compound or a mutant channel or a screen.

Check what you have first:

```console
$ mol2eeg doctor
mol2eeg 0.1.0
python  3.11.8
numpy   2.1.3
scipy   1.14.1

simulation layer (steps 4-6): ready -- no external tools needed
  thalamic LUT: 9x6x7 grid, built 2026-12-19T18:07:12+00:00

structural layer (steps 1-3): external tools
  vina                   not found
  obabel                 /usr/bin/obabel
  mk_prepare_ligand.py   not found
  ...
```

---

## Step 0: install the tools

| Tool | Purpose | Install |
|---|---|---|
| AutoDock Vina ≥ 1.2 | docking | `conda install -c conda-forge vina` |
| Open Babel | 3D embedding, protonation | `conda install -c conda-forge openbabel` |
| Meeko | preferred PDBQT preparation | `pip install meeko` (needs RDKit) |
| GROMACS ≥ 2023 | MD | [manual.gromacs.org](https://manual.gromacs.org/current/install-guide/) |
| ColabFold | structure prediction fallback | `pip install "colabfold[alphafold]"`, or the hosted notebook |

---

## Step 1: get a structure

```python
from mol2eeg.structures import resolve_structure

src = resolve_structure("Cav3.1", site="central_cavity", out_dir="structures/")
print(src.kind, src.identifier, src.path)
for w in src.warnings:
    print("WARNING:", w)
```

`resolve_structure` takes the highest-resolution verified structure for the
target and prints what's wrong with using it. Read the warnings. The two that
matter most here:

### The closed-pore trap

```python
resolve_structure("HCN1", site="pore", download=False).warnings
# ('5U6P has a CLOSED pore (cAMP-bound, voltage sensors up, pore closed).
#   Open-pore blockers cannot dock to their experimental site in this
#   structure. Prefer HCN4 8OFI (open pore, ivabradine bound) ...', ...)
```

Dock ivabradine into 5U6P and you'll get a score. It will be meaningless: the
S6 bundle crossing is shut, so the intracellular vestibule where ivabradine
actually binds isn't open in that model.

### The predicted-monomer trap

HCN2 has no verified full-length structure in the registry, so the fallback is
ColabFold or a homology model on 5U6P. A predicted monomer has no pore at all:
the conduction pathway is formed by four subunits. Use it for the cytosolic
CNBD and nothing else.

```python
from mol2eeg.structures import colabfold_command, fetch_uniprot_sequence

seq = fetch_uniprot_sequence("Q9UL51")
print(colabfold_command("hcn2.fasta", "models/"))
# ['colabfold_batch', '--num-models', '5', '--num-recycle', '3',
#  '--templates', 'hcn2.fasta', 'models/']
```

The command is returned, not run. Prediction is a GPU-hours job, so put it in
a scheduler.

### Verified structures

| Target | PDB | State | Res. | Reference |
|---|---|---|---|---|
| HCN1 | 5U6O | apo, sensors up, pore closed | 3.5 Å | Lee & MacKinnon 2017 |
| HCN1 | 5U6P | cAMP-bound, pore closed | 3.5 Å | Lee & MacKinnon 2017 |
| HCN1 | 6UQF | sensors down (cross-bridged) | 3.0 Å | Lee & MacKinnon 2019 |
| HCN4 | 8OFI | **open pore, ivabradine bound** | 3.6 Å | Saponaro *et al.* 2024 |
| Ca_v3.1 | 6KZO | apo | 3.3 Å | Zhao *et al.* 2019 |
| Ca_v3.1 | 6KZP | **Z944-bound** | 3.1 Å | Zhao *et al.* 2019 |

Re-check an identifier against RCSB before relying on it, since entries do get
superseded:

```python
from mol2eeg.structures import verify_pdb_id
verify_pdb_id("6KZP")["rcsb_accession_info"]["status_code"]  # 'REL'
```

---

## Step 2: validate the protocol before trusting any score

**Redock a ligand whose pose you already know.** The registry marks three
controls:

| Target | Structure | Ligand |
|---|---|---|
| HCN4 | 8OFI | ivabradine |
| HCN1 | 5U6P | cAMP |
| Ca_v3.1 | 6KZP | Z944 (component `DZR`) |

```python
from mol2eeg.docking import box_from_ligand, VinaConfig, run_vina, redocking_rmsd

box = box_from_ligand("structures/6KZP.cif", "DZR", padding_a=6.0)
config = VinaConfig(
    receptor="prep/6KZP.pdbqt", ligand="prep/z944.pdbqt",
    box=box, exhaustiveness=32, seed=20260101,
)
run = run_vina(config, "runs/redock-z944")
```

Then extract the top pose's heavy-atom coordinates and compare:

```python
rmsd = redocking_rmsd(top_pose_coords, crystal_coords,
                      symmetry_groups=[[11, 12]])   # e.g. equivalent fluorines
```

Below about 2 Å, carry on. Above it, stop: scores from that receptor and site
aren't worth calibrating, let alone propagating into a dose–response curve.

### Deriving the box

Don't carry a hard-coded box centre between depositions. Origins and chain
naming differ. Derive it:

```python
box = box_from_ligand("structures/8OFI.cif", "<component-id>", padding_a=6.0)
```

Look the component identifier up on the RCSB entry page; it is usually not the
common name of the drug. `box_from_ligand` enforces a minimum 18 Å edge: a box
wrapped tightly around a small ligand biases the search towards the known pose
and makes the redocking control meaningless.

### Ligand preparation

```python
from mol2eeg.docking import prepare_ligand
prepare_ligand("ivabradine", "prep/", ph=7.4)
```

Meeko is used when available, Open Babel otherwise. Check the protonation state. Ivabradine's tertiary amine is protonated at
pH 7.4, and its charge is part of how it blocks the pore, so a neutral
ivabradine is effectively a different molecule.

### Exhaustiveness

The default is 32, not Vina's 8. Ivabradine has twelve rotatable bonds, so the
conformational search is the limiting factor rather than the scoring function. If
`DockingRun.score_spread` is narrow across many modes, the search probably
found a shallow surface site rather than a pocket.

---

## Step 3: check the pose survives dynamics

A Vina pose is a static guess against a rigid receptor. The cheapest useful
check is a short MD run.

### Build the system

HCN and Ca_v3 are polytopic membrane proteins. A correct setup needs a lipid
bilayer, and the ligand needs parameters the protein force field does not
provide. The practical route:

1. [CHARMM-GUI Membrane Builder](https://charmm-gui.org/): protein in a POPC
   bilayer, solvated, neutralised with 150 mM KCl.
2. Ligand parameters from CGenFF (for CHARMM36), GAFF2, or OpenFF.
3. Merge into the topology.

This package does not build the membrane. It picks up from an assembled
system:

```python
from mol2eeg.md import MDSettings, run_workflow

settings = MDSettings(production_ns=20.0, temperature_k=310.15, n_replicates=3)
commands = run_workflow("system.gro", "topol.top", "md/rep0",
                        settings=settings, dry_run=True)
for c in commands:
    print(" ".join(c))
```

`dry_run=True` is the default: it writes the `.mdp` files and returns the plan.
See the plan before committing GPU time.

The protocol is minimise, then NVT with position restraints, then NPT with
semi-isotropic coupling (isotropic coupling squashes the bilayer in the plane
and wrecks the lipid packing), then unrestrained production.

### Judging the result

```python
from mol2eeg.md import stability_verdict
ok, why = stability_verdict(ligand_rmsd_nm)
# (False, 'ligand drifted: mean tail RMSD 0.71 nm > 0.5 nm')
```

Run three replicates with different velocity seeds. One trajectory can't tell
"stable" from "didn't happen to move".

None of this gives you a binding free energy. That needs alchemical FEP or
umbrella sampling with convergence analysis, and nothing here turns an MD
result into an affinity.

---

## Step 4: calibrate, then use

Collect scores alongside measured affinities and fit the affine map:

```python
from mol2eeg.docking.calibrate import (
    ReferencePoint, fit_calibration, calibration_report, save_affinities,
)

points = [
    ReferencePoint("ivabradine", "HCN4", vina_score=-9.4, measured_kd_m=5e-7,
                   source_pdb="8OFI"),
    # ... at least three, ideally five or more
]
cal = fit_calibration(points, target="HCN4")
print(calibration_report(cal))
```

```
calibration for HCN4:
  dG = 0.812 * vina_score + -1.204 kcal/mol
  fitted on 5 complexes
  R^2 = 0.671
  RMSE = 0.94 kcal/mol (a factor of 4.6 in K_d)
```

That fold-error is the error bar on every affinity you predict through the
calibration. Carry it into whatever you conclude.

Then record the run so it is reproducible:

```python
save_affinities({
    "format": "mol2eeg-affinities/1",
    "docking": [
        {"drug": "ivabradine", "target": "HCN4", "source_pdb": "8OFI",
         "site": "pore", "vina_score": -9.4, "vina_version": "1.2.5",
         "exhaustiveness": 32, "seed": 20260101, "redocking_rmsd_A": 1.3,
         "measured_kd_M": 5e-7,
         "measured_reference": "Bucchi et al. (2006) Br J Pharmacol 149:1053"},
    ],
    "calibrations": {"HCN4": {"slope": cal.slope, "intercept": cal.intercept,
                              "r_squared": cal.r_squared, "rmse": cal.rmse,
                              "n_points": cal.n_points}},
    "redocking_controls": [],
}, "src/mol2eeg/data/affinities.json")
```

---

## Step 5: feed it into the simulation

Convert a calibrated score to a $K_d$, then to an occupancy and a gating
handle:

```python
from mol2eeg.pharmacology.binding import dg_to_kd, vina_score_to_dg, occupancy
from mol2eeg.pharmacology.mapping import ChannelModulation
from mol2eeg import simulate

dg = float(vina_score_to_dg(-9.4, cal))
kd = float(dg_to_kd(dg))
theta = float(occupancy(1e-5, kd))

result = simulate(modulation=ChannelModulation(g_h_scale=1.0 - theta))
print(result.summary())
```

For a new compound, the better route is to add it to `drugs.json` with the
derived potency, a `confidence` of `"low"`, and a `reference` that says it came
from docking rather than from a measurement. Then it behaves like every other
compound, including carrying its grade into `Prediction.confidence`.

---

## A note on what to report

If you publish a result that passed through this pipeline, state:

1. the structure (PDB ID, resolution, state) and the redocking RMSD;
2. the Vina version, exhaustiveness and seed;
3. the calibration: slope, intercept, $n$, $R^2$, RMSE, and its fold-error;
4. whether the MD filter was applied and with how many replicates;
5. the confidence grade `mol2eeg` reported.

Points 3 and 5 are the ones people leave out, and they're the ones a reader
needs.
