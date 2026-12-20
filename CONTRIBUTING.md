# Contributing

Thanks for looking. One house rule, then the usual stuff.

## Numbers need citations

Every potency, structure and rate constant in here carries a citation and a
confidence grade. If you add a number without a source I'll ask for one, even
if the number is right.

The reason is in `docs/limitations.md`: this kind of pipeline produces
plausible-looking output from any input at all, so the only thing between a
user and a confident wrong answer is knowing where each number came from.

Grades:

- **high** — measured on the stated target in a primary paper, with a quoted
  IC50/EC50 and Hill coefficient.
- **medium** — measured, but on a related construct, species or current, or
  derived by an interpolation you've documented.
- **low** — an order-of-magnitude estimate read off a concentration range, or a
  value the source doesn't actually fit.

When in doubt grade it lower. `Prediction.confidence` reports the weakest grade
that contributed, so an honest `low` costs nothing but a label.

## Setup

```bash
git clone https://github.com/damnpapapa/mol2eeg
cd mol2eeg
pip install -e ".[dev]"
pre-commit install          # optional
pytest -m "not slow"        # about a minute
pytest -m slow              # about eight; runs the conductance-based model
```

Node is needed for the browser-parity tests. They skip without it.

## Adding a compound

Add an entry to `src/mol2eeg/data/drugs.json`:

```json
"mycompound": {
  "display_name": "My compound",
  "aliases": ["XYZ-123"],
  "smiles": "...",
  "canonical_smiles": "...",
  "class": "open-pore HCN blocker",
  "notes": "What someone should know before trusting a prediction about it.",
  "effects": [
    {
      "target": "thalamic_Ih",
      "action": "hcn_block",
      "potency_M": 3.0e-6,
      "hill": 1.0,
      "e_max": 1.0,
      "confidence": "high",
      "reference": "Author et al. (2024) Journal 12:345-356, Fig 3b",
      "doi": "10.xxxx/yyyy"
    }
  ]
}
```

`tests/test_pharmacology.py` checks the target exists, the potency is positive,
the grade is valid and the reference isn't empty. Please also add a test in
`tests/test_pipeline.py` saying what the compound should do. That's how the
claims in the README stay honest when the model changes underneath them.

If `e_max < 1`, say in `notes` why the block is partial.

## Adding a mechanism

A new `action` needs:

1. a case in `mol2eeg.pharmacology.mapping.modulation_from_effects`, with the
   composition rule written into the module docstring;
2. a field on `ChannelModulation` and a handle on the channel's
   `with_modulation`;
3. a path through to `ThalamicParams`.

If it changes the thalamic rhythm it also needs a new axis on the lookup table,
which means rebuilding the table and the browser bundle. That's the expensive
bit, so it's worth checking first whether the mechanism can be expressed
through an existing handle.

## Adding a structure

Edit `src/mol2eeg/data/targets.json`. Set `verified: true` only after checking
the entry on RCSB (`mol2eeg.structures.verify_pdb_id` does it for you). Record
the state honestly: whether the pore is open matters more than the resolution,
and `check_site_compatibility` reads those words.

## Changing the circuit

Any thalamic parameter change moves the published alpha frequency, so:

1. `python scripts/calibrate_thalamic.py --verify`
2. `python scripts/build_lut.py`
3. `mol2eeg export-web --out web/ --standalone`
4. update the numbers quoted in `README.md`, `README.ru.md`, `docs/science.md`
   and `paper/paper.md`
5. `pytest -m slow`

Step 4 is easy to forget. The docs quote specific frequencies, and if they
drift apart from the code nobody notices for months.

## Style

`ruff check` and `ruff format` run in CI, line length 100. NumPy-style
docstrings, and please document units on public functions: this package mixes
milliseconds, seconds and molar on purpose, and every boundary between them is
somewhere a bug can hide.

Type hints on public functions. `mypy` runs in CI but doesn't gate anything.

Name tests after the claim they check rather than the function they call:
`test_blocking_i_t_abolishes_the_rhythm`, not `test_simulate_3`.

For physics, prefer tests that assert behaviour the model ought to have over
tests that pin whatever it currently outputs.
`test_inactivation_recovery_sets_the_alpha_period` checks that the Ca_v3
recovery constant stays between 60 and 120 ms, because that range is what puts
the rhythm near 10 Hz; a snapshot test would happily enshrine a typo in the
rate equations. For stochastic quantities, fit a trend instead of demanding
strict ordering, and leave a comment saying why.

## Found a limitation I missed?

Open an issue. Genuinely useful: a documented limitation costs a paragraph, an
undocumented one costs somebody's conclusion.

## Conduct

Be decent to each other. Technical disagreement is welcome, personal attacks
aren't. See `CODE_OF_CONDUCT.md`.
