# Running the demo

## The quick way

`web/standalone.html` has everything inlined: the page, the JavaScript, the
thalamic lookup table and the drug registry. Nothing to install.

```bash
unzip mol2eeg.zip
cd mol2eeg
```

Then open it:

| macOS | `open web/standalone.html` |
|---|---|
| Linux | `xdg-open web/standalone.html` |
| Windows | `start web\standalone.html` |

Or drag the file onto a browser window. The only thing it fetches from the
network is the IBM Plex font; offline it falls back to a system font and works
fine.

## The multi-file version

`web/index.html` loads its data with `fetch()` and imports `mol2eeg-core.js` as
a module. Browsers block both over `file://`, so double-clicking it gives you a
blank page. Serve the directory instead:

```bash
python3 -m http.server 8000 --directory web
```

Open <http://localhost:8000>, Ctrl-C to stop. Any static server does the job;
`npx serve web` works too.

Use this one while you're editing the page, since the data and the code stay
separate and readable.

## Rebuilding

```bash
python3 -m pip install -e .          # Python 3.10+
mol2eeg export-web --out web/ --standalone
```

That regenerates all five files from the package sources. Run it after editing
`src/mol2eeg/web/index.html`, `src/mol2eeg/web/mol2eeg-core.js` or
`src/mol2eeg/data/drugs.json`.

Change anything in the thalamic model and the shipped lookup table is stale:

```bash
python3 scripts/calibrate_thalamic.py --verify   # still around 10 Hz?
python3 scripts/build_lut.py                     # 90 s, 378 conditions
mol2eeg export-web --out web/ --standalone
python3 -m pytest tests/test_web_parity.py -q    # browser still agrees with Python?
```

## Putting it online

It's a static page, no backend and no build step.

There's a workflow at `.github/workflows/pages.yml` that publishes `web/` to
GitHub Pages on every push to `main`. Switch it on once under
Settings -> Pages -> Source: GitHub Actions, and the demo lands at
`https://damnpapapa.github.io/mol2eeg/`.

Netlify, Vercel, Cloudflare Pages and plain S3 all take the folder as-is with
an empty build command. Or upload `standalone.html` on its own somewhere and
link to it.

## When it doesn't work

| Symptom | Cause | Fix |
|---|---|---|
| Blank page | `index.html` over `file://` | use `standalone.html` or serve the directory |
| Panels draw but stay empty | `thalamic_lut.json` not being served | all four files need to be in the same directory |
| `no bundled thalamic LUT found` | table never built | `python3 scripts/build_lut.py` |
| Fonts look off | Google Fonts unreachable | harmless, it falls back |
| `Failed to load module script` | server sends `.js` as `text/plain` | `python3 -m http.server` gets this right, some minimal servers don't |
| Dose-response panel pauses a second | it runs 26 conditions when you switch compound | expected; the slider stays responsive |

## Cost

Nothing but the browser. One condition (interpolate the surface, resynthesise
the drive, integrate 18 s of cortex, estimate the spectrum, fit the background,
find the peak) is about 11 ms. The dose-response curve is 26 of those and runs
once per compound.
