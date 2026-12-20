"""Building the browser bundle for the interactive demo.

The demo in ``web/`` is a single HTML page that runs the *cortical* half of the
pipeline in JavaScript -- the Jansen-Rit column, a Welch periodogram and the
aperiodic peak fit -- while the expensive thalamic half arrives precomputed as
the lookup table of :mod:`mol2eeg.models.lut`.  The page therefore needs two
data files, and this module writes them:

``thalamic_lut.json``
    The response surface, minified.
``drugs.json``
    A trimmed projection of the drug registry: display name, class, effects,
    confidence grades and references.  Trimmed rather than copied so the page
    does not ship SMILES and notes it never renders.

Two output shapes are supported.  :func:`export_bundle` writes the page beside
its data files, for serving from a directory.  :func:`export_standalone` inlines
both JSON documents into the page, producing one self-contained file that works
from ``file://`` and can be pasted into a notebook or published as-is.
"""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

from ..models.lut import load_lut
from ..pharmacology.registry import load_drugs

__all__ = ["TEMPLATE_NAME", "drug_payload", "export_bundle", "export_standalone"]

#: Name of the page template inside ``mol2eeg/web``.
TEMPLATE_NAME = "index.html"

_LUT_PLACEHOLDER = '<script id="lut-data" type="application/json">null</script>'
_DRUGS_PLACEHOLDER = '<script id="drug-data" type="application/json">null</script>'
_IMPORT_LINE = 'import * as core from "./mol2eeg-core.js";'
CORE_NAME = "mol2eeg-core.js"


def drug_payload() -> dict[str, object]:
    """Projection of the drug registry for the browser.

    Only the fields the page renders are included, and the per-effect
    confidence grade and citation travel with the numbers so the demo can show
    where each potency came from.
    """
    out: dict[str, object] = {}
    for key, drug in load_drugs().items():
        effects = [
            {
                "target": e.target,
                "action": e.action,
                "potency_M": e.potency_m,
                "hill": e.hill,
                "e_max": e.e_max,
                "confidence": e.confidence,
                "reference": e.reference,
            }
            for e in drug.effects
            if e.target in {"thalamic_Ih", "Cav3.1"}
        ]
        if not effects:
            continue
        out[key] = {
            "display_name": drug.display_name,
            "class": drug.drug_class,
            "notes": drug.notes,
            "effects": effects,
            "confidence": drug.lowest_confidence(("thalamic_Ih", "Cav3.1")),
        }
    return {"format": "mol2eeg-drugs/1", "drugs": out}


def _read_template() -> str:
    """Read the page template shipped inside the package."""
    resource = resources.files("mol2eeg.web").joinpath(TEMPLATE_NAME)
    if not resource.is_file():
        raise FileNotFoundError(
            f"{TEMPLATE_NAME} is not bundled with mol2eeg.web; run from a source "
            "checkout, where it lives in web/."
        )
    return resource.read_text(encoding="utf-8")


def export_bundle(out_dir: str | Path) -> list[Path]:
    """Write ``index.html`` plus its two JSON data files into *out_dir*.

    Returns
    -------
    list of pathlib.Path
        The files written.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    lut_path = out / "thalamic_lut.json"
    lut_path.write_text(json.dumps(load_lut().to_dict(), separators=(",", ":")), encoding="utf-8")
    written.append(lut_path)

    drugs_path = out / "drugs.json"
    drugs_path.write_text(json.dumps(drug_payload(), separators=(",", ":")), encoding="utf-8")
    written.append(drugs_path)

    page = out / TEMPLATE_NAME
    page.write_text(_read_template(), encoding="utf-8")
    written.append(page)
    return written


def _inline_core(page: str) -> str:
    """Splice ``mol2eeg-core.js`` into the page, replacing its import.

    The module exports with ``export function`` / ``export const``; those
    keywords are stripped and the exported names are gathered into a ``core``
    object, so the page body needs no change beyond losing its import line.
    """
    source = (
        resources.files("mol2eeg.web").joinpath(CORE_NAME).read_text(encoding="utf-8")
    )
    names = sorted(set(re.findall(r"^export (?:function|const|let) (\w+)", source, re.M)))
    if not names:
        raise ValueError(f"no exports found in {CORE_NAME}; cannot inline it")
    stripped = re.sub(r"^export ", "", source, flags=re.M)
    bundle = (
        "/* --- inlined " + CORE_NAME + " --- */\n"
        + stripped
        + "\nconst core = { "
        + ", ".join(names)
        + " };\n/* --- end of inlined core --- */"
    )
    return page.replace(_IMPORT_LINE, bundle)


def export_standalone(path: str | Path) -> Path:
    """Write one self-contained HTML file: data and core module inlined.

    The template carries two empty ``<script type="application/json">`` blocks
    as placeholders and one import of the core module; all three are replaced
    here.  The result opens from ``file://`` with nothing beside it, which is
    what a reviewer or a notebook needs.
    """
    page = _read_template()
    lut_json = json.dumps(load_lut().to_dict(), separators=(",", ":"))
    drugs_json = json.dumps(drug_payload(), separators=(",", ":"))

    if _LUT_PLACEHOLDER not in page or _DRUGS_PLACEHOLDER not in page:
        raise ValueError(
            "the page template no longer contains the expected data placeholders; "
            "update mol2eeg.web.export to match web/index.html"
        )
    page = page.replace(
        _LUT_PLACEHOLDER,
        f'<script id="lut-data" type="application/json">{lut_json}</script>',
    )
    page = page.replace(
        _DRUGS_PLACEHOLDER,
        f'<script id="drug-data" type="application/json">{drugs_json}</script>',
    )

    page = _inline_core(page)
    if _IMPORT_LINE in page:
        raise ValueError(
            "the core module import is still present after inlining; "
            "update mol2eeg.web.export to match web/index.html"
        )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    return target
