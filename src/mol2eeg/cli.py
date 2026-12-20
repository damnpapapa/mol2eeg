"""Command-line interface.

::

    mol2eeg simulate --drug ivabradine --dose 10uM
    mol2eeg dose-response --drug ethosuximide --from 1uM --to 10mM -n 25
    mol2eeg list drugs
    mol2eeg show ivabradine
    mol2eeg doctor
    mol2eeg dock --drug ivabradine --target HCN4 --out runs/ --dry-run
    mol2eeg export-web --out web/

Built on :mod:`argparse` so the package has no CLI dependency beyond the
standard library; NumPy and SciPy are the only runtime requirements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__

__all__ = ["main", "parse_concentration"]

_UNITS = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
}


def parse_concentration(text: str) -> float:
    """Parse a concentration such as ``10uM``, ``1.5 mM``, ``2e-6`` into molar.

    A bare number is interpreted as molar.

    Examples
    --------
    >>> round(parse_concentration("10uM"), 12)
    1e-05
    >>> parse_concentration("1 mM")
    0.001
    >>> parse_concentration("2.5e-7")
    2.5e-07
    """
    s = text.strip().replace(" ", "").lower()
    for suffix, factor in sorted(_UNITS.items(), key=lambda kv: -len(kv[0])):
        if s.endswith(suffix):
            head = s[: -len(suffix)]
            if (head and head[-1].isdigit()) or head.endswith("."):
                return float(head) * factor
    return float(s)


def _fmt_conc(c: float) -> str:
    """Render a molar concentration in the most readable unit."""
    if c == 0:
        return "0"
    for suffix, factor in (("mM", 1e-3), ("uM", 1e-6), ("nM", 1e-9), ("pM", 1e-12)):
        if c >= factor:
            return f"{c / factor:.4g} {suffix}"
    return f"{c:.3g} M"


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_simulate(args: argparse.Namespace) -> int:
    from .pipeline import SimulationSettings, simulate

    settings = SimulationSettings(duration_s=args.duration, seed=args.seed)
    kwargs: dict[str, object] = {"mode": args.mode, "settings": settings}
    if args.cocktail:
        doses = {}
        for item in args.cocktail:
            name, _, conc = item.partition("=")
            if not conc:
                raise SystemExit(f"--cocktail entries look like NAME=DOSE, got {item!r}")
            doses[name] = parse_concentration(conc)
        kwargs["cocktail"] = doses
    elif args.drug:
        kwargs["drug"] = args.drug
        kwargs["concentration_m"] = parse_concentration(args.dose)

    prediction = simulate(**kwargs)  # type: ignore[arg-type]
    print(prediction.summary())

    bands = prediction.band_powers()
    print("\nband power:")
    for name, value in bands.items():
        print(f"  {name:>6s}  {value:10.4f}")

    print("\nthalamic drive:")
    f = prediction.features
    if np.isfinite(f.f0_hz):
        print(
            f"  f0 = {f.f0_hz:.2f} Hz, amplitude = {f.amplitude:.4f}, "
            f"oscillatory fraction = {f.osc_index:.2f}"
        )
    else:
        print("  no rhythmic drive (pacemaker silent)")

    if prediction.caveats:
        print("\ncaveats:")
        for c in prediction.caveats:
            print(f"  - {c}")

    if args.save_spectrum:
        out = Path(args.save_spectrum)
        np.savetxt(
            out,
            np.column_stack([prediction.spectrum.freqs, prediction.spectrum.psd]),
            header="frequency_hz power_density",
            comments="# ",
        )
        print(f"\nspectrum written to {out}")
    return 0


def cmd_dose_response(args: argparse.Namespace) -> int:
    from .pipeline import SimulationSettings, dose_response

    lo = parse_concentration(args.from_)
    hi = parse_concentration(args.to)
    doses = np.logspace(np.log10(lo), np.log10(hi), args.n)
    settings = SimulationSettings(duration_s=args.duration, seed=args.seed)
    results = dose_response(args.drug, doses, mode=args.mode, settings=settings)

    print(f"{'dose':>12s} {'g_h':>7s} {'dV1/2':>7s} {'g_T':>7s} {'f_alpha':>9s} {'power':>9s}")
    rows = []
    for p in results:
        c = p.concentration_m if isinstance(p.concentration_m, float) else float("nan")
        f = p.alpha_frequency_hz
        print(
            f"{_fmt_conc(c) if np.isfinite(c) else 'control':>12s} "
            f"{p.modulation.g_h_scale:7.3f} "
            f"{p.modulation.h_v_half_shift:+7.1f} "
            f"{p.modulation.g_t_scale:7.3f} "
            f"{(f'{f:.2f}' if np.isfinite(f) else '--'):>9s} "
            f"{p.alpha_power:9.3f}"
        )
        rows.append(
            {
                "concentration_M": c,
                "g_h_scale": p.modulation.g_h_scale,
                "h_v_half_shift_mV": p.modulation.h_v_half_shift,
                "g_t_scale": p.modulation.g_t_scale,
                "alpha_frequency_hz": None if not np.isfinite(f) else f,
                "alpha_band_power": p.alpha_power,
            }
        )
    if results[0].caveats:
        print("\ncaveats:")
        for c in results[-1].caveats:
            print(f"  - {c}")
    if args.out:
        Path(args.out).write_text(
            json.dumps({"drug": args.drug, "points": rows}, indent=2), encoding="utf-8"
        )
        print(f"\nwritten to {args.out}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from .pharmacology.registry import load_drugs, load_targets

    if args.what == "drugs":
        for key, drug in sorted(load_drugs().items()):
            targets = ", ".join(drug.targets)
            print(f"{key:14s} {drug.display_name:24s} {drug.drug_class:34s} -> {targets}")
    else:
        for key, target in sorted(load_targets().items()):
            n = len(target.structures)
            kind = "composite" if target.is_composite else f"{n} structure(s)"
            print(f"{key:14s} {target.display_name:34s} {target.gene:12s} {kind}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from .pharmacology.registry import get_drug

    d = get_drug(args.drug)
    print(f"{d.display_name}  [{d.key}]")
    if d.aliases:
        print(f"  aliases: {', '.join(d.aliases)}")
    print(f"  class:   {d.drug_class}")
    print(f"  SMILES:  {d.canonical_smiles or d.smiles}")
    print("  effects:")
    for e in d.effects:
        unit = "" if e.action.endswith("_block") else " mV"
        print(
            f"    {e.target:14s} {e.action:18s} "
            f"potency {_fmt_conc(e.potency_m):>10s}  "
            f"nH {e.hill:.2f}  Emax {e.e_max:g}{unit}  [{e.confidence}]"
        )
        print(f"      {e.reference}")
    if d.notes:
        print(f"  notes:   {d.notes}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .docking.ligands import available_preparers
    from .docking.vina import check_tooling

    print(f"mol2eeg {__version__}")
    print(f"python  {sys.version.split()[0]}")
    try:
        import scipy

        print(f"numpy   {np.__version__}\nscipy   {scipy.__version__}")
    except ImportError:
        print(f"numpy   {np.__version__}\nscipy   MISSING")

    print("\nsimulation layer (steps 4-6): ready -- no external tools needed")
    try:
        from .models.lut import load_lut

        lut = load_lut()
        built = lut.metadata.get("built_utc", "unknown")
        print(f"  thalamic LUT: {lut.shape[0]}x{lut.shape[1]}x{lut.shape[2]} grid, built {built}")
    except FileNotFoundError as exc:
        print(f"  thalamic LUT: NOT BUILT -- {exc}")

    print("\nstructural layer (steps 1-3): external tools")
    for tool, path in check_tooling().items():
        print(f"  {tool:22s} {path or 'not found'}")
    for tool, path in available_preparers().items():
        if tool not in {"obabel"}:
            print(f"  {tool:22s} {path or 'not found'}")
    print(
        "\nMissing structural tools only block `mol2eeg dock` and the MD helpers; "
        "simulation and the web demo work without them."
    )
    return 0


def cmd_dock(args: argparse.Namespace) -> int:
    from .docking.ligands import prepare_ligand
    from .docking.vina import VinaConfig, box_from_ligand, run_vina
    from .structures.fetch import resolve_structure

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = resolve_structure(
        args.target, site=args.site, out_dir=out_dir, download=not args.dry_run
    )
    print(f"structure: {source.kind} {source.identifier}")
    for w in source.warnings:
        print(f"  WARNING: {w}")
    if not source.is_experimental:
        print(
            "  No experimental structure available. Predict one first "
            "(mol2eeg.structures.fetch.colabfold_command) and rerun with "
            "--receptor pointing at the model."
        )
        return 1

    ligand = prepare_ligand(args.drug, out_dir, dry_run=args.dry_run)
    print(f"ligand:    {ligand}")

    if args.ligand_component and source.path is not None:
        box = box_from_ligand(source.path, args.ligand_component)
        print(
            f"box:       centre ({box.center_x:.1f}, {box.center_y:.1f}, "
            f"{box.center_z:.1f}), size {box.size_x:.0f}x{box.size_y:.0f}x{box.size_z:.0f} A"
        )
    else:
        print(
            "box:       NOT DERIVED. Pass --ligand-component with the chemical "
            "component id of a reference ligand (see "
            "`mol2eeg.data/affinities.json` -> redocking_controls) so the box "
            "comes from coordinates rather than guesswork."
        )
        return 1

    receptor = Path(args.receptor) if args.receptor else out_dir / f"{source.identifier}.pdbqt"
    config = VinaConfig(
        receptor=receptor,
        ligand=ligand,
        box=box,
        exhaustiveness=args.exhaustiveness,
        seed=args.seed,
    )
    run = run_vina(config, out_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(f"\ndry run: configuration written to {run.log_path.with_suffix('.conf')}")
        return 0
    print(f"\nbest score: {run.best_score:.2f} kcal/mol  ({len(run.poses)} modes)")
    print(
        "Remember: this is a Vina score, not a binding free energy. Calibrate it "
        "with mol2eeg.docking.calibrate.fit_calibration before converting to K_d."
    )
    return 0


def cmd_export_web(args: argparse.Namespace) -> int:
    from .web.export import export_bundle, export_standalone

    paths = export_bundle(args.out)
    for p in paths:
        print(f"wrote {p}")
    if args.standalone:
        target = Path(args.out) / "standalone.html"
        export_standalone(target)
        size_kb = target.stat().st_size / 1024
        print(f"wrote {target} ({size_kb:.0f} kB, opens straight from file://)")
    print(
        f"\nServe the directory to use index.html:\n"
        f"  python -m http.server 8000 --directory {args.out}\n"
        f"Opening index.html directly from the filesystem will not work -- it "
        f"loads its data with fetch(). Use standalone.html for that."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser (exposed for documentation and tests)."""
    ap = argparse.ArgumentParser(
        prog="mol2eeg",
        description="Channel pharmacology to simulated EEG spectra.",
    )
    ap.add_argument("--version", action="version", version=f"mol2eeg {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="simulate one pharmacological condition")
    p.add_argument("--drug", help="drug name from the registry")
    p.add_argument("--dose", default="0", help="concentration, e.g. 10uM (default: 0)")
    p.add_argument("--cocktail", nargs="+", metavar="NAME=DOSE", help="simulate a combination")
    p.add_argument("--mode", choices=["full", "lut"], default="lut")
    p.add_argument("--duration", type=float, default=16.0, help="EEG segment length, s")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-spectrum", metavar="PATH", help="write the PSD as text")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("dose-response", help="sweep a concentration ladder")
    p.add_argument("--drug", required=True)
    p.add_argument("--from", dest="from_", default="1nM")
    p.add_argument("--to", default="10mM")
    p.add_argument("-n", type=int, default=21)
    p.add_argument("--mode", choices=["full", "lut"], default="lut")
    p.add_argument("--duration", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", metavar="PATH", help="write results as JSON")
    p.set_defaults(func=cmd_dose_response)

    p = sub.add_parser("list", help="list registry contents")
    p.add_argument("what", choices=["drugs", "targets"])
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="show one drug's pharmacology and provenance")
    p.add_argument("drug")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("doctor", help="report environment and tool availability")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("dock", help="run (or plan) a docking job")
    p.add_argument("--drug", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--site", default="pore")
    p.add_argument("--out", required=True, metavar="DIR")
    p.add_argument("--receptor", metavar="PDBQT", help="prepared receptor file")
    p.add_argument(
        "--ligand-component",
        metavar="ID",
        help="chemical component id of a reference ligand, used to derive the box",
    )
    p.add_argument("--exhaustiveness", type=int, default=32)
    p.add_argument("--seed", type=int, default=20260101)
    p.add_argument("--dry-run", action="store_true", help="plan without executing")
    p.set_defaults(func=cmd_dock)

    p = sub.add_parser("export-web", help="write the browser demo bundle")
    p.add_argument("--out", default="web", metavar="DIR")
    p.add_argument(
        "--standalone",
        action="store_true",
        help="also write standalone.html, a single file that opens from file://",
    )
    p.set_defaults(func=cmd_export_web)

    return ap


def main(argv: list[str] | None = None) -> int:
    """Entry point.  Returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
