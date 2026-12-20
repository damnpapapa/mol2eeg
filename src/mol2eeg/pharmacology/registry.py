"""Loading and querying the bundled drug and target registries.

The JSON files under ``mol2eeg/data`` are the single source of truth for every
affinity in the package.  Nothing in the code hard-codes a potency: if a value
looks wrong, it is editable in one place, and every entry carries a citation and
a ``confidence`` grade.

``confidence`` grades
---------------------
``high``
    Directly measured on the stated target in a primary paper, with a quoted
    IC50/EC50 and Hill coefficient.
``medium``
    Measured, but on a related construct, species or current -- or derived by a
    documented interpolation across isoforms.
``low``
    Order-of-magnitude estimate read off a reported concentration range, or a
    value for which the paper gives no explicit fit.

:func:`Drug.lowest_confidence` surfaces the weakest link of whatever is actually
used in a simulation, and :class:`~mol2eeg.pipeline.Prediction` propagates it
into its output so the grade cannot be lost on the way to a figure.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

__all__ = [
    "Action",
    "Drug",
    "Effect",
    "Target",
    "available_drugs",
    "available_targets",
    "get_drug",
    "get_target",
    "load_drugs",
    "load_targets",
]

Action = Literal[
    "hcn_block",
    "hcn_vhalf_shift",
    "hcn_tau_scale",
    "cav3_block",
    "cav3_vhalf_h_shift",
]

_VALID_ACTIONS: frozenset[str] = frozenset(
    ("hcn_block", "hcn_vhalf_shift", "hcn_tau_scale", "cav3_block", "cav3_vhalf_h_shift")
)

_CONFIDENCE_ORDER: Mapping[str, int] = {"high": 3, "medium": 2, "low": 1}


@dataclass(frozen=True)
class Effect:
    """One drug acting on one target through one mechanism.

    Attributes
    ----------
    target
        Key into the target registry.
    action
        Which gating handle this effect moves.
    potency_m
        IC50 (for ``*_block``) or EC50 (for modulation), in **molar**.
    hill
        Hill coefficient of the concentration-effect relationship.
    e_max
        Saturating effect.  Fraction blocked in ``[0, 1]`` for ``*_block``,
        millivolts for ``*_shift``, dimensionless multiplier for ``*_tau_scale``.
    confidence
        ``"high"``, ``"medium"`` or ``"low"`` -- see the module docstring.
    reference
        Free-text citation, including any caveat about how the value was derived.
    doi
        DOI of the primary source, when there is one.
    """

    target: str
    action: Action
    potency_m: float
    hill: float
    e_max: float
    confidence: str
    reference: str
    doi: str | None = None

    def __post_init__(self) -> None:
        if self.action not in _VALID_ACTIONS:
            raise ValueError(
                f"unknown action {self.action!r}; expected one of {sorted(_VALID_ACTIONS)}"
            )
        if self.potency_m <= 0.0:
            raise ValueError(f"potency must be positive, got {self.potency_m}")
        if self.hill <= 0.0:
            raise ValueError(f"Hill coefficient must be positive, got {self.hill}")
        if self.confidence not in _CONFIDENCE_ORDER:
            raise ValueError(f"confidence must be high/medium/low, got {self.confidence!r}")
        if self.action.endswith("_block") and not 0.0 <= self.e_max <= 1.0:
            raise ValueError(f"e_max for a block action must lie in [0, 1], got {self.e_max}")


@dataclass(frozen=True)
class Drug:
    """A modulator and everything known about how it acts."""

    key: str
    display_name: str
    smiles: str
    effects: tuple[Effect, ...]
    drug_class: str = ""
    aliases: tuple[str, ...] = ()
    canonical_smiles: str | None = None
    inchikey: str | None = None
    notes: str = ""
    dockable: bool = True

    def effects_on(self, target: str) -> tuple[Effect, ...]:
        """Return every effect this drug has on *target*."""
        return tuple(e for e in self.effects if e.target == target)

    @property
    def targets(self) -> tuple[str, ...]:
        """Distinct targets this drug acts on, in registry order."""
        seen: dict[str, None] = {}
        for e in self.effects:
            seen.setdefault(e.target, None)
        return tuple(seen)

    def lowest_confidence(self, targets: Sequence[str] | None = None) -> str:
        """Weakest confidence grade among the relevant effects.

        Parameters
        ----------
        targets
            Restrict to effects on these targets.  ``None`` considers all.
        """
        relevant = [e for e in self.effects if targets is None or e.target in set(targets)]
        if not relevant:
            return "high"
        return min(relevant, key=lambda e: _CONFIDENCE_ORDER[e.confidence]).confidence

    def caveats(self, targets: Sequence[str] | None = None) -> tuple[str, ...]:
        """Human-readable caveats for the effects actually in use."""
        out: list[str] = []
        if self.notes:
            out.append(self.notes)
        for e in self.effects:
            if targets is not None and e.target not in set(targets):
                continue
            if e.confidence != "high":
                out.append(f"[{e.confidence}] {e.target}/{e.action}: {e.reference}")
        return tuple(out)


@dataclass(frozen=True)
class StructureRecord:
    """One experimental structure of a target."""

    pdb: str
    state: str
    ligand: str | None
    resolution_a: float | None
    method: str
    reference: str
    doi: str | None = None
    verified: bool = False
    redocking_reference: bool = False
    note: str = ""


@dataclass(frozen=True)
class Target:
    """A molecular target: its sequence identity, structures and binding sites."""

    key: str
    display_name: str
    gene: str
    uniprot: str | None
    organism: str
    channel_family: str
    structures: tuple[StructureRecord, ...] = ()
    sites: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    fallback: Mapping[str, Any] | None = None
    is_composite: bool = False
    note: str = ""

    @property
    def dockable(self) -> bool:
        """Whether docking against this target makes sense at all."""
        return not self.is_composite

    def best_structure(self, *, ligand_bound: bool | None = None) -> StructureRecord | None:
        """Return the highest-resolution verified structure, optionally holo/apo.

        Returns ``None`` when the registry has no structure, which is the signal
        to take the ``fallback`` route (ColabFold or a homology model).
        """
        candidates = [s for s in self.structures if s.verified]
        if ligand_bound is True:
            candidates = [s for s in candidates if s.ligand is not None]
        elif ligand_bound is False:
            candidates = [s for s in candidates if s.ligand is None]
        if not candidates:
            return None
        return min(candidates, key=lambda s: s.resolution_a or float("inf"))

    def redocking_controls(self) -> tuple[StructureRecord, ...]:
        """Structures suitable for redocking validation (ligand pose known)."""
        return tuple(s for s in self.structures if s.redocking_reference)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _read_json(name: str) -> dict[str, Any]:
    with resources.files("mol2eeg.data").joinpath(name).open("r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def load_drugs() -> Mapping[str, Drug]:
    """Load and validate the bundled drug registry (cached)."""
    raw = _read_json("drugs.json")
    out: dict[str, Drug] = {}
    for key, spec in raw["drugs"].items():
        effects = tuple(
            Effect(
                target=e["target"],
                action=e["action"],
                potency_m=float(e["potency_M"]),
                hill=float(e.get("hill", 1.0)),
                e_max=float(e["e_max"]),
                confidence=e.get("confidence", "low"),
                reference=e.get("reference", ""),
                doi=e.get("doi"),
            )
            for e in spec["effects"]
        )
        out[key] = Drug(
            key=key,
            display_name=spec.get("display_name", key),
            smiles=spec.get("smiles", ""),
            canonical_smiles=spec.get("canonical_smiles"),
            inchikey=spec.get("inchikey"),
            drug_class=spec.get("class", ""),
            aliases=tuple(spec.get("aliases", ())),
            notes=spec.get("notes", ""),
            dockable=bool(spec.get("dockable", True)),
            effects=effects,
        )
    return out


@lru_cache(maxsize=1)
def load_targets() -> Mapping[str, Target]:
    """Load and validate the bundled target registry (cached)."""
    raw = _read_json("targets.json")
    out: dict[str, Target] = {}
    for key, spec in raw["targets"].items():
        structures = tuple(
            StructureRecord(
                pdb=s["pdb"],
                state=s.get("state", ""),
                ligand=s.get("ligand"),
                resolution_a=s.get("resolution_a"),
                method=s.get("method", ""),
                reference=s.get("reference", ""),
                doi=s.get("doi"),
                verified=bool(s.get("verified", False)),
                redocking_reference=bool(s.get("redocking_reference", False)),
                note=s.get("note", ""),
            )
            for s in spec.get("structures", ())
        )
        out[key] = Target(
            key=key,
            display_name=spec.get("display_name", key),
            gene=spec.get("gene", ""),
            uniprot=spec.get("uniprot"),
            organism=spec.get("organism", ""),
            channel_family=spec.get("channel_family", ""),
            structures=structures,
            sites=spec.get("sites", {}),
            fallback=spec.get("fallback"),
            is_composite=bool(spec.get("is_composite", False)),
            note=spec.get("note", ""),
        )
    return out


def _resolve(name: str, table: Mapping[str, Any]) -> str:
    """Resolve *name* against registry keys, display names and aliases."""
    if name in table:
        return name
    folded = name.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    for key, entry in table.items():
        candidates = [key, getattr(entry, "display_name", "")]
        candidates.extend(getattr(entry, "aliases", ()) or ())
        for cand in candidates:
            if not cand:
                continue
            if cand.strip().lower().replace(" ", "").replace("-", "").replace("_", "") == folded:
                return key
    raise KeyError(f"{name!r} not found; available: {sorted(table)}")


def get_drug(name: str) -> Drug:
    """Look up a drug by key, display name or alias (case/punctuation tolerant)."""
    drugs = load_drugs()
    return drugs[_resolve(name, drugs)]


def get_target(name: str) -> Target:
    """Look up a target by key or display name."""
    targets = load_targets()
    return targets[_resolve(name, targets)]


def available_drugs() -> tuple[str, ...]:
    """Sorted keys of every registered drug."""
    return tuple(sorted(load_drugs()))


def available_targets() -> tuple[str, ...]:
    """Sorted keys of every registered target."""
    return tuple(sorted(load_targets()))


def iter_effects() -> Iterator[tuple[str, Effect]]:
    """Yield ``(drug_key, effect)`` for the whole registry."""
    for key, drug in load_drugs().items():
        for effect in drug.effects:
            yield key, effect
