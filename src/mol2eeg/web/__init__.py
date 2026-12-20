"""Browser demo assets and the exporter that assembles them.

``index.html`` and ``mol2eeg-core.js`` are shipped inside the package so that an
installed copy can regenerate the demo with ``mol2eeg export-web``.
"""

from __future__ import annotations

from . import export
from .export import drug_payload, export_bundle, export_standalone

__all__ = ["drug_payload", "export", "export_bundle", "export_standalone"]
