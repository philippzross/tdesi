"""Core public Python API for the tdesi (TCR Design) toolkit.

Public symbols are loaded lazily via PEP 562 ``__getattr__`` so that
``import tdesi`` and CLI discovery stay fast and lightweight.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .version import __version__

_PUBLIC_EXPORTS: dict[str, str] = {
    "AssembledTCR": "assembly",
    "assemble_alpha": "assembly",
    "assemble_beta": "assembly",
    "assemble_tcr": "assembly",
    "DesignCandidate": "export",
    "build_design_rows": "export",
    "read_candidates_csv": "export",
    "write_design_csv": "export",
    "CANONICAL_AMINO_ACIDS": "reference",
    "DESIGN_COLUMNS": "reference",
    "TCRReference": "reference",
    "TargetEpitope": "reference",
    "default_reference_dir": "reference",
    "load_reference": "reference",
    "reference_with_targets": "reference",
    "ValidationIssue": "validation",
    "ValidationReport": "validation",
    "validate_design_csv": "validation",
    "validate_design_rows": "validation",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve curated public symbols from their owning submodules."""
    module_name = _PUBLIC_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AssembledTCR",
    "CANONICAL_AMINO_ACIDS",
    "DESIGN_COLUMNS",
    "DesignCandidate",
    "TCRReference",
    "TargetEpitope",
    "ValidationIssue",
    "ValidationReport",
    "__version__",
    "assemble_alpha",
    "assemble_beta",
    "assemble_tcr",
    "build_design_rows",
    "default_reference_dir",
    "load_reference",
    "read_candidates_csv",
    "reference_with_targets",
    "validate_design_csv",
    "validate_design_rows",
    "write_design_csv",
]
