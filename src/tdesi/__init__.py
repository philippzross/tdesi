"""Core utilities for the tdesi (TCR Design) toolkit."""

from tdesi.assembly import AssembledTCR, assemble_alpha, assemble_beta, assemble_tcr
from tdesi.export import (
    DesignCandidate,
    build_design_rows,
    read_candidates_csv,
    write_design_csv,
)
from tdesi.reference import (
    CANONICAL_AMINO_ACIDS,
    DESIGN_COLUMNS,
    TargetEpitope,
    TCRReference,
    default_reference_dir,
    load_reference,
    reference_with_targets,
)
from tdesi.validation import (
    ValidationIssue,
    ValidationReport,
    validate_design_csv,
    validate_design_rows,
)

__version__ = "0.1.0"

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
