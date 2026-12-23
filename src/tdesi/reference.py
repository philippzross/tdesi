"""Bundled TCRAFT germline reference data loader for tdesi."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files as resource_files
from pathlib import Path
from typing import Any, Literal

CANONICAL_AMINO_ACIDS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

DESIGN_COLUMNS: tuple[str, ...] = (
    "Sample_id",
    "V_alpha",
    "V_beta",
    "CDR3_alpha",
    "CDR3_beta",
    "J_alpha",
    "J_beta",
    "Alpha Sequence",
    "Beta Sequence",
    "Epitope",
    "Rank",
)


@dataclass(frozen=True)
class TargetEpitope:
    """Single peptide-HLA design target."""

    epitope_number: int
    peptide: str
    hla_allele: str = "HLA-A*02:01"


@dataclass(frozen=True)
class TCRReference:
    """Immutable container holding TCRAFT germline segments, constants, and optional targets."""

    trav: dict[str, str]
    traj: dict[str, str]
    trbv: dict[str, str]
    trbj: dict[str, str]
    trac: str
    trbc: str
    targets: tuple[TargetEpitope, ...] = ()
    cdr3_min_length: int = 10
    cdr3_max_length: int = 18
    default_num_designs: int = 5
    max_designs_per_target: int | None = None
    prefix_pattern: str = r"^[a-z0-9-]+$"
    hla_a0201_heavy_seq: str = ""
    human_b2m_seq: str = ""
    default_unrelated_decoys: tuple[dict[str, str], ...] = ()

    @property
    def target_by_peptide(self) -> dict[str, TargetEpitope]:
        return {target.peptide: target for target in self.targets}

    @property
    def target_by_number(self) -> dict[int, TargetEpitope]:
        return {target.epitope_number: target for target in self.targets}

    @property
    def w_anchor_traj_genes(self) -> tuple[str, ...]:
        """Return TRAJ genes whose conserved J anchor residue is W instead of F."""
        return tuple(gene for gene, seq in self.traj.items() if seq.startswith("W"))

    def expected_v_anchor(self, chain: Literal["alpha", "beta"], v_gene: str) -> str:
        """Return the conserved N-terminal CDR3 residue contributed by the V gene ('C')."""
        genes = self.trav if chain == "alpha" else self.trbv
        return genes[v_gene][-1]

    def expected_j_anchor(self, chain: Literal["alpha", "beta"], j_gene: str) -> str:
        """Return the conserved C-terminal CDR3 residue contributed by the J gene ('F' or 'W')."""
        genes = self.traj if chain == "alpha" else self.trbj
        return genes[j_gene][0]


def default_reference_dir() -> Path:
    """Locate bundled TCRAFT reference data (overridable via ``TDESI_REF_DIR``)."""
    env_dir = os.environ.get("TDESI_REF_DIR")
    if env_dir:
        return Path(env_dir)
    pkg_dir = Path(str(resource_files("tdesi.data.reference")))
    if pkg_dir.is_dir():
        return pkg_dir
    return Path(__file__).resolve().parent / "data" / "reference"


def _load_gene_csv(path: Path) -> dict[str, str]:
    genes: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gene = row["gene"].strip()
            seq = row["sequence"].strip()
            if gene in genes:
                raise ValueError(f"Duplicate gene identifier {gene!r} in {path}")
            genes[gene] = seq
    return genes


@lru_cache(maxsize=4)
def _load_reference_cached(resolved_dir: Path) -> TCRReference:
    if not resolved_dir.is_dir():
        raise FileNotFoundError(
            f"TCRAFT reference directory not found: {resolved_dir}. "
            "Check your tdesi installation or set TDESI_REF_DIR."
        )

    trav = _load_gene_csv(resolved_dir / "trav.csv")
    traj = _load_gene_csv(resolved_dir / "traj.csv")
    trbv = _load_gene_csv(resolved_dir / "trbv.csv")
    trbj = _load_gene_csv(resolved_dir / "trbj.csv")

    constants = json.loads((resolved_dir / "constant_regions.json").read_text(encoding="utf-8"))
    defaults_path = resolved_dir / "defaults.json"
    meta: dict[str, Any] = (
        json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.is_file() else {}
    )
    constraints = meta.get("constraints", {})

    raw_targets = meta.get("targets", [])
    targets = tuple(
        TargetEpitope(
            epitope_number=int(item["epitope_number"]),
            peptide=str(item["peptide"]),
            hla_allele=str(item.get("hla_allele", "HLA-A*02:01")),
        )
        for item in raw_targets
    )
    raw_decoys = meta.get("default_unrelated_decoys", [])
    decoys = tuple(
        {str(k): str(v) for k, v in d.items()} for d in raw_decoys if isinstance(d, dict)
    )

    max_designs_raw = constraints.get("max_designs_per_target")
    return TCRReference(
        trav=trav,
        traj=traj,
        trbv=trbv,
        trbj=trbj,
        trac=str(constants["TRAC"]),
        trbc=str(constants["TRBC"]),
        targets=targets,
        cdr3_min_length=int(constraints.get("cdr3_min_length", 10)),
        cdr3_max_length=int(constraints.get("cdr3_max_length", 18)),
        default_num_designs=int(constraints.get("default_num_designs", 5)),
        max_designs_per_target=int(max_designs_raw) if max_designs_raw is not None else None,
        prefix_pattern=str(constraints.get("prefix_pattern", r"^[a-z0-9-]+$")),
        hla_a0201_heavy_seq=str(meta.get("hla_a0201_heavy_seq", "")),
        human_b2m_seq=str(meta.get("human_b2m_seq", "")),
        default_unrelated_decoys=decoys,
    )


def load_reference(reference_dir: Path | str | None = None) -> TCRReference:
    """Load the TCRAFT gene sets, constant regions, and default constraints."""
    resolved = Path(reference_dir).resolve() if reference_dir else default_reference_dir().resolve()
    return _load_reference_cached(resolved)


def reference_with_targets(
    ref: TCRReference,
    targets: Sequence[TargetEpitope],
    *,
    max_designs_per_target: int | None = None,
) -> TCRReference:
    """Return a copy of ``ref`` scoped to custom ``targets`` and optional sizing cap."""
    return replace(
        ref,
        targets=tuple(targets),
        max_designs_per_target=(
            ref.max_designs_per_target
            if max_designs_per_target is None
            else int(max_designs_per_target)
        ),
    )
