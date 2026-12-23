"""Tests for bundled TCRAFT reference data loading and integrity."""

from __future__ import annotations

import csv
import re
import tomllib
from pathlib import Path

from tdesi.reference import CANONICAL_AMINO_ACIDS, default_reference_dir, load_reference


def test_tcraft_gene_counts_and_anchors() -> None:
    ref = load_reference()

    assert len(ref.trav) == 45
    assert len(ref.traj) == 60
    assert len(ref.trbv) == 47
    assert len(ref.trbj) == 12

    # Every V gene ends with conserved C
    assert all(seq.endswith("C") for seq in ref.trav.values())
    assert all(seq.endswith("C") for seq in ref.trbv.values())

    # All TRBJ start with F; TRAJ33/38/55 start with W and all other TRAJ start with F
    assert all(seq.startswith("F") for seq in ref.trbj.values())
    assert set(ref.w_anchor_traj_genes) == {"TRAJ33", "TRAJ38", "TRAJ55"}
    for gene, seq in ref.traj.items():
        expected = "W" if gene in {"TRAJ33", "TRAJ38", "TRAJ55"} else "F"
        assert seq.startswith(expected), f"{gene} unexpectedly starts with {seq[0]!r}"

    # All sequences use canonical 20 amino acids only
    for table in (ref.trav, ref.traj, ref.trbv, ref.trbj):
        for seq in table.values():
            assert set(seq) <= CANONICAL_AMINO_ACIDS

    assert len(ref.trac) == 140
    assert len(ref.trbc) == 179
    assert set(ref.trac) <= CANONICAL_AMINO_ACIDS
    assert set(ref.trbc) <= CANONICAL_AMINO_ACIDS


def test_general_defaults_and_no_hardcoded_targets() -> None:
    ref = load_reference()

    assert ref.cdr3_min_length == 10
    assert ref.cdr3_max_length == 18
    assert ref.default_num_designs == 5
    assert ref.max_designs_per_target is None
    assert ref.targets == ()
    assert len(ref.hla_a0201_heavy_seq) == 275
    assert len(ref.human_b2m_seq) == 99
    assert [d["decoy_id"] for d in ref.default_unrelated_decoys] == ["3REW", "7ZUC"]


def test_reference_peptides_table_empirical_only() -> None:
    path = Path(default_reference_dir()) / "reference_peptides.csv"
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["allele", "peptide", "PDB entry", "citation", "notes"]
        rows = list(reader)

    assert len(rows) == 6
    peptides = [row["peptide"] for row in rows]
    assert len(peptides) == len(set(peptides)), "Duplicate peptides in reference_peptides.csv"
    for required in ("LLLGIGILV", "CLGGLLTMV", "FLWGPRALV", "GLMWLSYFV", "RLSSPLHFV", "AMDLGIHKV"):
        assert required in peptides

    for row in rows:
        assert row["allele"] == "HLA-A*02:01"
        assert len(row["peptide"]) == 9 and set(row["peptide"]) <= CANONICAL_AMINO_ACIDS
        assert row["citation"].strip()
        assert row["notes"].strip()
        pdb_id = row["PDB entry"].strip()
        assert re.fullmatch(r"[0-9A-Z]{4}", pdb_id), f"Expected empirical PDB ID, got {pdb_id!r}"


def test_pyproject_uv_and_pixi_metadata() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "tdesi"
    assert data["project"]["scripts"]["tdesi"] == "tdesi.cli:main"
    assert "dev" in data["dependency-groups"]
    pixi = data["tool"]["pixi"]
    assert "conda-forge" in pixi["workspace"]["channels"]
    assert pixi["pypi-dependencies"]["tdesi"] == {"path": ".", "editable": True}
    assert {"default", "modal", "structure", "dev", "all"} <= set(pixi["environments"])
