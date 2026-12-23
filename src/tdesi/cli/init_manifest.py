#!/usr/bin/env python3
"""Initialize a turnkey custom-target TCR design manifest JSON from local pMHC structures.

Parses HLA heavy (chain A), optional B2M (chain B), and peptide (chain C) sequences
directly from user-supplied ``.cif``/``.pdb`` files, validates peptide consistency across
positive and negative conformers, assigns portfolio weights and conformer IDs, attaches
standard unrelated HLA-A*02:01 decoys (3REW, 7ZUC), and validates the generated manifest
with ``load_design_manifest``.

Example:
    tdesi init \\
      --target-id NYESO \\
      --target-cifs path/to/state1.cif path/to/state2.cif \\
      --negative-cifs path/to/wt1.cif \\
      --num-designs 5 \\
      --out nyeso_manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tdesi.pipelines.dock_atlas import read_structure
from tdesi.pipelines.schemas import (
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    load_design_manifest,
)

DEFAULT_HUMAN_B2M_SEQ = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)
STANDARD_UNRELATED_DECOYS: list[dict[str, str]] = [
    {
        "decoy_id": "3REW",
        "peptide": "CLGGLLTMV",
        "pdb_id": "3REW",
        "notes": "EBV LMP2A HLA-A*02:01 self/template decoy.",
    },
    {
        "decoy_id": "7ZUC",
        "peptide": "LLLGIGILV",
        "pdb_id": "7ZUC",
        "notes": "Tumor-associated HLA-A*02:01 9-mer decoy.",
    },
]
_TEAM_SLUG_RE = re.compile(r"^[a-z0-9-]+$")


def _slugify_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    return slug or "tcr-design"


def _normalize_weights(n: int, raw_weights: Sequence[float] | None) -> list[float]:
    if n < 1:
        raise ValueError("At least one positive --target-cifs file is required.")
    if raw_weights is None:
        base = [1.0 / n] * n
    else:
        if len(raw_weights) != n:
            raise ValueError(
                f"Expected {n} --weights matching {n} --target-cifs, got {len(raw_weights)}."
            )
        if any(w < 0.0 for w in raw_weights):
            raise ValueError(f"All --weights must be non-negative, got {list(raw_weights)}.")
        total = sum(raw_weights)
        if total <= 0.0:
            raise ValueError(f"--weights must sum to a positive number, got {total}.")
        base = [float(w) / total for w in raw_weights]

    rounded = [round(w, 6) for w in base]
    remainder = round(1.0 - sum(rounded), 6)
    if remainder != 0.0:
        max_idx = max(range(n), key=lambda i: rounded[i])
        rounded[max_idx] = round(rounded[max_idx] + remainder, 6)
    return rounded


def _parse_pmhc_sequences(
    path: Path,
    *,
    hla_chain: str,
    b2m_chain: str,
    peptide_chain: str,
) -> tuple[str, str | None, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Structure file not found: {resolved}")
    st = read_structure(resolved)
    hla_seq = st.chain_sequence(hla_chain).strip().upper()
    if not hla_seq:
        raise ValueError(
            f"Missing or empty HLA heavy chain {hla_chain!r} in {resolved} "
            f"(found chains: {sorted(st.chains)})."
        )
    b2m_seq = st.chain_sequence(b2m_chain).strip().upper() or None
    pep_seq = st.chain_sequence(peptide_chain).strip().upper()
    if not pep_seq:
        raise ValueError(
            f"Missing or empty peptide chain {peptide_chain!r} in {resolved} "
            f"(found chains: {sorted(st.chains)})."
        )
    return hla_seq, b2m_seq, pep_seq


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a validated custom-target TCR design manifest JSON "
            "from local pMHC CIF/PDB files."
        )
    )
    parser.add_argument(
        "--target-id",
        required=True,
        help="Short identifier for the target epitope (e.g. NYESO).",
    )
    parser.add_argument(
        "--target-cifs",
        nargs="+",
        required=True,
        help="One or more positive design pMHC .cif/.pdb conformer files.",
    )
    parser.add_argument(
        "--negative-cifs",
        nargs="*",
        default=[],
        help="Zero or more WT/negative control pMHC .cif/.pdb conformer files.",
    )
    parser.add_argument(
        "--eval-cifs",
        nargs="*",
        default=[],
        help="Optional extra positive evaluation pMHC .cif/.pdb conformer files.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional portfolio weights for --target-cifs (normalized to sum to 1.0).",
    )
    parser.add_argument(
        "--hla-allele",
        default="HLA-A*02:01",
        help="HLA allele label (default: HLA-A*02:01).",
    )
    parser.add_argument(
        "--hla-chain",
        default=CHAIN_HLA_HEAVY,
        help=f"Chain ID for HLA heavy chain (default: {CHAIN_HLA_HEAVY}).",
    )
    parser.add_argument(
        "--b2m-chain",
        default=CHAIN_B2M,
        help=f"Chain ID for optional B2M chain (default: {CHAIN_B2M}).",
    )
    parser.add_argument(
        "--peptide-chain",
        default=CHAIN_PEPTIDE,
        help=f"Chain ID for peptide chain (default: {CHAIN_PEPTIDE}).",
    )
    parser.add_argument(
        "--project-id",
        "--team-slug",
        dest="team_slug",
        default=None,
        help="Output ID prefix matching ^[a-z0-9-]+$ (default: derived from --target-id).",
    )
    parser.add_argument(
        "--team-display-name",
        default=None,
        help="Human-readable project/display name (default: derived from --project-id).",
    )
    parser.add_argument(
        "--epitope-number",
        type=int,
        default=1,
        help="1-based epitope index in the manifest (default: 1).",
    )
    parser.add_argument(
        "--generation-multiplier",
        type=float,
        default=1.0,
        help="Target generation multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--num-designs",
        "--target-count",
        dest="target_count",
        type=int,
        default=5,
        help="Number of ranked TCR designs to output per target (default: 5).",
    )
    parser.add_argument(
        "--guaranteed-count",
        type=int,
        default=None,
        help="Top-N priority tier count for basin balancing (default: matches --num-designs).",
    )
    parser.add_argument(
        "--local-cache-dir",
        default=None,
        help="Local cache directory recorded in the manifest.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output manifest JSON path (default: configs/<target_id>_manifest.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    target_id = args.target_id.strip()
    if not target_id:
        parser.error("--target-id must be non-empty.")

    if args.target_count < 1:
        parser.error("--num-designs / --target-count must be >= 1.")
    guaranteed_count = (
        int(args.target_count)
        if args.guaranteed_count is None
        else min(int(args.guaranteed_count), int(args.target_count))
    )
    if guaranteed_count < 1:
        parser.error("--guaranteed-count must be >= 1.")

    team_slug = args.team_slug.strip() if args.team_slug is not None else _slugify_id(target_id)
    if not _TEAM_SLUG_RE.match(team_slug):
        parser.error(f"--project-id / --team-slug {team_slug!r} must match ^[a-z0-9-]+$.")

    team_display_name = (
        args.team_display_name.strip()
        if args.team_display_name and args.team_display_name.strip()
        else team_slug.replace("-", " ").title()
    )
    out_path = args.out or Path(f"configs/{target_id.lower()}_manifest.json")
    local_cache_dir = args.local_cache_dir or f"experiments/tcr_design/{target_id.lower()}"

    target_paths = [Path(p).resolve() for p in args.target_cifs]
    eval_paths = [Path(p).resolve() for p in args.eval_cifs]
    negative_paths = [Path(p).resolve() for p in args.negative_cifs]

    weights = _normalize_weights(len(target_paths), args.weights)

    hla_seq_ref: str | None = None
    b2m_seq_ref: str | None = None
    target_peptide: str | None = None
    conformers: list[dict[str, Any]] = []
    portfolio_weights: dict[str, float] = {}

    for idx, (path, weight) in enumerate(zip(target_paths, weights, strict=True)):
        hla_seq, b2m_seq, pep_seq = _parse_pmhc_sequences(
            path,
            hla_chain=args.hla_chain,
            b2m_chain=args.b2m_chain,
            peptide_chain=args.peptide_chain,
        )
        if hla_seq_ref is None:
            hla_seq_ref = hla_seq
        if b2m_seq_ref is None and b2m_seq is not None:
            b2m_seq_ref = b2m_seq
        if target_peptide is None:
            target_peptide = pep_seq
        elif pep_seq != target_peptide:
            raise ValueError(
                f"Inconsistent target peptide in {path}: got {pep_seq!r}, "
                f"expected {target_peptide!r} (from {target_paths[0]})."
            )
        conf_id = f"{target_id}_P{idx}"
        portfolio_weights[conf_id] = weight
        conformers.append(
            {
                "conformer_id": conf_id,
                "peptide": pep_seq,
                "role": "positive_design",
                "is_wt": False,
                "source_tool": "user_supplied",
                "modal_path": "",
                "local_path": str(path),
                "notes": f"User-supplied positive design conformer {path.name}.",
            }
        )

    assert hla_seq_ref is not None and target_peptide is not None

    for idx, path in enumerate(eval_paths):
        _hla_seq, b2m_seq, pep_seq = _parse_pmhc_sequences(
            path,
            hla_chain=args.hla_chain,
            b2m_chain=args.b2m_chain,
            peptide_chain=args.peptide_chain,
        )
        if b2m_seq_ref is None and b2m_seq is not None:
            b2m_seq_ref = b2m_seq
        if pep_seq != target_peptide:
            raise ValueError(
                f"Inconsistent eval peptide in {path}: got {pep_seq!r}, "
                f"expected target peptide {target_peptide!r}."
            )
        conformers.append(
            {
                "conformer_id": f"{target_id}_E{idx}",
                "peptide": pep_seq,
                "role": "positive_eval",
                "is_wt": False,
                "source_tool": "user_supplied",
                "modal_path": "",
                "local_path": str(path),
                "notes": f"User-supplied positive evaluation conformer {path.name}.",
            }
        )

    wt_peptide = ""
    wt_id = ""
    for idx, path in enumerate(negative_paths):
        _hla_seq, b2m_seq, pep_seq = _parse_pmhc_sequences(
            path,
            hla_chain=args.hla_chain,
            b2m_chain=args.b2m_chain,
            peptide_chain=args.peptide_chain,
        )
        if b2m_seq_ref is None and b2m_seq is not None:
            b2m_seq_ref = b2m_seq
        if pep_seq == target_peptide:
            raise ValueError(
                f"Negative control {path} has the same peptide sequence {pep_seq!r} "
                f"as the target peptide."
            )
        if not wt_peptide:
            wt_peptide = pep_seq
            wt_id = f"{target_id}_WT"
        elif pep_seq != wt_peptide:
            raise ValueError(
                f"Inconsistent negative control peptide in {path}: got {pep_seq!r}, "
                f"expected {wt_peptide!r} (from {negative_paths[0]})."
            )
        conformers.append(
            {
                "conformer_id": f"{target_id}_NEG{idx}",
                "peptide": pep_seq,
                "role": "negative_eval",
                "is_wt": True,
                "source_tool": "user_supplied",
                "modal_path": "",
                "local_path": str(path),
                "notes": f"User-supplied negative control conformer {path.name}.",
            }
        )

    manifest_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "team_slug": team_slug,
        "team_display_name": team_display_name,
        "modal_runs_volume": "tdesi-runs",
        "modal_weights_volume": "tdesi-weights",
        "local_cache_dir": local_cache_dir,
        "chain_convention": {
            "hla_heavy": args.hla_chain,
            "b2m": args.b2m_chain,
            "peptide": args.peptide_chain,
            "tcr_alpha": "D",
            "tcr_beta": "E",
        },
        "hla_a0201_heavy_seq": hla_seq_ref,
        "human_b2m_seq": b2m_seq_ref or DEFAULT_HUMAN_B2M_SEQ,
        "targets": {
            target_id: {
                "target_id": target_id,
                "epitope_number": int(args.epitope_number),
                "peptide": target_peptide,
                "wt_id": wt_id,
                "wt_peptide": wt_peptide,
                "hla_allele": str(args.hla_allele),
                "portfolio_weights": portfolio_weights,
                "generation_multiplier": float(args.generation_multiplier),
                "conformers": conformers,
            }
        },
        "unrelated_decoys": STANDARD_UNRELATED_DECOYS,
        "geometry_gates": {
            "crossing_angle_min_deg": 25.0,
            "crossing_angle_max_deg": 85.0,
            "crossing_angle_ideal_deg": 50.0,
            "incident_angle_max_deg": 25.0,
            "require_canonical_polarity": True,
            "min_pep_contact_fraction": 0.25,
            "tcr_com_x_min_A": -2.0,
            "tcr_com_z_min_A": 15.0,
        },
        "contrastive_defaults": {
            "lambda_wt": 0.7,
            "lambda_mhc": 0.4,
            "gamma_repertoire": 0.25,
            "temperature": 0.2,
            "n_samples_per_scaffold": 100,
        },
        "budget_guardrails": {
            "modal_smoke_max_candidates_per_target": 30,
            "target_submission_count_per_epitope": int(args.target_count),
            "guaranteed_tested_per_epitope": guaranteed_count,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    validated = load_design_manifest(out_path)
    tspec = validated.targets[target_id]
    summary = {
        "manifest_path": str(out_path.resolve()),
        "team_slug": validated.team_slug,
        "target_id": tspec.target_id,
        "peptide": tspec.peptide,
        "wt_peptide": tspec.wt_peptide,
        "hla_allele": tspec.hla_allele,
        "n_hla_residues": len(validated.hla_a0201_heavy_seq),
        "n_b2m_residues": len(validated.human_b2m_seq),
        "used_default_b2m": b2m_seq_ref is None,
        "n_positive_design": len(tspec.positive_design_conformers),
        "n_positive_eval": len(
            [c for c in tspec.conformers if c.role == "positive_eval"]
        ),
        "n_negative_eval": len(tspec.negative_eval_conformers),
        "portfolio_weights": tspec.portfolio_weights,
        "unrelated_decoys": [d.decoy_id for d in validated.unrelated_decoys],
        "target_count": validated.budget_guardrails.target_submission_count_per_epitope,
        "guaranteed_count": validated.budget_guardrails.guaranteed_tested_per_epitope,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
