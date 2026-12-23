#!/usr/bin/env python3
"""Provider-agnostic CLI for Contrastive Atlas-Guided TCR CDR3 Design.

Runs identically on Modal, RunPod, local GPU, or local CPU mock mode.

Example (local mock dry run):
    tdesi design \\
        --manifest nyeso_manifest.json \\
        --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \\
        --out-dir runs/nyeso/gen_mock \\
        --backend mock \\
        --score-all-conformers
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from tdesi.pipelines.contrastive_design import (
    ContrastiveDesignConfig,
    HermesBackend,
    InverseFoldingScorer,
    LigandMPNNBackend,
    MockInverseFoldingBackend,
    VDJNativenessPrior,
    run_contrastive_design_pipeline,
)
from tdesi.pipelines.schemas import (
    DOCK_ATLAS_COLUMNS,
    ScaffoldRecord,
    default_manifest_path,
    load_design_manifest,
    read_records_csv,
)


def _parse_targets(raw_targets: Sequence[str] | None) -> list[str] | None:
    if not raw_targets:
        return None
    parsed: list[str] = []
    for item in raw_targets:
        for part in item.split(","):
            tok = part.strip()
            if tok and tok not in parsed:
                parsed.append(tok)
    return parsed or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tdesi design",
        description="Run contrastive atlas-guided TCR CDR3 generation and fast scoring.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_manifest_path(),
        help=(
            "Path to target design manifest JSON "
            "(default: TDESI_MANIFEST_PATH or ./tdesi_manifest.json)."
        ),
    )
    parser.add_argument(
        "--scaffolds-csv",
        type=Path,
        required=True,
        help="Input dock_atlas_scaffolds.csv matching DOCK_ATLAS_COLUMNS.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for designed_candidates.csv and diagnostics.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Target IDs to design for (comma- or space-separated, e.g. NYESO).",
    )
    parser.add_argument(
        "--n-samples-per-scaffold",
        type=int,
        default=None,
        help="Unique CDR3 pairs sampled per scaffold (default: manifest contrastive_defaults).",
    )
    parser.add_argument(
        "--lambda-wt",
        type=float,
        default=None,
        help="Penalty weight for WT self-peptide twin log-probs (default: manifest).",
    )
    parser.add_argument(
        "--lambda-mhc",
        type=float,
        default=None,
        help="Penalty weight for MHC-only decoy log-probs (default: manifest).",
    )
    parser.add_argument(
        "--gamma-repertoire",
        type=float,
        default=None,
        help="Reward weight for human V(D)J repertoire nativeness prior (default: manifest).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for contrastive categorical sampling (default: manifest).",
    )
    parser.add_argument(
        "--wt-agg",
        choices=("max", "mean"),
        default="max",
        help="Aggregation across WT conformers (max = worst-case suppression).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed.",
    )
    parser.add_argument(
        "--backend",
        choices=("ligandmpnn", "mock"),
        default="ligandmpnn",
        help="Inverse-folding backend ('ligandmpnn' for GPU/weights, 'mock' for CPU dry runs).",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("/weights/ligandmpnn"),
        help="Directory holding LigandMPNN checkpoint weights.",
    )
    parser.add_argument(
        "--model-type",
        choices=("ligand_mpnn", "soluble_mpnn", "protein_mpnn"),
        default="ligand_mpnn",
        help="MPNN model architecture ('ligand_mpnn', 'soluble_mpnn', or 'protein_mpnn').",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default=None,
        help=(
            "MPNN checkpoint filename under --weights-dir "
            "(default: auto-resolved from --model-type)."
        ),
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("independent", "joint_autoregressive"),
        default="joint_autoregressive",
        help="CDR3α+β sampling strategy ('joint_autoregressive' or 'independent').",
    )
    parser.add_argument(
        "--ligandmpnn-repo-dir",
        type=Path,
        default=None,
        help="Path to cloned LigandMPNN repository (or set LIGANDMPNN_REPO_DIR).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device override for LigandMPNN (e.g. 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--hermes-weights-dir",
        type=Path,
        default=Path("/weights/hermes"),
        help="Directory holding optional StatPhysBio/hermes weights.",
    )
    parser.add_argument(
        "--disable-hermes",
        action="store_true",
        help="Force lightweight contact/electrostatic/clash proxy instead of hermes.",
    )
    parser.add_argument(
        "--disable-olga",
        action="store_true",
        help="Force canonical junctional log-likelihood prior instead of OLGA.",
    )
    parser.add_argument(
        "--score-all-conformers",
        action="store_true",
        help="Also emit all_conformer_scores.csv (eval_stage='gen_fast_score').",
    )
    parser.add_argument(
        "--use-multistate-positive",
        action="store_true",
        help="Average positive target log-probs across portfolio-weighted positive_design states.",
    )
    parser.add_argument(
        "--allow-internal-cys",
        action="store_true",
        help="Allow sampling internal cysteines in CDR3 (not recommended for developability).",
    )
    parser.add_argument(
        "--soft-liability-penalty",
        type=float,
        default=0.0,
        help="Optional composite score penalty per NG/NS/DG soft chemical liability motif.",
    )
    parser.add_argument(
        "--max-candidates-per-target",
        type=int,
        default=None,
        help="Optional cap on ranked candidates written per target.",
    )
    parser.add_argument(
        "--max-per-scaffold",
        type=int,
        default=5,
        help="Soft cap on candidates per scaffold during stratified selection (<=0 disables).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Apply manifest smoke-test budget guardrails (caps candidates/target).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    manifest = load_design_manifest(args.manifest)
    defaults = manifest.contrastive_defaults

    n_samples = (
        args.n_samples_per_scaffold
        if args.n_samples_per_scaffold is not None
        else defaults.n_samples_per_scaffold
    )
    max_per_target = args.max_candidates_per_target
    if args.smoke_test:
        smoke_cap = manifest.budget_guardrails.modal_smoke_max_candidates_per_target
        max_per_target = smoke_cap if max_per_target is None else min(max_per_target, smoke_cap)
        if args.n_samples_per_scaffold is None:
            n_samples = min(n_samples, 10)

    config = ContrastiveDesignConfig(
        lambda_wt=defaults.lambda_wt if args.lambda_wt is None else args.lambda_wt,
        lambda_mhc=defaults.lambda_mhc if args.lambda_mhc is None else args.lambda_mhc,
        gamma_repertoire=(
            defaults.gamma_repertoire if args.gamma_repertoire is None else args.gamma_repertoire
        ),
        temperature=defaults.temperature if args.temperature is None else args.temperature,
        n_samples_per_scaffold=n_samples,
        wt_agg=args.wt_agg,
        seed=args.seed,
        disallow_internal_cys=not args.allow_internal_cys,
        score_all_conformers=args.score_all_conformers,
        max_candidates_per_target=max_per_target,
        max_per_scaffold=args.max_per_scaffold if args.max_per_scaffold > 0 else None,
        use_multistate_positive=args.use_multistate_positive,
        model_type=args.model_type,
        sampling_mode=args.sampling_mode,
        soft_liability_penalty=args.soft_liability_penalty,
    )

    scaffolds = read_records_csv(
        args.scaffolds_csv, ScaffoldRecord, required_columns=DOCK_ATLAS_COLUMNS
    )
    targets = _parse_targets(args.targets)

    if_scorer: InverseFoldingScorer
    if args.backend == "mock":
        if_scorer = MockInverseFoldingBackend(seed=args.seed)
    else:
        if_scorer = LigandMPNNBackend(
            weights_dir=args.weights_dir,
            checkpoint_name=args.checkpoint_name,
            model_type=args.model_type,
            ligandmpnn_repo_dir=args.ligandmpnn_repo_dir,
            device=args.device,
            seed=args.seed,
        )

    physics_scorer = HermesBackend(
        weights_dir=args.hermes_weights_dir,
        use_hermes=not args.disable_hermes,
    )
    repertoire_prior = VDJNativenessPrior(use_olga=not args.disable_olga)

    result = run_contrastive_design_pipeline(
        manifest=manifest,
        scaffolds=scaffolds,
        out_dir=args.out_dir,
        config=config,
        targets=targets,
        if_scorer=if_scorer,
        physics_scorer=physics_scorer,
        repertoire_prior=repertoire_prior,
    )

    summary_out = {
        "design_engine": result.design_engine,
        "designed_candidates_csv": str(result.designed_candidates_csv),
        "all_conformer_scores_csv": (
            str(result.all_conformer_scores_csv) if result.all_conformer_scores_csv else None
        ),
        "summary_json": str(result.summary_json),
        "n_candidates_total": result.stats["n_candidates_total"],
        "n_candidates_per_target": result.stats["n_candidates_per_target"],
        "n_all_conformer_rows": result.stats["n_all_conformer_rows"],
        "elapsed_sec": result.stats["elapsed_sec"],
    }
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
