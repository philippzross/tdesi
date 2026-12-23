"""CLI to stage pMHC conformers and build the contrastive TCR dock atlas.

Example:
    tdesi atlas \\
        --manifest nyeso_manifest.json \\
        --out-dir runs/nyeso/dock_atlas \\
        --top-k-per-conformer 15
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tdesi.pipelines.dock_atlas import (
    build_dock_atlas,
    format_scaffold_summary_table,
    local_conformer_path,
    stage_target_conformers_from_modal,
)
from tdesi.pipelines.schemas import default_manifest_path, load_design_manifest


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``tdesi atlas``."""
    parser = argparse.ArgumentParser(
        prog="tdesi atlas",
        description="Build a canonical TCR-pMHC dock atlas for contrastive TCR design.",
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
        "--targets",
        nargs="+",
        default=None,
        help="Target epitope IDs to process (default: all targets in --manifest).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/tcr_design"),
        help="Output/cache directory for staged targets, docked twins, and CSV.",
    )
    parser.add_argument(
        "--top-k-per-conformer",
        type=int,
        default=15,
        help="Number of top-scoring scaffolds retained per positive conformer (default: 15).",
    )
    parser.add_argument(
        "--max-per-v-alpha",
        type=int,
        default=3,
        help=(
            "Soft diversity cap per V_alpha family per conformer before backfill "
            "(default: 3, preventing TRAV12-2 N-terminal bias)."
        ),
    )
    parser.add_argument(
        "--offline-pdb-dir",
        type=Path,
        default=None,
        help="Optional local directory containing template .cif/.cif.gz/.pdb files.",
    )
    parser.add_argument(
        "--offline-metadata",
        type=Path,
        default=None,
        help="Optional local STCRDab summary TSV/CSV/JSON metadata table.",
    )
    parser.add_argument(
        "--max-resolution",
        type=float,
        default=3.5,
        help="Maximum X-ray/EM resolution in Angstroms (default: 3.5).",
    )
    parser.add_argument(
        "--max-templates",
        type=int,
        default=200,
        help="Maximum number of candidate template PDBs to evaluate (default: 200).",
    )
    parser.add_argument(
        "--min-v-identity",
        type=float,
        default=0.95,
        help="Minimum TCRAFT V-gene sequence identity for template acceptance (default: 0.95).",
    )
    parser.add_argument(
        "--max-germline-clashes",
        type=int,
        default=1,
        help=(
            "Maximum allowed non-CDR3 germline-peptide heavy-atom clashes (<2.5 A); "
            "set negative to disable (default: 1)."
        ),
    )
    parser.add_argument(
        "--no-thread-wildtype-germline",
        action="store_true",
        help="Disable wild-type TCRAFT germline threading before scoring and writing CIFs.",
    )
    parser.add_argument(
        "--allow-clashing-backfill",
        action="store_true",
        help="Allow templates exceeding --max-germline-clashes to backfill when below top-K.",
    )
    parser.add_argument(
        "--mhc-only-mode",
        choices=("remove_peptide", "poly_ala_p4_p8"),
        default="remove_peptide",
        help="How to construct MHC-only contrastive baseline CIFs (default: remove_peptide).",
    )
    parser.add_argument(
        "--skip-stage",
        action="store_true",
        help="Skip staging missing target pMHC conformers from Modal volume.",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Disable outbound STCRDab/RCSB HTTP requests (offline mode).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned staging/atlas work without downloading or writing outputs.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dock-atlas staging and construction CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    manifest = load_design_manifest(args.manifest)
    manifest_dir = Path(args.manifest).resolve().parent
    targets = list(args.targets) if args.targets else list(manifest.targets.keys())
    unknown = [t for t in targets if t not in manifest.targets]
    if unknown:
        parser.error(f"Unknown target IDs {unknown}; available: {sorted(manifest.targets)}")

    all_conformers_local = True
    for tid in targets:
        for conf in manifest.targets[tid].conformers:
            dest = local_conformer_path(args.out_dir, tid, conf, manifest_dir=manifest_dir)
            if conf.local_path and not dest.is_file():
                raise FileNotFoundError(
                    f"Conformer {conf.conformer_id} specifies local_path="
                    f"{conf.local_path!r}, but file does not exist at {dest}."
                )
            if not dest.is_file():
                all_conformers_local = False

    if not args.skip_stage and not all_conformers_local:
        stage_target_conformers_from_modal(
            manifest,
            targets=targets,
            cache_dir=args.out_dir,
            manifest_dir=manifest_dir,
            include_eval_conformers=True,
            dry_run=args.dry_run,
        )

    records = build_dock_atlas(
        manifest,
        targets=targets,
        out_dir=args.out_dir,
        manifest_dir=manifest_dir,
        top_k_per_conformer=args.top_k_per_conformer,
        max_per_v_alpha=args.max_per_v_alpha,
        offline_pdb_dir=args.offline_pdb_dir,
        offline_metadata=args.offline_metadata,
        max_resolution=args.max_resolution,
        max_templates=args.max_templates,
        min_v_identity=args.min_v_identity,
        max_germline_clashes=args.max_germline_clashes,
        thread_wildtype_germline=not args.no_thread_wildtype_germline,
        allow_clashing_backfill=args.allow_clashing_backfill,
        mhc_only_mode=args.mhc_only_mode,
        allow_network=not args.no_network,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(
            f"[dry-run] Targets={targets} out_dir={args.out_dir} "
            f"top_k={args.top_k_per_conformer} mhc_only_mode={args.mhc_only_mode}"
        )
        return 0

    print(format_scaffold_summary_table(records))
    csv_path = args.out_dir / "dock_atlas_scaffolds.csv"
    print(f"\nSaved {len(records)} scaffold records to {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
