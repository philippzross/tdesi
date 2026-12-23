"""Unified command-line interface for the tdesi (TCR Design) toolkit."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from tdesi.version import __version__

_DELEGATED_COMMANDS: dict[str, tuple[str, str]] = {
    "init": (
        "tdesi.cli.init_manifest",
        "Initialize a validated target manifest JSON from pMHC .cif/.pdb files",
    ),
    "atlas": (
        "tdesi.cli.dock_atlas",
        "Stage 1: build canonical STCRDab/RCSB germline dock atlas & WT-threaded twins",
    ),
    "design": (
        "tdesi.cli.contrastive_design",
        "Stage 2: contrastive CDR3 alpha+beta inverse folding & OLGA scoring",
    ),
    "cofold": (
        "tdesi.cli.cofold_screen",
        "Stage 3/4: prepare, run-local, score, and multi-engine rank-export co-folding",
    ),
    "runpod": (
        "tdesi.cli.runpod",
        "Cloud GPU (RunPod): pod status, smoke test, and multi-GPU wave orchestration",
    ),
    "modal": (
        "tdesi.cli.modal_cli",
        "Cloud GPU (Modal): launch packaged pMHC folding, OpenMM, MPNN, and co-folding apps",
    ),
}


def _cmd_info(args: argparse.Namespace) -> int:
    from tdesi.reference import default_reference_dir, load_reference

    ref = load_reference(args.ref_dir)
    has_modal = importlib.util.find_spec("modal") is not None
    has_gemmi = importlib.util.find_spec("gemmi") is not None
    has_numpy = importlib.util.find_spec("numpy") is not None
    has_runpod_key = bool(os.environ.get("RUNPOD_API_KEY"))

    print(f"tdesi v{__version__} — General-Purpose TCR Design Toolkit")
    print(f"  Reference dir:             {default_reference_dir()}")
    print(f"  CDR3 length bounds:        {ref.cdr3_min_length}-{ref.cdr3_max_length} aa")
    print(
        f"  Default designs/target:    {ref.default_num_designs} (set via --num-designs)"
    )
    print("  TCRAFT Germline Gene Panel:")
    print(
        f"    TRAV: {len(ref.trav)} | TRAJ: {len(ref.traj)} | "
        f"TRBV: {len(ref.trbv)} | TRBJ: {len(ref.trbj)}"
    )
    print(f"    TRAJ with W anchor:      {', '.join(ref.w_anchor_traj_genes)}")
    print(f"    TRAC length: {len(ref.trac)} aa | TRBC length: {len(ref.trbc)} aa")
    if ref.default_unrelated_decoys:
        decoy_str = ", ".join(
            f"{d['decoy_id']} ({d['peptide']})" for d in ref.default_unrelated_decoys
        )
        print(f"  Default HLA-A*02:01 decoys: {decoy_str}")
    print("  Optional Extras & Cloud Readiness:")
    print(f"    modal installed:         {'yes' if has_modal else 'no (install tdesi[modal])'}")
    print(f"    RUNPOD_API_KEY set:      {'yes' if has_runpod_key else 'no'}")
    print(
        f"    local gemmi / numpy:     {'yes' if has_gemmi else 'no'} / "
        f"{'yes' if has_numpy else 'no'}"
    )
    return 0


def _resolve_cli_reference(args: argparse.Namespace):
    from tdesi.reference import load_reference

    ref = load_reference(args.ref_dir)
    manifest_path: Path | None = getattr(args, "manifest", None)
    if manifest_path is not None:
        from tdesi.pipelines.cofold_screen import reference_for_manifest
        from tdesi.pipelines.schemas import load_design_manifest

        manifest = load_design_manifest(manifest_path)
        return reference_for_manifest(manifest, ref)
    return ref


def _cmd_assemble(args: argparse.Namespace) -> int:
    from tdesi.export import build_design_rows, read_candidates_csv, write_design_csv
    from tdesi.validation import validate_design_csv

    ref = _resolve_cli_reference(args)
    prefix = args.prefix
    candidates = read_candidates_csv(args.input_csv)
    rows = build_design_rows(
        candidates,
        prefix=prefix,
        ref=ref,
        auto_rank=args.auto_rank,
    )
    out_path = write_design_csv(rows, args.output)
    print(f"Wrote {len(rows)} assembled designs to {out_path}")

    if not args.no_validate:
        report = validate_design_csv(out_path, ref=ref, expected_prefix=prefix)
        print(report.format_text())
        return 0 if report.is_valid else 1
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from tdesi.validation import validate_design_csv

    ref = _resolve_cli_reference(args)
    report = validate_design_csv(
        args.design_csv,
        ref=ref,
        expected_prefix=args.prefix,
        require_single_prefix=not args.allow_multiple_prefixes,
        check_developability=not args.no_developability,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())

    if not report.is_valid:
        return 1
    if args.strict_warnings and report.warnings:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    epilog_lines = ["Pipeline & Cloud Subcommands:"]
    for name, (_, help_text) in _DELEGATED_COMMANDS.items():
        epilog_lines.append(f"  {name:12s} {help_text}")
    epilog_lines.append("\nRun `tdesi <subcommand> --help` for detailed options.")

    parser = argparse.ArgumentParser(
        prog="tdesi",
        description="tdesi — General-purpose computational TCR design toolkit.",
        epilog="\n".join(epilog_lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="Optional path to custom TCRAFT reference directory (defaults to bundled data).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser(
        "info", help="Display TCRAFT germline panel counts, defaults, and cloud readiness."
    )
    p_info.set_defaults(func=_cmd_info)

    p_asm = sub.add_parser(
        "assemble",
        help="Assemble a candidate design CSV into full-length TCRAFT alpha/beta chains.",
    )
    p_asm.add_argument("input_csv", type=Path, help="Candidate CSV with V/J/CDR3/Epitope columns.")
    p_asm.add_argument(
        "-o", "--output", type=Path, required=True, help="Output assembled design CSV path."
    )
    p_asm.add_argument(
        "--prefix",
        "--run-id",
        "--team",
        dest="prefix",
        default="tdesi",
        help="Sample_id prefix (lowercase letters, digits, hyphens; default: tdesi).",
    )
    p_asm.add_argument(
        "--auto-rank",
        action="store_true",
        help="Assign consecutive ranks 1..N per epitope in input row order.",
    )
    p_asm.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional design manifest JSON to scope target epitopes and sizing caps.",
    )
    p_asm.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip post-assembly validation.",
    )
    p_asm.set_defaults(func=_cmd_assemble)

    p_val = sub.add_parser(
        "validate",
        help="Validate a TCR design CSV against TCRAFT rules and optional manifest constraints.",
    )
    p_val.add_argument("design_csv", type=Path, help="Design CSV file to validate.")
    p_val.add_argument(
        "--prefix",
        "--run-id",
        "--team",
        dest="prefix",
        default=None,
        help="Assert that every Sample_id uses this prefix.",
    )
    p_val.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional design manifest JSON to scope target epitopes and sizing caps.",
    )
    p_val.add_argument(
        "--allow-multiple-prefixes",
        "--allow-multiple-teams",
        dest="allow_multiple_prefixes",
        action="store_true",
        help="Allow rows from multiple Sample_id prefixes in a single CSV.",
    )
    p_val.add_argument(
        "--no-developability",
        action="store_true",
        help="Disable non-fatal expression/developability warnings.",
    )
    p_val.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit non-zero if any warnings are emitted.",
    )
    p_val.add_argument("--json", action="store_true", help="Emit validation report as JSON.")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Delegate pipeline and cloud subcommands directly so they own their full argparse flags.
    cmd_idx = 0
    ref_dir_override: str | None = None
    while cmd_idx < len(args_list):
        tok = args_list[cmd_idx]
        if tok == "--ref-dir" and cmd_idx + 1 < len(args_list):
            ref_dir_override = args_list[cmd_idx + 1]
            cmd_idx += 2
            continue
        if tok.startswith("--ref-dir="):
            ref_dir_override = tok.split("=", 1)[1]
            cmd_idx += 1
            continue
        break

    if cmd_idx < len(args_list) and args_list[cmd_idx] in _DELEGATED_COMMANDS:
        subcmd = args_list[cmd_idx]
        sub_argv = args_list[cmd_idx + 1 :]
        if ref_dir_override is not None:
            os.environ["TDESI_REF_DIR"] = ref_dir_override
        mod_name, _ = _DELEGATED_COMMANDS[subcmd]
        module = importlib.import_module(mod_name)
        return int(module.main(sub_argv))

    parser = build_parser()
    args = parser.parse_args(args_list)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
