"""Ergonomic `tdesi modal` launcher for packaged Modal GPU workflows."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

MODAL_APPS: dict[str, tuple[str, str]] = {
    "smoke": (
        "tdesi.modal_apps.smoke_test",
        "L4 GPU + persistent volumes + TCRAFT assembly verification",
    ),
    "pmhc-boltz2": (
        "tdesi.modal_apps.ensemble_boltz2",
        "L40S Stage 0 multi-seed Boltz-2 (X-ray/MD) pMHC conformer generation",
    ),
    "pmhc-protenix": (
        "tdesi.modal_apps.ensemble_protenix",
        "L40S Stage 0 multi-seed Protenix pMHC conformer generation",
    ),
    "pmhc-esmfold2": (
        "tdesi.modal_apps.ensemble_esmfold2",
        "L4 Stage 0 multi-seed ESMFold2.1 pMHC conformer generation",
    ),
    "relax-pmhc": (
        "tdesi.modal_apps.relax_openmm",
        "L4/L40S Stage 0 OpenMM implicit minimization or explicit GCMC+MD pMHC relaxation",
    ),
    "relax-scaffolds": (
        "tdesi.modal_apps.tcr_scaffold_relax",
        "L4 Stage 1b OpenMM 5-chain WT-threaded TCR-pMHC scaffold relaxation",
    ),
    "design": (
        "tdesi.modal_apps.tcr_design_gen",
        "L4 Stage 2 contrastive CDR3 alpha+beta inverse folding (LigandMPNN/SolubleMPNN + OLGA)",
    ),
    "cofold": (
        "tdesi.modal_apps.tcr_cofold_screen",
        "L40S Stage 3 TCR-pMHC co-folding screen (Boltz-2 / Protenix)",
    ),
}


def resolve_modal_app_path(app_key: str) -> Path:
    """Resolve the installed `.py` file path for a packaged `tdesi.modal_apps` module."""
    if app_key not in MODAL_APPS:
        valid = ", ".join(sorted(MODAL_APPS))
        raise ValueError(f"Unknown Modal workflow {app_key!r}. Available: {valid}")
    module_name, _ = MODAL_APPS[app_key]
    spec = importlib.util.find_spec(module_name)
    if spec is None or not spec.origin:
        raise FileNotFoundError(f"Could not locate Modal module {module_name!r}.")
    return Path(spec.origin).resolve()


def build_modal_run_command(
    app_key: str,
    forward_args: Sequence[str] = (),
    *,
    modal_exe: str | None = None,
) -> list[str]:
    """Build the `modal run <path> ...` command line for a packaged Modal workflow."""
    app_path = resolve_modal_app_path(app_key)
    exe = modal_exe or shutil.which("modal")
    if exe:
        base = [exe, "run", str(app_path)]
    elif importlib.util.find_spec("modal") is not None:
        base = [sys.executable, "-m", "modal", "run", str(app_path)]
    else:
        raise RuntimeError(
            "Modal is not installed in this Python environment.\n"
            "Install with uv:   uv tool install 'tdesi[modal] @ git+https://github.com/philippzross/tdesi.git'\n"
            "  or in checkout:  uv sync --extra modal\n"
            "Install with pixi: pixi run -e modal tdesi modal ...\n"
            "Then authenticate once via `modal setup`."
        )
    return [*base, *forward_args]


def _print_help() -> None:
    print("usage: tdesi modal [--print-cmd] <workflow> [modal_args...]")
    print("\nDispatch packaged Modal GPU workflows without cloning the repository.\n")
    print("Workflows:")
    print(f"  {'list':18s} List all available Modal workflows and resolved module paths")
    for key, (_, desc) in MODAL_APPS.items():
        print(f"  {key:18s} {desc}")
    print("\nExample:")
    print("  tdesi modal smoke")
    print(
        "  tdesi modal design --manifest my_manifest.json "
        "--scaffolds-csv atlas.csv --local-out-dir gen"
    )


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in ("-h", "--help"):
        _print_help()
        return 0

    print_only = False
    while raw_args and raw_args[0] == "--print-cmd":
        print_only = True
        raw_args.pop(0)

    if not raw_args or raw_args[0] in ("-h", "--help"):
        _print_help()
        return 0

    app_key = raw_args[0]
    forward_args = raw_args[1:]

    if app_key == "list":
        for key, (mod_name, desc) in MODAL_APPS.items():
            path = resolve_modal_app_path(key)
            print(f"{key:16s}  {mod_name:36s}  {desc}")
            print(f"                  path: {path}")
        return 0

    if app_key not in MODAL_APPS:
        print(
            f"Error: unknown Modal workflow {app_key!r}. Run `tdesi modal --help` to see options.",
            file=sys.stderr,
        )
        return 2

    if print_only:
        app_path = resolve_modal_app_path(app_key)
        exe = shutil.which("modal") or "modal"
        print(" ".join([exe, "run", str(app_path), *forward_args]))
        return 0

    try:
        cmd = build_modal_run_command(app_key, forward_args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
