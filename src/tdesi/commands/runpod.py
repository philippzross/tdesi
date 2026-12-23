#!/usr/bin/env python3
"""Stdlib-only RunPod GraphQL + SSH controller for tdesi cloud workflows.

Thin CLI wrapper around `tdesi.cloud` providing Modal-like lifecycle automation
(`smoke`) and detached multi-pod / multi-GPU wave orchestration (`deploy-wave`,
`poll-wave`, `pull-wave`).
"""

from __future__ import annotations

import argparse
import json

from tdesi.cloud import (  # noqa: F401
    DEFAULT_GPU_FALLBACKS,
    DEFAULT_IMAGE,
    DEFAULT_SSH_KEY,
    GPU_CANDIDATES,
    GRAPHQL_URL,
    REMOTE_BASE_DIR,
    REMOTE_BOLTZ_CACHE,
    REMOTE_MSA_DIR,
    REMOTE_PROTENIX_ROOT,
    REMOTE_REPO_DIR,
    REMOTE_RUN_DIR,
    REMOTE_TARGETS_DIR,
    REMOTE_VENV_DIR,
    REPO_TAR_EXCLUDES,
    RUNPOD_GRAPHQL_URL,
    CloudHooks,
    _add_bytes_to_tar,
    _build_dir_tarball,
    _build_package_tarball,
    _build_pod_bootstrap_cmd,
    _build_pod_launcher_script,
    _build_run_inputs_tarball,
    _build_scoring_results_tarball,
    _cleanup_pods_best_effort,
    _compute_wave_shard_plan,
    _extract_ssh_endpoint,
    _get_api_key,
    _is_scoring_artifact,
    _probe_pod_status,
    _pull_remote_subpath,
    _select_wave_pods,
    _ssh_base_args,
    _utc_now_iso,
    _write_json_atomic,
    build_smoke_pmhc_boltz2_yaml,
    deploy_pod,
    ensure_ssh_key,
    get_account_status,
    get_pod,
    graphql_request,
    ssh_exec,
    ssh_exec_capture,
    ssh_pull_dir,
    ssh_push_tar_file,
    ssh_push_text,
    terminate_pod,
    wait_for_pod_ssh,
)
from tdesi.cloud import wave_runner as _wave_runner
from tdesi.pipelines.cofold_screen import SUPPORTED_ENGINES
from tdesi.pipelines.schemas import default_manifest_path


def _build_hooks() -> CloudHooks:
    """Resolve hooks from module globals so unit-test monkeypatching works cleanly."""
    return CloudHooks(
        ensure_ssh_key=ensure_ssh_key,
        get_account_status=get_account_status,
        get_pod=get_pod,
        deploy_pod=deploy_pod,
        terminate_pod=terminate_pod,
        wait_for_pod_ssh=wait_for_pod_ssh,
        ssh_exec=ssh_exec,
        ssh_exec_capture=ssh_exec_capture,
        ssh_push_text=ssh_push_text,
        ssh_push_tar_file=ssh_push_tar_file,
        ssh_pull_dir=ssh_pull_dir,
        build_repo_tarball=_build_package_tarball,
        build_dir_tarball=_build_dir_tarball,
        build_run_inputs_tarball=_build_run_inputs_tarball,
        build_scoring_results_tarball=_build_scoring_results_tarball,
        pull_remote_subpath=_pull_remote_subpath,
    )


def run_smoke(args: argparse.Namespace) -> int:
    return _wave_runner.run_smoke(args, hooks=_build_hooks())


def run_deploy_wave(args: argparse.Namespace) -> int:
    return _wave_runner.run_deploy_wave(args, hooks=_build_hooks())


def run_poll_wave(args: argparse.Namespace) -> int:
    return _wave_runner.run_poll_wave(args, hooks=_build_hooks())


def run_pull_wave(args: argparse.Namespace) -> int:
    return _wave_runner.run_pull_wave(args, hooks=_build_hooks())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tdesi runpod",
        description="RunPod GraphQL + SSH workflow controller for tdesi.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show RunPod balance, active pods, and network volumes.")
    p_term = sub.add_parser("terminate", help="Terminate a specific pod by ID.")
    p_term.add_argument("--pod-id", required=True)
    sub.add_parser("terminate-all", help="Terminate all active pods on this RunPod account.")

    p_smoke = sub.add_parser(
        "smoke",
        help="Boot a GPU pod, predict N reference pMHC structures via Boltz-2, pull & terminate.",
    )
    p_smoke.add_argument(
        "--peptide",
        default="CLGGLLTMV",
        help="9-mer HLA-A*02:01 peptide for smoke test (default: CLGGLLTMV / 3REW).",
    )
    p_smoke.add_argument(
        "--gpu", default=",".join(DEFAULT_GPU_FALLBACKS), help="Comma-separated GPU order."
    )
    p_smoke.add_argument("--cloud", default="AUTO", choices=("AUTO", "COMMUNITY", "SECURE"))
    p_smoke.add_argument("--name", default="tdesi-runpod-smoke")
    p_smoke.add_argument("--image", default=DEFAULT_IMAGE)
    p_smoke.add_argument("--volume-id", default="")
    p_smoke.add_argument("--num-samples", type=int, default=10)
    p_smoke.add_argument("--out-dir", default="runs/runpod_smoke")
    p_smoke.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY))

    p_dep = sub.add_parser(
        "deploy-wave",
        help=(
            "Deploy N pods, push tdesi/targets/inputs, bootstrap co-fold stack, and launch "
            "detached sharded co-folding via nohup (auto-cleans all pods on any setup error)."
        ),
    )
    p_dep.add_argument("--wave-name", default=None, help="Short identifier for this wave.")
    p_dep.add_argument("--candidates-csv", required=True, help="Path to designed_candidates.csv.")
    p_dep.add_argument("--out-dir", required=True, help="Local run directory.")
    p_dep.add_argument("--wave-state", default=None, help="Override path for wave_state.json.")
    p_dep.add_argument("--manifest", default=str(default_manifest_path()))
    p_dep.add_argument("--targets-dir", default="runs/targets")
    p_dep.add_argument("--msa-dir", default=None, help="Optional local cached MSA directory.")
    p_dep.add_argument("--prepared-dir", default=None, help="Dir with cofold_jobs.json/inputs/.")
    p_dep.add_argument("--force-prepare", action="store_true", help="Re-run prepare_cofold_jobs.")
    p_dep.add_argument(
        "--engines",
        nargs="+",
        choices=list(SUPPORTED_ENGINES),
        default=["boltz2_xray", "boltz2_md"],
        help="Co-folding engines to run in this wave.",
    )
    p_dep.add_argument("--targets", nargs="+", default=None, help="Optional target filter.")
    p_dep.add_argument("--max-candidates-per-target", type=int, default=None)
    p_dep.add_argument("--no-decoys", action="store_true")
    p_dep.add_argument("--groove-only", action="store_true")
    p_dep.add_argument("--use-msa-server", action="store_true")
    p_dep.add_argument("--template-matrix", action="store_true")
    p_dep.add_argument("--template-top-k", type=int, default=20)
    p_dep.add_argument("--boltz-chunk-size", type=int, default=30, help="YAMLs per boltz call.")
    p_dep.add_argument("--seed", type=int, default=101)
    p_dep.add_argument("--diffusion-samples", type=int, default=1)
    p_dep.add_argument("--recycling-steps", type=int, default=3)
    p_dep.add_argument("--sampling-steps", type=int, default=200)
    p_dep.add_argument("--num-pods", type=int, default=1, help="Number of pods to deploy.")
    p_dep.add_argument("--gpu-count", type=int, default=1, help="GPUs per pod.")
    p_dep.add_argument(
        "--gpu", default=",".join(DEFAULT_GPU_FALLBACKS), help="Comma-separated GPU order."
    )
    p_dep.add_argument("--cloud", default="AUTO", choices=("AUTO", "COMMUNITY", "SECURE"))
    p_dep.add_argument("--image", default=DEFAULT_IMAGE)
    p_dep.add_argument("--container-disk-gb", type=int, default=50)
    p_dep.add_argument("--volume-gb", type=int, default=50)
    p_dep.add_argument("--min-vcpu", type=int, default=4)
    p_dep.add_argument("--min-mem-gb", type=int, default=16)
    p_dep.add_argument("--volume-id", default="")
    p_dep.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY))
    p_dep.add_argument("--ssh-timeout", type=float, default=180.0)
    p_dep.add_argument("--runtime-null-timeout", type=float, default=120.0)
    p_dep.add_argument("--bootstrap-timeout", type=float, default=600.0)
    p_dep.add_argument("--pod-retries", type=int, default=2)
    p_dep.add_argument("--skip-bootstrap", action="store_true")
    p_dep.add_argument("--detached-bootstrap", action="store_true")
    p_dep.add_argument("--dry-run", action="store_true")

    p_poll = sub.add_parser(
        "poll-wave",
        help="Poll GraphQL status, balance, checkpoint progress, nvidia-smi, and log tails.",
    )
    p_poll.add_argument("--wave-state", required=True, help="Path to wave_state.json.")
    p_poll.add_argument("--tail-lines", type=int, default=8, help="Log tail lines per shard.")
    p_poll.add_argument("--ssh-timeout", type=float, default=20.0)
    p_poll.add_argument("--ssh-key", default=None)

    p_pull = sub.add_parser(
        "pull-wave",
        help="Pull results/checkpoints/logs from wave pods, optionally score on-pod, and stop.",
    )
    p_pull.add_argument("--wave-state", required=True, help="Path to wave_state.json.")
    p_pull.add_argument("--out-dir", default=None, help="Override local output directory.")
    p_pull.add_argument("--pods", default=None, help="Comma-separated pod indices or IDs.")
    p_pull.add_argument("--score-on-pod", action="store_true")
    p_pull.add_argument("--score-per-pod", action="store_true")
    p_pull.add_argument("--rank-export-on-pod", action="store_true")
    p_pull.add_argument("--terminate", action="store_true")
    p_pull.add_argument("--force-terminate", action="store_true")
    p_pull.add_argument("--ssh-timeout", type=float, default=300.0)
    p_pull.add_argument("--ssh-key", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(get_account_status(), indent=2))
        return 0
    if args.cmd == "terminate":
        terminate_pod(args.pod_id)
        print(f"Terminated pod {args.pod_id}")
        return 0
    if args.cmd == "terminate-all":
        pods = get_account_status().get("pods") or []
        for p in pods:
            terminate_pod(p["id"])
            print(f"Terminated pod {p['id']}")
        if not pods:
            print("No active pods to terminate.")
        return 0
    if args.cmd == "smoke":
        return run_smoke(args)
    if args.cmd == "deploy-wave":
        return run_deploy_wave(args)
    if args.cmd == "poll-wave":
        return run_poll_wave(args)
    if args.cmd == "pull-wave":
        return run_pull_wave(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
