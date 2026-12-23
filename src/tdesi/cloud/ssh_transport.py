"""Stdlib-only SSH command execution and tar-streaming transport for RunPod pods."""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tdesi.cloud.runpod_api import _extract_ssh_endpoint, get_pod

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_TAR_EXCLUDES = frozenset(
    {
        ".git",
        "experiments",
        "runs",
        "submissions",
        "results",
        ".venv",
        ".pixi",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".DS_Store",
    }
)
REMOTE_BASE_DIR = "/workspace"
REMOTE_REPO_DIR = f"{REMOTE_BASE_DIR}/tdesi"
REMOTE_RUN_DIR = f"{REMOTE_BASE_DIR}/run"
REMOTE_TARGETS_DIR = f"{REMOTE_BASE_DIR}/targets"
REMOTE_MSA_DIR = f"{REMOTE_BASE_DIR}/msas"
REMOTE_VENV_DIR = f"{REMOTE_BASE_DIR}/.venv"
REMOTE_BOLTZ_CACHE = f"{REMOTE_BASE_DIR}/weights/boltz"
REMOTE_PROTENIX_ROOT = f"{REMOTE_BASE_DIR}/weights/protenix"


def _ssh_base_args(host: str, port: int, key_path: Path) -> list[str]:
    return [
        "ssh",
        "-i",
        str(key_path),
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        f"root@{host}",
    ]


def wait_for_pod_ssh(
    pod_id: str,
    key_path: Path,
    *,
    timeout_s: float = 180.0,
    runtime_null_timeout_s: float = 120.0,
    get_pod_fn: Callable[[str], dict[str, Any] | None] | None = None,
) -> tuple[str, int, dict[str, Any]]:
    """Poll until the pod exposes public TCP port 22 and accepts an SSH command.

    Fails fast if `runtime` stays `null` beyond `runtime_null_timeout_s` (default 120s).
    """
    fetch_pod = get_pod_fn or get_pod
    t_start = time.monotonic()
    deadline = t_start + timeout_s
    last_endpoint: tuple[str, int] | None = None
    saw_runtime = False
    probe_cmd = (
        "echo READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
    )
    while time.monotonic() < deadline:
        pod = fetch_pod(pod_id)
        if pod is None:
            raise RuntimeError(f"Pod {pod_id} disappeared while waiting for startup.")
        if pod.get("runtime") is not None:
            saw_runtime = True
        elif not saw_runtime and (time.monotonic() - t_start) >= runtime_null_timeout_s:
            raise TimeoutError(
                f"Pod {pod_id} stuck with runtime=null after "
                f"{time.monotonic() - t_start:.0f}s."
            )
        endpoint = _extract_ssh_endpoint(pod)
        if endpoint is not None:
            host, port = endpoint
            if endpoint != last_endpoint:
                print(
                    f"[runpod_ctl] Pod {pod_id} exposed TCP SSH at root@{host}:{port} "
                    f"(cost=${pod.get('costPerHr')}/hr); testing SSH...",
                    file=sys.stderr,
                    flush=True,
                )
                last_endpoint = endpoint
            try:
                probe = subprocess.run(
                    [*_ssh_base_args(host, port, key_path), probe_cmd],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
            except subprocess.TimeoutExpired:
                probe = None
            if probe is not None and probe.returncode == 0 and "READY" in probe.stdout:
                gpu_line = probe.stdout.strip().splitlines()[-1]
                print(
                    f"[runpod_ctl] SSH ready on {pod_id}! GPU: {gpu_line}",
                    file=sys.stderr,
                    flush=True,
                )
                return host, port, pod
        time.sleep(5.0)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for SSH on pod {pod_id}.")


def ssh_exec(
    host: str,
    port: int,
    key_path: Path,
    command: str,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command remotely over SSH, streaming output live."""
    cmd = [*_ssh_base_args(host, port, key_path), f"bash -lc {shlex.quote(command)}"]
    return subprocess.run(cmd, check=check, text=True)


def ssh_exec_capture(
    host: str,
    port: int,
    key_path: Path,
    command: str,
    *,
    timeout_s: float = 30.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a remote bash command over SSH and capture stdout/stderr."""
    cmd = [*_ssh_base_args(host, port, key_path), f"bash -lc {shlex.quote(command)}"]
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout_s)


def ssh_push_text(
    host: str,
    port: int,
    key_path: Path,
    text: str,
    remote_path: str,
) -> None:
    """Write UTF-8 text content to a remote file over SSH."""
    remote_dir = str(Path(remote_path).parent)
    cmd = [
        *_ssh_base_args(host, port, key_path),
        f"mkdir -p {shlex.quote(remote_dir)} && cat > {shlex.quote(remote_path)}",
    ]
    subprocess.run(cmd, input=text, text=True, check=True)


def ssh_push_tar_file(
    host: str,
    port: int,
    key_path: Path,
    tar_path: Path,
    remote_dir: str,
    *,
    skip_old_files: bool = False,
    timeout_s: float = 300.0,
) -> None:
    """Stream a local .tar.gz archive into a remote directory over SSH.

    Always passes `--no-same-owner --no-same-permissions` for RunPod SECURE FUSE volumes.
    """
    extra = " --skip-old-files" if skip_old_files else ""
    q_dir = shlex.quote(remote_dir)
    remote_cmd = (
        f"mkdir -p {q_dir} && "
        f"tar --no-same-owner --no-same-permissions -xzf -{extra} -C {q_dir}"
    )
    cmd = [*_ssh_base_args(host, port, key_path), remote_cmd]
    with tar_path.open("rb") as fh:
        proc = subprocess.run(cmd, stdin=fh, capture_output=True, timeout=timeout_s)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"Failed pushing {tar_path.name} -> {remote_dir}: {err}")


def ssh_pull_dir(
    host: str,
    port: int,
    key_path: Path,
    remote_dir: str,
    local_dir: Path,
) -> None:
    """Stream a remote directory to local_dir using tar-over-SSH."""
    local_dir.mkdir(parents=True, exist_ok=True)
    tar_path = local_dir / "_pull_bundle.tar.gz"
    cmd = [
        *_ssh_base_args(host, port, key_path),
        f"tar -czf - -C {shlex.quote(remote_dir)} .",
    ]
    with tar_path.open("wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed pulling {remote_dir}: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(local_dir, filter="data")
    tar_path.unlink(missing_ok=True)


_FALLBACK_PYPROJECT_TOML = """[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "tdesi"
dynamic = ["version"]
requires-python = ">=3.11"
dependencies = []

[project.scripts]
tdesi = "tdesi.cli:main"

[tool.hatch.version]
path = "src/tdesi/version.py"

[tool.hatch.build.targets.wheel]
packages = ["src/tdesi"]
"""


def _build_package_tarball(
    dest_tar: Path,
    *,
    repo_root: Path | None = None,
    package_dir: Path | None = None,
) -> Path:
    """Archive `tdesi` cleanly for remote RunPod installation from a checkout OR installed wheel.

    When a source checkout (`pyproject.toml` + `src/tdesi`) is available, archives the
    project tree excluding VCS/caches/runs. When running from a wheel (`uv tool` / `pixi` /
    `site-packages`), archives the installed `tdesi` package (including bundled reference data)
    under `src/tdesi/` alongside a minimal `pyproject.toml`.
    """
    if repo_root is not None:
        use_repo = True
        root_dir = repo_root
    elif package_dir is not None:
        use_repo = False
        root_dir = package_dir
    else:
        has_repo = (REPO_ROOT / "pyproject.toml").is_file() and (
            REPO_ROOT / "src" / "tdesi"
        ).is_dir()
        use_repo = has_repo
        root_dir = REPO_ROOT if has_repo else Path(__file__).resolve().parents[1]

    with tarfile.open(dest_tar, "w:gz") as tf:
        if use_repo:
            for root, dirs, files in os.walk(root_dir):
                rel_root = Path(root).relative_to(root_dir)
                dirs[:] = sorted(
                    d for d in dirs if d not in REPO_TAR_EXCLUDES and not d.endswith(".egg-info")
                )
                for fname in sorted(files):
                    if fname in REPO_TAR_EXCLUDES or fname.endswith(".pyc"):
                        continue
                    full = Path(root) / fname
                    arc = str(rel_root / fname) if str(rel_root) != "." else fname
                    tf.add(full, arcname=arc, recursive=False)
        else:
            _add_bytes_to_tar(tf, "pyproject.toml", _FALLBACK_PYPROJECT_TOML.encode("utf-8"))
            for root, dirs, files in os.walk(root_dir):
                rel_root = Path(root).relative_to(root_dir)
                dirs[:] = sorted(
                    d for d in dirs if d not in REPO_TAR_EXCLUDES and not d.endswith(".egg-info")
                )
                for fname in sorted(files):
                    if fname in REPO_TAR_EXCLUDES or fname.endswith(".pyc"):
                        continue
                    full = Path(root) / fname
                    arc = (
                        f"src/tdesi/{rel_root / fname}"
                        if str(rel_root) != "."
                        else f"src/tdesi/{fname}"
                    )
                    tf.add(full, arcname=arc, recursive=False)
    return dest_tar


_build_repo_tarball = _build_package_tarball


def _build_dir_tarball(src_dir: Path, dest_tar: Path) -> Path:
    """Archive all files inside `src_dir` with paths relative to `src_dir`."""
    with tarfile.open(dest_tar, "w:gz") as tf:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            rel_root = Path(root).relative_to(src_dir)
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                full = Path(root) / fname
                arc = str(rel_root / fname) if str(rel_root) != "." else fname
                tf.add(full, arcname=arc, recursive=False)
    return dest_tar


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def _build_run_inputs_tarball(
    *,
    manifest_path: Path,
    candidates_csv: Path,
    prepared_dir: Path,
    dest_tar: Path,
    local_msa_dir: Path | None = None,
    local_targets_dir: Path | None = None,
) -> Path:
    """Archive manifest, candidates CSV, `cofold_jobs.json`, `inputs/`, and `checkpoints/`."""
    replacements: list[tuple[str, str]] = []
    if local_msa_dir is not None:
        for variant in (str(local_msa_dir.resolve()), str(local_msa_dir)):
            if variant and (variant, REMOTE_MSA_DIR) not in replacements:
                replacements.append((variant, REMOTE_MSA_DIR))
    if local_targets_dir is not None:
        for variant in (str(local_targets_dir.resolve()), str(local_targets_dir)):
            if variant and (variant, REMOTE_TARGETS_DIR) not in replacements:
                replacements.append((variant, REMOTE_TARGETS_DIR))

    with tarfile.open(dest_tar, "w:gz") as tf:
        tf.add(manifest_path, arcname="tcr_design_manifest.json", recursive=False)
        tf.add(candidates_csv, arcname="designed_candidates.csv", recursive=False)
        plan_path = prepared_dir / "cofold_jobs.json"
        if plan_path.is_file():
            tf.add(plan_path, arcname="cofold_jobs.json", recursive=False)

        inputs_dir = prepared_dir / "inputs"
        if inputs_dir.is_dir():
            for root, dirs, files in os.walk(inputs_dir):
                dirs.sort()
                rel_root = Path(root).relative_to(prepared_dir)
                for fname in sorted(files):
                    full = Path(root) / fname
                    arc = str(rel_root / fname)
                    if replacements and full.suffix in (".yaml", ".yml", ".json"):
                        text = full.read_text(encoding="utf-8")
                        for old, new in replacements:
                            text = text.replace(old, new)
                        _add_bytes_to_tar(tf, arc, text.encode("utf-8"))
                    else:
                        tf.add(full, arcname=arc, recursive=False)

        ckpt_dir = prepared_dir / "checkpoints"
        if ckpt_dir.is_dir():
            for root, dirs, files in os.walk(ckpt_dir):
                dirs.sort()
                rel_root = Path(root).relative_to(prepared_dir)
                for fname in sorted(files):
                    if not fname.endswith(".done.json"):
                        continue
                    full = Path(root) / fname
                    tf.add(full, arcname=str(rel_root / fname), recursive=False)
    return dest_tar


def _is_scoring_artifact(fname: str) -> bool:
    return (
        ("_model_" in fname and fname.endswith(".cif"))
        or fname.endswith("sample_0.cif")
        or (fname.startswith("confidence_") and fname.endswith(".json"))
        or ("summary_confidence_" in fname and fname.endswith(".json"))
        or (fname.startswith("pae_") and fname.endswith(".npz"))
        or ("pae" in fname and fname.endswith(".json"))
    )


def _build_scoring_results_tarball(
    results_dir: Path,
    dest_tar: Path,
    *,
    exclude_job_relpaths: set[str] | None = None,
) -> tuple[Path, int]:
    """Archive minimal scoring artifacts (`cif`, `confidence`, `pae`) from local `results/`."""
    excluded = exclude_job_relpaths or set()
    n_files = 0
    with tarfile.open(dest_tar, "w:gz") as tf:
        if results_dir.is_dir():
            for engine_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
                for job_dir in sorted(p for p in engine_dir.iterdir() if p.is_dir()):
                    rel_job = f"{engine_dir.name}/{job_dir.name}"
                    if rel_job in excluded:
                        continue
                    for art in sorted(job_dir.iterdir()):
                        if art.is_file() and _is_scoring_artifact(art.name):
                            tf.add(art, arcname=f"{rel_job}/{art.name}", recursive=False)
                            n_files += 1
    return dest_tar, n_files
