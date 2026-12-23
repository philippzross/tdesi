"""Stdlib-only RunPod GraphQL API client and pod lifecycle helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
GRAPHQL_URL = RUNPOD_GRAPHQL_URL
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_runpod"
DEFAULT_GPU_FALLBACKS = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
    "NVIDIA L40S",
)
GPU_CANDIDATES = DEFAULT_GPU_FALLBACKS


def _read_key_from_dotenv(env_path: Path, var_name: str = "RUNPOD_API_KEY") -> str:
    """Read a single variable from a dotenv file without executing or logging it."""
    if not env_path.is_file():
        return ""
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != var_name:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1]
        return cleaned.strip()
    return ""


def _get_api_key(env_path: Path | None = None) -> str:
    """Return RUNPOD_API_KEY from environment or optional `.env` file (never logs it)."""
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    dotenv_target = env_path if env_path is not None else (Path.cwd() / ".env")
    key = _read_key_from_dotenv(dotenv_target, "RUNPOD_API_KEY")
    if not key:
        raise RuntimeError(
            "RUNPOD_API_KEY is not set in the environment or .env. "
            "Provide a Restricted (GraphQL: Read/Write) RunPod API key."
        )
    return key


def graphql_request(
    query: str,
    variables: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute a RunPod GraphQL query/mutation with Bearer authentication."""
    api_key = _get_api_key()
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        RUNPOD_GRAPHQL_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "tdesi/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RunPod GraphQL HTTP {exc.code}: {err_body[:600]}") from exc
    data = json.loads(raw)
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL errors: {json.dumps(data['errors'])}")
    if "data" not in data:
        raise RuntimeError(f"Unexpected RunPod response (missing 'data'): {raw[:400]}")
    return data["data"]


def ensure_ssh_key(key_path: Path = DEFAULT_SSH_KEY) -> tuple[Path, str]:
    """Ensure an Ed25519 SSH keypair exists locally and return (private_key, pub_text)."""
    key_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(key_path.parent, 0o700)
    pub_path = Path(f"{key_path}.pub")
    if not key_path.is_file() or not pub_path.is_file():
        subprocess.run(
            [
                "ssh-keygen",
                "-t",
                "ed25519",
                "-N",
                "",
                "-f",
                str(key_path),
                "-C",
                "tdesi-runpod",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    os.chmod(key_path, 0o600)
    return key_path, pub_path.read_text(encoding="utf-8").strip()


def get_account_status() -> dict[str, Any]:
    """Return RunPod balance, active pods, and network volumes."""
    q = """
    {
      myself {
        id
        clientBalance
        spendLimit
        networkVolumes {
          id
          name
          size
          dataCenterId
        }
        pods {
          id
          name
          desiredStatus
          costPerHr
          runtime {
            uptimeInSeconds
            ports {
              ip
              isIpPublic
              privatePort
              publicPort
              type
            }
          }
        }
      }
    }
    """
    return graphql_request(q)["myself"]


def get_pod(pod_id: str) -> dict[str, Any] | None:
    """Query detailed runtime state and exposed ports for a single pod."""
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine {
          podHostId
        }
        runtime {
          uptimeInSeconds
          ports {
            ip
            isIpPublic
            privatePort
            publicPort
            type
          }
          gpus {
            id
            gpuUtilPercent
            memoryUtilPercent
          }
        }
      }
    }
    """
    return graphql_request(q, {"id": pod_id}).get("pod")


def deploy_pod(
    *,
    name: str,
    gpu_types: tuple[str, ...] = DEFAULT_GPU_FALLBACKS,
    gpu_count: int = 1,
    cloud_type: str = "AUTO",
    image_name: str = DEFAULT_IMAGE,
    container_disk_gb: int = 40,
    volume_gb: int = 25,
    min_vcpu: int = 4,
    min_mem_gb: int = 16,
    network_volume_id: str | None = None,
    ssh_pub_key: str,
) -> dict[str, Any]:
    """Deploy an on-demand GPU pod, trying cheapest available (cloud, GPU) pairs first."""
    if cloud_type == "AUTO":
        # Prefer Community ($0.33-$0.35/hr), then cheapest Secure ($0.59/hr A40 -> $0.69 -> $0.89)
        secure_order = sorted(
            gpu_types,
            key=lambda g: (
                0 if "A40" in g else (1 if "A6000" in g else (2 if "4090" in g else 3))
            ),
        )
        candidates: list[tuple[str, str]] = [("COMMUNITY", g) for g in gpu_types] + [
            ("SECURE", g) for g in secure_order
        ]
    else:
        candidates = [(cloud_type, g) for g in gpu_types]

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        imageName
        costPerHr
        desiredStatus
        machineId
        machine {
          podHostId
        }
      }
    }
    """
    errors: list[str] = []
    for cloud, gpu_id in candidates:
        inp: dict[str, Any] = {
            "cloudType": cloud,
            "gpuCount": gpu_count,
            "volumeInGb": 0 if network_volume_id else volume_gb,
            "containerDiskInGb": container_disk_gb,
            "minVcpuCount": min_vcpu,
            "minMemoryInGb": min_mem_gb,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": image_name,
            "dockerArgs": "",
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "supportPublicIp": True,
            "startSsh": True,
            "env": [{"key": "PUBLIC_KEY", "value": ssh_pub_key}],
        }
        if network_volume_id:
            inp["networkVolumeId"] = network_volume_id
        try:
            res = graphql_request(mutation, {"input": inp})
            pod = res.get("podFindAndDeployOnDemand")
            if pod and pod.get("id"):
                pod["_selected_gpu"] = gpu_id
                pod["_selected_cloud"] = cloud
                return pod
        except Exception as exc:
            errors.append(f"{cloud}/{gpu_id}: {exc}")
            print(f"[runpod_ctl] Candidate {cloud}/{gpu_id} unavailable: {exc}", flush=True)
    raise RuntimeError("Failed to deploy any requested RunPod GPU:\n  " + "\n  ".join(errors))


def terminate_pod(pod_id: str) -> None:
    """Permanently terminate a RunPod pod so GPU billing stops immediately."""
    mutation = """
    mutation($id: String!) {
      podTerminate(input: { podId: $id })
    }
    """
    graphql_request(mutation, {"id": pod_id})


def _extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    """Extract public TCP port 22 `(host, port)` from a RunPod pod runtime payload."""
    runtime = pod.get("runtime") or {}
    for p in runtime.get("ports") or []:
        if (
            p.get("privatePort") == 22
            and p.get("ip")
            and p.get("publicPort")
            and p.get("isIpPublic", True)
        ):
            return (str(p["ip"]), int(p["publicPort"]))
    return None


def _cleanup_pods_best_effort(
    pod_ids: list[str],
    *,
    reason: str,
    terminate_fn: Callable[[str], None] | None = None,
) -> None:
    """Terminate all provided pod IDs on a best-effort basis without masking caller errors."""
    if not pod_ids:
        return
    term = terminate_fn or terminate_pod
    print(
        f"[runpod_ctl] Cleanup ({reason}): terminating {len(pod_ids)} pod(s): {pod_ids}",
        file=sys.stderr,
        flush=True,
    )
    for pid in pod_ids:
        try:
            term(pid)
            print(f"[runpod_ctl] Terminated pod {pid}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(
                f"[runpod_ctl] WARNING: failed terminating pod {pid}: {exc}",
                file=sys.stderr,
                flush=True,
            )
