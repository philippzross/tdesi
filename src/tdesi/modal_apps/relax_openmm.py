"""Modal OpenMM physics cleanup & explicit-solvent GCMC + 5 ns MD workflows.

Implements:
  1. `minimize_implicit_batch`: Stage 2 standardized GPU L-BFGS minimization in
     AMBER ff14SB + GBn2 implicit solvent with gentle CA restraints, preserving
     all canonical disulfide bridges and computing pre/post steric clash,
     cis-peptide, energy, and coordinate-shift QC metrics (including CA-only
     MHC-Diff sidechain rebuilding).
  2. `relax_explicit_gcmc_5ns`: Stage 4 explicit-solvent TIP3P + 150 mM NaCl setup
     with 3-stage `grand` Grand Canonical Monte Carlo (GCMC) buried-water
     equilibration in the HLA-A*02:01 peptide-binding groove, followed by 5.0 ns
     unrestrained NPT MD (300 K, 1 bar), exporting both hydrated (Chain W conserved
     groove HOH waters) and dry (ML-ready) relaxed medoids + trajectory stats.

Run from repository root:
    modal run modal_apps/relax_openmm.py --stage implicit --manifest-json <path>
    modal run modal_apps/relax_openmm.py --stage explicit --manifest-json <path>
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FAST,
    GPU_FOLD,
    get_runs_volume,
    standard_volumes,
    with_tdesi_context,
)
from tdesi.modal_apps.pmhc_defaults import MODAL_GPU_RATE_PER_SEC

app = modal.App("tdesi-openmm-relax")
runs_vol = get_runs_volume()

OPENMM_PYTHON = "/opt/micromamba/envs/openmm/bin/python"

openmm_image = with_tdesi_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .env(
        {
            "DEBIAN_FRONTEND": "noninteractive",
            "MAMBA_ROOT_PREFIX": "/opt/micromamba",
            "PATH": (
                "/opt/micromamba/bin:/usr/local/cuda/bin:"
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
        }
    )
    .apt_install("git", "wget", "curl", "bzip2", "ca-certificates")
    .run_commands(
        (
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest "
            "| tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba"
        ),
        (
            "micromamba create -y -p /opt/micromamba/envs/openmm -c conda-forge "
            "python=3.11 'openmm>=8.2,<8.5' cuda-version=12.6 pdbfixer openmmtools "
            "mdtraj parmed pymbar lxml gemmi scipy 'numpy>=2,<3' pandas"
        ),
        "git clone --depth 1 https://github.com/essex-lab/grand.git /opt/grand",
        (
            "python3 -c \"import pathlib; "
            "[p.write_text("
            "p.read_text()"
            ".replace('from simtk.openmm.app import', 'from openmm.app import')"
            ".replace('from simtk.openmm import', 'from openmm import')"
            ".replace('import simtk.openmm', 'import openmm')"
            ".replace('from simtk import unit', 'from openmm import unit')"
            ".replace('from simtk.unit import', 'from openmm.unit import')"
            ".replace('from simtk import openmm', 'import openmm')"
            ".replace('import simtk.unit as unit', 'import openmm.unit as unit')"
            ".replace('simtk.openmm.app', 'openmm.app')"
            ".replace('simtk.openmm', 'openmm')"
            ".replace('simtk.unit', 'openmm.unit')"
            ") for p in pathlib.Path('/opt/grand').rglob('*.py')]\""
        ),
        f"{OPENMM_PYTHON} -m pip install --no-deps --no-build-isolation -e /opt/grand",
        (
            f"{OPENMM_PYTHON} -c "
            "'import openmm, pdbfixer, openmmtools, mdtraj, gemmi, grand; "
            "print(\"OpenMM\", openmm.__version__, \"grand\", grand.__version__)'"
        ),
    )
    .pip_install("gemmi", "numpy")
)


def _run_openmm_script(script_module: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one of the mounted worker modules inside `/opt/micromamba/envs/openmm`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("worker_mod", script_module)
    if spec is None or spec.origin is None:
        raise FileNotFoundError(f"Cannot locate OpenMM worker module {script_module}")
    script_path = spec.origin

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_json = tmp_dir / "input.json"
        out_json = tmp_dir / "output.json"
        in_json.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [OPENMM_PYTHON, str(script_path), str(in_json), str(out_json)],
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"OpenMM subprocess failed (rc={proc.returncode})")
        return json.loads(out_json.read_text(encoding="utf-8"))


@app.function(
    image=openmm_image,
    gpu=GPU_FAST,  # L4 24GB
    cpu=4.0,
    memory=16384,
    volumes=standard_volumes(),
    timeout=3600,
)
def minimize_implicit_batch(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Run standardized Stage 2 OpenMM implicit minimization over a chunk of structures."""
    import tdesi.modal_apps as modal_apps

    worker_path = Path(modal_apps.__file__).with_name("_openmm_implicit_worker.py")
    t0 = time.perf_counter()
    res = _run_openmm_script(str(worker_path), {"jobs": jobs})
    elapsed = time.perf_counter() - t0
    runs_vol.commit()
    rate = MODAL_GPU_RATE_PER_SEC[GPU_FAST]
    return {
        "platform": res["platform"],
        "n_jobs": len(jobs),
        "elapsed_sec": round(elapsed, 2),
        "estimated_cost_usd": round(elapsed * rate, 4),
        "results": res["results"],
    }


@app.function(
    image=openmm_image,
    gpu=GPU_FOLD,  # L40S 48GB
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def relax_explicit_gcmc_5ns(job: dict[str, Any]) -> dict[str, Any]:
    """Run Stage 4 GCMC buried-water equilibration + 5.0 ns explicit NPT MD for one medoid."""
    import tdesi.modal_apps as modal_apps

    worker_path = Path(modal_apps.__file__).with_name("_openmm_explicit_worker.py")
    worker_bytes = worker_path.read_bytes()
    worker_lines = worker_bytes.count(b"\n")
    worker_sha = hashlib.sha256(worker_bytes).hexdigest()[:12]
    print(
        f"[Modal] worker={worker_path} lines={worker_lines} sha256={worker_sha}",
        flush=True,
    )
    expected_sha = job.get("expected_worker_sha256")
    if expected_sha and worker_sha != expected_sha:
        raise RuntimeError(f"Stale worker mount: expected {expected_sha}, got {worker_sha}")
    t0 = time.perf_counter()
    summary = _run_openmm_script(str(worker_path), job)
    elapsed = time.perf_counter() - t0
    runs_vol.commit()
    rate = MODAL_GPU_RATE_PER_SEC[GPU_FOLD]
    summary["modal_wall_sec"] = round(elapsed, 2)
    summary["gpu_tier"] = GPU_FOLD
    summary["estimated_cost_usd"] = round(elapsed * rate, 4)
    sum_path = Path(job["out_summary_json"])
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    runs_vol.commit()
    return summary


@app.local_entrypoint()
def main(
    stage: str = "implicit",
    run_name: str = "tdesi-pmhc-relax",
    target_id: str = "",
    manifest_json: str = "",
    out_dir: str = "",
    batch_size: int = 25,
) -> None:
    """Dispatch Stage 0 (`implicit`) or (`explicit`) OpenMM pMHC relaxation jobs on Modal GPUs."""
    resolved_out_dir = Path(out_dir) if out_dir.strip() else Path("runs") / run_name / "metrics"
    if stage == "implicit":
        if not manifest_json:
            raise ValueError("Pass --manifest-json pointing to implicit minimization job list")
        jobs = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
        chunks = [jobs[i : i + batch_size] for i in range(0, len(jobs), batch_size)]
        print(f"[Local] Dispatching {len(jobs)} implicit jobs across {len(chunks)} L4 workers...")
        chunk_outputs = list(minimize_implicit_batch.map(chunks))
        all_rows = []
        total_cost = 0.0
        max_wall = 0.0
        sum_wall = 0.0
        for co in chunk_outputs:
            all_rows.extend(co["results"])
            total_cost += co["estimated_cost_usd"]
            sum_wall += co["elapsed_sec"]
            max_wall = max(max_wall, co["elapsed_sec"])
        resolved_out_dir.mkdir(parents=True, exist_ok=True)
        out_file = "openmm_implicit_qc.json"
        payload = {
            "stage": "openmm_implicit_qc",
            "n_structures": len(all_rows),
            "n_workers": len(chunks),
            "max_worker_sec": round(max_wall, 2),
            "sum_gpu_sec": round(sum_wall, 2),
            "estimated_cost_usd": round(total_cost, 4),
            "rows": all_rows,
        }
        (resolved_out_dir / out_file).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[Local] Completed {len(all_rows)} implicit minimizations | "
            f"wall={max_wall:.1f}s | total_cost=${total_cost:.4f}"
        )
    elif stage == "explicit":
        if not manifest_json:
            raise ValueError("Pass --manifest-json pointing to explicit GCMC+MD job manifest")
        jobs = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
        print(
            f"[Local] Dispatching {len(jobs)} 5ns GCMC+MD relaxation jobs across L40S workers..."
        )
        summaries = list(relax_explicit_gcmc_5ns.map(jobs))
        resolved_out_dir.mkdir(parents=True, exist_ok=True)
        total_cost = sum(s["estimated_cost_usd"] for s in summaries)
        sum_gpu_sec = sum(s["modal_wall_sec"] for s in summaries)
        max_wall = max((s["modal_wall_sec"] for s in summaries), default=0.0)
        payload = {
            "stage": "openmm_explicit_gcmc_5ns",
            "target_id": target_id,
            "n_medoids": len(summaries),
            "max_worker_sec": round(max_wall, 2),
            "sum_gpu_sec": round(sum_gpu_sec, 2),
            "estimated_cost_usd": round(total_cost, 4),
            "summaries": summaries,
        }
        (resolved_out_dir / "openmm_explicit_summaries.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(
            f"[Local] Completed {len(summaries)} 5ns GCMC+MD runs | "
            f"wall={max_wall:.1f}s | total_cost=${total_cost:.4f}"
        )
    else:
        raise ValueError(f"Unknown --stage {stage!r} (expected 'implicit' or 'explicit')")
