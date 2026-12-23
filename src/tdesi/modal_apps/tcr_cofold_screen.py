"""Thin Modal L40S wrapper for TCR-pMHC co-folding screens using Boltz-2 and Protenix.

Reuses the persistent `tdesi-weights` (`/weights/boltz`, `/weights/protenix`) and
`tdesi-runs` (`/runs`) volumes from `tdesi.modal_apps.common`. Includes an explicit
`--max-candidates-per-target` guardrail and `--budget-usd` cost cap so Modal runs
never overrun budget.

Run via:
    tdesi modal cofold \\
      --manifest nyeso_manifest.json \\
      --candidates-csv runs/nyeso/gen/designed_candidates.csv \\
      --run-name nyeso-cofold \\
      --max-candidates-per-target 30
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FOLD,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_tdesi_context,
)
from tdesi.modal_apps.pmhc_defaults import (
    MODAL_CPU_CORE_RATE_PER_SEC,
    MODAL_GPU_RATE_PER_SEC,
    MODAL_MEM_GIB_RATE_PER_SEC,
)
from tdesi.pipelines.cofold_screen import (
    ENGINE_BOLTZ_CONFIGS,
    CofoldJobSpec,
    build_boltz2_cli_command,
    build_protenix_cli_command,
    export_validated_designs,
    extract_protenix_pae_to_npz,
    prepare_cofold_jobs,
    score_completed_jobs,
    select_ranked_portfolio,
)
from tdesi.pipelines.schemas import (
    DesignedCandidateRecord,
    default_manifest_path,
    load_design_manifest,
    read_records_csv,
)

app = modal.App("tdesi-tcr-cofold-screen")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

BOLTZ_CACHE_DIR = f"{WEIGHTS_MOUNT_PATH}/boltz"
PROTENIX_ROOT = f"{WEIGHTS_MOUNT_PATH}/protenix"
DEFAULT_PROTENIX_MODEL = "protenix_base_default_v1.0.0"
DEFAULT_BUDGET_USD = 20.0
DEFAULT_TARGETS_REMOTE_DIR = ""
DEFAULT_DESIGNS_OUT = ""
BOLTZ_CHUNK_SIZE = 20

# Conservative per-job wall-clock estimates on L40S (seconds) for pre-flight budget checks.
ESTIMATED_SEC_PER_JOB: dict[str, float] = {
    "boltz2_xray": 45.0,
    "boltz2_md": 45.0,
    "protenix": 60.0,
}

boltz2_image = with_tdesi_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": (
                "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
        }
    )
    .apt_install("git", "wget", "curl", "build-essential")
    .pip_install("boltz[cuda]", "gemmi", "biopython", "pyyaml")
)

protenix_image = with_tdesi_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": (
                "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
            "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
        }
    )
    .apt_install("git", "wget", "curl", "build-essential", "clang", "ninja-build")
    .pip_install("protenix", "gemmi", index_url="https://pypi.org/simple")
)


def estimate_batch_cost_usd(
    job_counts_by_engine: dict[str, int],
    *,
    gpu_tier: str = GPU_FOLD,
) -> float:
    """Estimate total Modal GPU cost (USD) before dispatching co-folding jobs."""
    rate = MODAL_GPU_RATE_PER_SEC[gpu_tier]
    total_sec = sum(
        count * ESTIMATED_SEC_PER_JOB.get(engine, 60.0)
        for engine, count in job_counts_by_engine.items()
    )
    return round(total_sec * rate, 4)


@app.function(
    image=boltz2_image,
    gpu=GPU_FOLD,
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_boltz2_cofold_batch(
    run_name: str,
    engine: str,
    job_payloads: list[dict[str, Any]],
    *,
    seed: int = 101,
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    use_msa_server: bool = False,
) -> dict[str, Any]:
    """Run a batch of Boltz-2 TCR-pMHC co-folding jobs on L40S with chunked checkpointing."""
    if engine not in ENGINE_BOLTZ_CONFIGS:
        raise ValueError(f"Unsupported Boltz-2 engine: {engine!r}")
    t0 = time.perf_counter()
    runs_vol.reload()
    Path(BOLTZ_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    weights_precached = (Path(BOLTZ_CACHE_DIR) / "boltz2_conf.ckpt").exists()

    work_root = Path(f"/tmp/boltz2_cofold_{engine}")
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    run_root = Path(RUNS_MOUNT_PATH) / run_name / "results" / engine
    pending: list[dict[str, Any]] = []
    for item in job_payloads:
        job_id = str(item["job_id"])
        dest_dir = run_root / job_id
        if dest_dir.is_dir() and any(dest_dir.glob("*_model_*.cif")):
            continue
        pending.append(item)

    n_copied = 0
    chunk_size = BOLTZ_CHUNK_SIZE
    if pending:
        env = os.environ.copy()
        env["BOLTZ_CACHE"] = BOLTZ_CACHE_DIR
        env["PYTHONUNBUFFERED"] = "1"

        n_chunks = (len(pending) + chunk_size - 1) // chunk_size
        for chunk_idx in range(n_chunks):
            chunk_items = pending[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            chunk_yaml_dir = work_root / f"yamls_chunk_{chunk_idx}"
            chunk_out_dir = work_root / f"out_chunk_{chunk_idx}"
            chunk_yaml_dir.mkdir(parents=True, exist_ok=True)
            chunk_out_dir.mkdir(parents=True, exist_ok=True)

            chunk_job_ids: list[str] = []
            for item in chunk_items:
                job_id = str(item["job_id"])
                (chunk_yaml_dir / f"{job_id}.yaml").write_text(
                    str(item["yaml_text"]), encoding="utf-8"
                )
                chunk_job_ids.append(job_id)

            chunk_t0 = time.perf_counter()
            print(
                f"[{engine}] Starting chunk {chunk_idx + 1}/{n_chunks} "
                f"({len(chunk_job_ids)} jobs)..."
            )
            cmd = build_boltz2_cli_command(
                chunk_yaml_dir,
                chunk_out_dir,
                BOLTZ_CACHE_DIR,
                engine=engine,
                diffusion_samples=diffusion_samples,
                recycling_steps=recycling_steps,
                sampling_steps=sampling_steps,
                seed=seed,
                use_msa_server=use_msa_server,
            )
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Boltz-2 batch {engine} chunk {chunk_idx + 1}/{n_chunks} failed "
                    f"(rc={proc.returncode}): {proc.stderr[-2000:]}"
                )

            chunk_copied = 0
            for job_id in chunk_job_ids:
                pred_dirs = list(chunk_out_dir.glob(f"boltz_results_*/predictions/{job_id}"))
                if not pred_dirs:
                    continue
                dest_dir = run_root / job_id
                dest_dir.mkdir(parents=True, exist_ok=True)
                for art in pred_dirs[0].iterdir():
                    if art.is_file():
                        shutil.copy2(art, dest_dir / art.name)
                chunk_copied += 1
            n_copied += chunk_copied
            if chunk_idx == 0:
                weights_vol.commit()
            runs_vol.commit()
            chunk_elapsed = round(time.perf_counter() - chunk_t0, 2)
            print(
                f"[{engine}] Committed chunk {chunk_idx + 1}/{n_chunks}: "
                f"{chunk_copied}/{len(chunk_job_ids)} jobs copied in {chunk_elapsed}s"
            )

    elapsed = round(time.perf_counter() - t0, 2)
    cost = round(elapsed * MODAL_GPU_RATE_PER_SEC[GPU_FOLD], 4)
    return {
        "engine": engine,
        "gpu_tier": GPU_FOLD,
        "weights_precached": weights_precached,
        "n_requested": len(job_payloads),
        "n_executed": len(pending),
        "n_copied": n_copied,
        "n_skipped_cached": len(job_payloads) - len(pending),
        "elapsed_sec": elapsed,
        "estimated_cost_usd": cost,
    }


@app.function(
    image=protenix_image,
    gpu=GPU_FOLD,
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_protenix_cofold_batch(
    run_name: str,
    job_payloads: list[dict[str, Any]],
    *,
    model_name: str = DEFAULT_PROTENIX_MODEL,
    seed: int = 101,
    n_sample: int = 5,
) -> dict[str, Any]:
    """Run a batch of Protenix TCR-pMHC co-folding jobs on L40S using cached weights."""
    t0 = time.perf_counter()
    runs_vol.reload()
    Path(PROTENIX_ROOT).mkdir(parents=True, exist_ok=True)
    weights_precached = (Path(PROTENIX_ROOT) / "checkpoint" / f"{model_name}.pt").exists()

    work_root = Path("/tmp/protenix_cofold")
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    run_root = Path(RUNS_MOUNT_PATH) / run_name / "results" / "protenix"
    pending_jobs: list[dict[str, Any]] = []
    for item in job_payloads:
        job_id = str(item["job_id"])
        dest_dir = run_root / job_id
        if dest_dir.is_dir() and any(dest_dir.glob("*sample_0.cif")):
            continue
        job_obj = json.loads(json.dumps(item["job_json"]))
        for seq_entry in job_obj.get("sequences", []):
            prot = seq_entry.get("proteinChain")
            if not prot:
                continue
            if prot.get("id") == ["C"] and not prot.get("unpairedMsaPath"):
                pep_seq = str(prot["sequence"]).strip().upper()
                pep_a3m_dir = work_root / "peptide_a3m"
                pep_a3m_dir.mkdir(parents=True, exist_ok=True)
                pep_a3m = pep_a3m_dir / f"{pep_seq}.a3m"
                if not pep_a3m.exists():
                    pep_a3m.write_text(f">query\n{pep_seq}\n", encoding="utf-8")
                prot["unpairedMsaPath"] = str(pep_a3m)
                prot["pairedMsaPath"] = str(pep_a3m)
        pending_jobs.append(job_obj)

    if pending_jobs:
        input_json = work_root / "inputs.json"
        input_json.write_text(json.dumps(pending_jobs, indent=2), encoding="utf-8")
        out_tmp = work_root / "out"
        out_tmp.mkdir(parents=True, exist_ok=True)
        cmd = build_protenix_cli_command(
            input_json,
            out_tmp,
            model_name=model_name,
            seeds=(seed,),
            n_sample=n_sample,
            use_msa=True,
            need_atom_confidence=True,
        )
        env = os.environ.copy()
        env["PROTENIX_ROOT_DIR"] = PROTENIX_ROOT
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Protenix batch failed (rc={proc.returncode}): {proc.stderr[-2000:]}"
            )
        for job_obj in pending_jobs:
            job_id = str(job_obj["name"])
            pred_dir = out_tmp / job_id / f"seed_{seed}" / "predictions"
            if not pred_dir.is_dir():
                continue
            dest_dir = run_root / job_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            for art in pred_dir.iterdir():
                if art.is_file():
                    shutil.copy2(art, dest_dir / art.name)
            full0 = sorted(pred_dir.glob("*full_data_sample_0.json"))
            if full0:
                extract_protenix_pae_to_npz(full0[0], dest_dir / f"pae_{job_id}.npz")
        weights_vol.commit()
        runs_vol.commit()

    elapsed = round(time.perf_counter() - t0, 2)
    cost = round(elapsed * MODAL_GPU_RATE_PER_SEC[GPU_FOLD], 4)
    return {
        "engine": "protenix",
        "gpu_tier": GPU_FOLD,
        "weights_precached": weights_precached,
        "n_requested": len(job_payloads),
        "n_executed": len(pending_jobs),
        "n_skipped_cached": len(job_payloads) - len(pending_jobs),
        "elapsed_sec": elapsed,
        "estimated_cost_usd": cost,
    }


@app.function(
    image=boltz2_image,
    gpu=None,
    cpu=4.0,
    memory=8192,
    volumes=standard_volumes(),
    timeout=600,
)
def score_and_export_cofold_remote(
    run_name: str,
    manifest_json_text: str,
    candidates_csv_text: str,
    jobs_json_text: str,
    *,
    targets_remote_dir: str = DEFAULT_TARGETS_REMOTE_DIR,
) -> dict[str, Any]:
    """Score completed co-fold jobs on CPU, export validated submission, and persist on volume."""
    t0 = time.perf_counter()
    runs_vol.reload()

    tmp_dir = Path(f"/tmp/score_cofold_{run_name}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest_tmp = tmp_dir / "tcr_design_manifest.json"
    candidates_tmp = tmp_dir / "designed_candidates.csv"
    manifest_tmp.write_text(manifest_json_text, encoding="utf-8")
    candidates_tmp.write_text(candidates_csv_text, encoding="utf-8")

    manifest = load_design_manifest(manifest_tmp)
    candidates = read_records_csv(candidates_tmp, DesignedCandidateRecord)
    jobs_raw = json.loads(jobs_json_text)
    jobs = [
        CofoldJobSpec(
            job_id=str(j["job_id"]),
            candidate_id=str(j["candidate_id"]),
            target_id=str(j["target_id"]),
            condition=str(j["condition"]),
            conformer_id=j["conformer_id"],
            is_wt=bool(j["is_wt"]),
            peptide=str(j["peptide"]),
            engine=str(j["engine"]),
            method=j["method"],
            groove_only=bool(j["groove_only"]),
            include_b2m=bool(j["include_b2m"]),
            template_cif_path=j["template_cif_path"],
            input_path=str(j["input_path"]),
            cdr3_alpha_range=(int(j["cdr3_alpha_range"][0]), int(j["cdr3_alpha_range"][1])),
            cdr3_beta_range=(int(j["cdr3_beta_range"][0]), int(j["cdr3_beta_range"][1])),
            chain_lengths={str(k): int(v) for k, v in j["chain_lengths"].items()},
        )
        for j in jobs_raw
    ]

    run_root = Path(RUNS_MOUNT_PATH) / run_name
    results_dir = run_root / "results"
    run_root.mkdir(parents=True, exist_ok=True)

    evaluated, all_conf_rows = score_completed_jobs(
        jobs,
        candidates,
        results_dir,
        manifest,
        targets_dir=targets_remote_dir,
    )
    ranked = select_ranked_portfolio(evaluated, manifest)

    # Also score each individual engine so X-ray vs MD agreement is directly inspectable.
    per_engine_eval: dict[str, list[dict[str, Any]]] = {}
    for eng in sorted({j.engine for j in jobs}):
        eng_jobs = [j for j in jobs if j.engine == eng]
        eng_eval, _ = score_completed_jobs(
            eng_jobs,
            candidates,
            results_dir,
            manifest,
            targets_dir=targets_remote_dir,
        )
        per_engine_eval[eng] = [
            {
                "candidate_id": r.candidate_id,
                "target_id": r.target_id,
                "design_conformer_id": r.design_conformer_id,
                "target_iptm": r.target_iptm,
                "wt_iptm": r.wt_iptm,
                "delta_iptm": r.delta_iptm_target_minus_wt,
                "target_cdr3_pep_ipae": r.target_cdr3_pep_ipae,
                "wt_cdr3_pep_ipae": r.wt_cdr3_pep_ipae,
                "delta_ipae": r.delta_ipae_wt_minus_target,
                "crossing_angle_deg": r.crossing_angle_deg,
                "incident_angle_deg": r.incident_angle_deg,
                "canonical_polarity": r.canonical_polarity,
                "pep_contact_fraction": r.pep_contact_fraction,
                "induced_fit_nearest_conformer": r.induced_fit_nearest_conformer,
                "induced_fit_pep_rmsd": r.induced_fit_pep_rmsd,
            }
            for r in eng_eval
        ]

    evaluated_path = run_root / "evaluated_candidates.csv"
    all_conf_path = run_root / "cofold_all_conformer_scores.csv"
    per_engine_path = run_root / "per_engine_evaluated.json"
    submission_path = run_root / f"{manifest.team_slug}.csv"
    report_path = run_root / "validation_report.json"

    out_sub, report = export_validated_designs(
        ranked,
        manifest,
        submission_path,
        evaluated_csv_path=evaluated_path,
        all_conformer_scores=all_conf_rows,
        all_conformer_csv_path=all_conf_path,
    )
    per_engine_path.write_text(json.dumps(per_engine_eval, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    runs_vol.commit()

    elapsed = round(time.perf_counter() - t0, 2)
    cpu_cost = round(
        elapsed * (4.0 * MODAL_CPU_CORE_RATE_PER_SEC + 8.0 * MODAL_MEM_GIB_RATE_PER_SEC),
        4,
    )
    summary = {
        "run_name": run_name,
        "targets_remote_dir": targets_remote_dir,
        "n_jobs_total": len(jobs),
        "n_evaluated": len(evaluated),
        "n_ranked": len(ranked),
        "n_all_conformer_rows": len(all_conf_rows),
        "n_by_target": {
            tid: sum(1 for r in ranked if r.target_id == tid)
            for tid in sorted({r.target_id for r in ranked})
        },
        "n_by_engine": {eng: len(rows) for eng, rows in per_engine_eval.items()},
        "is_valid": report.is_valid,
        "n_errors": len(report.errors),
        "n_warnings": len(report.warnings),
        "elapsed_sec": elapsed,
        "estimated_cost_usd": cpu_cost,
        "remote_dir": str(run_root),
    }
    return {
        "evaluated_candidates_csv": evaluated_path.read_text(encoding="utf-8"),
        "all_conformer_scores_csv": all_conf_path.read_text(encoding="utf-8"),
        "per_engine_evaluated_json": per_engine_path.read_text(encoding="utf-8"),
        "submission_csv": out_sub.read_text(encoding="utf-8"),
        "validation_report_json": report_path.read_text(encoding="utf-8"),
        "summary": summary,
    }


@app.local_entrypoint()
def main(
    candidates_csv: str = "runs/gen/designed_candidates.csv",
    run_name: str = "tdesi-cofold",
    manifest: str = "",
    engines: str = "boltz2_xray,boltz2_md",
    max_candidates_per_target: int = -1,
    include_decoys: bool = False,
    groove_only: bool = False,
    msa_dir: str = "",
    use_msa_server: bool = True,
    budget_usd: float = DEFAULT_BUDGET_USD,
    allow_over_budget: bool = False,
    targets_remote_dir: str = DEFAULT_TARGETS_REMOTE_DIR,
    designs_out: str = DEFAULT_DESIGNS_OUT,
    local_out_dir: str = "",
    score_only: bool = False,
    dry_run: bool = False,
) -> None:
    """Prepare jobs locally, enforce smoke-test + USD budget guardrails, run & score on Modal."""
    manifest_path = Path(manifest.strip()) if manifest.strip() else default_manifest_path()
    loaded_manifest = load_design_manifest(manifest_path)
    effective_submission_out = (
        designs_out.strip() or f"runs/{run_name}/{loaded_manifest.team_slug}_designs.csv"
    )
    default_cap = loaded_manifest.budget_guardrails.modal_smoke_max_candidates_per_target
    cap = default_cap if max_candidates_per_target <= 0 else max_candidates_per_target
    effective_msa_dir = msa_dir.strip() or None
    effective_use_msa_server = use_msa_server

    candidates = read_records_csv(candidates_csv, DesignedCandidateRecord)
    engine_list = [e.strip() for e in engines.split(",") if e.strip()]
    local_stage = Path(loaded_manifest.local_cache_dir) / "modal_cofold_staging" / run_name
    jobs = prepare_cofold_jobs(
        candidates,
        loaded_manifest,
        local_stage,
        engines=engine_list,
        include_decoys=include_decoys,
        groove_only=groove_only,
        msa_dir=effective_msa_dir,
        manifest_dir=manifest_path.resolve().parent,
        use_msa_server=effective_use_msa_server,
        max_candidates_per_target=cap,
    )

    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.engine] = counts.get(j.engine, 0) + 1
    est_cost = 0.0 if score_only else estimate_batch_cost_usd(counts, gpu_tier=GPU_FOLD)
    plan_summary = {
        "run_name": run_name,
        "max_candidates_per_target": cap,
        "msa_dir": effective_msa_dir,
        "use_msa_server": effective_use_msa_server,
        "targets_remote_dir": targets_remote_dir,
        "designs_out": effective_submission_out,
        "score_only": score_only,
        "job_counts": counts,
        "estimated_cost_usd": est_cost,
        "budget_usd": budget_usd,
        "dry_run": dry_run,
    }
    print(json.dumps(plan_summary, indent=2))

    if not score_only and est_cost > budget_usd and not allow_over_budget:
        raise RuntimeError(
            f"Estimated cost ${est_cost:.2f} exceeds budget guardrail ${budget_usd:.2f}. "
            "Reduce --max-candidates-per-target / engines or pass --allow-over-budget=true."
        )
    if dry_run:
        return

    results: list[dict[str, Any]] = []
    if not score_only:
        handles = []
        for eng in engine_list:
            eng_jobs = [j for j in jobs if j.engine == eng]
            if not eng_jobs:
                continue
            if eng in ENGINE_BOLTZ_CONFIGS:
                payloads = [
                    {
                        "job_id": j.job_id,
                        "yaml_text": Path(j.input_path).read_text(encoding="utf-8"),
                    }
                    for j in eng_jobs
                ]
                handles.append(
                    run_boltz2_cofold_batch.spawn(
                        run_name,
                        eng,
                        payloads,
                        use_msa_server=effective_use_msa_server,
                    )
                )
            else:
                payloads = [
                    {
                        "job_id": j.job_id,
                        "job_json": json.loads(Path(j.input_path).read_text(encoding="utf-8"))[0],
                    }
                    for j in eng_jobs
                ]
                handles.append(run_protenix_cofold_batch.spawn(run_name, payloads))
        for handle in handles:
            results.append(handle.get())

    manifest_json_text = Path(manifest_path).read_text(encoding="utf-8")
    candidates_csv_text = Path(candidates_csv).read_text(encoding="utf-8")
    jobs_json_text = json.dumps([j.to_dict() for j in jobs], indent=2)
    score_res = score_and_export_cofold_remote.remote(
        run_name,
        manifest_json_text,
        candidates_csv_text,
        jobs_json_text,
        targets_remote_dir=targets_remote_dir,
    )

    mirror_dir = (
        Path(local_out_dir.strip())
        if local_out_dir.strip()
        else Path(loaded_manifest.local_cache_dir) / run_name
    )
    mirror_dir.mkdir(parents=True, exist_ok=True)
    eval_out = mirror_dir / "evaluated_candidates.csv"
    all_conf_out = mirror_dir / "cofold_all_conformer_scores.csv"
    per_engine_out = mirror_dir / "per_engine_evaluated.json"
    report_out = mirror_dir / "validation_report.json"
    eval_out.write_text(score_res["evaluated_candidates_csv"], encoding="utf-8")
    all_conf_out.write_text(score_res["all_conformer_scores_csv"], encoding="utf-8")
    per_engine_out.write_text(score_res["per_engine_evaluated_json"], encoding="utf-8")
    report_out.write_text(score_res["validation_report_json"], encoding="utf-8")

    sub_path = Path(effective_submission_out)
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.write_text(score_res["submission_csv"], encoding="utf-8")

    total_gpu_cost = round(sum(r["estimated_cost_usd"] for r in results), 4)
    total_cpu_cost = float(score_res["summary"]["estimated_cost_usd"])
    total_actual = round(total_gpu_cost + total_cpu_cost, 4)
    print(
        json.dumps(
            {
                "actual_estimated_gpu_cost_usd": total_gpu_cost,
                "actual_estimated_cpu_cost_usd": total_cpu_cost,
                "actual_estimated_cost_usd": total_actual,
                "batches": results,
                "scoring_summary": score_res["summary"],
                "mirrored_files": {
                    "evaluated_candidates_csv": str(eval_out),
                    "cofold_all_conformer_scores_csv": str(all_conf_out),
                    "per_engine_evaluated_json": str(per_engine_out),
                    "validation_report_json": str(report_out),
                    "submission_csv": str(sub_path),
                },
            },
            indent=2,
        )
    )
