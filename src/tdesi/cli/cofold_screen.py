#!/usr/bin/env python3
"""Provider-agnostic CLI for TCR-pMHC co-folding screen, scoring, and design export.

Modes:
  prepare      Generate paired Boltz-2/Protenix input files and `cofold_jobs.json`.
  run-local    Execute prepared jobs locally with checkpointing/resume (supports GPU sharding).
  score        Parse finished structures/PAE/confidence into `evaluated_candidates.csv`.
  rank-export  Diversify, basin-balance, rank 1..N per target, and validate design CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tdesi.pipelines.cofold_screen import (
    ENGINE_BOLTZ_CONFIGS,
    SUPPORTED_ENGINES,
    CofoldJobSpec,
    MultiEngineScoringConfig,
    build_boltz2_cli_command,
    build_protenix_cli_command,
    build_v_gene_msa_cache_plan,
    export_validated_designs,
    extract_protenix_pae_to_npz,
    merge_multi_engine_records,
    prepare_cofold_jobs,
    score_completed_jobs,
    select_multi_engine_portfolio,
    select_ranked_portfolio,
)
from tdesi.pipelines.msa_cache import build_candidate_msa_cache
from tdesi.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    CORE_ALL_CONFORMER_COLUMNS,
    CORE_EVALUATED_COLUMNS,
    EVALUATED_CANDIDATE_COLUMNS,
    AllConformerScoreRecord,
    DesignedCandidateRecord,
    EvaluatedCandidateRecord,
    default_manifest_path,
    load_design_manifest,
    read_records_csv,
    write_records_csv,
)


def _load_jobs(plan_path: Path) -> list[CofoldJobSpec]:
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    jobs: list[CofoldJobSpec] = []
    for item in raw:
        jobs.append(
            CofoldJobSpec(
                job_id=str(item["job_id"]),
                candidate_id=str(item["candidate_id"]),
                target_id=str(item["target_id"]),
                condition=str(item["condition"]),
                conformer_id=item.get("conformer_id"),
                is_wt=bool(item.get("is_wt", False)),
                peptide=str(item["peptide"]),
                engine=str(item["engine"]),
                method=item.get("method"),
                groove_only=bool(item.get("groove_only", False)),
                include_b2m=bool(item.get("include_b2m", True)),
                template_cif_path=item.get("template_cif_path"),
                input_path=str(item["input_path"]),
                cdr3_alpha_range=(
                    int(item["cdr3_alpha_range"][0]),
                    int(item["cdr3_alpha_range"][1]),
                ),
                cdr3_beta_range=(
                    int(item["cdr3_beta_range"][0]),
                    int(item["cdr3_beta_range"][1]),
                ),
                chain_lengths={str(k): int(v) for k, v in item["chain_lengths"].items()},
            )
        )
    return jobs


def _resolve_job_input_path(job: CofoldJobSpec, out_dir: Path) -> Path:
    """Resolve a job input YAML/JSON path, falling back to `out_dir/inputs/<engine>/`."""
    direct = Path(job.input_path)
    if direct.is_file():
        return direct
    by_name = out_dir / "inputs" / job.engine / direct.name
    if by_name.is_file():
        return by_name
    ext = ".yaml" if job.engine in ENGINE_BOLTZ_CONFIGS else ".json"
    by_id = out_dir / "inputs" / job.engine / f"{job.job_id}{ext}"
    if by_id.is_file():
        return by_id
    return direct


def _has_existing_results(job: CofoldJobSpec, out_dir: Path) -> bool:
    """Return True if canonical prediction artifacts already exist for a job."""
    job_results_dir = out_dir / "results" / job.engine / job.job_id
    if not job_results_dir.is_dir():
        return False
    if job.engine in ENGINE_BOLTZ_CONFIGS:
        return any(job_results_dir.glob("*_model_*.cif")) and any(
            job_results_dir.glob("confidence_*.json")
        )
    return any(job_results_dir.glob("*sample_0.cif"))


def _is_job_completed(job: CofoldJobSpec, out_dir: Path, *, backfill_ckpt: bool = False) -> bool:
    """Check checkpoint or existing prediction artifacts for clean resume."""
    ckpt_file = out_dir / "checkpoints" / job.engine / f"{job.job_id}.done.json"
    if ckpt_file.is_file():
        return True
    if _has_existing_results(job, out_dir):
        if backfill_ckpt:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            ckpt_file.write_text(
                json.dumps(
                    {
                        "job_id": job.job_id,
                        "engine": job.engine,
                        "status": "completed_backfilled",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return True
    return False


def _run_boltz2_chunked(
    engine: str,
    engine_jobs: Sequence[CofoldJobSpec],
    out_dir: Path,
    *,
    shard_index: int,
    num_shards: int,
    total_shard_jobs: int,
    completed_so_far: int,
    chunk_size: int,
    cache_dir: str | None,
    seed: int,
    diffusion_samples: int,
    recycling_steps: int,
    sampling_steps: int,
    use_msa_server: bool,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Run pending Boltz-2 jobs for one engine in chunked YAML dirs to amortize weight loading."""
    if chunk_size < 1:
        raise ValueError(f"boltz_chunk_size must be >= 1, got {chunk_size}")

    summaries: list[dict[str, Any]] = []
    chunk_plans: list[dict[str, Any]] = []
    pending: list[CofoldJobSpec] = []
    done_count = completed_so_far

    for job in engine_jobs:
        if _is_job_completed(job, out_dir, backfill_ckpt=not dry_run):
            summaries.append({"job_id": job.job_id, "engine": engine, "status": "skipped_cached"})
            done_count += 1
        else:
            pending.append(job)

    if not pending:
        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine={engine} "
            f"all {len(engine_jobs)} jobs already cached ({done_count}/{total_shard_jobs})",
            file=sys.stderr,
            flush=True,
        )
        return summaries, done_count, chunk_plans

    boltz_cache = cache_dir or os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz"))
    env = os.environ.copy()
    env["BOLTZ_CACHE"] = boltz_cache
    env["PYTHONUNBUFFERED"] = "1"

    n_chunks = (len(pending) + chunk_size - 1) // chunk_size
    for chunk_idx in range(n_chunks):
        chunk_jobs = pending[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        chunk_root = out_dir / "tmp" / engine / f"shard_{shard_index}" / f"chunk_{chunk_idx:04d}"
        chunk_yaml_dir = chunk_root / "yamls"
        chunk_out_dir = chunk_root / "out"

        cmd = build_boltz2_cli_command(
            chunk_yaml_dir,
            chunk_out_dir,
            boltz_cache,
            engine=engine,
            diffusion_samples=diffusion_samples,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            seed=seed,
            use_msa_server=use_msa_server,
        )
        chunk_plans.append(
            {
                "engine": engine,
                "chunk_index": chunk_idx,
                "n_jobs": len(chunk_jobs),
                "first_job_id": chunk_jobs[0].job_id,
                "last_job_id": chunk_jobs[-1].job_id,
                "cmd": cmd,
            }
        )

        if dry_run:
            for job in chunk_jobs:
                summaries.append(
                    {
                        "job_id": job.job_id,
                        "engine": engine,
                        "status": "dry_run",
                        "chunk_index": chunk_idx,
                    }
                )
            continue

        shutil.rmtree(chunk_root, ignore_errors=True)
        chunk_yaml_dir.mkdir(parents=True, exist_ok=True)
        chunk_out_dir.mkdir(parents=True, exist_ok=True)

        for job in chunk_jobs:
            src_yaml = _resolve_job_input_path(job, out_dir)
            if not src_yaml.is_file():
                raise FileNotFoundError(
                    f"Missing Boltz-2 input YAML for {job.job_id}: {src_yaml}"
                )
            shutil.copy2(src_yaml, chunk_yaml_dir / f"{job.job_id}.yaml")

        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine={engine} "
            f"starting chunk {chunk_idx + 1}/{n_chunks} ({len(chunk_jobs)} jobs) | "
            f"progress={done_count}/{total_shard_jobs}",
            file=sys.stderr,
            flush=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=sys.stderr, stderr=sys.stderr, text=True)
        chunk_elapsed = round(time.perf_counter() - t0, 2)

        # Salvage any completed predictions in the chunk before checking returncode so
        # interrupted or partially failed chunks still resume cleanly on restart.
        copied_in_chunk = 0
        missing_jobs: list[str] = []
        per_job_elapsed = round(chunk_elapsed / max(1, len(chunk_jobs)), 2)
        for job in chunk_jobs:
            pred_dirs = list(chunk_out_dir.glob(f"boltz_results_*/predictions/{job.job_id}"))
            pred_dir = pred_dirs[0] if pred_dirs else None
            has_cif = bool(pred_dir and any(pred_dir.glob("*_model_*.cif")))
            if not pred_dir or not has_cif:
                missing_jobs.append(job.job_id)
                continue
            job_results_dir = out_dir / "results" / engine / job.job_id
            job_results_dir.mkdir(parents=True, exist_ok=True)
            for artifact in pred_dir.iterdir():
                if artifact.is_file():
                    shutil.copy2(artifact, job_results_dir / artifact.name)
            ckpt_file = out_dir / "checkpoints" / engine / f"{job.job_id}.done.json"
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            meta = {
                "job_id": job.job_id,
                "engine": engine,
                "status": "completed",
                "elapsed_sec": per_job_elapsed,
                "chunk_elapsed_sec": chunk_elapsed,
                "chunk_size": len(chunk_jobs),
                "seed": seed,
            }
            ckpt_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            summaries.append(meta)
            copied_in_chunk += 1
            done_count += 1

        shutil.rmtree(chunk_root, ignore_errors=True)

        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine={engine} "
            f"finished chunk {chunk_idx + 1}/{n_chunks}: {copied_in_chunk}/{len(chunk_jobs)} "
            f"copied in {chunk_elapsed:.1f}s | progress={done_count}/{total_shard_jobs}",
            file=sys.stderr,
            flush=True,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f"Boltz-2 chunk {chunk_idx + 1}/{n_chunks} ({engine}) failed "
                f"(rc={proc.returncode}; salvaged {copied_in_chunk}/{len(chunk_jobs)} jobs)."
            )
        if missing_jobs:
            raise FileNotFoundError(
                f"Boltz-2 chunk {chunk_idx + 1}/{n_chunks} ({engine}) produced no model CIF for "
                f"{len(missing_jobs)}/{len(chunk_jobs)} jobs: {missing_jobs[:5]}"
            )

    return summaries, done_count, chunk_plans


def _run_protenix_chunked(
    engine_jobs: Sequence[CofoldJobSpec],
    out_dir: Path,
    *,
    shard_index: int,
    num_shards: int,
    total_shard_jobs: int,
    completed_so_far: int,
    chunk_size: int,
    protenix_root: str | None,
    protenix_model: str,
    seed: int,
    protenix_n_samples: int,
    allow_unsafe_single_seq: bool,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Run pending Protenix jobs in batched JSON chunks to amortize model weight loading."""
    if chunk_size < 1:
        raise ValueError(f"protenix_chunk_size must be >= 1, got {chunk_size}")

    summaries: list[dict[str, Any]] = []
    chunk_plans: list[dict[str, Any]] = []
    pending: list[CofoldJobSpec] = []
    done_count = completed_so_far

    for job in engine_jobs:
        if _is_job_completed(job, out_dir, backfill_ckpt=not dry_run):
            summaries.append(
                {"job_id": job.job_id, "engine": "protenix", "status": "skipped_cached"}
            )
            done_count += 1
        else:
            pending.append(job)

    if not pending:
        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine=protenix "
            f"all {len(engine_jobs)} jobs already cached ({done_count}/{total_shard_jobs})",
            file=sys.stderr,
            flush=True,
        )
        return summaries, done_count, chunk_plans

    env = os.environ.copy()
    if protenix_root:
        env["PROTENIX_ROOT_DIR"] = protenix_root
    env["PYTHONUNBUFFERED"] = "1"

    n_chunks = (len(pending) + chunk_size - 1) // chunk_size
    for chunk_idx in range(n_chunks):
        chunk_jobs = pending[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        chunk_root = (
            out_dir / "tmp" / "protenix" / f"shard_{shard_index}" / f"chunk_{chunk_idx:04d}"
        )
        chunk_batch_json = chunk_root / "inputs.json"
        chunk_out_dir = chunk_root / "out"

        cmd = build_protenix_cli_command(
            chunk_batch_json,
            chunk_out_dir,
            model_name=protenix_model,
            seeds=(seed,),
            n_sample=protenix_n_samples,
            use_msa=True,
            need_atom_confidence=True,
            allow_unsafe_single_seq=allow_unsafe_single_seq,
        )
        chunk_plans.append(
            {
                "engine": "protenix",
                "chunk_index": chunk_idx,
                "n_jobs": len(chunk_jobs),
                "first_job_id": chunk_jobs[0].job_id,
                "last_job_id": chunk_jobs[-1].job_id,
                "cmd": cmd,
            }
        )

        if dry_run:
            for job in chunk_jobs:
                summaries.append(
                    {
                        "job_id": job.job_id,
                        "engine": "protenix",
                        "status": "dry_run",
                        "chunk_index": chunk_idx,
                    }
                )
            continue

        shutil.rmtree(chunk_root, ignore_errors=True)
        chunk_root.mkdir(parents=True, exist_ok=True)
        chunk_out_dir.mkdir(parents=True, exist_ok=True)

        batch_objs: list[dict[str, Any]] = []
        for job in chunk_jobs:
            src_json = _resolve_job_input_path(job, out_dir)
            if not src_json.is_file():
                raise FileNotFoundError(
                    f"Missing Protenix input JSON for {job.job_id}: {src_json}"
                )
            loaded = json.loads(src_json.read_text(encoding="utf-8"))
            job_obj = loaded[0] if isinstance(loaded, list) else loaded
            batch_objs.append(job_obj)
        chunk_batch_json.write_text(json.dumps(batch_objs, indent=2), encoding="utf-8")

        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine=protenix "
            f"starting chunk {chunk_idx + 1}/{n_chunks} ({len(chunk_jobs)} jobs) | "
            f"progress={done_count}/{total_shard_jobs}",
            file=sys.stderr,
            flush=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=sys.stderr, stderr=sys.stderr, text=True)
        chunk_elapsed = round(time.perf_counter() - t0, 2)

        copied_in_chunk = 0
        missing_jobs: list[str] = []
        per_job_elapsed = round(chunk_elapsed / max(1, len(chunk_jobs)), 2)
        for job in chunk_jobs:
            pred_dir = chunk_out_dir / job.job_id / f"seed_{seed}" / "predictions"
            if not pred_dir.is_dir():
                matches = list(chunk_out_dir.rglob(f"{job.job_id}*sample_0.cif"))
                if matches:
                    pred_dir = matches[0].parent
            cifs0 = sorted(pred_dir.glob("*sample_0.cif")) if pred_dir.is_dir() else []
            if not cifs0:
                missing_jobs.append(job.job_id)
                continue

            job_results_dir = out_dir / "results" / "protenix" / job.job_id
            job_results_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cifs0[0], job_results_dir / f"{job.job_id}_sample_0.cif")

            confs0 = sorted(pred_dir.glob("*summary_confidence_sample_0.json"))
            if confs0:
                shutil.copy2(
                    confs0[0],
                    job_results_dir / f"{job.job_id}_summary_confidence_sample_0.json",
                )

            full0 = sorted(pred_dir.glob("*full_data_sample_0.json"))
            pae_npz_written = False
            if full0:
                extracted = extract_protenix_pae_to_npz(
                    full0[0], job_results_dir / f"pae_{job.job_id}.npz"
                )
                pae_npz_written = extracted is not None

            ckpt_file = out_dir / "checkpoints" / "protenix" / f"{job.job_id}.done.json"
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            meta = {
                "job_id": job.job_id,
                "engine": "protenix",
                "status": "completed",
                "elapsed_sec": per_job_elapsed,
                "chunk_elapsed_sec": chunk_elapsed,
                "chunk_size": len(chunk_jobs),
                "n_samples": protenix_n_samples,
                "pae_npz": pae_npz_written,
                "seed": seed,
            }
            ckpt_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            summaries.append(meta)
            copied_in_chunk += 1
            done_count += 1

        shutil.rmtree(chunk_root, ignore_errors=True)

        print(
            f"[run_cofold_screen] shard={shard_index}/{num_shards} engine=protenix "
            f"finished chunk {chunk_idx + 1}/{n_chunks}: {copied_in_chunk}/{len(chunk_jobs)} "
            f"copied in {chunk_elapsed:.1f}s | progress={done_count}/{total_shard_jobs}",
            file=sys.stderr,
            flush=True,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f"Protenix chunk {chunk_idx + 1}/{n_chunks} failed "
                f"(rc={proc.returncode}; salvaged {copied_in_chunk}/{len(chunk_jobs)} jobs)."
            )
        if missing_jobs:
            raise FileNotFoundError(
                f"Protenix chunk {chunk_idx + 1}/{n_chunks} produced no sample_0 CIF for "
                f"{len(missing_jobs)}/{len(chunk_jobs)} jobs: {missing_jobs[:5]}"
            )

    return summaries, done_count, chunk_plans


def _run_job_local(
    job: CofoldJobSpec,
    out_dir: Path,
    *,
    cache_dir: str | None,
    protenix_root: str | None,
    protenix_model: str,
    seed: int,
    diffusion_samples: int,
    protenix_n_samples: int = 5,
    recycling_steps: int,
    sampling_steps: int,
    use_msa_server: bool,
    allow_unsafe_single_seq: bool = False,
    dry_run: bool,
) -> dict[str, Any]:
    if _is_job_completed(job, out_dir, backfill_ckpt=not dry_run):
        return {"job_id": job.job_id, "engine": job.engine, "status": "skipped_cached"}

    ckpt_file = out_dir / "checkpoints" / job.engine / f"{job.job_id}.done.json"
    job_results_dir = out_dir / "results" / job.engine / job.job_id
    tmp_dir = out_dir / "tmp" / job.engine / job.job_id
    input_path = _resolve_job_input_path(job, out_dir)

    if job.engine in ENGINE_BOLTZ_CONFIGS:
        boltz_cache = cache_dir or os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz"))
        cmd = build_boltz2_cli_command(
            input_path,
            tmp_dir,
            boltz_cache,
            engine=job.engine,
            diffusion_samples=diffusion_samples,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            seed=seed,
            use_msa_server=use_msa_server,
        )
        env = os.environ.copy()
        env["BOLTZ_CACHE"] = boltz_cache
        env["PYTHONUNBUFFERED"] = "1"
    else:
        cmd = build_protenix_cli_command(
            input_path,
            tmp_dir,
            model_name=protenix_model,
            seeds=(seed,),
            n_sample=protenix_n_samples,
            use_msa=True,
            need_atom_confidence=True,
            allow_unsafe_single_seq=allow_unsafe_single_seq,
        )
        env = os.environ.copy()
        if protenix_root:
            env["PROTENIX_ROOT_DIR"] = protenix_root
        env["PYTHONUNBUFFERED"] = "1"

    if dry_run:
        return {"job_id": job.job_id, "engine": job.engine, "status": "dry_run", "cmd": cmd}

    if not input_path.is_file():
        raise FileNotFoundError(f"Missing co-fold input for {job.job_id}: {input_path}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    job_results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Co-fold job {job.job_id} ({job.engine}) failed (rc={proc.returncode}):\n"
            f"{proc.stderr[-1500:]}"
        )

    # Collect prediction artifacts into canonical `results/<engine>/<job_id>/`.
    if job.engine in ENGINE_BOLTZ_CONFIGS:
        pred_dirs = list(tmp_dir.glob("boltz_results_*/predictions/*"))
        if not pred_dirs:
            raise FileNotFoundError(f"No Boltz-2 prediction dir found under {tmp_dir}")
        for artifact in pred_dirs[0].iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, job_results_dir / artifact.name)
    else:
        pred_dirs = list(tmp_dir.glob(f"{job.job_id}/seed_{seed}/predictions"))
        if not pred_dirs:
            pred_dirs = list(tmp_dir.glob("*/seed_*/predictions"))
        if not pred_dirs:
            raise FileNotFoundError(f"No Protenix prediction dir found under {tmp_dir}")
        for artifact in pred_dirs[0].iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, job_results_dir / artifact.name)
        full0 = sorted(pred_dirs[0].glob("*full_data_sample_0.json"))
        if full0:
            extract_protenix_pae_to_npz(full0[0], job_results_dir / f"pae_{job.job_id}.npz")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    meta = {
        "job_id": job.job_id,
        "engine": job.engine,
        "status": "completed",
        "elapsed_sec": elapsed,
        "seed": seed,
    }
    ckpt_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare, run, score, and export TCR-pMHC co-folding screens."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["prepare", "run-local", "score", "rank-export"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--manifest",
        default=str(default_manifest_path()),
        help=(
            "Path to target design manifest JSON "
            "(default: TDESI_MANIFEST_PATH or ./tdesi_manifest.json)."
        ),
    )
    parser.add_argument(
        "--candidates-csv",
        default="runs/gen/designed_candidates.csv",
        help="Path to designed_candidates.csv (input for prepare/run-local/score).",
    )
    parser.add_argument(
        "--out-dir",
        default="runs/cofold",
        help="Output directory for prepared inputs, checkpoints, results, and CSVs.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target ID filter (e.g., NYESO).",
    )
    parser.add_argument(
        "--max-candidates-per-target",
        type=int,
        default=None,
        help="Optional cap per target (smoke-test / budget guardrail).",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=list(SUPPORTED_ENGINES),
        default=list(SUPPORTED_ENGINES),
        help="Co-folding engines to schedule or run.",
    )
    parser.add_argument(
        "--no-decoys",
        action="store_true",
        help="Skip unrelated HLA-A*02:01 decoy jobs (3REW/7ZUC).",
    )
    parser.add_argument(
        "--groove-only",
        action="store_true",
        help="Use truncated HLA alpha1-alpha2 groove (1-180) without B2M for fast screening.",
    )
    parser.add_argument(
        "--template-matrix",
        action="store_true",
        help="Generate 7x per-conformer template-conditioned Boltz-2 jobs for top finalists.",
    )
    parser.add_argument(
        "--template-top-k",
        type=int,
        default=20,
        help="Number of top candidates per target included in --template-matrix.",
    )
    parser.add_argument(
        "--msa-dir",
        default=None,
        help="Directory holding cached heavy/b2m MSAs and optional v_genes/ germline MSAs.",
    )
    parser.add_argument(
        "--use-msa-server",
        action="store_true",
        help=(
            "Omit `msa:` on non-peptide Boltz-2 chains lacking cached MSAs and pass "
            "`--use_msa_server` to `boltz predict` (keeps `msa: empty` for peptide chain C)."
        ),
    )
    parser.add_argument(
        "--targets-dir",
        default=None,
        help="Local cache directory containing curated target conformer .cif files.",
    )
    parser.add_argument(
        "--boltz-cache",
        default=None,
        help="Boltz-2 weights cache directory (defaults to $BOLTZ_CACHE or ~/.boltz).",
    )
    parser.add_argument(
        "--protenix-root",
        default=None,
        help="Protenix weights root directory (defaults to $PROTENIX_ROOT_DIR).",
    )
    parser.add_argument(
        "--protenix-model",
        default="protenix_base_default_v1.0.0",
        help="Protenix checkpoint name.",
    )
    parser.add_argument(
        "--protenix-chunk-size",
        type=int,
        default=25,
        help="Number of pending Protenix jobs batched per `protenix pred` call during run-local.",
    )
    parser.add_argument(
        "--protenix-n-samples",
        type=int,
        default=5,
        help="Number of diffusion samples (`-e`) per Protenix job.",
    )
    parser.add_argument(
        "--allow-unsafe-protenix-single-seq",
        action="store_true",
        help=(
            "Override the fail-fast safety guard that blocks non-ESM Protenix checkpoints "
            "without MSAs."
        ),
    )
    parser.add_argument(
        "--build-msa-cache",
        action="store_true",
        help=(
            "Verify/build exact candidate-length Protenix A3M MSAs under --msa-dir "
            "during --mode prepare."
        ),
    )
    parser.add_argument(
        "--fetch-missing-msas",
        action="store_true",
        help="Fetch missing core/germline V-gene MSAs from ColabFold API when --build-msa-cache.",
    )
    parser.add_argument("--seed", type=int, default=101, help="Random seed for inference.")
    parser.add_argument(
        "--diffusion-samples",
        type=int,
        default=1,
        help="Diffusion samples per job.",
    )
    parser.add_argument(
        "--sample-agg",
        choices=["model_0", "median", "mean"],
        default="median",
        help="Aggregation mode across diffusion samples during --mode score.",
    )
    parser.add_argument("--recycling-steps", type=int, default=3, help="Boltz-2 recycling steps.")
    parser.add_argument("--sampling-steps", type=int, default=200, help="Boltz-2 sampling steps.")
    parser.add_argument(
        "--boltz-chunk-size",
        type=int,
        default=30,
        help=(
            "Number of pending Boltz-2 YAMLs run per `boltz predict <chunk_dir>` call "
            "during --mode run-local (amortizes model weight loading)."
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard index for multi-GPU execution.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for multi-GPU execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions/commands without launching GPU binaries.",
    )
    parser.add_argument(
        "--evaluated-csv",
        default=None,
        help="Optional override path for evaluated_candidates.csv.",
    )
    parser.add_argument(
        "--all-conformer-csv",
        default=None,
        help="Optional override path for all_conformer_scores.csv.",
    )
    parser.add_argument(
        "--per-engine-json",
        default=None,
        help="Optional override path for per_engine_evaluated.json during --mode score.",
    )
    parser.add_argument(
        "--max-per-scaffold",
        type=int,
        default=8,
        help="Soft diversity cap per scaffold_id during portfolio selection.",
    )
    parser.add_argument(
        "--max-per-v-pair",
        type=int,
        default=12,
        help="Soft diversity cap per (V_alpha, V_beta) pair during portfolio selection.",
    )
    parser.add_argument(
        "--designs-out",
        "--submission-out",
        "-o",
        dest="designs_out",
        default=None,
        help=(
            "Output path for the validated design CSV "
            "(default: <out-dir>/<manifest.team_slug>_designs.csv)."
        ),
    )
    parser.add_argument(
        "--use-target-pool-multipliers",
        action="store_true",
        help=(
            "Scale --max-candidates-per-target by each target's manifest "
            "generation_multiplier during --mode prepare / run-local."
        ),
    )
    parser.add_argument(
        "--xray-evaluated-csv",
        default=None,
        help="Primary Boltz-2 X-ray evaluated_candidates.csv for multi-engine --mode rank-export.",
    )
    parser.add_argument(
        "--md-evaluated-csv",
        default=None,
        help="Optional Boltz-2 MD evaluated_candidates.csv for multi-engine --mode rank-export.",
    )
    parser.add_argument(
        "--decoy-evaluated-csv",
        default=None,
        help="Optional decoy evaluated_candidates.csv for multi-engine --mode rank-export.",
    )
    parser.add_argument(
        "--decoy-metrics-json",
        default=None,
        help="Optional stage3b_decoy_interface_metrics.json for multi-engine --mode rank-export.",
    )
    parser.add_argument(
        "--template-conformer-csv",
        default=None,
        help="Optional all_conformer_scores.csv with cofold_template rows for --mode rank-export.",
    )
    parser.add_argument(
        "--protenix-evaluated-csv",
        default=None,
        help="Optional Protenix-MSA evaluated_candidates.csv for multi-engine --mode rank-export.",
    )
    parser.add_argument(
        "--protenix-scope",
        choices=["top50", "top100", "all", "none"],
        default="top100",
        help="Rank scope within each target where Protenix-MSA re-ranking is applied.",
    )
    parser.add_argument(
        "--no-demote-cross-engine-geom-fail",
        action="store_true",
        help="Disable strict demotion of Protenix geometry failures behind passing peers.",
    )
    parser.add_argument(
        "--master-metrics-out",
        default=None,
        help="Optional output CSV path for unified multi-engine audit metrics.",
    )
    parser.add_argument(
        "--write-msa-plan",
        action="store_true",
        help="Also emit v_gene_msa_cache_plan.json during --mode prepare.",
    )
    return parser


def _serialize_per_engine_record(rec: EvaluatedCandidateRecord) -> dict[str, Any]:
    """Serialize an EvaluatedCandidateRecord for `per_engine_evaluated.json`."""
    return {
        "candidate_id": rec.candidate_id,
        "target_id": rec.target_id,
        "design_conformer_id": rec.design_conformer_id,
        "scaffold_id": rec.scaffold_id,
        "target_iptm": rec.target_iptm,
        "target_pep_tcr_iptm": rec.target_pep_tcr_iptm,
        "wt_iptm": rec.wt_iptm,
        "wt_pep_tcr_iptm": rec.wt_pep_tcr_iptm,
        "delta_iptm": rec.delta_iptm_target_minus_wt,
        "target_cdr3_pep_ipae": rec.target_cdr3_pep_ipae,
        "wt_cdr3_pep_ipae": rec.wt_cdr3_pep_ipae,
        "delta_ipae": rec.delta_ipae_wt_minus_target,
        "decoy_max_iptm": rec.decoy_max_iptm,
        "decoy_min_cdr3_pep_ipae": rec.decoy_min_cdr3_pep_ipae,
        "delta_decoy_ipae": rec.delta_decoy_ipae,
        "decoy_max_pep_tcr_iptm": rec.decoy_max_pep_tcr_iptm,
        "delta_decoy_pair_iptm": rec.delta_decoy_pair_iptm,
        "crossing_angle_deg": rec.crossing_angle_deg,
        "incident_angle_deg": rec.incident_angle_deg,
        "canonical_polarity": rec.canonical_polarity,
        "pep_contact_fraction": rec.pep_contact_fraction,
        "pep_contacts": rec.pep_contacts,
        "pep_contacts_p4_p8": rec.pep_contacts_p4_p8,
        "hydrophobic_mhc": rec.hydrophobic_mhc,
        "contacts_hla_r65": rec.contacts_hla_r65,
        "mhc_alpha1_fraction": rec.mhc_alpha1_fraction,
        "tcr_com_x_A": rec.tcr_com_x_A,
        "tcr_com_z_A": rec.tcr_com_z_A,
        "pep_hbonds": rec.pep_hbonds,
        "cdr3b_hydrophobic_frac": rec.cdr3b_hydrophobic_frac,
        "induced_fit_nearest_conformer": rec.induced_fit_nearest_conformer,
        "induced_fit_pep_rmsd": rec.induced_fit_pep_rmsd,
        "protenix_wt_iptm": rec.protenix_wt_iptm,
        "protenix_delta_iptm": rec.protenix_delta_iptm,
        "protenix_geom_pass": rec.protenix_geom_pass,
        "protenix_tier0": rec.protenix_tier0,
        "n_diffusion_samples": rec.n_diffusion_samples,
        "final_score": rec.final_score,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_design_manifest(args.manifest)
    manifest_dir = Path(args.manifest).resolve().parent
    out_dir = Path(args.out_dir)
    designs_out = (
        Path(args.designs_out)
        if args.designs_out
        else out_dir / f"{manifest.team_slug}_designs.csv"
    )
    eval_csv = (
        Path(args.evaluated_csv) if args.evaluated_csv else out_dir / "evaluated_candidates.csv"
    )
    all_conf_csv = (
        Path(args.all_conformer_csv)
        if args.all_conformer_csv
        else out_dir / "all_conformer_scores.csv"
    )
    per_engine_json = (
        Path(args.per_engine_json)
        if args.per_engine_json
        else out_dir / "per_engine_evaluated.json"
    )
    plan_path = out_dir / "cofold_jobs.json"

    if args.mode == "prepare":
        candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
        if args.targets:
            wanted = set(args.targets)
            candidates = [c for c in candidates if c.target_id in wanted]
        if args.build_msa_cache:
            if not args.msa_dir:
                raise ValueError("--build-msa-cache requires --msa-dir.")
            build_candidate_msa_cache(
                candidates,
                manifest,
                args.msa_dir,
                fetch_missing=args.fetch_missing_msas,
            )
        jobs = prepare_cofold_jobs(
            candidates,
            manifest,
            out_dir,
            engines=args.engines,
            include_decoys=not args.no_decoys,
            groove_only=args.groove_only,
            msa_dir=args.msa_dir,
            targets_dir=args.targets_dir,
            manifest_dir=manifest_dir,
            template_matrix=args.template_matrix,
            template_top_k=args.template_top_k,
            max_candidates_per_target=args.max_candidates_per_target,
            use_target_pool_multipliers=args.use_target_pool_multipliers,
            use_msa_server=args.use_msa_server,
            protenix_model=args.protenix_model,
            allow_unsafe_protenix_single_seq=args.allow_unsafe_protenix_single_seq,
        )
        if args.write_msa_plan:
            trav = sorted({c.V_alpha for c in candidates})
            trbv = sorted({c.V_beta for c in candidates})
            plan = build_v_gene_msa_cache_plan(
                trav, trbv, manifest=manifest, cache_dir=args.msa_dir or "msas"
            )
            (out_dir / "v_gene_msa_cache_plan.json").write_text(
                json.dumps(plan, indent=2), encoding="utf-8"
            )
        print(
            json.dumps(
                {
                    "mode": "prepare",
                    "n_candidates": len(candidates),
                    "n_jobs": len(jobs),
                    "engines": list(args.engines),
                    "plan_path": str(plan_path),
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "run-local":
        if not plan_path.is_file():
            candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
            if args.targets:
                wanted = set(args.targets)
                candidates = [c for c in candidates if c.target_id in wanted]
            jobs = prepare_cofold_jobs(
                candidates,
                manifest,
                out_dir,
                engines=args.engines,
                include_decoys=not args.no_decoys,
                groove_only=args.groove_only,
                msa_dir=args.msa_dir,
                targets_dir=args.targets_dir,
                manifest_dir=manifest_dir,
                template_matrix=args.template_matrix,
                template_top_k=args.template_top_k,
                max_candidates_per_target=args.max_candidates_per_target,
                use_target_pool_multipliers=args.use_target_pool_multipliers,
                use_msa_server=args.use_msa_server,
                protenix_model=args.protenix_model,
                allow_unsafe_protenix_single_seq=args.allow_unsafe_protenix_single_seq,
            )
        else:
            jobs = [j for j in _load_jobs(plan_path) if j.engine in set(args.engines)]

        if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
            raise ValueError(
                f"Invalid shard arguments: shard_index={args.shard_index}, "
                f"num_shards={args.num_shards}"
            )
        if args.boltz_chunk_size < 1:
            raise ValueError(f"--boltz-chunk-size must be >= 1, got {args.boltz_chunk_size}")
        if args.protenix_chunk_size < 1:
            raise ValueError(
                f"--protenix-chunk-size must be >= 1, got {args.protenix_chunk_size}"
            )

        shard_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard_index]
        total_shard_jobs = len(shard_jobs)
        summaries: list[dict[str, Any]] = []
        chunk_plans: list[dict[str, Any]] = []
        protenix_chunk_plans: list[dict[str, Any]] = []
        done_count = 0

        # Group Boltz-2 jobs by engine and run in chunked YAML directories.
        boltz_engines_present: list[str] = []
        for eng in args.engines:
            if eng in ENGINE_BOLTZ_CONFIGS and eng not in boltz_engines_present:
                boltz_engines_present.append(eng)
        for eng in boltz_engines_present:
            eng_jobs = [j for j in shard_jobs if j.engine == eng]
            if not eng_jobs:
                continue
            eng_summaries, done_count, eng_chunks = _run_boltz2_chunked(
                eng,
                eng_jobs,
                out_dir,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                total_shard_jobs=total_shard_jobs,
                completed_so_far=done_count,
                chunk_size=args.boltz_chunk_size,
                cache_dir=args.boltz_cache,
                seed=args.seed,
                diffusion_samples=args.diffusion_samples,
                recycling_steps=args.recycling_steps,
                sampling_steps=args.sampling_steps,
                use_msa_server=args.use_msa_server,
                dry_run=args.dry_run,
            )
            summaries.extend(eng_summaries)
            chunk_plans.extend(eng_chunks)

        # Run Protenix jobs in batched JSON chunks.
        protenix_jobs = [j for j in shard_jobs if j.engine == "protenix"]
        if protenix_jobs:
            px_summaries, done_count, px_chunks = _run_protenix_chunked(
                protenix_jobs,
                out_dir,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                total_shard_jobs=total_shard_jobs,
                completed_so_far=done_count,
                chunk_size=args.protenix_chunk_size,
                protenix_root=args.protenix_root,
                protenix_model=args.protenix_model,
                seed=args.seed,
                protenix_n_samples=args.protenix_n_samples,
                allow_unsafe_single_seq=args.allow_unsafe_protenix_single_seq,
                dry_run=args.dry_run,
            )
            summaries.extend(px_summaries)
            protenix_chunk_plans.extend(px_chunks)

        # Run any remaining non-Boltz, non-Protenix jobs per job with checkpointing.
        other_jobs = [
            j for j in shard_jobs if j.engine not in ENGINE_BOLTZ_CONFIGS and j.engine != "protenix"
        ]
        for job in other_jobs:
            meta = _run_job_local(
                job,
                out_dir,
                cache_dir=args.boltz_cache,
                protenix_root=args.protenix_root,
                protenix_model=args.protenix_model,
                seed=args.seed,
                diffusion_samples=args.diffusion_samples,
                protenix_n_samples=args.protenix_n_samples,
                recycling_steps=args.recycling_steps,
                sampling_steps=args.sampling_steps,
                use_msa_server=args.use_msa_server,
                allow_unsafe_single_seq=args.allow_unsafe_protenix_single_seq,
                dry_run=args.dry_run,
            )
            summaries.append(meta)
            if meta["status"] in ("completed", "skipped_cached"):
                done_count += 1
                if not args.dry_run:
                    print(
                        f"[run_cofold_screen] shard={args.shard_index}/{args.num_shards} "
                        f"engine={job.engine} job={job.job_id} status={meta['status']} | "
                        f"progress={done_count}/{total_shard_jobs}",
                        file=sys.stderr,
                        flush=True,
                    )

        n_chunks_by_engine: dict[str, int] = {}
        for cp in chunk_plans:
            eng = str(cp["engine"])
            n_chunks_by_engine[eng] = n_chunks_by_engine.get(eng, 0) + 1

        output_summary: dict[str, Any] = {
            "mode": "run-local",
            "shard": f"{args.shard_index}/{args.num_shards}",
            "n_shard_jobs": total_shard_jobs,
            "boltz_chunk_size": args.boltz_chunk_size,
            "protenix_chunk_size": args.protenix_chunk_size,
            "protenix_n_samples": args.protenix_n_samples,
            "n_boltz_chunks_by_engine": n_chunks_by_engine,
            "n_protenix_chunks": len(protenix_chunk_plans),
            "completed": sum(1 for s in summaries if s["status"] == "completed"),
            "skipped_cached": sum(1 for s in summaries if s["status"] == "skipped_cached"),
            "dry_run": args.dry_run,
        }
        if args.dry_run:
            output_summary["planned_chunks"] = chunk_plans[:6]
            output_summary["planned_protenix_chunks"] = protenix_chunk_plans[:6]
        print(json.dumps(output_summary, indent=2))
        return 0

    if args.mode == "score":
        candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
        if args.targets:
            wanted = set(args.targets)
            candidates = [c for c in candidates if c.target_id in wanted]
        jobs = _load_jobs(plan_path)
        if args.engines:
            wanted_engines = set(args.engines)
            jobs = [j for j in jobs if j.engine in wanted_engines]
        evaluated, all_conf_rows = score_completed_jobs(
            jobs,
            candidates,
            out_dir / "results",
            manifest,
            targets_dir=args.targets_dir,
            manifest_dir=manifest_dir,
            sample_agg=args.sample_agg,
        )
        write_records_csv(evaluated, eval_csv, EVALUATED_CANDIDATE_COLUMNS)
        if all_conf_rows:
            write_records_csv(all_conf_rows, all_conf_csv, ALL_CONFORMER_SCORE_COLUMNS)

        per_engine_eval: dict[str, list[dict[str, Any]]] = {}
        engines_present = sorted({j.engine for j in jobs})
        if len(engines_present) == 1:
            per_engine_eval[engines_present[0]] = [
                _serialize_per_engine_record(r) for r in evaluated
            ]
        else:
            for eng in engines_present:
                eng_jobs = [j for j in jobs if j.engine == eng]
                eng_eval, _ = score_completed_jobs(
                    eng_jobs,
                    candidates,
                    out_dir / "results",
                    manifest,
                    targets_dir=args.targets_dir,
                    manifest_dir=manifest_dir,
                    sample_agg=args.sample_agg,
                )
                per_engine_eval[eng] = [_serialize_per_engine_record(r) for r in eng_eval]
        per_engine_json.parent.mkdir(parents=True, exist_ok=True)
        per_engine_json.write_text(json.dumps(per_engine_eval, indent=2) + "\n", encoding="utf-8")

        print(
            json.dumps(
                {
                    "mode": "score",
                    "n_evaluated": len(evaluated),
                    "n_conformer_scores": len(all_conf_rows),
                    "n_by_engine": {eng: len(rows) for eng, rows in per_engine_eval.items()},
                    "evaluated_csv": str(eval_csv),
                    "all_conformer_csv": str(all_conf_csv) if all_conf_rows else None,
                    "per_engine_evaluated_json": str(per_engine_json),
                },
                indent=2,
            )
        )
        return 0

    # mode == "rank-export"
    if args.xray_evaluated_csv:
        xray_records = read_records_csv(
            args.xray_evaluated_csv, EvaluatedCandidateRecord, CORE_EVALUATED_COLUMNS
        )
        md_records = (
            read_records_csv(
                args.md_evaluated_csv, EvaluatedCandidateRecord, CORE_EVALUATED_COLUMNS
            )
            if args.md_evaluated_csv
            else []
        )
        decoy_records = (
            read_records_csv(
                args.decoy_evaluated_csv, EvaluatedCandidateRecord, CORE_EVALUATED_COLUMNS
            )
            if args.decoy_evaluated_csv
            else None
        )
        decoy_metrics_by_id = (
            json.loads(Path(args.decoy_metrics_json).read_text(encoding="utf-8"))
            if args.decoy_metrics_json
            else None
        )
        template_rows = (
            read_records_csv(
                args.template_conformer_csv, AllConformerScoreRecord, CORE_ALL_CONFORMER_COLUMNS
            )
            if args.template_conformer_csv
            else None
        )
        protenix_records = (
            read_records_csv(
                args.protenix_evaluated_csv, EvaluatedCandidateRecord, CORE_EVALUATED_COLUMNS
            )
            if args.protenix_evaluated_csv
            else None
        )
        if args.targets:
            wanted = set(args.targets)
            xray_records = [r for r in xray_records if r.target_id in wanted]
            md_records = [r for r in md_records if r.target_id in wanted]
            if decoy_records is not None:
                decoy_records = [r for r in decoy_records if r.target_id in wanted]
            if template_rows is not None:
                template_rows = [r for r in template_rows if r.target_id in wanted]
            if protenix_records is not None:
                protenix_records = [r for r in protenix_records if r.target_id in wanted]

        me_cfg = MultiEngineScoringConfig(
            demote_cross_engine_geom_fail=not args.no_demote_cross_engine_geom_fail,
            protenix_rerank_scope=args.protenix_scope,
        )
        merged, meta_by_id = merge_multi_engine_records(
            xray_records,
            md_records,
            decoy_records=decoy_records,
            decoy_metrics_by_id=decoy_metrics_by_id,
            template_rows=template_rows,
            protenix_records=protenix_records,
            gates=manifest.geometry_gates,
            config=me_cfg,
        )
        ranked = select_multi_engine_portfolio(
            merged,
            manifest,
            meta_by_id=meta_by_id,
            config=me_cfg,
            max_per_scaffold=args.max_per_scaffold,
            max_per_v_pair=args.max_per_v_pair,
        )
        if args.master_metrics_out:
            master_path = Path(args.master_metrics_out)
            master_path.parent.mkdir(parents=True, exist_ok=True)
            extra_cols = (
                "portfolio_tier",
                "portfolio_tier_label",
                "xray_tier",
                "md_tier",
                "xray_score",
                "md_score",
                "decoy_evaluated",
                "decoy_score",
                "template_score",
                "template_delta_iptm",
                "dual_t0",
                "boltz_score",
                "protenix_evaluated",
                "protenix_bonus",
            )
            fieldnames = list(EVALUATED_CANDIDATE_COLUMNS) + list(extra_cols)
            with master_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                for rec in ranked:
                    row = rec.to_csv_row()
                    meta = meta_by_id.get(rec.candidate_id, {})
                    for col in extra_cols:
                        val = meta.get(col)
                        if val is None:
                            row[col] = ""
                        elif isinstance(val, bool):
                            row[col] = "true" if val else "false"
                        elif isinstance(val, float):
                            row[col] = f"{val:.6g}"
                        else:
                            row[col] = str(val)
                    writer.writerow(row)
        out_csv, report = export_validated_designs(
            ranked,
            manifest,
            designs_out,
            evaluated_csv_path=Path(args.evaluated_csv) if args.evaluated_csv else None,
        )
        print(report.format_text())
        print(f"Designs written to: {out_csv}")
        return 0 if report.is_valid else 1

    records = read_records_csv(eval_csv, EvaluatedCandidateRecord, CORE_EVALUATED_COLUMNS)
    if args.targets:
        wanted = set(args.targets)
        records = [r for r in records if r.target_id in wanted]
    ranked = select_ranked_portfolio(
        records,
        manifest,
        max_per_scaffold=args.max_per_scaffold,
        max_per_v_pair=args.max_per_v_pair,
    )
    out_csv, report = export_validated_designs(
        ranked,
        manifest,
        designs_out,
        evaluated_csv_path=eval_csv,
    )
    print(report.format_text())
    print(f"Designs written to: {out_csv}")
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
