"""Modal workflow for multi-seed pMHC ensemble generation using Boltz-2 (MIT license).

Generates all-atom pMHC predictions per target across both:
  - `boltz2_xray` (5 seeds x 5 samples, method="x-ray diffraction", step_scale=1.5)
  - `boltz2_md`   (5 seeds x 5 samples, method="md", step_scale=1.2)
using cached (or automatically ColabFold-fetched) paired+unpaired HLA/B2M MSAs.

Run via:
    tdesi modal pmhc-boltz2 \\
      --run-name nyeso-pmhc \\
      --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \\
      --local-out-dir runs/nyeso/pmhc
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
    RUNS_VOLUME_NAME,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_tdesi_context,
)
from tdesi.modal_apps.pmhc_defaults import (
    HLA_A0201_HEAVY,
    HUMAN_B2M,
    MODAL_GPU_RATE_PER_SEC,
    parse_peptide_targets,
)
from tdesi.modal_apps.structure_utils import a3m_to_boltz_csv, normalize_pmhc_cif_str
from tdesi.pipelines.msa_cache import ensure_pmhc_msa_files, format_a3m

app = modal.App("tdesi-pmhc-boltz2")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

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

BOLTZ_CACHE_DIR = f"{WEIGHTS_MOUNT_PATH}/boltz"


def _extract_pep_mhc_pae(
    npz_path: Path, n_heavy: int = 275, n_b2m: int = 99, n_pep: int = 9
) -> dict[str, float | None]:
    import numpy as np

    if not npz_path.is_file():
        return {"pae_pep_mhc": None, "pae_mhc_pep": None, "pae_pep_mean": None}
    data = np.load(npz_path)
    key = "pae" if "pae" in data.files else data.files[0]
    pae = np.asarray(data[key], dtype=np.float64)
    n_tot = n_heavy + n_b2m + n_pep
    if pae.shape[0] < n_tot or pae.shape[1] < n_tot:
        return {"pae_pep_mhc": None, "pae_mhc_pep": None, "pae_pep_mean": None}
    mhc_end = n_heavy + n_b2m
    pep_sl = slice(mhc_end, mhc_end + n_pep)
    mhc_sl = slice(0, mhc_end)
    return {
        "pae_pep_mhc": round(float(np.mean(pae[pep_sl, mhc_sl])), 4),
        "pae_mhc_pep": round(float(np.mean(pae[mhc_sl, pep_sl])), 4),
        "pae_pep_mean": round(float(np.mean(pae[pep_sl, pep_sl])), 4),
    }


@app.function(
    image=boltz2_image,
    gpu=GPU_FOLD,  # L40S 48GB
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_boltz2_ensemble(
    targets: list[dict[str, Any]],
    msa_files: dict[str, str],
    run_name: str = "tdesi-pmhc-boltz2",
    xray_seeds: list[int] | None = None,
    md_seeds: list[int] | None = None,
    diffusion_samples: int = 5,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    modes: list[str] | None = None,
    write_metadata: bool = True,
) -> dict[str, Any]:
    """Run Boltz-2 xray and md ensembles on GPU using precomputed ColabFold MSAs."""
    import torch
    from boltz.data.parse.csv import parse_csv

    t_total_start = time.perf_counter()
    Path(BOLTZ_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    weights_precached = (Path(BOLTZ_CACHE_DIR) / "boltz2_conf.ckpt").exists()

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    if xray_seeds is None:
        xray_seeds = [101, 102, 103, 104, 105]
    if md_seeds is None:
        md_seeds = [201, 202, 203, 204, 205]

    work_root = Path("/tmp/boltz2_work")
    shutil.rmtree(work_root, ignore_errors=True)
    msa_dir = work_root / "msas"
    msa_dir.mkdir(parents=True, exist_ok=True)

    # Convert precomputed A3Ms to Boltz-2 CSV format (key,sequence) and verify via Boltz's parser
    heavy_csv_txt, heavy_msa_stats = a3m_to_boltz_csv(
        msa_files["heavy_paired.a3m"], msa_files["heavy_unpaired.a3m"], max_total=8192
    )
    b2m_csv_txt, b2m_msa_stats = a3m_to_boltz_csv(
        msa_files["b2m_paired.a3m"], msa_files["b2m_unpaired.a3m"], max_total=8192
    )
    heavy_csv_path = msa_dir / "heavy.csv"
    b2m_csv_path = msa_dir / "b2m.csv"
    heavy_csv_path.write_text(heavy_csv_txt, encoding="utf-8")
    b2m_csv_path.write_text(b2m_csv_txt, encoding="utf-8")

    parsed_h = parse_csv(heavy_csv_path)
    parsed_b = parse_csv(b2m_csv_path)
    print(
        f"[Boltz-2] Verified Boltz CSV MSA parser: "
        f"Heavy sequences={len(parsed_h.sequences)} ({heavy_msa_stats}), "
        f"B2M sequences={len(parsed_b.sequences)} ({b2m_msa_stats})",
        flush=True,
    )

    mode_configs = [
        {
            "tool_id": "boltz2_xray",
            "method": "x-ray diffraction",
            "step_scale": 1.5,
            "num_subsampled_msa": 1024,
            "seeds": xray_seeds,
        },
        {
            "tool_id": "boltz2_md",
            "method": "md",
            "step_scale": 1.2,
            "num_subsampled_msa": 512,
            "seeds": md_seeds,
        },
    ]
    if modes is not None:
        mode_configs = [c for c in mode_configs if c["tool_id"] in modes]

    all_mode_summaries: dict[str, Any] = {}
    env = os.environ.copy()
    env["BOLTZ_CACHE"] = BOLTZ_CACHE_DIR
    env["PYTHONUNBUFFERED"] = "1"

    for cfg in mode_configs:
        tool_id = cfg["tool_id"]
        t_mode_start = time.perf_counter()
        per_target_samples: dict[str, list[dict[str, Any]]] = {t["id"]: [] for t in targets}

        yaml_dir = work_root / f"yamls_{tool_id}"
        yaml_dir.mkdir(parents=True, exist_ok=True)
        for t in targets:
            tid = t["id"]
            pep = t["peptide"]
            (Path(RUNS_MOUNT_PATH) / run_name / "raw" / tool_id / tid).mkdir(
                parents=True, exist_ok=True
            )
            yaml_path = yaml_dir / f"{tid}.yaml"
            yaml_content = (
                "version: 1\n"
                "sequences:\n"
                "  - protein:\n"
                "      id: A\n"
                f"      sequence: {HLA_A0201_HEAVY}\n"
                f"      msa: {heavy_csv_path}\n"
                "  - protein:\n"
                "      id: B\n"
                f"      sequence: {HUMAN_B2M}\n"
                f"      msa: {b2m_csv_path}\n"
                "  - protein:\n"
                "      id: C\n"
                f"      sequence: {pep}\n"
                "      msa: empty\n"
            )
            yaml_path.write_text(yaml_content, encoding="utf-8")

        for s_idx, seed in enumerate(cfg["seeds"]):
            t_seed = time.perf_counter()
            out_seed_dir = work_root / f"out_{tool_id}_seed{seed}"
            shutil.rmtree(out_seed_dir, ignore_errors=True)
            out_seed_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                "boltz",
                "predict",
                str(yaml_dir),
                "--out_dir",
                str(out_seed_dir),
                "--cache",
                BOLTZ_CACHE_DIR,
                "--model",
                "boltz2",
                "--method",
                cfg["method"],
                "--diffusion_samples",
                str(diffusion_samples),
                "--max_parallel_samples",
                str(diffusion_samples),
                "--recycling_steps",
                str(recycling_steps),
                "--sampling_steps",
                str(sampling_steps),
                "--step_scale",
                str(cfg["step_scale"]),
                "--subsample_msa",
                "--num_subsampled_msa",
                str(cfg["num_subsampled_msa"]),
                "--seed",
                str(seed),
                "--write_full_pae",
                "--output_format",
                "mmcif",
                "--num_workers",
                "2",
                "--override",
            ]
            tids_str = ",".join(t["id"] for t in targets)
            print(
                f"[{tool_id}] Running [{tids_str}] seed={seed} "
                f"({s_idx + 1}/{len(cfg['seeds'])})...",
                flush=True,
            )
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout[-2000:], flush=True)
                print(proc.stderr[-2000:], flush=True)
                raise RuntimeError(
                    f"boltz predict failed for {tool_id} seed={seed}: rc={proc.returncode}"
                )
            if s_idx == 0:
                weights_vol.commit()

            for t in targets:
                tid = t["id"]
                pep = t["peptide"]
                raw_target_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / tool_id / tid
                pred_subdirs = list(out_seed_dir.glob(f"boltz_results_*/predictions/{tid}"))
                if not pred_subdirs:
                    raise FileNotFoundError(
                        f"Missing Boltz predictions for {tid} in {out_seed_dir}"
                    )
                pred_dir = pred_subdirs[0]
                cif_files = sorted(pred_dir.glob("*_model_*.cif"))
                if len(cif_files) != diffusion_samples:
                    raise RuntimeError(
                        f"Expected {diffusion_samples} CIFs in {pred_dir}, found {len(cif_files)}"
                    )

                for k, cif_file in enumerate(cif_files):
                    stem_parts = cif_file.stem.split("_model_")
                    model_idx = stem_parts[-1] if len(stem_parts) > 1 else str(k)
                    conf_file = pred_dir / f"confidence_{cif_file.name.replace('.cif', '.json')}"
                    pae_file = pred_dir / f"pae_{cif_file.name.replace('.cif', '.npz')}"

                    raw_cif_str = cif_file.read_text(encoding="utf-8")
                    norm_cif_str, norm_info = normalize_pmhc_cif_str(
                        raw_cif_str, pep, fmt="mmcif", copy_index=0
                    )
                    out_name = f"seed{seed}_sample{k}.cif"
                    (raw_target_dir / out_name).write_text(norm_cif_str, encoding="utf-8")

                    conf = (
                        json.loads(conf_file.read_text(encoding="utf-8"))
                        if conf_file.is_file()
                        else {}
                    )
                    pae_stats = _extract_pep_mhc_pae(
                        pae_file,
                        n_heavy=len(HLA_A0201_HEAVY),
                        n_b2m=len(HUMAN_B2M),
                        n_pep=len(pep),
                    )
                    global_plddt = conf.get("complex_plddt")
                    if global_plddt is not None and global_plddt <= 1.5:
                        global_plddt = round(float(global_plddt) * 100.0, 3)

                    rec = {
                        "sample_id": f"seed{seed}_sample{k}",
                        "file": out_name,
                        "seed": seed,
                        "sample_idx": k,
                        "boltz_rank": int(model_idx) if model_idx.isdigit() else k,
                        "method": cfg["method"],
                        "step_scale": cfg["step_scale"],
                        "num_subsampled_msa": cfg["num_subsampled_msa"],
                        "ranking_score": conf.get("confidence_score"),
                        "ptm": conf.get("ptm"),
                        "iptm": conf.get("iptm"),
                        "protein_iptm": conf.get("protein_iptm"),
                        "global_plddt": norm_info["ca_bfactor_all"] or global_plddt,
                        "peptide_plddt": norm_info["ca_bfactor_pep"],
                        "chains_present": conf.get("chains_ptm"),
                        **pae_stats,
                    }
                    per_target_samples[tid].append(rec)

            shutil.rmtree(out_seed_dir, ignore_errors=True)
            dt_seed = time.perf_counter() - t_seed
            print(
                f"[{tool_id}] seed={seed} finished all {len(targets)} targets in {dt_seed:.1f}s.",
                flush=True,
            )

        mode_targets_meta = {
            t["id"]: {
                "peptide": t["peptide"],
                "n_samples": len(per_target_samples[t["id"]]),
                "samples": per_target_samples[t["id"]],
            }
            for t in targets
        }

        t_mode_elapsed = time.perf_counter() - t_mode_start
        gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FOLD]
        tool_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / tool_id
        tool_meta = {
            "tool": tool_id,
            "model_name": "boltz2",
            "training_cutoff": "2023-06-01",
            "includes_b2m": True,
            "uses_msa": True,
            "method_conditioning": cfg["method"],
            "step_scale": cfg["step_scale"],
            "num_subsampled_msa": cfg["num_subsampled_msa"],
            "seeds": cfg["seeds"],
            "diffusion_samples_per_seed": diffusion_samples,
            "recycling_steps": recycling_steps,
            "sampling_steps": sampling_steps,
            "msa_stats": {"heavy": heavy_msa_stats, "b2m": b2m_msa_stats},
            "gpu": gpu_info,
            "gpu_tier": GPU_FOLD,
            "gpu_rate_usd_per_sec": gpu_rate,
            "weights_precached": weights_precached,
            "elapsed_sec": round(t_mode_elapsed, 2),
            "estimated_cost_usd": round(t_mode_elapsed * gpu_rate, 4),
            "targets": mode_targets_meta,
        }
        if write_metadata:
            (tool_dir / "metadata.json").write_text(
                json.dumps(tool_meta, indent=2), encoding="utf-8"
            )
        all_mode_summaries[tool_id] = tool_meta

    t_total = time.perf_counter() - t_total_start
    weights_vol.commit()
    runs_vol.commit()
    print(
        f"[Boltz-2] Completed {list(all_mode_summaries)} in {t_total:.1f}s total | "
        f"CUDA max VRAM: {round(torch.cuda.max_memory_allocated() / (1024**3), 2)} GB",
        flush=True,
    )
    return {"total_elapsed_sec": round(t_total, 2), "modes": all_mode_summaries}


@app.local_entrypoint()
def main(
    run_name: str = "tdesi-pmhc-boltz2",
    peptides: str = "",
    targets_json: str = "",
    msa_dir: str = "runs/msa_cache",
    local_out_dir: str = "",
    diffusion_samples: int = 5,
    download_structures: bool = True,
) -> None:
    targets = parse_peptide_targets(peptides, targets_json=targets_json)
    core_recs, _ = ensure_pmhc_msa_files(
        HLA_A0201_HEAVY,
        HUMAN_B2M,
        msa_dir,
        fetch_missing=True,
    )
    msa_files = {fn: format_a3m(recs) for fn, recs in core_recs.items()}
    mode_results = list(
        run_boltz2_ensemble.starmap(
            [
                (
                    targets,
                    msa_files,
                    run_name,
                    None,
                    None,
                    diffusion_samples,
                    3,
                    200,
                    ["boltz2_xray"],
                ),
                (
                    targets,
                    msa_files,
                    run_name,
                    None,
                    None,
                    diffusion_samples,
                    3,
                    200,
                    ["boltz2_md"],
                ),
            ]
        )
    )
    all_modes: dict[str, Any] = {}
    for res in mode_results:
        all_modes.update(res["modes"])

    out_local = Path(local_out_dir) if local_out_dir.strip() else Path("runs") / run_name / "raw"
    for tool_id, meta in all_modes.items():
        tdir = out_local / tool_id
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if download_structures:
            subprocess.run(
                [
                    "modal",
                    "volume",
                    "get",
                    "--force",
                    RUNS_VOLUME_NAME,
                    f"{run_name}/raw/{tool_id}",
                    str(out_local),
                ],
                check=False,
            )
    print(
        json.dumps(
            {
                m: {
                    "elapsed_sec": d["elapsed_sec"],
                    "estimated_cost_usd": d["estimated_cost_usd"],
                    "n_samples": {k: v["n_samples"] for k, v in d["targets"].items()},
                }
                for m, d in all_modes.items()
            },
            indent=2,
        )
    )
