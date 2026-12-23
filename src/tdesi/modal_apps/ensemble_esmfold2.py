"""Modal workflow for multi-seed pMHC ensemble generation with ESMFold2.1 on L4 GPUs.

Generates all-atom pMHC predictions per target (10 seeds x 5 diffusion samples)
using biohub/ESMFold2.1 on NVIDIA L4 (24 GB VRAM, Ada Lovelace SM 8.9 FP8).

Run via:
    tdesi modal pmhc-esmfold2 \\
      --run-name nyeso-pmhc \\
      --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \\
      --local-out-dir runs/nyeso/pmhc
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FAST,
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
from tdesi.modal_apps.structure_utils import normalize_pmhc_cif_str

app = modal.App("tdesi-pmhc-esmfold2")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

esmfold2_image = with_tdesi_context(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "curl", "build-essential")
    .pip_install("esm>=3.5.0", "gemmi")
)

HF_CACHE_DIR = f"{WEIGHTS_MOUNT_PATH}/hf_cache"
MODEL_ID = "biohub/ESMFold2.1"


@app.function(
    image=esmfold2_image,
    gpu=GPU_FAST,  # L4 24GB SM89 native FP8
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_esmfold2_ensemble(
    targets: list[dict[str, Any]],
    run_name: str = "tdesi-pmhc-esmfold2",
    seeds: list[int] | None = None,
    num_loops: int = 20,
    num_sampling_steps: int = 200,
    num_diffusion_samples: int = 5,
    write_metadata: bool = True,
) -> dict[str, Any]:
    """Run biohub/ESMFold2.1 10 seeds x 5 samples on L4 GPU."""
    import torch
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        ProteinInput,
        StructurePredictionInput,
    )

    t_total_start = time.perf_counter()
    os.environ["HF_HOME"] = HF_CACHE_DIR
    os.environ["HF_HUB_CACHE"] = f"{HF_CACHE_DIR}/hub"
    Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = list(range(10))

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    cache_marker = Path(HF_CACHE_DIR) / "hub" / f"models--{MODEL_ID.replace('/', '--')}"
    weights_precached = cache_marker.exists()

    t_load_start = time.perf_counter()
    print(f"[ESMFold2.1] Loading {MODEL_ID} on {gpu_info}...", flush=True)
    model = EsmFold2Model.from_pretrained(MODEL_ID, device="cuda").eval()
    try:
        model.set_kernel_backend("fused")
        kernel_backend = "fused"
    except Exception as exc:
        print(f"[ESMFold2.1] Fused backend unavailable ({exc}); using default.", flush=True)
        kernel_backend = "default"
    t_load_elapsed = time.perf_counter() - t_load_start
    weights_vol.commit()

    builder = ESMFold2InputBuilder()
    targets_meta: dict[str, Any] = {}
    t_infer_start = time.perf_counter()

    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        raw_tdir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "esmfold2" / tid
        raw_tdir.mkdir(parents=True, exist_ok=True)
        samples_meta: list[dict[str, Any]] = []

        spi = StructurePredictionInput(
            sequences=[
                ProteinInput(id="A", sequence=HLA_A0201_HEAVY),
                ProteinInput(id="B", sequence=HUMAN_B2M),
                ProteinInput(id="C", sequence=pep),
            ]
        )

        for seed in seeds:
            t_seed = time.perf_counter()
            with torch.inference_mode():
                fold_out = builder.fold(
                    model,
                    spi,
                    num_loops=num_loops,
                    num_sampling_steps=num_sampling_steps,
                    num_diffusion_samples=num_diffusion_samples,
                    seed=seed,
                    complex_id=f"{tid}_s{seed}",
                )
            samples = fold_out if isinstance(fold_out, list) else [fold_out]
            for k, s in enumerate(samples):
                ptm = float(s.ptm) if s.ptm is not None else 0.0
                iptm = float(s.iptm) if s.iptm is not None else 0.0
                rank_score = 0.8 * iptm + 0.2 * ptm
                plddt_arr = (
                    s.plddt.float().cpu().numpy()
                    if hasattr(s.plddt, "cpu")
                    else s.plddt
                )
                global_plddt = float(plddt_arr.mean())
                if global_plddt <= 1.5:
                    global_plddt *= 100.0

                raw_cif = s.complex.to_mmcif()
                norm_cif, norm_info = normalize_pmhc_cif_str(
                    raw_cif, pep, fmt="mmcif", copy_index=0
                )
                out_name = f"seed{seed}_sample{k}.cif"
                (raw_tdir / out_name).write_text(norm_cif, encoding="utf-8")

                samples_meta.append(
                    {
                        "sample_id": f"seed{seed}_sample{k}",
                        "file": out_name,
                        "seed": seed,
                        "sample_idx": k,
                        "ranking_score": round(rank_score, 4),
                        "ptm": round(ptm, 4),
                        "iptm": round(iptm, 4),
                        "global_plddt": norm_info["ca_bfactor_all"] or round(global_plddt, 3),
                        "peptide_plddt": norm_info["ca_bfactor_pep"],
                    }
                )
            print(
                f"[ESMFold2.1] {tid} seed={seed} ({len(samples)} samples) in "
                f"{time.perf_counter() - t_seed:.1f}s",
                flush=True,
            )

        targets_meta[tid] = {
            "peptide": pep,
            "n_samples": len(samples_meta),
            "samples": samples_meta,
        }

    t_infer_elapsed = time.perf_counter() - t_infer_start
    t_total = time.perf_counter() - t_total_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FAST]

    tool_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "esmfold2"
    meta = {
        "tool": "esmfold2",
        "model_name": MODEL_ID,
        "training_cutoff": "2021-09-30",
        "includes_b2m": True,
        "uses_msa": False,
        "kernel_backend": kernel_backend,
        "seeds": seeds,
        "num_loops": num_loops,
        "num_sampling_steps": num_sampling_steps,
        "num_diffusion_samples": num_diffusion_samples,
        "gpu": gpu_info,
        "gpu_tier": GPU_FAST,
        "peak_vram_gb": peak_vram_gb,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "model_load_sec": round(t_load_elapsed, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "elapsed_sec": round(t_total, 2),
        "estimated_cost_usd": round(t_total * gpu_rate, 4),
        "targets": targets_meta,
    }
    if write_metadata:
        (tool_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    runs_vol.commit()
    return meta


@app.local_entrypoint()
def main(
    run_name: str = "tdesi-pmhc-esmfold2",
    peptides: str = "",
    targets_json: str = "",
    local_out_dir: str = "",
    num_diffusion_samples: int = 5,
    download_structures: bool = True,
) -> None:
    targets = parse_peptide_targets(peptides, targets_json=targets_json)
    seed_chunks = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    chunk_metas = list(
        run_esmfold2_ensemble.starmap(
            [(targets, run_name, sc, 20, 200, num_diffusion_samples, False) for sc in seed_chunks]
        )
    )
    merged = dict(chunk_metas[0])
    merged["seeds"] = [s for sc in seed_chunks for s in sc]
    merged["model_load_sec"] = round(max(m["model_load_sec"] for m in chunk_metas), 2)
    merged["peak_vram_gb"] = round(max(m["peak_vram_gb"] for m in chunk_metas), 2)
    merged["inference_sec"] = round(sum(m["inference_sec"] for m in chunk_metas), 2)
    merged["elapsed_sec"] = round(sum(m["elapsed_sec"] for m in chunk_metas), 2)
    merged["estimated_cost_usd"] = round(sum(m["estimated_cost_usd"] for m in chunk_metas), 4)
    merged["n_workers"] = len(chunk_metas)
    merged_targets: dict[str, Any] = {}
    for t in targets:
        tid = t["id"]
        all_samples = [s for m in chunk_metas for s in m["targets"][tid]["samples"]]
        all_samples.sort(key=lambda x: (int(x["seed"]), int(x["sample_idx"])))
        merged_targets[tid] = {
            "peptide": t["peptide"],
            "n_samples": len(all_samples),
            "samples": all_samples,
        }
    merged["targets"] = merged_targets

    out_base = Path(local_out_dir) if local_out_dir.strip() else Path("runs") / run_name / "raw"
    out_local = out_base / "esmfold2"
    out_local.mkdir(parents=True, exist_ok=True)
    meta_path = out_local / "metadata.json"
    meta_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    subprocess.run(
        [
            "modal",
            "volume",
            "put",
            "-f",
            RUNS_VOLUME_NAME,
            str(meta_path),
            f"{run_name}/raw/esmfold2/metadata.json",
        ],
        check=True,
    )
    if download_structures:
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                "--force",
                RUNS_VOLUME_NAME,
                f"{run_name}/raw/esmfold2",
                str(out_base),
            ],
            check=False,
        )
    print(json.dumps({k: v for k, v in merged.items() if k != "targets"}, indent=2))
