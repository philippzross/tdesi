"""Modal workflow for multi-seed pMHC ensemble generation using Protenix (v1.0.0).

Generates all-atom pMHC predictions per target (10 seeds x 5 diffusion samples):
  - Seeds 101..105 (25 samples): full paired+unpaired ColabFold MSAs (`msa_mode="full"`)
  - Seeds 106..110 (25 samples): per-seed subsampled MSAs (`msa_mode="subsampled_512"`)

Run via:
    tdesi modal pmhc-protenix \\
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
from tdesi.modal_apps.structure_utils import normalize_pmhc_cif_str, subsample_a3m_records
from tdesi.pipelines.msa_cache import ensure_pmhc_msa_files, format_a3m

app = modal.App("tdesi-pmhc-protenix")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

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

PROTENIX_ROOT = f"{WEIGHTS_MOUNT_PATH}/protenix"
DEFAULT_MODEL_NAME = "protenix_base_default_v1.0.0"


def _write_jobs_json(
    targets: list[dict[str, Any]],
    msa_dir: Path,
    h_unpaired: Path,
    h_paired: Path,
    b_unpaired: Path,
    b_paired: Path,
    json_path: Path,
) -> None:
    jobs = []
    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        pep_a3m = msa_dir / f"pep_{tid}.a3m"
        pep_a3m.write_text(f">query\n{pep}\n", encoding="utf-8")
        jobs.append(
            {
                "name": tid,
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": HLA_A0201_HEAVY,
                            "count": 1,
                            "id": ["A"],
                            "unpairedMsaPath": str(h_unpaired),
                            "pairedMsaPath": str(h_paired),
                        }
                    },
                    {
                        "proteinChain": {
                            "sequence": HUMAN_B2M,
                            "count": 1,
                            "id": ["B"],
                            "unpairedMsaPath": str(b_unpaired),
                            "pairedMsaPath": str(b_paired),
                        }
                    },
                    {
                        "proteinChain": {
                            "sequence": pep,
                            "count": 1,
                            "id": ["C"],
                            "unpairedMsaPath": str(pep_a3m),
                            "pairedMsaPath": str(pep_a3m),
                        }
                    },
                ],
            }
        )
    json_path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


@app.function(
    image=protenix_image,
    gpu=GPU_FOLD,  # L40S 48GB
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_protenix_ensemble(
    targets: list[dict[str, Any]],
    msa_files: dict[str, str],
    run_name: str = "tdesi-pmhc-protenix",
    model_name: str = DEFAULT_MODEL_NAME,
    full_seeds: list[int] | None = None,
    subsampled_seeds: list[int] | None = None,
    n_sample: int = 5,
    write_metadata: bool = True,
) -> dict[str, Any]:
    """Run 10 seeds x 5 samples (5 full-MSA + 5 subsampled-MSA) on L40S GPU."""
    t_total_start = time.perf_counter()
    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = PROTENIX_ROOT
    env["PYTHONUNBUFFERED"] = "1"
    Path(PROTENIX_ROOT).mkdir(parents=True, exist_ok=True)

    if full_seeds is None:
        full_seeds = [101, 102, 103, 104, 105]
    if subsampled_seeds is None:
        subsampled_seeds = [106, 107, 108, 109, 110]

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    work_dir = Path("/tmp/protenix_ensemble")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(PROTENIX_ROOT) / "checkpoint" / f"{model_name}.pt"
    weights_precached = ckpt_path.exists()

    # Build batch list: one batch with full MSAs across full_seeds, plus one per subsampled seed
    batches: list[dict[str, Any]] = []
    if full_seeds:
        full_msa_dir = work_dir / "msa_full"
        full_msa_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in msa_files.items():
            (full_msa_dir / fname).write_text(content, encoding="utf-8")
        full_json = work_dir / "inputs_full.json"
        _write_jobs_json(
            targets,
            full_msa_dir,
            full_msa_dir / "heavy_unpaired.a3m",
            full_msa_dir / "heavy_paired.a3m",
            full_msa_dir / "b2m_unpaired.a3m",
            full_msa_dir / "b2m_paired.a3m",
            full_json,
        )
        batches.append(
            {
                "tag": "full",
                "msa_mode": "full",
                "seeds": full_seeds,
                "json_path": full_json,
                "out_dir": work_dir / "out_full",
            }
        )

    for s in subsampled_seeds:
        s_dir = work_dir / f"msa_sub_{s}"
        s_dir.mkdir(parents=True, exist_ok=True)
        hp_sub, hu_sub, paired_idx = subsample_a3m_records(
            msa_files["heavy_paired.a3m"],
            msa_files["heavy_unpaired.a3m"],
            seed=s,
            max_paired=256,
            max_unpaired=512,
        )
        bp_sub, bu_sub, _ = subsample_a3m_records(
            msa_files["b2m_paired.a3m"],
            msa_files["b2m_unpaired.a3m"],
            seed=s,
            max_paired=256,
            max_unpaired=512,
            shared_paired_indices=paired_idx,
        )
        (s_dir / "heavy_paired.a3m").write_text(hp_sub, encoding="utf-8")
        (s_dir / "heavy_unpaired.a3m").write_text(hu_sub, encoding="utf-8")
        (s_dir / "b2m_paired.a3m").write_text(bp_sub, encoding="utf-8")
        (s_dir / "b2m_unpaired.a3m").write_text(bu_sub, encoding="utf-8")
        sub_json = work_dir / f"inputs_sub_{s}.json"
        _write_jobs_json(
            targets,
            s_dir,
            s_dir / "heavy_unpaired.a3m",
            s_dir / "heavy_paired.a3m",
            s_dir / "b2m_unpaired.a3m",
            s_dir / "b2m_paired.a3m",
            sub_json,
        )
        batches.append(
            {
                "tag": f"sub_{s}",
                "msa_mode": "subsampled_512",
                "seeds": [s],
                "json_path": sub_json,
                "out_dir": work_dir / f"out_sub_{s}",
            }
        )

    per_target_samples: dict[str, list[dict[str, Any]]] = {t["id"]: [] for t in targets}
    for t in targets:
        raw_tdir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "protenix" / t["id"]
        raw_tdir.mkdir(parents=True, exist_ok=True)

    t_infer_start = time.perf_counter()
    for batch in batches:
        seeds_arg = ",".join(str(x) for x in batch["seeds"])
        out_dir = batch["out_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "protenix",
            "pred",
            "-i",
            str(batch["json_path"]),
            "-o",
            str(out_dir),
            "-n",
            model_name,
            "-s",
            seeds_arg,
            "-e",
            str(n_sample),
            "--use_msa",
            "true",
            "--use_default_params",
            "true",
            "--dtype",
            "bf16",
            "--trimul_kernel",
            "cuequivariance",
            "--triatt_kernel",
            "cuequivariance",
        ]
        print(
            f"[Protenix] Running batch={batch['tag']} seeds={seeds_arg} on {gpu_info}",
            flush=True,
        )
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:], flush=True)
            print(proc.stderr[-2000:], flush=True)
            raise RuntimeError(f"protenix pred failed ({batch['tag']}): rc={proc.returncode}")

        for t in targets:
            tid = t["id"]
            pep = t["peptide"]
            raw_tdir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "protenix" / tid
            for seed in batch["seeds"]:
                pred_dir = out_dir / tid / f"seed_{seed}" / "predictions"
                if not pred_dir.exists():
                    raise FileNotFoundError(f"Missing Protenix prediction dir: {pred_dir}")
                for k in range(n_sample):
                    cifs = sorted(pred_dir.glob(f"*sample_{k}.cif"))
                    confs = sorted(pred_dir.glob(f"*summary_confidence_sample_{k}.json"))
                    if not cifs:
                        raise FileNotFoundError(f"Missing sample_{k}.cif in {pred_dir}")
                    norm_cif_str, norm_info = normalize_pmhc_cif_str(
                        cifs[0].read_text(encoding="utf-8"), pep, fmt="mmcif", copy_index=0
                    )
                    out_name = f"seed{seed}_sample{k}.cif"
                    (raw_tdir / out_name).write_text(norm_cif_str, encoding="utf-8")

                    c = json.loads(confs[0].read_text(encoding="utf-8")) if confs else {}
                    pair_iptm = c.get("chain_pair_iptm")
                    # Mean peptide (chain index 2) <-> MHC (indices 0, 1) ipTM
                    pep_mhc_iptm = None
                    if isinstance(pair_iptm, list) and len(pair_iptm) >= 3:
                        try:
                            vals = [float(pair_iptm[2][0]), float(pair_iptm[2][1])]
                            pep_mhc_iptm = round(sum(vals) / len(vals), 4)
                        except Exception:
                            pep_mhc_iptm = None

                    per_target_samples[tid].append(
                        {
                            "sample_id": f"seed{seed}_sample{k}",
                            "file": out_name,
                            "seed": seed,
                            "sample_idx": k,
                            "msa_mode": batch["msa_mode"],
                            "ranking_score": c.get("ranking_score"),
                            "ptm": c.get("ptm"),
                            "iptm": c.get("iptm"),
                            "global_plddt": norm_info["ca_bfactor_all"] or c.get("plddt"),
                            "peptide_plddt": norm_info["ca_bfactor_pep"],
                            "chain_ptm": c.get("chain_ptm"),
                            "chain_pair_iptm": pair_iptm,
                            "pep_mhc_iptm": pep_mhc_iptm,
                        }
                    )

        shutil.rmtree(out_dir, ignore_errors=True)

    t_infer_elapsed = time.perf_counter() - t_infer_start
    t_total = time.perf_counter() - t_total_start
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FOLD]

    tool_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "protenix"
    meta = {
        "tool": "protenix",
        "model_name": model_name,
        "training_cutoff": "2021-09-30",
        "includes_b2m": True,
        "uses_msa": True,
        "full_seeds": full_seeds,
        "subsampled_seeds": subsampled_seeds,
        "n_sample_per_seed": n_sample,
        "gpu": gpu_info,
        "gpu_tier": GPU_FOLD,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "inference_sec": round(t_infer_elapsed, 2),
        "elapsed_sec": round(t_total, 2),
        "estimated_cost_usd": round(t_total * gpu_rate, 4),
        "targets": {
            t["id"]: {
                "peptide": t["peptide"],
                "n_samples": len(per_target_samples[t["id"]]),
                "samples": per_target_samples[t["id"]],
            }
            for t in targets
        },
    }
    if write_metadata:
        (tool_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    weights_vol.commit()
    runs_vol.commit()
    return meta


@app.local_entrypoint()
def main(
    run_name: str = "tdesi-pmhc-protenix",
    peptides: str = "",
    targets_json: str = "",
    msa_dir: str = "runs/msa_cache",
    local_out_dir: str = "",
    n_sample: int = 5,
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
    chunk_args = [
        (
            targets,
            msa_files,
            run_name,
            DEFAULT_MODEL_NAME,
            [101, 102, 103, 104, 105],
            [],
            n_sample,
            False,
        ),
        (targets, msa_files, run_name, DEFAULT_MODEL_NAME, [], [106, 107, 108], n_sample, False),
        (targets, msa_files, run_name, DEFAULT_MODEL_NAME, [], [109, 110], n_sample, False),
    ]
    chunk_metas = list(run_protenix_ensemble.starmap(chunk_args))

    merged = dict(chunk_metas[0])
    merged["full_seeds"] = [101, 102, 103, 104, 105]
    merged["subsampled_seeds"] = [106, 107, 108, 109, 110]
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
    out_local = out_base / "protenix"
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
            f"{run_name}/raw/protenix/metadata.json",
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
                f"{run_name}/raw/protenix",
                str(out_base),
            ],
            check=False,
        )
    print(json.dumps({k: v for k, v in merged.items() if k != "targets"}, indent=2))
