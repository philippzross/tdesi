#!/usr/bin/env bash
# RunPod multi-GPU batch runner for Contrastive Atlas-Guided TCR-pMHC co-folding screens.
# Designed for A40 / RTX 4090 / L40S pods with `/workspace` storage and our pinned Boltz-2 stack.
#
# Usage:
#   ./scripts/runpod_batch.sh [--dry-run] [--no-decoys] [--use-msa-server] \
#                             [--run-score] [--run-rank-export] [--boltz-chunk-size 30]
#
# Key environment overrides:
#   WORKSPACE_DIR, REPO_DIR, MANIFEST, CANDIDATES_CSV, OUT_DIR, MSA_DIR, TARGETS_DIR,
#   ENGINES, TARGETS, NO_DECOYS, USE_MSA_SERVER, GROOVE_ONLY, BOLTZ_CHUNK_SIZE,
#   MAX_CANDIDATES_PER_TARGET, TEMPLATE_MATRIX, TEMPLATE_TOP_K, SKIP_PREPARE,
#   RUN_SCORE, RUN_RANK_EXPORT, SUBMISSION_OUT, NUM_GPUS, POD_INDEX, NUM_PODS,
#   PROGRESS_INTERVAL_SEC, SEED, DIFFUSION_SAMPLES, SAMPLE_AGG, RECYCLING_STEPS,
#   SAMPLING_STEPS, BOLTZ_CACHE, PROTENIX_ROOT_DIR
#
# Tip: For top-300 Stage 3A-2 variance reduction with cached MSAs, set
#   DIFFUSION_SAMPLES=3..5 (and SAMPLE_AGG=median, the default).

set -euo pipefail

DRY_RUN=0
NO_DECOYS="${NO_DECOYS:-0}"
USE_MSA_SERVER="${USE_MSA_SERVER:-0}"
GROOVE_ONLY="${GROOVE_ONLY:-0}"
RUN_SCORE="${RUN_SCORE:-0}"
RUN_RANK_EXPORT="${RUN_RANK_EXPORT:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
BOLTZ_CHUNK_SIZE="${BOLTZ_CHUNK_SIZE:-30}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-decoys)
      NO_DECOYS=1
      shift
      ;;
    --use-msa-server)
      USE_MSA_SERVER=1
      shift
      ;;
    --groove-only)
      GROOVE_ONLY=1
      shift
      ;;
    --run-score)
      RUN_SCORE=1
      shift
      ;;
    --no-score)
      RUN_SCORE=0
      shift
      ;;
    --run-rank-export)
      RUN_RANK_EXPORT=1
      shift
      ;;
    --skip-prepare)
      SKIP_PREPARE=1
      shift
      ;;
    --boltz-chunk-size)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --boltz-chunk-size" >&2
        exit 2
      fi
      BOLTZ_CHUNK_SIZE="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-${WORKSPACE_DIR}/tdesi}"
MANIFEST="${MANIFEST:-${WORKSPACE_DIR}/tdesi_manifest.json}"
CANDIDATES_CSV="${CANDIDATES_CSV:-${WORKSPACE_DIR}/tcr_design/designed_candidates.csv}"
OUT_DIR="${OUT_DIR:-${WORKSPACE_DIR}/tcr_design/cofold}"
MSA_DIR="${MSA_DIR:-}"
TARGETS_DIR="${TARGETS_DIR:-${WORKSPACE_DIR}/tcr_design/targets}"
ENGINES="${ENGINES:-boltz2_xray boltz2_md}"
TARGETS="${TARGETS:-}"
MAX_CANDIDATES_PER_TARGET="${MAX_CANDIDATES_PER_TARGET:-}"
TEMPLATE_MATRIX="${TEMPLATE_MATRIX:-0}"
TEMPLATE_TOP_K="${TEMPLATE_TOP_K:-20}"
DESIGNS_OUT="${DESIGNS_OUT:-${SUBMISSION_OUT:-${OUT_DIR}/tdesi_designs.csv}}"
POD_INDEX="${POD_INDEX:-0}"
NUM_PODS="${NUM_PODS:-1}"
PROGRESS_INTERVAL_SEC="${PROGRESS_INTERVAL_SEC:-60}"
SEED="${SEED:-101}"
DIFFUSION_SAMPLES="${DIFFUSION_SAMPLES:-1}"
SAMPLE_AGG="${SAMPLE_AGG:-median}"
RECYCLING_STEPS="${RECYCLING_STEPS:-3}"
SAMPLING_STEPS="${SAMPLING_STEPS:-200}"

export BOLTZ_CACHE="${BOLTZ_CACHE:-${WORKSPACE_DIR}/weights/boltz}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${WORKSPACE_DIR}/weights/protenix}"
export PYTHONUNBUFFERED=1

if [[ -z "${NUM_GPUS:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  else
    NUM_GPUS=1
  fi
fi
if [[ "${NUM_GPUS}" -lt 1 ]]; then
  NUM_GPUS=1
fi
if [[ "${NUM_PODS}" -lt 1 ]]; then
  NUM_PODS=1
fi

TOTAL_SHARDS=$(( NUM_PODS * NUM_GPUS ))
SHARD_OFFSET=$(( POD_INDEX * NUM_GPUS ))

log() {
  echo "[runpod_batch $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

run_cmd() {
  log "CMD: $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

log_shard_progress() {
  local plan_path="${OUT_DIR}/cofold_jobs.json"
  if [[ ! -f "${plan_path}" ]]; then
    return 0
  fi
  python3 - "${plan_path}" "${OUT_DIR}" "${SHARD_OFFSET}" "${NUM_GPUS}" "${TOTAL_SHARDS}" "${ENGINES}" <<'PY'
import json
import sys
from pathlib import Path

plan_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
shard_offset = int(sys.argv[3])
num_gpus = int(sys.argv[4])
total_shards = int(sys.argv[5])
wanted_engines = set(sys.argv[6].split())

jobs = [j for j in json.loads(plan_path.read_text(encoding="utf-8")) if j.get("engine") in wanted_engines]
parts = []
pod_done = 0
pod_total = 0
for g in range(num_gpus):
    s_idx = shard_offset + g
    s_jobs = [j for idx, j in enumerate(jobs) if idx % total_shards == s_idx]
    s_done = sum(
        1
        for j in s_jobs
        if (out_dir / "checkpoints" / str(j["engine"]) / f"{j['job_id']}.done.json").is_file()
    )
    pod_done += s_done
    pod_total += len(s_jobs)
    parts.append(f"shard_{s_idx}={s_done}/{len(s_jobs)}")

pct = (100.0 * pod_done / pod_total) if pod_total else 100.0
print(f"pod_progress={pod_done}/{pod_total} ({pct:.1f}%) | " + ", ".join(parts))
PY
}

log "Starting TCR co-fold batch | pod=${POD_INDEX}/${NUM_PODS} | GPUs=${NUM_GPUS} | shards=${SHARD_OFFSET}..$(( SHARD_OFFSET + NUM_GPUS - 1 ))/${TOTAL_SHARDS} | engines=${ENGINES} | chunk_size=${BOLTZ_CHUNK_SIZE} | no_decoys=${NO_DECOYS} | use_msa_server=${USE_MSA_SERVER} | run_score=${RUN_SCORE} | dry_run=${DRY_RUN}"

# 1. Bootstrap Python environment on persistent volume with verified RunPod Boltz-2 pins.
#    (PyTorch >=2.16 removes torch.jit.script, breaking cuequivariance_ops_torch;
#     torch==2.7.1 + boltz==2.2.1 + cuequivariance-*==0.8.1 is verified on RunPod CUDA 12.)
VENV_DIR="${WORKSPACE_DIR}/.venv"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUT_DIR}" "${TARGETS_DIR}" "${BOLTZ_CACHE}" "${PROTENIX_ROOT_DIR}"
  if [[ -n "${MSA_DIR}" ]]; then
    mkdir -p "${MSA_DIR}"
  fi
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  # shellcheck source=/dev/null
  source "${VENV_DIR}/bin/activate"
  python3 -c "import torch, boltz, cuequivariance_ops_torch, gemmi, numpy, yaml; assert hasattr(torch.jit, 'script')" 2>/dev/null || {
    log "Installing verified Boltz-2 stack into ${VENV_DIR}..."
    if ! command -v uv >/dev/null 2>&1; then
      python3 -m pip install -q --no-cache-dir uv || true
    fi
    INSTALLED_WITH_UV=0
    if command -v uv >/dev/null 2>&1; then
      log "Using uv for parallel wheel install..."
      uv pip uninstall --python "${VENV_DIR}/bin/python" torchvision torchaudio >/dev/null 2>&1 || true
      if uv pip install --python "${VENV_DIR}/bin/python" --no-cache \
        "torch==2.7.1" \
        "boltz==2.2.1" \
        "cuequivariance-ops-cu12==0.8.1" \
        "cuequivariance-ops-torch-cu12==0.8.1" \
        "cuequivariance-torch==0.8.1" \
        "gemmi" "numpy" "pyyaml"; then
        INSTALLED_WITH_UV=1
      else
        log "uv install failed; falling back to pip..."
      fi
    fi
    if [[ "${INSTALLED_WITH_UV}" -eq 0 ]]; then
      python3 -m pip install --upgrade pip >/dev/null
      python3 -m pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
      python3 -m pip install --no-cache-dir \
        "torch==2.7.1" \
        "boltz==2.2.1" \
        "cuequivariance-ops-cu12==0.8.1" \
        "cuequivariance-ops-torch-cu12==0.8.1" \
        "cuequivariance-torch==0.8.1" \
        "gemmi" "numpy" "pyyaml"
    fi
  }
  python3 -m pip install --no-deps -e "${REPO_DIR}" >/dev/null
  log "Verified Python env: $(python3 -c 'import torch, gemmi, numpy, yaml; print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} gemmi={gemmi.__version__} numpy={numpy.__version__}")')"
fi

# 2. Verify/sync target conformers and precomputed MSAs (optional remote URL or Modal sync).
if [[ -n "${SYNC_TARGETS_CMD:-}" ]]; then
  log "Syncing target conformers via SYNC_TARGETS_CMD"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    bash -c "${SYNC_TARGETS_CMD}"
  fi
fi
if [[ -n "${SYNC_MSAS_CMD:-}" ]]; then
  log "Syncing MSAs via SYNC_MSAS_CMD"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    bash -c "${SYNC_MSAS_CMD}"
  fi
fi

# Build shared CLI flags.
# shellcheck disable=SC2206
ENGINE_ARR=(${ENGINES})
COMMON_FLAGS=()
if [[ -n "${MSA_DIR}" ]]; then
  COMMON_FLAGS+=(--msa-dir "${MSA_DIR}")
fi
if [[ -n "${TARGETS}" ]]; then
  # shellcheck disable=SC2206
  TARGET_ARR=(${TARGETS})
  COMMON_FLAGS+=(--targets "${TARGET_ARR[@]}")
fi
if [[ "${NO_DECOYS}" -eq 1 ]]; then
  COMMON_FLAGS+=(--no-decoys)
fi
if [[ "${USE_MSA_SERVER}" -eq 1 ]]; then
  COMMON_FLAGS+=(--use-msa-server)
fi
if [[ "${GROOVE_ONLY}" -eq 1 ]]; then
  COMMON_FLAGS+=(--groove-only)
fi

# 3. Prepare paired (Target, WT, optional decoy, optional 7x template) co-fold inputs.
if [[ "${SKIP_PREPARE}" -eq 1 && -f "${OUT_DIR}/cofold_jobs.json" ]]; then
  log "Skipping --mode prepare (reusing existing ${OUT_DIR}/cofold_jobs.json)"
else
  PREPARE_ARGS=(
    python3 -m tdesi cofold
    --mode prepare
    --manifest "${MANIFEST}"
    --candidates-csv "${CANDIDATES_CSV}"
    --out-dir "${OUT_DIR}"
    --targets-dir "${TARGETS_DIR}"
    --write-msa-plan
    --engines "${ENGINE_ARR[@]}"
  )
  if [[ "${#COMMON_FLAGS[@]}" -gt 0 ]]; then
    PREPARE_ARGS+=("${COMMON_FLAGS[@]}")
  fi
  if [[ -n "${MAX_CANDIDATES_PER_TARGET}" ]]; then
    PREPARE_ARGS+=(--max-candidates-per-target "${MAX_CANDIDATES_PER_TARGET}")
  fi
  if [[ "${TEMPLATE_MATRIX}" -eq 1 ]]; then
    PREPARE_ARGS+=(--template-matrix --template-top-k "${TEMPLATE_TOP_K}")
  fi
  run_cmd "${PREPARE_ARGS[@]}"
fi

# 4. Run chunked, sharded inference across all visible GPUs with checkpointing/resume.
if [[ "${DRY_RUN}" -eq 1 ]]; then
  for ((g = 0; g < NUM_GPUS; g++)); do
    SHARD_IDX=$(( SHARD_OFFSET + g ))
    log "DRY-RUN shard ${SHARD_IDX}/${TOTAL_SHARDS}: CUDA_VISIBLE_DEVICES=${g} run_cofold_screen.py --mode run-local --shard-index ${SHARD_IDX} --num-shards ${TOTAL_SHARDS} --boltz-chunk-size ${BOLTZ_CHUNK_SIZE} --engines ${ENGINES}"
  done
else
  PIDS=()
  SHARD_INDICES=()
  for ((g = 0; g < NUM_GPUS; g++)); do
    SHARD_IDX=$(( SHARD_OFFSET + g ))
    SHARD_LOG="${OUT_DIR}/shard_${SHARD_IDX}.log"
    log "Launching GPU ${g} -> shard ${SHARD_IDX}/${TOTAL_SHARDS} (chunk_size=${BOLTZ_CHUNK_SIZE}) -> ${SHARD_LOG}"
    RUN_ARGS=(
      python3 -m tdesi cofold
      --mode run-local
      --manifest "${MANIFEST}"
      --candidates-csv "${CANDIDATES_CSV}"
      --out-dir "${OUT_DIR}"
      --targets-dir "${TARGETS_DIR}"
      --boltz-cache "${BOLTZ_CACHE}"
      --protenix-root "${PROTENIX_ROOT_DIR}"
      --boltz-chunk-size "${BOLTZ_CHUNK_SIZE}"
      --seed "${SEED}"
      --diffusion-samples "${DIFFUSION_SAMPLES}"
      --recycling-steps "${RECYCLING_STEPS}"
      --sampling-steps "${SAMPLING_STEPS}"
      --shard-index "${SHARD_IDX}"
      --num-shards "${TOTAL_SHARDS}"
      --engines "${ENGINE_ARR[@]}"
    )
    if [[ "${#COMMON_FLAGS[@]}" -gt 0 ]]; then
      RUN_ARGS+=("${COMMON_FLAGS[@]}")
    fi
    CUDA_VISIBLE_DEVICES="${g}" "${RUN_ARGS[@]}" >"${SHARD_LOG}" 2>&1 &
    PIDS+=("$!")
    SHARD_INDICES+=("${SHARD_IDX}")
  done

  log "Initial progress: $(log_shard_progress)"
  while true; do
    ALIVE=0
    for pid in "${PIDS[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        ALIVE=$(( ALIVE + 1 ))
      fi
    done
    if [[ "${ALIVE}" -eq 0 ]]; then
      break
    fi
    sleep "${PROGRESS_INTERVAL_SEC}"
    log "Progress (active_shards=${ALIVE}/${NUM_GPUS}): $(log_shard_progress)"
  done

  FAILED=0
  for idx in "${!PIDS[@]}"; do
    pid="${PIDS[$idx]}"
    s_idx="${SHARD_INDICES[$idx]}"
    if wait "${pid}"; then
      log "Shard ${s_idx}/${TOTAL_SHARDS} exited cleanly (rc=0)"
    else
      rc=$?
      log "ERROR: Shard ${s_idx}/${TOTAL_SHARDS} failed (rc=${rc}); inspect ${OUT_DIR}/shard_${s_idx}.log"
      FAILED=1
    fi
  done
  log "Final progress: $(log_shard_progress)"
  if [[ "${FAILED}" -ne 0 ]]; then
    log "One or more GPU shards failed; inspect ${OUT_DIR}/shard_*.log and re-run to resume."
    exit 1
  fi
fi

# 5. Optionally score completed complexes on-pod inside .venv (where gemmi/numpy exist).
if [[ "${RUN_SCORE}" -eq 1 ]]; then
  SCORE_ARGS=(
    python3 -m tdesi cofold
    --mode score
    --manifest "${MANIFEST}"
    --candidates-csv "${CANDIDATES_CSV}"
    --out-dir "${OUT_DIR}"
    --targets-dir "${TARGETS_DIR}"
    --sample-agg "${SAMPLE_AGG}"
    --engines "${ENGINE_ARR[@]}"
  )
  if [[ -n "${TARGETS}" ]]; then
    # shellcheck disable=SC2206
    TARGET_ARR=(${TARGETS})
    SCORE_ARGS+=(--targets "${TARGET_ARR[@]}")
  fi
  run_cmd "${SCORE_ARGS[@]}"
else
  log "Skipping --mode score (set RUN_SCORE=1 or pass --run-score to score on-pod)."
fi

if [[ "${RUN_RANK_EXPORT}" -eq 1 ]]; then
  RANK_ARGS=(
    python3 -m tdesi cofold
    --mode rank-export
    --manifest "${MANIFEST}"
    --out-dir "${OUT_DIR}"
    --designs-out "${DESIGNS_OUT}"
  )
  if [[ -n "${TARGETS}" ]]; then
    # shellcheck disable=SC2206
    TARGET_ARR=(${TARGETS})
    RANK_ARGS+=(--targets "${TARGET_ARR[@]}")
  fi
  run_cmd "${RANK_ARGS[@]}"
fi

# 6. Package final CSVs, per-engine JSON, job plan, and validation artifacts into a bundle.
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BUNDLE_PATH="${OUT_DIR}/cofold_bundle_${STAMP}.tar.gz"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  BUNDLE_ITEMS=()
  for f in \
    "${OUT_DIR}/evaluated_candidates.csv" \
    "${OUT_DIR}/all_conformer_scores.csv" \
    "${OUT_DIR}/per_engine_evaluated.json" \
    "${OUT_DIR}/cofold_jobs.json" \
    "${OUT_DIR}/v_gene_msa_cache_plan.json" \
    "${DESIGNS_OUT}"; do
    if [[ -f "$f" ]]; then
      BUNDLE_ITEMS+=("$f")
    fi
  done
  if [[ "${#BUNDLE_ITEMS[@]}" -gt 0 ]]; then
    tar -czf "${BUNDLE_PATH}" "${BUNDLE_ITEMS[@]}"
    log "Packaged outputs -> ${BUNDLE_PATH}"
  fi
else
  log "DRY-RUN bundle target: ${BUNDLE_PATH}"
fi

log "Done."
