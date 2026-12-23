# Cloud GPU Compute (Modal & RunPod)

`tdesi` separates lightweight local CPU preparation/scoring from heavy GPU
workloads so you can run the same wheel install against **Modal**, **RunPod**,
or local NVIDIA GPUs.

## Compute & Provider Matrix

| Stage | Local CPU (stdlib only) | Local GPU / Modal | RunPod Multi-GPU |
| :--- | :--- | :--- | :--- |
| **Stage 0** pMHC conformer folding | — | `tdesi modal pmhc-boltz2` / `pmhc-protenix` / `pmhc-esmfold2` + `relax-pmhc` | Optional |
| **Step 0** Manifest init | `tdesi init` | — | — |
| **Stage 1** Dock atlas build | `tdesi atlas` | — | — |
| **Stage 1b** OpenMM 5-chain relax | — | `tdesi modal relax-scaffolds` (L4) | — |
| **Stage 2** Contrastive CDR3α+β design | `tdesi design --backend mock` | `tdesi design` / `tdesi modal design` (L4) | Optional |
| **Stage 3** Co-folding screen | `tdesi cofold --mode prepare` & `score` | `tdesi cofold --mode run-local` / `tdesi modal cofold` (L40S) | `tdesi runpod deploy-wave` |
| **Stage 4** Rank, export & validate | `tdesi cofold --mode rank-export` & `tdesi validate` | — | — |

---

## Modal Setup

1. Install with the `modal` extra:
   ```bash
   uv tool install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
   ```
2. Authenticate once:
   ```bash
   modal setup
   ```
3. Inspect the packaged GPU apps and run the smoke test:
   ```bash
   tdesi modal list
   tdesi modal smoke
   ```

Modal apps use two persistent volumes (configurable via environment variables):
- `TDESI_MODAL_WEIGHTS_VOLUME` (default `tdesi-weights`) — caches Boltz-2, Protenix, ESMFold, and MPNN weights across runs.
- `TDESI_MODAL_RUNS_VOLUME` (default `tdesi-runs`) — stores per-run checkpoints and structure outputs.

All 8 Modal apps are bundled inside the `tdesi` wheel and invoked through
`tdesi modal <app> [args...]`:

| App alias | GPU | Purpose |
| :--- | :---: | :--- |
| `smoke` | L4 | Verify GPU, persistent volumes, and TCRAFT assembly |
| `pmhc-boltz2` | L40S | Stage 0 multi-seed Boltz-2 (`x-ray` / `md`) pMHC conformers |
| `pmhc-protenix` | L40S | Stage 0 multi-seed Protenix pMHC conformers |
| `pmhc-esmfold2` | L4 | Stage 0 multi-seed ESMFold2.1 pMHC conformers |
| `relax-pmhc` | L4 / L40S | Stage 0 OpenMM implicit minimization or explicit GCMC+MD |
| `relax-scaffolds` | L4 | Stage 1b OpenMM 5-chain WT-threaded scaffold relaxation |
| `design` | L4 | Stage 2 contrastive CDR3α+β inverse folding (`LigandMPNN` / `SolubleMPNN` + `OLGA`) |
| `cofold` | L40S | Stage 3 Boltz-2 / Protenix co-folding screen |

---

## RunPod Multi-GPU Waves

`tdesi runpod` requires **zero extra Python packages** — it uses Python's
standard library GraphQL client plus system `ssh`/`scp`. It works from both a
git checkout and an installed `uv`/`pixi`/`pip` wheel by packaging the installed
`tdesi` package into a clean tarball for remote installation.

1. Export your API key (never commit it to git):
   ```bash
   export RUNPOD_API_KEY="rpa_..."
   ```
2. Check account status or run a single-pod smoke check:
   ```bash
   tdesi runpod status
   tdesi runpod smoke --gpu-type "NVIDIA L40S"
   ```
3. Launch, monitor, and tear down a sharded co-folding wave:
   ```bash
   # Deploy sharded pods
   tdesi runpod deploy-wave \
     --wave-name nyeso-boltz \
     --manifest nyeso_manifest.json \
     --candidates-csv runs/nyeso/gen/designed_candidates.csv \
     --prepared-dir runs/nyeso/cofold_boltz \
     --out-dir runs/nyeso/cofold_boltz \
     --msa-dir runs/nyeso/msa_cache \
     --engines boltz2_xray boltz2_md \
     --diffusion-samples 3 \
     --boltz-chunk-size 30 \
     --num-pods 2 \
     --gpu-count 1

   # Poll GPU utilization and log tails
   tdesi runpod poll-wave --wave-state runs/nyeso/cofold_boltz/wave_state.json

   # Pull results and terminate pods
   tdesi runpod pull-wave \
     --wave-state runs/nyeso/cofold_boltz/wave_state.json \
     --score-on-pod \
     --terminate
   ```

---

## Cost Hygiene & Cleanup

- Always confirm zero lingering GPU instances after a run:
  ```bash
  tdesi runpod status
  modal app list
  ```
- Start every new target with a small `--max-candidates-per-target` smoke pass
  before launching a multi-hundred-candidate co-folding wave.
- Never commit `RUNPOD_API_KEY`, `.env`, SSH private keys, or Modal tokens.
