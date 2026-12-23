# `tdesi` End-to-End Workflow Guide (Stages 0 → 4)

This guide walks through designing **ranked, target-specific, TCRAFT-assembled paired αβ TCRs** (default: `5`, configurable via `--num-designs`) for any custom peptide–MHC (pMHC) target — starting either from **peptide sequence(s)** (Stage 0) or from **existing pMHC `.cif`/`.pdb` structure(s)** (Step 0) — using local CPUs/GPUs, **Modal**, or **RunPod**.

> **Important:** Every score produced by `tdesi` (`LL`, `iPAE`, `ipTM`, `delta_decoy_ipae`, `delta_decoy_pair_iptm`, and empirical HLA-A\*02:01 structural priors) is a **predicted binding and specificity proxy**, not an empirical affinity measurement. Experimental SPR/BLI/flow-cytometry validation is required before any therapeutic or functional claim.

---

## Pipeline Overview

```mermaid
flowchart LR
    S0["Stage 0 (Optional)\npMHC Conformer Folding\n(tdesi modal pmhc-*\n+ relax-pmhc)"] --> A["Step 0\nTarget Manifest\n(tdesi init)"]
    A --> B["Stage 1\nGermline Dock Atlas\n(tdesi atlas\n+ optional OpenMM relax)"]
    B --> C["Stage 2\nContrastive CDR3α+β\nInverse Folding\n(LigandMPNN / SolubleMPNN\n+ OLGA P_gen)"]
    C --> D["Stage 3\nStaged Co-Folding\n(Boltz-2 X-ray/MD, Decoys,\nTemplates, Protenix-MSA)"]
    D --> E["Stage 4\nMulti-Engine Consensus\nRanking & Validation\n(N Ranked TCRAFT Designs)"]
```

---

## Prerequisites & Input Format

### Installation (`uv` / `pixi`)

```bash
# uv global CLI with Modal support
uv tool install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"

# Or in a cloned checkout with pixi
pixi install -e modal
pixi run -e modal tdesi info
```

Verify your environment and cloud readiness:

```bash
tdesi info
```

### Structure Format & Chain Convention

Input target and negative-control pMHC files may be **mmCIF** (`.cif` / `.cif.gz`) or **PDB** (`.pdb`). By default `tdesi` uses the 5-chain convention (3 chains for pMHC inputs, 5 chains after TCR docking and during co-folding):

| Chain | Role | Required in pMHC Input? | Notes |
| :---: | :--- | :---: | :--- |
| `A` | HLA heavy chain | Yes | Full ectodomain (or α1–α2 groove if using `--groove-only` in Stage 3) |
| `B` | β2-microglobulin (B2M) | Optional | Falls back to canonical human B2M sequence when absent |
| `C` | Peptide | Yes | Must match across all positive `--target-cifs` (and separately across `--negative-cifs`) |
| `D` | TCR α chain | Output / co-fold | Added by Stage 1 docking and Stage 3 co-folding |
| `E` | TCR β chain | Output / co-fold | Added by Stage 1 docking and Stage 3 co-folding |

Non-default chain IDs can be overridden during `tdesi init` with `--hla-chain`, `--b2m-chain`, and `--peptide-chain`.

### Compute & Provider Matrix

| Stage | Local CPU (stdlib only) | Local GPU / Modal | RunPod Multi-GPU |
| :--- | :--- | :--- | :--- |
| **Stage 0** pMHC conformer folding | — | `tdesi modal pmhc-boltz2` / `pmhc-protenix` / `pmhc-esmfold2` + `relax-pmhc` | Optional |
| **Step 0** Manifest init | `tdesi init` | — | — |
| **Stage 1** Dock atlas build | `tdesi atlas` (pure-Python Kabsch + WT threading) | — | — |
| **Stage 1b** OpenMM 5-chain relax | — | `tdesi modal relax-scaffolds` (L4) | — |
| **Stage 2** Contrastive CDR3α+β design | `tdesi design --backend mock` dry runs | `tdesi design` / `tdesi modal design` (L4) | Optional |
| **Stage 3** Co-folding screen | `tdesi cofold --mode prepare` & `score` | `tdesi cofold --mode run-local` / `tdesi modal cofold` (L40S) | `tdesi runpod deploy-wave` |
| **Stage 4** Rank, export & validate | `tdesi cofold --mode rank-export` & `tdesi validate` | — | — |

---

## Stage 0 (Optional) — Predict pMHC Conformer Ensembles from Sequence

Skip to **Step 0** if you already have target pMHC `.cif`/`.pdb` structures.

Generate multi-seed HLA-A\*02:01 pMHC conformers on Modal GPUs directly from peptide sequences (ColabFold MSAs for HLA heavy + B2M are fetched and cached automatically under `--msa-dir`):

```bash
# Verify Modal GPU + volumes first
tdesi modal smoke

# Boltz-2 X-ray + MD conformer ensemble (L40S)
tdesi modal pmhc-boltz2 \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --msa-dir runs/nyeso/msa_cache \
  --local-out-dir runs/nyeso/pmhc

# Optional independent conformers with Protenix (L40S) and ESMFold2.1 (L4)
tdesi modal pmhc-protenix \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --msa-dir runs/nyeso/msa_cache \
  --local-out-dir runs/nyeso/pmhc

tdesi modal pmhc-esmfold2 \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --local-out-dir runs/nyeso/pmhc
```

To relax selected pMHC conformers with OpenMM (implicit ff14SB/GBn2 minimization or explicit TIP3P + `grand` GCMC + 5 ns NPT MD):

```bash
tdesi modal relax-pmhc \
  --stage implicit \
  --run-name nyeso-pmhc \
  --manifest-json runs/nyeso/pmhc/implicit_jobs.json \
  --out-dir runs/nyeso/pmhc/metrics
```

---

## Step 0 — Initialize a Target Manifest

`tdesi init` parses your local pMHC structures, validates peptide consistency across conformers, and emits a self-contained JSON manifest. Choose how many final ranked TCRs to output with `--num-designs` (default: `5`).

```bash
tdesi init \
  --target-id NYESO \
  --target-cifs path/to/nyeso_state1.cif path/to/nyeso_state2.cif \
  --negative-cifs path/to/nyeso_wt1.cif \
  --weights 0.6 0.4 \
  --hla-allele "HLA-A*02:01" \
  --num-designs 5 \
  --out nyeso_manifest.json
```

**Optional flags:**
- `--eval-cifs path/to/eval1.cif ...` — add held-out positive evaluation conformers (`role: positive_eval`).
- `--hla-chain`, `--b2m-chain`, `--peptide-chain` — override default `A` / `B` / `C` chain IDs.
- **No WT/self control?** Omit `--negative-cifs`. The pipeline runs cleanly in MHC-only contrastive mode and relies on target vs. MHC-only contrast plus the unrelated decoys (`3REW` / `7ZUC`) during Stage 3.
- **Subtler mutations (e.g., single conservative substitution):** Set `--generation-multiplier 2.0` so Stage 3 screens a larger candidate pool when `--use-target-pool-multipliers` is passed.

---

## Stage 1 — Build & Relax the Canonical Germline Dock Atlas

### 1a. Build the Dock Atlas (Local CPU)

Wild-type TCRAFT germline threading is enabled by default before scoring and writing docked 5-chain twins.

```bash
tdesi atlas \
  --manifest nyeso_manifest.json \
  --out-dir runs/nyeso/dock_atlas \
  --min-v-identity 0.95 \
  --max-germline-clashes 1 \
  --top-k-per-conformer 25 \
  --max-per-v-alpha 3
```

Key outputs:
- `runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv`
- `runs/nyeso/dock_atlas/docked/<TARGET_ID>/*.cif` (target, WT if provided, and MHC-only twins)

Use `--offline-pdb-dir <dir>` and `--offline-metadata <tsv>` with `--no-network` to run completely offline from a local STCRDab template cache.

### 1b. Relax Threaded 5-Chain Scaffolds with OpenMM (Optional, Recommended)

Rebuilds side chains for threaded wild-type TCRAFT germline residues on Modal L4 and resolves minor heavy-atom steric clashes before inverse folding:

```bash
tdesi modal relax-scaffolds \
  --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --manifest nyeso_manifest.json \
  --batch-size 12 \
  --local-out-dir runs/nyeso/dock_atlas_relaxed
```

---

## Stage 2 — Contrastive CDR3α+β Inverse Folding

Defaults:
- Joint autoregressive α+β decoding (`--sampling-mode joint_autoregressive`).
- `ligand_mpnn` (also supports `soluble_mpnn` for soluble biologics / TCR-mimics and `protein_mpnn`).
- OLGA `P_gen` repertoire nativeness prior enabled by default.
- Hard TCRAFT/cysteine/N-glyc/homopolymer filters enabled; pass `--soft-liability-penalty 0.15` for soluble TCR biologics.

### Option A — Modal L4 GPU (Recommended)

```bash
tdesi modal design \
  --run-name nyeso-gen \
  --manifest nyeso_manifest.json \
  --scaffolds-csv runs/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv \
  --model-type ligand_mpnn \
  --sampling-mode joint_autoregressive \
  --n-samples-per-scaffold 100 \
  --max-per-scaffold 5 \
  --score-all-conformers \
  --local-out-dir runs/nyeso/gen
```

### Option B — Local GPU or CPU Mock Dry Run

```bash
# Fast CPU smoke test (no GPU or MPNN weights required)
tdesi design \
  --manifest nyeso_manifest.json \
  --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --out-dir runs/nyeso/gen_mock \
  --backend mock \
  --sampling-mode joint_autoregressive \
  --n-samples-per-scaffold 20 \
  --score-all-conformers
```

---

## Stage 3 — Staged Co-Folding Verification

### 3a. Prepare Inputs & Build the Reusable V-Gene MSA Cache

`tdesi` includes a fail-fast guard blocking non-ESM Protenix checkpoints without MSAs. Building the reusable germline V-gene `.a3m` and Boltz-2 `.csv` MSA cache once handles both Protenix and Boltz-2 cleanly:

```bash
tdesi cofold \
  --mode prepare \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --out-dir runs/nyeso/cofold_boltz \
  --engines boltz2_xray boltz2_md protenix \
  --msa-dir runs/nyeso/msa_cache \
  --build-msa-cache \
  --fetch-missing-msas \
  --max-candidates-per-target 200 \
  --use-target-pool-multipliers \
  --write-msa-plan
```

### 3b. Run Co-Folding — Option A: RunPod Multi-GPU Wave

`tdesi runpod` deploys sharded GPU pods, packages your installed `tdesi` code cleanly (whether installed via `uv`, `pixi`, or editable checkout), bootstraps Boltz-2/Protenix, executes detached sharded runs, pulls results, and terminates pods when `--terminate` is passed:

```bash
# 1. Deploy Boltz-2 wave (X-ray + MD + decoys)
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

# 2. Poll progress, GPU utilization, and log tails
tdesi runpod poll-wave --wave-state runs/nyeso/cofold_boltz/wave_state.json

# 3. Pull completed results/checkpoints/logs and terminate pods
tdesi runpod pull-wave \
  --wave-state runs/nyeso/cofold_boltz/wave_state.json \
  --score-on-pod \
  --terminate

# 4. Always confirm zero pods remain active
tdesi runpod status
```

### 3b. Run Co-Folding — Option B: Modal L40S

```bash
tdesi modal cofold \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --run-name nyeso-cofold \
  --engines boltz2_xray,boltz2_md \
  --msa-dir runs/nyeso/msa_cache \
  --local-out-dir runs/nyeso/cofold_modal
```

### 3b. Run Co-Folding — Option C: Local GPU

```bash
tdesi cofold \
  --mode run-local \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --out-dir runs/nyeso/cofold_boltz \
  --engines boltz2_xray boltz2_md \
  --msa-dir runs/nyeso/msa_cache \
  --diffusion-samples 3 \
  --boltz-chunk-size 30 \
  --seed 101
```

Score completed predictions per engine:

```bash
tdesi cofold \
  --mode score \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --out-dir runs/nyeso/cofold_boltz \
  --engines boltz2_xray \
  --sample-agg median \
  --evaluated-csv runs/nyeso/cofold_boltz/evaluated_xray.csv
```

---

## Stage 4 — Multi-Engine Consensus Ranking, Export & Validation

Combine Boltz-2 X-ray, Boltz-2 MD, decoy interface specificity metrics, optional template-conditioned conformer matrices, and Protenix-MSA re-ranking into a diversified, TCRAFT-validated CSV:

```bash
tdesi cofold \
  --mode rank-export \
  --manifest nyeso_manifest.json \
  --xray-evaluated-csv runs/nyeso/cofold_boltz/evaluated_xray.csv \
  --md-evaluated-csv runs/nyeso/cofold_boltz/evaluated_md.csv \
  --protenix-evaluated-csv runs/nyeso/cofold_boltz/evaluated_protenix.csv \
  --protenix-scope top100 \
  --max-per-scaffold 8 \
  --max-per-v-pair 12 \
  --master-metrics-out runs/nyeso/final_master_metrics.csv \
  --designs-out runs/nyeso/nyeso_designs.csv
```

Validate the final design CSV against your manifest:

```bash
tdesi validate runs/nyeso/nyeso_designs.csv --manifest nyeso_manifest.json
```

---

## Scientific Caveats & Adapting Beyond HLA-A\*02:01 9-mers

- **Proxy scores vs. wet-lab reality:** All scores are computational proxies, not measured binding affinities ($K_D$), off-target toxicity screens, or T-cell activation assays.
- **Allele & peptide-length defaults:** Empirical structural priors (groove residue ranges, HLA Arg65 contacts, TCR center-of-mass gates, canonical crossing-angle range `[25°, 85°]`), default unrelated decoys (`3REW`, `7ZUC`), and STCRDab dock-atlas defaults are tuned for **HLA-A\*02:01 9-mer** pMHC complexes. For non-A\*02:01 alleles or 8-/10-/11-mer peptides:
  - Replace `unrelated_decoys` in your manifest with allele- and length-matched self-peptides.
  - Provide allele-matched TCR–pMHC templates (`--offline-pdb-dir` / `--offline-metadata`) if STCRDab coverage is sparse.
  - Review and adjust `geometry_gates` in your manifest before ranking.
- **Security & cloud hygiene:** Never commit `RUNPOD_API_KEY`, `.env`, tokens, or private SSH keys. Always verify `tdesi runpod status` reports `"pods": []` and `modal app list` shows `0` running apps after cloud runs.
