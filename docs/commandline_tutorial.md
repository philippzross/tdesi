# Command-Line Tutorial (Stages 0 → 4)

This tutorial walks through designing **ranked, target-specific, TCRAFT-assembled
paired αβ TCRs** (default `5`, configurable via `--num-designs`) for any custom
pMHC target — starting from either **peptide sequences** (Stage 0) or **existing
pMHC `.cif`/`.pdb` structures** (Step 0).

---

## Stage 0 (Optional) — Generate pMHC Conformers from Sequence

Skip to **Step 0** if you already have target pMHC `.cif`/`.pdb` structures.

Generate multi-seed HLA-A\*02:01 pMHC conformers on Modal GPUs directly from
peptide sequences. ColabFold MSAs for HLA heavy + B2M are fetched and cached
automatically under `--msa-dir`:

```bash
# 1. Verify Modal GPU + persistent volumes
tdesi modal smoke

# 2. Generate Boltz-2 X-ray + MD pMHC conformer ensembles (L40S)
tdesi modal pmhc-boltz2 \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --msa-dir runs/nyeso/msa_cache \
  --local-out-dir runs/nyeso/pmhc

# 3. Optional independent ensembles with Protenix (L40S) and ESMFold2.1 (L4)
tdesi modal pmhc-protenix \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --msa-dir runs/nyeso/msa_cache \
  --local-out-dir runs/nyeso/pmhc

tdesi modal pmhc-esmfold2 \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --local-out-dir runs/nyeso/pmhc

# 4. Optional OpenMM implicit or explicit GCMC+MD pMHC relaxation
tdesi modal relax-pmhc \
  --stage implicit \
  --run-name nyeso-pmhc \
  --manifest-json runs/nyeso/pmhc/implicit_jobs.json \
  --out-dir runs/nyeso/pmhc/metrics
```

---

## Step 0 — Initialize a Target Manifest

`tdesi init` parses your positive target pMHC structures (and optional wild-type
negative controls), verifies peptide consistency across conformers, attaches
standard HLA-A\*02:01 decoys (`3REW`, `7ZUC`), and writes a validated manifest
JSON:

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

Useful options:
- `--eval-cifs` — add held-out positive evaluation conformers.
- `--hla-chain`, `--b2m-chain`, `--peptide-chain` — override default `A` / `B` / `C` chain IDs.
- Omit `--negative-cifs` if you have no WT/self control; `tdesi` runs cleanly in
  MHC-only contrastive mode plus unrelated decoys.
- Pass `--generation-multiplier 2.0` for subtle single-residue mutations.

---

## Stage 1 — Build & Relax the Canonical Germline Dock Atlas

### 1a. Superpose STCRDab/RCSB Templates & Thread WT Germlines (Local CPU)

```bash
tdesi atlas \
  --manifest nyeso_manifest.json \
  --out-dir runs/nyeso/dock_atlas \
  --min-v-identity 0.95 \
  --max-germline-clashes 1 \
  --top-k-per-conformer 25 \
  --max-per-v-alpha 3
```

Outputs:
- `runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv`
- `runs/nyeso/dock_atlas/docked/<TARGET_ID>/*.cif` (target, WT if provided, and MHC-only twins)

For fully offline runs, pass `--offline-pdb-dir`, `--offline-metadata`, and `--no-network`.

### 1b. Side-Chain Repack Threaded 5-Chain Scaffolds with OpenMM (Optional, Modal L4)

```bash
tdesi modal relax-scaffolds \
  --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --manifest nyeso_manifest.json \
  --batch-size 12 \
  --local-out-dir runs/nyeso/dock_atlas_relaxed
```

---

## Stage 2 — Contrastive CDR3α+β Inverse Folding

### Option A — Modal L4 GPU (recommended)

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

### Option B — Local CPU Mock Dry Run

```bash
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

## Stage 3 — Staged Multi-Engine Co-Folding Verification

### 3a. Prepare Inputs & Build the Reusable V-Gene MSA Cache (Local CPU)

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

### 3b. Run Co-Folding on Modal, RunPod, or Local GPU

- **Modal L40S:**
  ```bash
  tdesi modal cofold \
    --manifest nyeso_manifest.json \
    --candidates-csv runs/nyeso/gen/designed_candidates.csv \
    --run-name nyeso-cofold \
    --engines boltz2_xray,boltz2_md \
    --msa-dir runs/nyeso/msa_cache \
    --local-out-dir runs/nyeso/cofold_modal
  ```
- **RunPod multi-GPU wave:** see [Cloud GPU compute](cloud_compute.md#runpod-multi-gpu-waves).
- **Local GPU:**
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

### 3c. Score Completed Predictions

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

## Stage 4 — Consensus Ranking, Export & Validation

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

tdesi validate runs/nyeso/nyeso_designs.csv --manifest nyeso_manifest.json
```

You can also assemble and validate a standalone candidate CSV directly at any
time:

```bash
tdesi assemble candidates.csv -o designs.csv --prefix nyeso --auto-rank
tdesi validate designs.csv --prefix nyeso
```
