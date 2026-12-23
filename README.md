# `tdesi` — Computational TCR Design Toolkit

`tdesi` (*TCR Design*) is a self-contained, general-purpose Python package for structure-guided paired αβ T-cell receptor (TCR) design, multi-engine co-folding verification, and consensus ranking with first-class cloud GPU support on **Modal** and **RunPod**.

The core package, bundled TCRAFT human germline reference panel (*Gaglione et al., Immunity 2026*, [doi:10.1016/j.immuni.2026.01.001](https://doi.org/10.1016/j.immuni.2026.01.001)), Stage 1 dock atlas builder, ColabFold MSA cache, and validator require **Python 3.11+ stdlib only**.

---

## Pipeline Overview

1. **Stage 0 (Optional) — pMHC Conformer Ensemble & Relaxation (`tdesi modal pmhc-*`, `tdesi modal relax-pmhc`):** Starting from peptide sequence(s) alone, generate multi-seed pMHC conformer ensembles on Modal GPUs using `Boltz-2` (`x-ray diffraction` / `md`), `Protenix`, and `ESMFold2.1`, with optional `OpenMM` implicit minimization or explicit-solvent GCMC + 5 ns NPT MD relaxation.
2. **Step 0 — Target Manifest Initialization (`tdesi init`):** Parse your positive target pMHC `.cif`/`.pdb` structure(s) and optional wild-type / self-peptide negative-control structure(s) into a validated design manifest JSON with your desired design count (`--num-designs`, default `5`).
3. **Stage 1 — Germline Dock Atlas & WT Threading (`tdesi atlas`, `tdesi modal relax-scaffolds`):** Superpose solved TCR–pMHC crystal templates from STCRDab/RCSB onto target, negative-control, and MHC-only structures, thread frameworks onto exact wild-type TCRAFT germlines, and optionally repack side chains with OpenMM on Modal L4.
4. **Stage 2 — Contrastive CDR3α+β Inverse Folding (`tdesi design`, `tdesi modal design`):** Sample anchor-locked paired CDR3α and CDR3β loops via joint autoregressive margin-anchored contrastive inverse folding (`LigandMPNN`, `SolubleMPNN`, or `ProteinMPNN`) with OLGA repertoire `P_gen` nativeness and developability filters.
5. **Stage 3 — Multi-Engine Co-Folding Verification (`tdesi cofold`, `tdesi modal cofold`, `tdesi runpod`):** Cross-validate candidates using cached V-gene MSAs across `Boltz-2` (`x-ray`, `md`), unrelated HLA-A\*02:01 decoys, per-conformer template matrices, and `Protenix-MSA` on local GPUs, Modal L40S, or sharded multi-GPU RunPod waves.
6. **Stage 4 — Consensus Ranking, Assembly & Validation (`tdesi cofold --mode rank-export`, `tdesi assemble`, `tdesi validate`):** Rank candidates by predicted interface confidence, predicted target-over-WT and decoy selectivity, and canonical docking geometry priors, then export a diversified, TCRAFT-validated CSV.

> **Scientific note:** All pipeline scores (`LL`, `iPAE`, `ipTM`, `delta_decoy_ipae`, `delta_decoy_pair_iptm`, composite `final_score`) are **computational proxies**, not measured binding affinities or safety screens. Experimental validation is required before functional or therapeutic claims.

---

## Installation

`tdesi` is configured primarily for **`uv`** and **`pixi`** (and remains fully `pip`-compatible).

### Option 1 — `uv` (Recommended)

Install `tdesi` globally as a CLI tool (add `[modal]` to include the Modal cloud GPU client):

```bash
# Core CLI + RunPod support (zero third-party deps)
uv tool install "tdesi @ git+https://github.com/philippzross/tdesi.git"

# With Modal cloud GPU support
uv tool install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

Or run one-off commands without installing globally:

```bash
uvx --from "git+https://github.com/philippzross/tdesi.git" tdesi info
```

For local development in a cloned repository:

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
uv sync --extra modal --group dev
uv run tdesi info
```

### Option 2 — `pixi`

Inside a cloned checkout (`pyproject.toml` embeds the `[tool.pixi.*]` workspace with `default`, `modal`, `structure`, `dev`, and `all` environments):

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
pixi install -e modal
pixi run -e modal tdesi info
```

Or add `tdesi` as a PyPI dependency in any existing Pixi project:

```bash
pixi add --pypi "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

### Option 3 — `pip`

```bash
pip install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

---

## Quickstart

### 1. Inspect the Bundled TCRAFT Germline Panel & Cloud Readiness

```bash
tdesi info
```

### 2. (Optional) Predict pMHC Conformers from a Peptide Sequence on Modal

If you do not already have pMHC `.cif`/`.pdb` structures, generate conformer ensembles directly from peptide sequences on Modal GPUs (HLA/B2M MSAs are fetched and cached automatically via ColabFold):

```bash
tdesi modal pmhc-boltz2 \
  --run-name nyeso-pmhc \
  --peptides "NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA" \
  --local-out-dir runs/nyeso/pmhc
```

### 3. Initialize a Target Manifest from pMHC Structures

```bash
tdesi init \
  --target-id NYESO \
  --target-cifs path/to/nyeso_state1.cif path/to/nyeso_state2.cif \
  --negative-cifs path/to/nyeso_wt.cif \
  --num-designs 5 \
  --out nyeso_manifest.json
```

### 4. Run Stages 1 → 4

```bash
# Stage 1: Build WT-threaded germline dock atlas (local CPU)
tdesi atlas \
  --manifest nyeso_manifest.json \
  --out-dir runs/nyeso/dock_atlas

# Stage 1b (optional, recommended): Relax 5-chain scaffolds with OpenMM on Modal L4
tdesi modal relax-scaffolds \
  --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --local-out-dir runs/nyeso/dock_atlas_relaxed

# Stage 2: Contrastive CDR3 alpha+beta generation on Modal L4 (or `tdesi design --backend mock` locally)
tdesi modal design \
  --run-name nyeso-gen \
  --manifest nyeso_manifest.json \
  --scaffolds-csv runs/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv \
  --local-out-dir runs/nyeso/gen

# Stage 3a: Prepare Boltz-2 / Protenix inputs + cached V-gene MSAs
tdesi cofold \
  --mode prepare \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --out-dir runs/nyeso/cofold \
  --engines boltz2_xray boltz2_md protenix \
  --msa-dir runs/nyeso/msa_cache \
  --build-msa-cache \
  --fetch-missing-msas

# Stage 3b: Run co-folding on RunPod multi-GPU wave (or Modal via `tdesi modal cofold`, or local GPU via `tdesi cofold --mode run-local`)
tdesi runpod deploy-wave \
  --wave-name nyeso-boltz \
  --manifest nyeso_manifest.json \
  --candidates-csv runs/nyeso/gen/designed_candidates.csv \
  --prepared-dir runs/nyeso/cofold \
  --out-dir runs/nyeso/cofold \
  --msa-dir runs/nyeso/msa_cache \
  --engines boltz2_xray boltz2_md \
  --num-pods 1 --gpu-count 1

# Stage 4: Score, rank, export, and validate final designs
tdesi validate runs/nyeso/cofold/tdesi_designs.csv --manifest nyeso_manifest.json
```

See **[docs/WORKFLOW.md](docs/WORKFLOW.md)** for the complete copy-pasteable workflow across Stages 0–4, Modal vs. RunPod configuration, and scientific caveats.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `tdesi info` | Show bundled TCRAFT germline counts, defaults, and Modal/RunPod readiness |
| `tdesi init` | Create a validated target design manifest JSON from pMHC `.cif`/`.pdb` files |
| `tdesi atlas` | Stage 1 STCRDab/RCSB dock atlas & WT germline threading |
| `tdesi design` | Stage 2 contrastive CDR3α+β inverse folding (local GPU or CPU mock) |
| `tdesi cofold` | Stage 3/4 `prepare`, `run-local`, `score`, and multi-engine `rank-export` |
| `tdesi assemble` | Assemble a V/J/CDR3 candidate CSV into full-length TCRAFT α/β chains |
| `tdesi validate` | Validate a TCR design CSV against TCRAFT rules & optional `--manifest` |
| `tdesi modal` | Dispatch packaged Modal GPU workflows (`smoke`, `pmhc-boltz2`, `pmhc-protenix`, `pmhc-esmfold2`, `relax-pmhc`, `relax-scaffolds`, `design`, `cofold`) |
| `tdesi runpod` | Manage RunPod GPU waves (`status`, `smoke`, `deploy-wave`, `poll-wave`, `pull-wave`, `terminate`, `terminate-all`) |

---

## Cloud Compute Hygiene

- **Modal:** Run `modal setup` (or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`). Verify access with `tdesi modal smoke`. Persistent volumes default to `tdesi-weights` and `tdesi-runs` (override via `TDESI_MODAL_WEIGHTS_VOLUME` / `TDESI_MODAL_RUNS_VOLUME`).
- **RunPod:** Export `RUNPOD_API_KEY` (or store in a gitignored `.env` file). Always pass `--terminate` to `tdesi runpod pull-wave` (or run `tdesi runpod terminate-all`) and confirm `tdesi runpod status` reports `"pods": []`.

---

## Testing & Linting

```bash
uv run pytest -q
uv run ruff check src/ tests/
bash -n src/tdesi/cloud/runpod_batch.sh
```
