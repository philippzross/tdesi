# Configuration & Manifest Schema

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TDESI_REF_DIR` | Bundled `tdesi/data/reference` | Override path to TCRAFT germline tables (`trav.csv`, `traj.csv`, `trbv.csv`, `trbj.csv`, `constant_regions.json`, `defaults.json`). |
| `TDESI_MANIFEST_PATH` | *(none)* | Default manifest JSON path when `--manifest` is omitted by pipeline helpers. |
| `TDESI_MODAL_WEIGHTS_VOLUME` | `tdesi-weights` | Modal persistent volume name for model weights (Boltz-2, Protenix, ESMFold, MPNN). |
| `TDESI_MODAL_RUNS_VOLUME` | `tdesi-runs` | Modal persistent volume name for cloud run artifacts and checkpoints. |
| `RUNPOD_API_KEY` | *(unset)* | RunPod API key required by `tdesi runpod` commands. |

## 5-Chain Structural Convention

Input pMHC files may be `.cif`, `.cif.gz`, or `.pdb`. By default `tdesi` uses:

| Chain | Role | Required in pMHC Input? | Notes |
| :---: | :--- | :---: | :--- |
| `A` | HLA heavy chain | Yes | Full ectodomain (or α1–α2 groove if using `--groove-only` in Stage 3) |
| `B` | β2-microglobulin (B2M) | Optional | Falls back to canonical human B2M sequence when absent |
| `C` | Peptide | Yes | Must match across all `--target-cifs` (and separately across `--negative-cifs`) |
| `D` | TCR α chain | Output / co-fold | Added during Stage 1 docking and Stage 3 co-folding |
| `E` | TCR β chain | Output / co-fold | Added during Stage 1 docking and Stage 3 co-folding |

Override input chain IDs during `tdesi init` via `--hla-chain`, `--b2m-chain`,
and `--peptide-chain`.

## Bundled Reference Data

All reference data lives under `src/tdesi/data/reference/` and is loaded via
`importlib.resources.files("tdesi.data.reference")` so it works identically from
source checkouts and installed wheels:

- `trav.csv` (45 genes), `traj.csv` (60 genes), `trbv.csv` (47 genes), `trbj.csv` (12 genes)
- `constant_regions.json` (`TRAC` 140 aa, `TRBC` 179 aa)
- `defaults.json` (CDR3 length bounds `10–18`, default 5 designs/target, canonical HLA-A\*02:01 & B2M sequences, default `3REW`/`7ZUC` decoys)
- `reference_peptides.csv` (6 empirical PDB HLA-A\*02:01 controls)

## Target Manifest JSON

Generated and validated by `tdesi init` (schema defined in
`src/tdesi/pipelines/schemas.py`). Key top-level sections:

- `schema_version`, `team_slug` (output ID prefix), `team_display_name`
- `chain_convention`, `hla_a0201_heavy_seq`, `human_b2m_seq`
- `targets`: per-target peptide, optional WT control, portfolio weights, and `conformers` (`positive_design`, `positive_eval`, `negative_eval`)
- `unrelated_decoys`: off-target pMHC controls screened during Stage 3
- `geometry_gates`, `contrastive_defaults`, `budget_guardrails`
