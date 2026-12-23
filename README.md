[![CI](https://github.com/philippzross/tdesi/actions/workflows/ci.yml/badge.svg)](https://github.com/philippzross/tdesi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

# `tdesi`

`tdesi` (*TCR Design*) is a general-purpose Python package for structure-guided
paired αβ T-cell receptor (TCR) design, multi-engine co-folding verification,
and consensus ranking with cloud GPU support on **Modal** and **RunPod**.

Given target peptide–MHC (pMHC) structures — or peptide sequences alone — `tdesi`
handles the full workflow:

- **Stage 0 (optional):** Generate and OpenMM-relax pMHC conformer ensembles from sequence on Modal (`Boltz-2`, `Protenix`, `ESMFold2.1`).
- **Stages 1–2:** Build a canonical STCRDab/RCSB germline dock atlas, thread exact wild-type TCRAFT frameworks (*Gaglione et al., Immunity 2026*), and run contrastive CDR3α+β inverse folding (`LigandMPNN`/`SolubleMPNN` + `OLGA`).
- **Stages 3–4:** Cross-validate candidates via cached V-gene MSAs across `Boltz-2` (`x-ray`/`md`), unrelated HLA-A\*02:01 decoys, and `Protenix-MSA` (on Modal, RunPod, or local GPUs), then rank, assemble, and validate final TCR designs.

The core Python library, bundled TCRAFT human germline reference panel, Stage 1
dock atlas builder, MSA cache, validator, and RunPod orchestrator require
**Python 3.11+ stdlib only**.

> **Scientific note:** All pipeline scores (`LL`, `iPAE`, `ipTM`,
> `delta_decoy_*`, `final_score`) are **computational proxies**, not measured
> binding affinities or safety screens. Experimental validation is required
> before functional or therapeutic claims.

## Install

`tdesi` requires Python 3.11+ and is configured primarily for **`uv`** and
**`pixi`** (while staying fully **`pip`**-compatible).

### `uv` (recommended)

```bash
# Core CLI + RunPod support (zero third-party deps)
uv tool install "tdesi @ git+https://github.com/philippzross/tdesi.git"

# With Modal cloud GPU support
uv tool install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

Or run without installing globally:

```bash
uvx --from "git+https://github.com/philippzross/tdesi.git" tdesi info
```

For local development:

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
uv sync --extra modal --group dev
uv run tdesi info
```

### `pixi`

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
pixi install -e modal
pixi run -e modal tdesi info
```

Or add to an existing Pixi project:

```bash
pixi add --pypi "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

### `pip`

```bash
pip install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

## Quick start (Python)

```python
from tdesi import DesignCandidate, assemble_tcr, build_design_rows, validate_design_rows

tcr = assemble_tcr(
    v_alpha="TRAV12-2",
    cdr3_alpha="CAVNVAGKSTF",
    j_alpha="TRAJ27",
    v_beta="TRBV6-5",
    cdr3_beta="CASSYVGNTGELFF",
    j_beta="TRBJ2-2",
)
print(len(tcr.alpha_full), len(tcr.beta_full))

rows = build_design_rows(
    [
        DesignCandidate(
            epitope="SLLMWITQC",
            v_alpha="TRAV12-2",
            cdr3_alpha="CAVNVAGKSTF",
            j_alpha="TRAJ27",
            v_beta="TRBV6-5",
            cdr3_beta="CASSYVGNTGELFF",
            j_beta="TRBJ2-2",
            rank=1,
        )
    ],
    prefix="nyeso",
)
report = validate_design_rows(rows, expected_prefix="nyeso")
print(report.format_text())
```

See the [Python tutorial](docs/python_tutorial.md) for manifest loading and CSV export.

## Command line

Inspect the bundled TCRAFT reference panel and cloud readiness:

```bash
tdesi info
```

Initialize a target manifest from local pMHC `.cif`/`.pdb` structures (or
generate conformers from peptide sequence first with `tdesi modal pmhc-boltz2`):

```bash
tdesi init \
  --target-id NYESO \
  --target-cifs path/to/nyeso_state1.cif path/to/nyeso_state2.cif \
  --negative-cifs path/to/nyeso_wt1.cif \
  --num-designs 5 \
  --out nyeso_manifest.json
```

Run the pipeline stages locally or on cloud GPUs:

```bash
# Stage 1: Germline dock atlas (local CPU)
tdesi atlas --manifest nyeso_manifest.json --out-dir runs/nyeso/dock_atlas

# Stage 2: Contrastive CDR3α+β inverse folding (Modal L4)
tdesi modal design \
  --run-name nyeso-gen \
  --manifest nyeso_manifest.json \
  --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --local-out-dir runs/nyeso/gen

# Stage 3: Multi-engine co-folding (Modal L40S or RunPod multi-GPU waves)
tdesi modal list
tdesi runpod status

# Validate final TCRAFT design CSV
tdesi validate runs/nyeso/nyeso_designs.csv --manifest nyeso_manifest.json
```

Run `tdesi --help` or `tdesi <subcommand> --help` for full options.

## Documentation

Browse the full documentation starting at [docs/index.md](docs/index.md):

- [Introduction and installation](docs/intro.md) — start here
- [Command-line tutorial](docs/commandline_tutorial.md) and [Python tutorial](docs/python_tutorial.md)
- [Cloud GPU compute (Modal & RunPod)](docs/cloud_compute.md) — persistent volumes, RunPod waves, and cost hygiene
- [Interpreting scores & caveats](docs/interpreting_scores.md) — metrics, TCRAFT validation, and non-A\*02:01 alleles
- [Command-line tools](docs/commandline_tools.md) and [Configuration](docs/configuration.md)
- [Development & package architecture](docs/development.md) and [Contributing](CONTRIBUTING.md)
- [Changelog](docs/changelog.md)
