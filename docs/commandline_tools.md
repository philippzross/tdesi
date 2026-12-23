# Command-Line Tools Reference

Every workflow in `tdesi` is exposed through the single `tdesi` executable
(or `python -m tdesi`). Subcommands are lazy-loaded on dispatch so
`tdesi --help` and `tdesi <subcommand> --help` stay instant without importing
optional dependencies.

## Global Options

```bash
tdesi [--version] [--ref-dir PATH] <subcommand> [options]
```

- `--version` — print the installed `tdesi` version (from `tdesi.version.__version__`).
- `--ref-dir PATH` — override the bundled TCRAFT reference directory (also configurable via `TDESI_REF_DIR`).

## Subcommands

| Subcommand | Module | Summary |
| :--- | :--- | :--- |
| `tdesi info` | `tdesi.cli.main` | Print bundled TCRAFT panel counts, default decoys, and Modal/RunPod readiness. |
| `tdesi init` | `tdesi.cli.init_manifest` | Parse local pMHC `.cif`/`.pdb` files into a validated target manifest JSON. |
| `tdesi atlas` | `tdesi.cli.dock_atlas` | Stage 1: build canonical STCRDab/RCSB germline dock atlas & WT-threaded 5-chain twins. |
| `tdesi design` | `tdesi.cli.contrastive_design` | Stage 2: contrastive CDR3α+β inverse folding (`LigandMPNN`/`SolubleMPNN`/`mock`) + OLGA scoring. |
| `tdesi cofold` | `tdesi.cli.cofold_screen` | Stage 3/4: `prepare`, `run-local`, `score`, and `rank-export` multi-engine co-folding screens. |
| `tdesi assemble` | `tdesi.cli.main` | Assemble a candidate CSV (`Epitope,V_alpha,CDR3_alpha,J_alpha,V_beta,CDR3_beta,J_beta`) into full-length TCRAFT chains. |
| `tdesi validate` | `tdesi.cli.main` | Validate a TCR design CSV against TCRAFT rules and an optional target manifest (`--json`, `--strict-warnings`). |
| `tdesi modal` | `tdesi.cli.modal_cli` | List or dispatch packaged Modal cloud GPU apps (`list`, `smoke`, `pmhc-boltz2`, `pmhc-protenix`, `pmhc-esmfold2`, `relax-pmhc`, `relax-scaffolds`, `design`, `cofold`). |
| `tdesi runpod` | `tdesi.cli.runpod` | Manage RunPod GPU pods (`status`, `smoke`, `deploy-wave`, `poll-wave`, `pull-wave`, `terminate`). |

Run `tdesi <subcommand> --help` for the complete flag reference of any command.
