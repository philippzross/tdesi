# `AGENTS.md` — Repository Guide for `tdesi`

Concise architecture and invariant reference for contributors and coding agents.

## Repository Map

- `pyproject.toml` — PEP 621 package metadata, `hatchling` dynamic version (`src/tdesi/version.py`), optional extras (`modal`, `structure`), `[dependency-groups]` (`dev`), and `[tool.pixi.*]` workspace config.
- `src/tdesi/`
  - `version.py` — Single source of truth for `__version__`.
  - `__init__.py` — Lazy PEP 562 public Python API (`__getattr__`, `__dir__`, `__all__`).
  - `reference.py`, `assembly.py`, `export.py`, `validation.py` — Core TCRAFT germline reference loader, paired αβ assembly, CSV export, and validator (stdlib only).
  - `data/reference/` — Bundled TCRAFT germline tables (`trav.csv`, `traj.csv`, `trbv.csv`, `trbj.csv`, `constant_regions.json`), defaults (`defaults.json`), and PDB control peptides (`reference_peptides.csv`).
  - `cli/` — Unified `tdesi` CLI (`main.py` lazy dispatcher + `init_manifest.py`, `dock_atlas.py`, `contrastive_design.py`, `cofold_screen.py`, `modal_cli.py`, `runpod.py`).
  - `pipelines/` — Core stage logic (`schemas.py`, `dock_atlas.py`, `contrastive_design.py`, `msa_cache.py`, `cofold_screen.py`).
  - `modal_apps/` — 8 packaged Modal cloud GPU apps (`smoke_test`, `ensemble_boltz2`, `ensemble_protenix`, `ensemble_esmfold2`, `relax_openmm`, `tcr_scaffold_relax`, `tcr_design_gen`, `tcr_cofold_screen`) + OpenMM worker scripts and lazy `structure_utils.py`.
  - `cloud/` — RunPod GraphQL API client, wheel-safe SSH tarball transport (`ssh_transport.py`), multi-GPU wave runner (`wave_runner.py`), and `runpod_batch.sh`.
- `tests/` — Unit, pipeline, Modal import, RunPod transport, CLI help, and packaging contract tests.
- `docs/` — Multi-page user and developer documentation (`docs/index.md` is the hub).
- `release-notes/` — Per-version release notes used for GitHub Releases.

## Core Invariants

1. **Zero required runtime dependencies** for core CPU CLI and Python API. Never add top-level imports of `modal`, `gemmi`, `numpy`, `torch`, or `olga` in `src/tdesi/` modules that run on the CPU CLI path.
2. **Wheel-safe path resolution everywhere:** Never rely on `Path(__file__).parents[...]` escaping `src/tdesi` to find data or configs. Use `importlib.resources.files("tdesi.data.reference")` and `importlib.util.find_spec(...)`.
3. **Keep `tdesi` target-agnostic:** Never hardcode target-specific epitopes, runs, or results into package code or reference data.
4. **Verify before committing:**
   ```bash
   uv run ruff check src/ tests/
   uv run pytest -q
   ```
