# Development & Package Architecture

This guide explains how `tdesi` is organized as a modern Python package —
combining structural best practices inspired by
[`openvax/mhcflurry`](https://github.com/openvax/mhcflurry) with modern
**`uv`**, **`pixi`**, and **`hatchling`** tooling.

## Directory Layout

```text
tdesi/
├── .github/workflows/       # Automated CI (lint/test/wheel smoke), reusable build, PyPI release
├── docs/                    # User-journey documentation (index -> intro -> tutorials -> reference)
├── release-notes/           # Per-version release notes attached to GitHub Releases
├── src/tdesi/               # src/ layout prevents accidentally importing uninstalled local code
│   ├── version.py           # Single source of truth for __version__ (read by pyproject.toml)
│   ├── __init__.py          # Lazy PEP 562 public Python API (__getattr__, __dir__, __all__)
│   ├── __main__.py          # Enables `python -m tdesi`
│   ├── reference.py         # Bundled TCRAFT reference loader (importlib.resources)
│   ├── assembly.py          # Full-length αβ TCR chain stitching
│   ├── export.py            # Design CSV generation
│   ├── validation.py        # TCRAFT structural & developability validator
│   ├── data/reference/      # Packaged germline tables, constant regions, and defaults
│   ├── cli/                 # Unified CLI dispatcher (main.py) + subcommand modules
│   ├── pipelines/           # Core Stage 1-4 algorithms and manifest schema
│   ├── modal_apps/          # 8 packaged Modal GPU apps + OpenMM workers
│   └── cloud/               # Wheel-safe RunPod GraphQL API, SSH transport, and wave runner
├── tests/                   # Unit, pipeline, cloud, CLI help, and packaging contract tests
├── AGENTS.md                # Compact repo map & invariants for developers and coding agents
├── CONTRIBUTING.md          # Setup, verification checks, and step-by-step release checklist
├── LICENSE                  # MIT license (referenced by pyproject.toml)
├── README.md                # Landing page: badges, install, Python & CLI quickstart, docs links
└── pyproject.toml           # Single PEP 621/735 config for hatchling, uv, pixi, pytest, and ruff
```

## Key Packaging Patterns Used in `tdesi`

1. **`src/` layout + `hatchling` (`pyproject.toml`):**
   Placing the package in `src/tdesi/` ensures tests and editable installs
   always test the packaged distribution rather than accidentally importing an
   uninstalled root directory. `pyproject.toml` replaces legacy `setup.py` and
   `requirements.txt` files while embedding `[tool.pixi.*]` and PEP 735
   `[dependency-groups]` in one file.
2. **Single-source dynamic versioning (`src/tdesi/version.py`):**
   `__version__` lives in one tiny file with zero imports. `pyproject.toml`
   reads it dynamically via `[tool.hatch.version]`, and `.github/workflows/release.yml`
   checks that every GitHub Release tag matches `version.py` before publishing.
3. **Lazy imports everywhere (`__init__.py`, `cli/main.py`, `modal_apps/structure_utils.py`):**
   `tdesi/__init__.py` uses PEP 562 `__getattr__`, and `tdesi/cli/main.py`
   dispatches subcommands via `importlib.import_module`. This keeps
   `tdesi --help` and `import tdesi` instant and avoids forcing heavy optional
   dependencies (`modal`, `gemmi`, `numpy`, `torch`) on CPU users.
4. **Wheel-safe resource & app discovery (`importlib.resources` & `importlib.util`):**
   Never use `Path(__file__).parents[...]` to escape the package directory.
   Reference tables are loaded via `importlib.resources.files("tdesi.data.reference")`
   and Modal app scripts are located inside `site-packages` via
   `importlib.util.find_spec`.
5. **Contract tests for packaging & CLI (`tests/test_packaging.py`, `tests/test_cli_help.py`):**
   Dedicated tests assert that `pyproject.toml` metadata stays synchronized with
   `version.py`, console entry points resolve cleanly, `tests/` is never bundled
   in wheels, every subcommand responds to `--help`, and `import tdesi` pulls in
   no optional third-party libraries.
6. **Automated CI + Trusted Publishing (`.github/workflows/`):**
   Every push/PR runs `ruff`, a Python 3.11–3.13 `pytest` matrix, and an
   isolated wheel build + CLI smoke test outside the checkout. Publishing a
   GitHub Release builds distributions via `build.yml` and publishes to PyPI
   via OIDC Trusted Publishing (`release.yml`) without long-lived API tokens.

## Common Developer Commands

```bash
# uv workflow
uv sync --extra modal --group dev
uv run ruff check src/ tests/
uv run pytest -q
uv build

# pixi workflow
pixi install -e all
pixi run -e all check
```
