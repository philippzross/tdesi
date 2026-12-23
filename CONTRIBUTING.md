# Contributing to `tdesi`

Thank you for contributing to **`tdesi`**. This guide covers setting up a
development environment, running checks, and cutting a versioned release.

## Development Setup

`tdesi` uses a standard `src/` package layout built with `hatchling` and
configured for both **`uv`** and **`pixi`**.

### Using `uv` (recommended)

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
uv sync --extra modal --group dev
uv run tdesi info
```

### Using `pixi`

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
pixi install -e all
pixi run -e all check
```

## Development Checks

Run these before opening a pull request:

```bash
# Lint (ruff)
uv run ruff check src/ tests/

# Full test suite (unit, pipeline, Modal import, RunPod, packaging & CLI checks)
uv run pytest -q

# Build sdist + wheel and verify isolated install outside the repo
uv build --out-dir /tmp/tdesi-dist
```

With Pixi:

```bash
pixi run -e all check
```

## Design Invariants to Preserve

1. **Zero required dependencies for core CPU workflows:** `tdesi info`, `init`,
   `atlas`, `design`, `cofold` (prepare/score/rank), `assemble`, `validate`, and
   `runpod` must run using Python 3.11+ stdlib only. Keep optional libraries
   (`modal`, `gemmi`, `numpy`, `olga`, `torch`) imported lazily inside functions
   or inside cloud GPU container entry points.
2. **Wheel-install safety:** Never assume a git checkout on disk. Load bundled
   reference data via `importlib.resources` (`tdesi.reference.default_reference_dir`)
   and locate Modal apps via `importlib.util.find_spec`.
3. **Single source of truth for version:** Edit `src/tdesi/version.py` only;
   `pyproject.toml` reads it dynamically via `[tool.hatch.version]`.
4. **No secrets or large artifacts in git:** Keep `.env`, API keys, `.cif`/`.pdb`
   outputs, checkpoints, and `runs/` out of commits.

## Publishing a Release

Releases follow bare semantic versioning (`MAJOR.MINOR.PATCH`, e.g., `0.2.0`,
or `v0.2.0` GitHub tags; `.github/workflows/release.yml` strips a leading `v`
and verifies an exact match with `src/tdesi/version.py`).

1. **Bump the version** in `src/tdesi/version.py`.
2. **Write release notes** in `release-notes/<version>.md` and link them in
   `docs/changelog.md`.
3. **Verify locally:**
   ```bash
   uv run ruff check src/ tests/
   uv run pytest -q
   uv build
   ```
4. **Merge to `main`** once GitHub Actions CI passes across Python 3.11–3.13 and
   the wheel smoke test.
5. **Create a GitHub Release** targeting the merged commit:
   ```bash
   gh release create v<version> \
     --title "tdesi <version>" \
     --notes-file release-notes/<version>.md
   ```
   Publishing the release triggers `.github/workflows/release.yml`, which checks
   the tag against `src/tdesi/version.py`, builds distributions via
   `.github/workflows/build.yml`, and uploads them to PyPI via Trusted
   Publishing (once the `release` environment is configured on PyPI and GitHub).
6. **Verify the published wheel** by installing into a clean environment outside
   the repo and running `tdesi --version && tdesi info`.
