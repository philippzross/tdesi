# `tdesi` Documentation

`tdesi` (*TCR Design*) is a general-purpose Python toolkit for structure-guided
paired αβ T-cell receptor (TCR) design, multi-engine co-folding verification,
and consensus ranking on local hardware or cloud GPUs (**Modal** and **RunPod**).

## Start here

- [Introduction and installation](intro.md) — install `tdesi` with `uv`, `pixi`, or `pip` and verify your setup.
- [Command-line tutorial](commandline_tutorial.md) — walk through the full Stage 0 → 4 TCR design workflow from the shell.
- [Python tutorial](python_tutorial.md) — load the bundled TCRAFT reference panel, assemble full-length αβ TCRs, validate designs, and inspect manifests from Python.

## User guides

- [Cloud GPU compute (Modal & RunPod)](cloud_compute.md) — configure Modal persistent volumes or RunPod multi-GPU waves, control costs, and troubleshoot runs.
- [Interpreting scores & caveats](interpreting_scores.md) — understand docking geometry gates, contrastive MPNN scores, co-folding metrics, and allele caveats.

## Reference

- [Command-line tools](commandline_tools.md) — subcommand and option reference for `tdesi`.
- [Configuration & manifest schema](configuration.md) — environment variables, 5-chain convention, bundled reference data, and target manifest JSON format.
- [Changelog](changelog.md) — release highlights and links to per-version release notes.

## Contributors and maintainers

- [Development & package architecture](development.md) — how `tdesi` is structured, why each packaging pattern is used, testing, and releasing.
- [Contributing guide](../CONTRIBUTING.md) — local setup, verification checks, and the PyPI release checklist.
