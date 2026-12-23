"""Shared Modal volumes, GPU presets, and image helpers for tdesi workflows."""

from __future__ import annotations

import os
from pathlib import Path

import modal

from tdesi.reference import default_reference_dir

LOCAL_REFERENCE_DIR: Path = default_reference_dir()
REMOTE_REFERENCE_DIR = "/app/tdesi_data/reference"

# Persistent Modal Volume names (overridable via env vars) and container mount paths.
WEIGHTS_VOLUME_NAME = os.environ.get("TDESI_MODAL_WEIGHTS_VOLUME", "tdesi-weights")
RUNS_VOLUME_NAME = os.environ.get("TDESI_MODAL_RUNS_VOLUME", "tdesi-runs")
WEIGHTS_MOUNT_PATH = "/weights"
RUNS_MOUNT_PATH = "/runs"

# Recommended GPU tiers by workload.
GPU_FAST = "L4"  # Smoke tests, OpenMM implicit relax, LigandMPNN / SolubleMPNN, ESMFold2.1
GPU_FOLD = "L40S"  # 48 GB VRAM — Boltz-2, Protenix, explicit GCMC + MD
GPU_HEAVY = "A100-80GB"  # Large ensembles and heavy counter-screening
GPU_MAX = "H100"  # Peak throughput sweeps


def get_weights_volume() -> modal.Volume:
    """Return (creating if needed) the persistent volume caching model weights & databases."""
    return modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)


def get_runs_volume() -> modal.Volume:
    """Return (creating if needed) the persistent volume storing structures and run outputs."""
    return modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)


def standard_volumes() -> dict[str, modal.Volume]:
    """Mount mapping for both shared tdesi persistent volumes."""
    return {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        RUNS_MOUNT_PATH: get_runs_volume(),
    }


def with_tdesi_context(image: modal.Image) -> modal.Image:
    """Attach bundled TCRAFT reference data and the installed `tdesi` package onto a Modal image.

    Call this as the final step on any custom model image so `add_local_*` layers
    are mounted cleanly after build steps, whether `tdesi` is installed from a wheel
    or an editable checkout.
    """
    ref_dir = default_reference_dir()
    return (
        image.env({"TDESI_REF_DIR": REMOTE_REFERENCE_DIR})
        .add_local_dir(str(ref_dir), remote_path=REMOTE_REFERENCE_DIR)
        .add_local_python_source("tdesi")
    )


def base_python_image(python_version: str = "3.12") -> modal.Image:
    """Minimal Debian-slim Python image preloaded with tdesi and TCRAFT reference data."""
    return with_tdesi_context(modal.Image.debian_slim(python_version=python_version))
