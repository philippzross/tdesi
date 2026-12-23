"""Quick end-to-end Modal GPU + Volume + TCRAFT reference smoke test.

Run via:
    tdesi modal smoke
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FAST,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    base_python_image,
    get_runs_volume,
    standard_volumes,
)

app = modal.App("tdesi-smoke-test")
image = base_python_image()
runs_vol = get_runs_volume()


@app.function(
    image=image,
    gpu=GPU_FAST,
    volumes=standard_volumes(),
    timeout=180,
)
def verify_environment() -> dict[str, Any]:
    """Verify GPU visibility, mounted volumes, and TCRAFT reference assembly inside Modal."""
    from tdesi import assemble_tcr, load_reference

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()

    ref = load_reference()
    sample = assemble_tcr(
        v_alpha="TRAV21",
        cdr3_alpha="CAVRSSNDYKLSF",
        j_alpha="TRAJ20",
        v_beta="TRBV12-3",
        cdr3_beta="CASSPSGWEQYF",
        j_beta="TRBJ2-7",
        ref=ref,
    )

    weights_dir = Path(WEIGHTS_MOUNT_PATH)
    runs_dir = Path(RUNS_MOUNT_PATH)
    assert weights_dir.is_dir(), f"Weights volume missing at {weights_dir}"
    assert runs_dir.is_dir(), f"Runs volume missing at {runs_dir}"

    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "gpu": gpu_info,
        "gene_counts": {
            "TRAV": len(ref.trav),
            "TRAJ": len(ref.traj),
            "TRBV": len(ref.trbv),
            "TRBJ": len(ref.trbj),
        },
        "sample_assembly_lengths": {
            "alpha_variable": len(sample.alpha_variable),
            "beta_variable": len(sample.beta_variable),
            "alpha_full": len(sample.alpha_full),
            "beta_full": len(sample.beta_full),
        },
        "weights_volume_entries": sorted(p.name for p in weights_dir.iterdir()),
    }

    smoke_dir = runs_dir / "_smoke_test"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_file = smoke_dir / "last_run.json"
    smoke_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    runs_vol.commit()
    result["persisted_to"] = str(smoke_file)
    return result


@app.local_entrypoint()
def main() -> None:
    report = verify_environment.remote()
    print(json.dumps(report, indent=2))
