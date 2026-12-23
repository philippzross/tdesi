"""Modal L4 wrapper for Contrastive Atlas-Guided TCR CDR3 Design.

Installs LigandMPNN + PyTorch + gemmi + olga (and optional hermes), caches
model weights under `/weights/ligandmpnn` and `/weights/hermes`, and executes
`tdesi.pipelines.contrastive_design.run_contrastive_design_pipeline`.

Example:
    tdesi modal design \\
        --run-name nyeso-gen \\
        --manifest nyeso_manifest.json \\
        --scaffolds-csv runs/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv \\
        --local-out-dir runs/nyeso/gen
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FAST,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_tdesi_context,
)

app = modal.App("tdesi-tcr-design-gen")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

LIGANDMPNN_REPO_DIR = "/opt/LigandMPNN"
LIGANDMPNN_WEIGHTS_DIR = f"{WEIGHTS_MOUNT_PATH}/ligandmpnn"
HERMES_WEIGHTS_DIR = f"{WEIGHTS_MOUNT_PATH}/hermes"

tcr_design_image = with_tdesi_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-runtime-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git", "wget", "curl", "ca-certificates")
    .pip_install(
        "torch",
        "numpy>=1.26,<2",
        "gemmi",
        "biopython",
        "pyyaml",
        "scipy",
        "prody",
        "ml-collections",
        "dm-tree",
        "setuptools",
    )
    .run_commands(
        f"git clone --depth 1 https://github.com/dauparas/LigandMPNN.git {LIGANDMPNN_REPO_DIR}",
        # OLGA 1.2.4/1.3.0 installs cleanly on Python 3.12 with numpy>=1.26,<2 pinned above.
        "pip install --no-cache-dir olga",
        # Optional StatPhysBio/hermes installation (requires isolated numpy<2 env / external
        # weights; kept non-fatal so the LigandMPNN/SolubleMPNN/OLGA image always builds).
        "pip install --no-cache-dir git+https://github.com/StatPhysBio/hermes.git || "
        "echo '[warn] optional hermes install skipped; proxy fallback will be used.'",
    )
    .env(
        {
            "LIGANDMPNN_REPO_DIR": LIGANDMPNN_REPO_DIR,
            "PYTHONUNBUFFERED": "1",
        }
    )
)


def _ensure_ligandmpnn_weights(weights_dir: Path, checkpoint_name: str) -> Path:
    """Download LigandMPNN checkpoint parameters into persistent volume if absent."""
    candidates = [
        weights_dir / checkpoint_name,
        weights_dir / "model_params" / checkpoint_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    weights_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(LIGANDMPNN_REPO_DIR) / "get_model_params.sh"
    if not script_path.is_file():
        raise FileNotFoundError(f"LigandMPNN get_model_params.sh not found at {script_path}.")
    print(f"[tcr_design_gen] Downloading LigandMPNN weights to {weights_dir}...", flush=True)
    subprocess.run(
        ["bash", str(script_path), str(weights_dir)],
        check=True,
    )
    weights_vol.commit()

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Checkpoint {checkpoint_name!r} still missing in {weights_dir} after download."
    )


def _rebase_cif_path(raw_path: str, base_dir: Path, target_id: str) -> str:
    """Keep existing CIF paths untouched; otherwise resolve against uploaded volume layout."""
    cleaned = raw_path.strip()
    if not cleaned:
        return raw_path
    existing = Path(cleaned)
    if existing.is_file():
        return cleaned
    name = existing.name
    for candidate in (
        base_dir / "docked" / target_id / name,
        base_dir / name,
    ):
        if candidate.is_file():
            return str(candidate)
    return raw_path


def _rebase_scaffold_paths(scaffolds: list[Any], base_dir: Path) -> list[Any]:
    """Rebase docked target/WT/MHC-only CIF paths relative to ``scaffolds_csv.parent``."""
    from dataclasses import replace

    rebased: list[Any] = []
    for scaf in scaffolds:
        wt_json = (scaf.docked_wt_cifs_json or "").strip()
        if wt_json:
            parsed_wt = json.loads(wt_json)
            if isinstance(parsed_wt, dict):
                wt_json = json.dumps(
                    {
                        str(k): _rebase_cif_path(str(v), base_dir, scaf.target_id)
                        for k, v in parsed_wt.items()
                    }
                )
            elif isinstance(parsed_wt, list):
                wt_json = json.dumps(
                    [_rebase_cif_path(str(v), base_dir, scaf.target_id) for v in parsed_wt]
                )
        rebased.append(
            replace(
                scaf,
                docked_target_cif=_rebase_cif_path(
                    scaf.docked_target_cif, base_dir, scaf.target_id
                ),
                docked_wt_cifs_json=wt_json,
                docked_mhc_only_cif=_rebase_cif_path(
                    scaf.docked_mhc_only_cif, base_dir, scaf.target_id
                ),
            )
        )
    return rebased


def _pack_inline_scaffolds(scaffolds_csv: Path) -> dict[str, Any]:
    """Bundle a local scaffold CSV and its referenced CIFs for turnkey remote execution."""
    import csv

    base_dir = scaffolds_csv.parent
    csv_text = scaffolds_csv.read_text(encoding="utf-8")
    files: dict[str, bytes] = {}

    def _add_cif(raw_path: str, target_id: str) -> None:
        cleaned = (raw_path or "").strip()
        if not cleaned:
            return
        cand = Path(cleaned)
        resolved: Path | None = None
        if cand.is_file():
            resolved = cand
        else:
            for alt in (
                base_dir / cleaned,
                base_dir / "docked" / target_id / cand.name,
                base_dir / cand.name,
            ):
                if alt.is_file():
                    resolved = alt
                    break
        if resolved is None:
            raise FileNotFoundError(
                f"Local scaffold CSV {scaffolds_csv} references missing CIF {raw_path!r} "
                f"(target={target_id})."
            )
        rel_key = f"{target_id}/{resolved.name}"
        if rel_key not in files:
            files[rel_key] = resolved.read_bytes()

    reader = csv.DictReader(csv_text.splitlines())
    for row in reader:
        target_id = (row.get("target_id") or "").strip()
        _add_cif(row.get("docked_target_cif") or "", target_id)
        _add_cif(row.get("docked_mhc_only_cif") or "", target_id)
        wt_json = (row.get("docked_wt_cifs_json") or "").strip()
        if wt_json:
            parsed_wt = json.loads(wt_json)
            if isinstance(parsed_wt, dict):
                for v in parsed_wt.values():
                    _add_cif(str(v), target_id)
            elif isinstance(parsed_wt, list):
                for v in parsed_wt:
                    _add_cif(str(v), target_id)

    return {
        "csv_name": scaffolds_csv.name,
        "csv_text": csv_text,
        "files": files,
    }


@app.function(
    image=tcr_design_image,
    gpu=GPU_FAST,  # L4 — fast inverse-folding logit extraction
    cpu=4.0,
    memory=16384,
    volumes=standard_volumes(),
    timeout=1800,
)
def run_contrastive_design_remote(
    run_name: str,
    scaffolds_csv: str,
    targets: list[str] | None = None,
    backend: str = "ligandmpnn",
    model_type: str = "ligand_mpnn",
    checkpoint_name: str | None = None,
    sampling_mode: str = "joint_autoregressive",
    n_samples_per_scaffold: int | None = None,
    lambda_wt: float | None = None,
    lambda_mhc: float | None = None,
    gamma_repertoire: float | None = None,
    temperature: float | None = None,
    wt_agg: str = "max",
    seed: int = 42,
    score_all_conformers: bool = True,
    use_multistate_positive: bool = False,
    allow_internal_cys: bool = False,
    max_candidates_per_target: int | None = None,
    smoke_test: bool = False,
    use_hermes: bool = True,
    use_olga: bool = True,
    max_per_scaffold: int | None = 5,
    margin_anchored: bool = True,
    zero_proxy_weights: bool = True,
    soft_liability_penalty: float = 0.0,
    inline_payload: dict[str, Any] | None = None,
    manifest_text: str | None = None,
) -> dict[str, Any]:
    """Run contrastive CDR3 generation on a Modal L4 GPU and persist CSVs to `/runs`."""
    import shutil
    import tempfile

    from tdesi.pipelines.contrastive_design import (
        DEFAULT_MPNN_CHECKPOINTS,
        ContrastiveDesignConfig,
        HermesBackend,
        InverseFoldingScorer,
        LigandMPNNBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )
    from tdesi.pipelines.schemas import (
        DOCK_ATLAS_COLUMNS,
        ScaffoldRecord,
        load_design_manifest,
        read_records_csv,
    )

    t0 = time.perf_counter()
    inline_root: Path | None = None
    manifest_tmp_path: Path | None = None
    try:
        if manifest_text is not None:
            inline_base = Path("/tmp/inline_manifests")
            inline_base.mkdir(parents=True, exist_ok=True)
            fd_dir = Path(tempfile.mkdtemp(prefix=f"{Path(run_name).name}_", dir=inline_base))
            manifest_tmp_path = fd_dir / "manifest.json"
            manifest_tmp_path.write_text(manifest_text, encoding="utf-8")
            manifest = load_design_manifest(manifest_tmp_path)
        else:
            raise ValueError(
                "manifest_text is required; pass --manifest <path> "
                "when invoking `tdesi modal design`."
            )
        defaults = manifest.contrastive_defaults

        if model_type not in DEFAULT_MPNN_CHECKPOINTS:
            raise ValueError(
                f"Unsupported model_type={model_type!r}; expected one of "
                f"{sorted(DEFAULT_MPNN_CHECKPOINTS)}."
            )
        if sampling_mode not in {"independent", "joint_autoregressive"}:
            raise ValueError(
                f"Unsupported sampling_mode={sampling_mode!r}; expected "
                "'independent' or 'joint_autoregressive'."
            )

        if inline_payload is not None:
            inline_base = Path("/tmp/inline_scaffolds")
            inline_base.mkdir(parents=True, exist_ok=True)
            inline_root = Path(tempfile.mkdtemp(prefix=f"{Path(run_name).name}_", dir=inline_base))
            for rel_key, raw_bytes in inline_payload.get("files", {}).items():
                dest = inline_root / "docked" / rel_key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_bytes)
            scaffolds_path = inline_root / str(
                inline_payload.get("csv_name") or "dock_atlas_scaffolds.csv"
            )
            scaffolds_path.write_text(str(inline_payload["csv_text"]), encoding="utf-8")
        else:
            scaffolds_path = Path(scaffolds_csv)
            if not scaffolds_path.is_file():
                raise FileNotFoundError(
                    f"Scaffolds CSV not found inside Modal container: {scaffolds_path}. "
                    "Ensure it lives under /runs on the tdesi-runs volume, or pass a "
                    "valid local CSV path to inline it automatically."
                )

        eff_n_samples = (
            n_samples_per_scaffold
            if n_samples_per_scaffold is not None
            else defaults.n_samples_per_scaffold
        )
        eff_max_per_target = max_candidates_per_target
        if smoke_test:
            smoke_cap = manifest.budget_guardrails.modal_smoke_max_candidates_per_target
            eff_max_per_target = (
                smoke_cap if eff_max_per_target is None else min(eff_max_per_target, smoke_cap)
            )
            if n_samples_per_scaffold is None:
                eff_n_samples = min(eff_n_samples, 15)

        if_scorer: InverseFoldingScorer
        if backend == "mock":
            if_scorer = MockInverseFoldingBackend(seed=seed)
        else:
            eff_checkpoint = checkpoint_name or DEFAULT_MPNN_CHECKPOINTS[model_type]
            _ensure_ligandmpnn_weights(Path(LIGANDMPNN_WEIGHTS_DIR), eff_checkpoint)
            if_scorer = LigandMPNNBackend(
                weights_dir=LIGANDMPNN_WEIGHTS_DIR,
                checkpoint_name=eff_checkpoint,
                model_type=model_type,
                ligandmpnn_repo_dir=LIGANDMPNN_REPO_DIR,
                seed=seed,
            )

        Path(HERMES_WEIGHTS_DIR).mkdir(parents=True, exist_ok=True)
        physics_scorer = HermesBackend(weights_dir=HERMES_WEIGHTS_DIR, use_hermes=use_hermes)
        repertoire_prior = VDJNativenessPrior(use_olga=use_olga)

        config = ContrastiveDesignConfig(
            lambda_wt=defaults.lambda_wt if lambda_wt is None else lambda_wt,
            lambda_mhc=defaults.lambda_mhc if lambda_mhc is None else lambda_mhc,
            gamma_repertoire=(
                defaults.gamma_repertoire if gamma_repertoire is None else gamma_repertoire
            ),
            temperature=defaults.temperature if temperature is None else temperature,
            n_samples_per_scaffold=eff_n_samples,
            wt_agg="mean" if wt_agg == "mean" else "max",
            seed=seed,
            disallow_internal_cys=not allow_internal_cys,
            score_all_conformers=score_all_conformers,
            max_candidates_per_target=eff_max_per_target,
            max_per_scaffold=max_per_scaffold,
            use_multistate_positive=use_multistate_positive,
            margin_anchored=margin_anchored,
            model_type=model_type,  # type: ignore[arg-type]
            sampling_mode=sampling_mode,  # type: ignore[arg-type]
            zero_proxy_weights=zero_proxy_weights,
            soft_liability_penalty=soft_liability_penalty,
        )

        scaffolds = read_records_csv(
            scaffolds_path, ScaffoldRecord, required_columns=DOCK_ATLAS_COLUMNS
        )
        scaffolds = _rebase_scaffold_paths(scaffolds, scaffolds_path.parent)
        out_dir = Path(RUNS_MOUNT_PATH) / run_name / "gen"

        result = run_contrastive_design_pipeline(
            manifest=manifest,
            scaffolds=scaffolds,
            out_dir=out_dir,
            config=config,
            targets=targets,
            if_scorer=if_scorer,
            physics_scorer=physics_scorer,
            repertoire_prior=repertoire_prior,
        )

        weights_vol.commit()
        runs_vol.commit()

        elapsed_total = round(time.perf_counter() - t0, 2)
        payload: dict[str, Any] = {
            "run_name": run_name,
            "remote_out_dir": str(out_dir),
            "designed_candidates_csv": str(result.designed_candidates_csv),
            "all_conformer_scores_csv": (
                str(result.all_conformer_scores_csv) if result.all_conformer_scores_csv else None
            ),
            "summary_json": str(result.summary_json),
            "smoke_test": smoke_test,
            "elapsed_total_sec": elapsed_total,
            "stats": result.stats,
            "designed_candidates_text": result.designed_candidates_csv.read_text(encoding="utf-8"),
            "all_conformer_scores_text": (
                result.all_conformer_scores_csv.read_text(encoding="utf-8")
                if result.all_conformer_scores_csv
                else None
            ),
        }
        return payload
    finally:
        if inline_root is not None and inline_root.exists():
            shutil.rmtree(inline_root, ignore_errors=True)
        if manifest_tmp_path is not None and manifest_tmp_path.parent.exists():
            shutil.rmtree(manifest_tmp_path.parent, ignore_errors=True)


@app.local_entrypoint()
def main(
    run_name: str = "tdesi-design",
    scaffolds_csv: str = "",
    targets: str = "",
    manifest: str = "",
    backend: str = "ligandmpnn",
    model_type: str = "ligand_mpnn",
    checkpoint_name: str = "",
    sampling_mode: str = "joint_autoregressive",
    n_samples_per_scaffold: int = 0,
    lambda_wt: float = -1.0,
    lambda_mhc: float = -1.0,
    gamma_repertoire: float = -1.0,
    temperature: float = -1.0,
    wt_agg: str = "max",
    seed: int = 42,
    score_all_conformers: bool = True,
    use_multistate_positive: bool = False,
    allow_internal_cys: bool = False,
    max_candidates_per_target: int = 0,
    max_per_scaffold: int = 5,
    margin_anchored: bool = True,
    zero_proxy_weights: bool = True,
    soft_liability_penalty: float = 0.0,
    use_hermes: bool = True,
    use_olga: bool = True,
    smoke_test: bool = False,
    local_out_dir: str = "",
) -> None:
    """Launch contrastive CDR3 design on Modal L4 with optional `--smoke-test` guardrail."""
    from tdesi.pipelines.schemas import default_manifest_path

    if not scaffolds_csv.strip():
        raise ValueError("Pass --scaffolds-csv pointing to dock_atlas_scaffolds.csv.")

    target_list = [t.strip() for t in targets.split(",") if t.strip()] or None
    manifest_path = Path(manifest.strip()) if manifest.strip() else default_manifest_path()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Design manifest not found: {manifest_path}. "
            "Pass --manifest <path> (created with `tdesi init`)."
        )
    manifest_text = manifest_path.read_text(encoding="utf-8")
    print(f"[tcr_design_gen] Inlining manifest {manifest_path}.", flush=True)

    local_scaf_path = Path(scaffolds_csv)
    inline_payload: dict[str, Any] | None = None
    if local_scaf_path.is_file():
        inline_payload = _pack_inline_scaffolds(local_scaf_path)
        print(
            f"[tcr_design_gen] Inlining local scaffold CSV {local_scaf_path} with "
            f"{len(inline_payload['files'])} CIF file(s).",
            flush=True,
        )

    payload = run_contrastive_design_remote.remote(
        run_name=run_name,
        scaffolds_csv=scaffolds_csv,
        targets=target_list,
        backend=backend,
        model_type=model_type,
        checkpoint_name=checkpoint_name.strip() or None,
        sampling_mode=sampling_mode,
        n_samples_per_scaffold=n_samples_per_scaffold if n_samples_per_scaffold > 0 else None,
        lambda_wt=lambda_wt if lambda_wt >= 0.0 else None,
        lambda_mhc=lambda_mhc if lambda_mhc >= 0.0 else None,
        gamma_repertoire=gamma_repertoire if gamma_repertoire >= 0.0 else None,
        temperature=temperature if temperature >= 0.0 else None,
        wt_agg=wt_agg,
        seed=seed,
        score_all_conformers=score_all_conformers,
        use_multistate_positive=use_multistate_positive,
        allow_internal_cys=allow_internal_cys,
        max_candidates_per_target=(
            max_candidates_per_target if max_candidates_per_target > 0 else None
        ),
        max_per_scaffold=max_per_scaffold if max_per_scaffold > 0 else None,
        margin_anchored=margin_anchored,
        zero_proxy_weights=zero_proxy_weights,
        soft_liability_penalty=soft_liability_penalty,
        use_hermes=use_hermes,
        use_olga=use_olga,
        smoke_test=smoke_test,
        inline_payload=inline_payload,
        manifest_text=manifest_text,
    )

    mirror_dir = Path(local_out_dir) if local_out_dir else Path("runs") / run_name
    mirror_dir.mkdir(parents=True, exist_ok=True)
    (mirror_dir / "designed_candidates.csv").write_text(
        payload["designed_candidates_text"], encoding="utf-8"
    )
    if payload["all_conformer_scores_text"] is not None:
        (mirror_dir / "gen_all_conformer_scores.csv").write_text(
            payload["all_conformer_scores_text"], encoding="utf-8"
        )
    (mirror_dir / "contrastive_design_summary.json").write_text(
        json.dumps(payload["stats"], indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run_name": payload["run_name"],
                "smoke_test": payload["smoke_test"],
                "remote_out_dir": payload["remote_out_dir"],
                "local_mirror_dir": str(mirror_dir),
                "design_engine": payload["stats"]["design_engine"],
                "n_candidates_per_target": payload["stats"]["n_candidates_per_target"],
                "n_all_conformer_rows": payload["stats"]["n_all_conformer_rows"],
                "elapsed_total_sec": payload["elapsed_total_sec"],
            },
            indent=2,
        )
    )
