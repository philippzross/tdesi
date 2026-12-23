"""Modal L4 wrapper for 5-chain docked TCR-pMHC scaffold OpenMM relaxation.

Reuses `openmm_image` and `OPENMM_PYTHON` directly from `tdesi.modal_apps.relax_openmm`
(no duplicate image definition or rebuild). Supports both inline local CIF upload
(`inline_cifs=True`) and remote `/runs/...` Modal volume paths (`inline_cifs=False`).

Example (dry-run plan inspection):
    tdesi modal relax-scaffolds \\
        --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \\
        --max-scaffolds 2 \\
        --dry-run

Example (run on Modal L4):
    tdesi modal relax-scaffolds \\
        --scaffolds-csv runs/nyeso/dock_atlas/dock_atlas_scaffolds.csv \\
        --local-out-dir runs/nyeso/dock_atlas_relaxed
"""

from __future__ import annotations

import csv
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

from tdesi.modal_apps.common import (
    GPU_FAST,
    RUNS_MOUNT_PATH,
    get_runs_volume,
    standard_volumes,
)
from tdesi.modal_apps.pmhc_defaults import MODAL_GPU_RATE_PER_SEC
from tdesi.modal_apps.relax_openmm import OPENMM_PYTHON, _run_openmm_script, openmm_image

app = modal.App("tdesi-tcr-scaffold-relax")
runs_vol = get_runs_volume()

DEFAULT_DOCK_ATLAS_COLUMNS: tuple[str, ...] = (
    "scaffold_id",
    "target_id",
    "positive_conformer_id",
    "pdb_id",
    "v_alpha",
    "j_alpha",
    "v_beta",
    "j_beta",
    "template_cdr3_alpha",
    "template_cdr3_beta",
    "cdr3a_len",
    "cdr3b_len",
    "crossing_angle_deg",
    "incident_angle_deg",
    "canonical_polarity",
    "germline_pep_clashes",
    "germline_pep_contacts",
    "germline_score",
    "docked_target_cif",
    "docked_wt_cifs_json",
    "docked_mhc_only_cif",
    "v_alpha_identity",
    "v_beta_identity",
    "germline_repacked",
)


def _resolve_local_cif_path(raw_path: str, scaffolds_dir: Path, target_id: str) -> Path | None:
    """Resolve a scaffold CIF path on the local filesystem, or return `None` if remote."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return None
    direct = Path(cleaned)
    candidates: list[Path] = [direct]
    if not direct.is_absolute():
        candidates.append(Path.cwd() / direct)
    name = direct.name
    candidates.extend(
        [
            scaffolds_dir / "docked" / target_id / name,
            scaffolds_dir / target_id / name,
            scaffolds_dir / name,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_wt_cifs(wt_json: str) -> list[tuple[str | None, str]]:
    """Parse `docked_wt_cifs_json` (dict or list) into `(wt_conformer_id, raw_path)` pairs."""
    cleaned = (wt_json or "").strip()
    if not cleaned:
        return []
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        return [(str(k), str(v)) for k, v in parsed.items() if str(v).strip()]
    if isinstance(parsed, list):
        return [(None, str(v)) for v in parsed if str(v).strip()]
    raise ValueError(f"Unsupported docked_wt_cifs_json type: {type(parsed).__name__}")


def _build_jobs_from_rows(
    rows: list[dict[str, str]],
    scaffolds_dir: Path,
    eff_run_name: str,
    *,
    is_groove_only: bool = False,
    strict_disulfides: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Expand scaffold CSV rows into target / WT / MHC-only OpenMM relaxation jobs."""
    entries: list[tuple[dict[str, Any], Path | None]] = []
    for row in rows:
        scaffold_id = row["scaffold_id"].strip()
        target_id = row["target_id"].strip()
        cdr3a = row.get("template_cdr3_alpha", "").strip()
        cdr3b = row.get("template_cdr3_beta", "").strip()

        raw_specs: list[tuple[str, str | None, str]] = []
        target_cif = row.get("docked_target_cif", "").strip()
        if target_cif:
            raw_specs.append(("target", None, target_cif))
        for wt_conf_id, wt_path in _parse_wt_cifs(row.get("docked_wt_cifs_json", "")):
            raw_specs.append(("wt", wt_conf_id, wt_path))
        mhc_only_cif = row.get("docked_mhc_only_cif", "").strip()
        if mhc_only_cif:
            raw_specs.append(("mhc_only", None, mhc_only_cif))

        for twin_role, wt_conf_id, raw_path in raw_specs:
            filename = Path(raw_path).name
            rel_out_path = f"docked/{target_id}/{filename}"
            local_path = _resolve_local_cif_path(raw_path, scaffolds_dir, target_id)
            job: dict[str, Any] = {
                "scaffold_id": scaffold_id,
                "target_id": target_id,
                "twin_role": twin_role,
                "wt_conformer_id": wt_conf_id,
                "filename": filename,
                "rel_out_path": rel_out_path,
                "raw_cif": str(local_path) if local_path is not None else raw_path,
                "relaxed_cif": f"{RUNS_MOUNT_PATH}/{eff_run_name}/{rel_out_path}",
                "is_groove_only": is_groove_only,
                "strict_disulfides": strict_disulfides,
                "template_cdr3_alpha": cdr3a,
                "template_cdr3_beta": cdr3b,
            }
            entries.append((job, local_path))

    all_local = bool(entries) and all(lp is not None for _, lp in entries)
    if all_local:
        for job, local_path in entries:
            assert local_path is not None
            job["raw_cif_text"] = local_path.read_text(encoding="utf-8")
    elif any(lp is not None for _, lp in entries):
        missing = [j["raw_cif"] for j, lp in entries if lp is None]
        raise FileNotFoundError(
            f"Mixed local and missing/remote CIF paths ({len(missing)} missing); "
            f"first missing: {missing[0]}"
        )
    return [job for job, _ in entries], all_local


def _write_fallback_relaxed_csv(
    rows: list[dict[str, str]],
    out_dir: Path,
    out_csv: Path,
    *,
    inline_cifs: bool,
    eff_run_name: str,
) -> None:
    """Write updated `dock_atlas_scaffolds.csv` paths with `germline_repacked=true`."""
    try:
        from tdesi.pipelines.schemas import DOCK_ATLAS_COLUMNS as cols
    except ImportError:
        cols = DEFAULT_DOCK_ATLAS_COLUMNS

    base_prefix = str(out_dir) if inline_cifs else f"{RUNS_MOUNT_PATH}/{eff_run_name}"

    def _remap(raw_path: str, target_id: str) -> str:
        cleaned = (raw_path or "").strip()
        if not cleaned:
            return cleaned
        return f"{base_prefix}/docked/{target_id}/{Path(cleaned).name}"

    out_rows: list[dict[str, str]] = []
    fieldnames = list(cols)
    for row in rows:
        target_id = row["target_id"].strip()
        updated = dict(row)
        updated["docked_target_cif"] = _remap(row.get("docked_target_cif", ""), target_id)
        updated["docked_mhc_only_cif"] = _remap(row.get("docked_mhc_only_cif", ""), target_id)
        wt_raw = (row.get("docked_wt_cifs_json") or "").strip()
        if wt_raw:
            parsed_wt = json.loads(wt_raw)
            if isinstance(parsed_wt, dict):
                updated["docked_wt_cifs_json"] = json.dumps(
                    {str(k): _remap(str(v), target_id) for k, v in parsed_wt.items()}
                )
            elif isinstance(parsed_wt, list):
                updated["docked_wt_cifs_json"] = json.dumps(
                    [_remap(str(v), target_id) for v in parsed_wt]
                )
        updated["germline_repacked"] = "true"
        for k in updated:
            if k not in fieldnames:
                fieldnames.append(k)
        out_rows.append(updated)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


@app.function(
    image=openmm_image,
    gpu=GPU_FAST,
    cpu=4.0,
    memory=16384,
    volumes=standard_volumes(),
    timeout=3600,
)
def relax_tcr_scaffolds_batch(
    jobs: list[dict[str, Any]],
    *,
    inline_cifs: bool = True,
) -> dict[str, Any]:
    """Run 2-stage OpenMM relaxation on a batch of docked TCR-pMHC scaffold CIFs.

    Supports both inline CIF text upload (`inline_cifs=True`, default) and
    remote `/runs/...` paths on the `tdesi-runs` volume (`inline_cifs=False`).
    """
    import tdesi.modal_apps as modal_apps

    worker_path = Path(modal_apps.__file__).with_name("_openmm_tcr_scaffold_worker.py")
    print(
        f"[Modal] OPENMM_PYTHON={OPENMM_PYTHON} worker={worker_path} "
        f"n_jobs={len(jobs)} inline_cifs={inline_cifs}",
        flush=True,
    )
    t0 = time.perf_counter()
    relaxed_cifs: dict[str, str] = {}

    if inline_cifs:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_dir = tmp_dir / "in"
            out_dir = tmp_dir / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            worker_jobs: list[dict[str, Any]] = []
            out_key_map: list[tuple[str, Path]] = []
            for idx, job in enumerate(jobs):
                wj = {k: v for k, v in job.items() if k != "raw_cif_text"}
                if "raw_cif_text" in job and job["raw_cif_text"] is not None:
                    raw_file = in_dir / f"{idx:04d}_{Path(job.get('filename', 'in.cif')).name}"
                    raw_file.write_text(str(job["raw_cif_text"]), encoding="utf-8")
                    wj["raw_cif"] = str(raw_file)
                rel_out = str(
                    job.get("rel_out_path")
                    or f"docked/{job.get('target_id', 'unknown')}/"
                    f"{Path(job.get('filename', f'{idx:04d}.cif')).name}"
                )
                wj["rel_out_path"] = rel_out
                out_file = out_dir / rel_out
                wj["relaxed_cif"] = str(out_file)
                worker_jobs.append(wj)
                out_key_map.append((rel_out, out_file))

            res = _run_openmm_script(str(worker_path), {"jobs": worker_jobs})
            for rel_out, out_file in out_key_map:
                if not out_file.is_file():
                    raise FileNotFoundError(f"OpenMM worker did not produce {out_file}")
                relaxed_cifs[rel_out] = out_file.read_text(encoding="utf-8")
    else:
        res = _run_openmm_script(str(worker_path), {"jobs": jobs})
        runs_vol.commit()

    elapsed = time.perf_counter() - t0
    rate = MODAL_GPU_RATE_PER_SEC[GPU_FAST]
    payload: dict[str, Any] = {
        "platform": res["platform"],
        "n_jobs": len(jobs),
        "elapsed_sec": round(elapsed, 2),
        "estimated_cost_usd": round(elapsed * rate, 4),
        "results": res["results"],
    }
    if inline_cifs:
        payload["relaxed_cifs"] = relaxed_cifs
    return payload


@app.local_entrypoint()
def main(
    scaffolds_csv: str,
    local_out_dir: str = "",
    manifest: str = "",
    max_scaffolds: int = 0,
    batch_size: int = 12,
    run_name: str = "",
    dry_run: bool = False,
    strict_disulfides: bool = True,
    is_groove_only: bool = False,
) -> None:
    """Relax docked TCR-pMHC scaffold CIFs on Modal L4 and emit QC + updated atlas CSV."""
    scaffolds_path = Path(scaffolds_csv)
    if not scaffolds_path.is_file():
        raise FileNotFoundError(f"Scaffolds CSV not found: {scaffolds_path}")

    with scaffolds_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        source_fieldnames = list(reader.fieldnames or [])

    if max_scaffolds > 0:
        rows = rows[:max_scaffolds]
    if not rows:
        raise ValueError(f"No scaffold rows selected from {scaffolds_path}")

    eff_run_name = run_name.strip() or f"{scaffolds_path.parent.name}-relaxed"
    out_dir = (
        Path(local_out_dir)
        if local_out_dir.strip()
        else Path("runs") / eff_run_name
    )
    eff_batch_size = max(1, int(batch_size))

    jobs, inline_cifs = _build_jobs_from_rows(
        rows,
        scaffolds_path.parent,
        eff_run_name,
        is_groove_only=is_groove_only,
        strict_disulfides=strict_disulfides,
    )
    chunks = [jobs[i : i + eff_batch_size] for i in range(0, len(jobs), eff_batch_size)]

    if dry_run:
        plan_preview = [
            {k: v for k, v in j.items() if k != "raw_cif_text"} for j in jobs[:6]
        ]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "scaffolds_csv": str(scaffolds_path),
                    "manifest": manifest,
                    "run_name": eff_run_name,
                    "local_out_dir": str(out_dir),
                    "inline_cifs": inline_cifs,
                    "n_scaffolds": len(rows),
                    "n_jobs": len(jobs),
                    "batch_size": eff_batch_size,
                    "n_chunks": len(chunks),
                    "is_groove_only": is_groove_only,
                    "strict_disulfides": strict_disulfides,
                    "sample_jobs": plan_preview,
                },
                indent=2,
            )
        )
        return

    print(
        f"[Local] Dispatching {len(jobs)} TCR scaffold relaxation jobs "
        f"({len(rows)} scaffolds) across {len(chunks)} Modal L4 workers "
        f"(inline_cifs={inline_cifs})..."
    )
    if inline_cifs:
        chunk_outputs = list(relax_tcr_scaffolds_batch.map(chunks))
    else:
        handles = [
            relax_tcr_scaffolds_batch.spawn(chunk, inline_cifs=False) for chunk in chunks
        ]
        chunk_outputs = [h.get() for h in handles]

    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    platforms: set[str] = set()
    total_cost = 0.0
    max_wall = 0.0
    sum_wall = 0.0
    written_cifs = 0

    for co in chunk_outputs:
        platforms.add(str(co.get("platform", "unknown")))
        total_cost += float(co.get("estimated_cost_usd", 0.0))
        sum_wall += float(co.get("elapsed_sec", 0.0))
        max_wall = max(max_wall, float(co.get("elapsed_sec", 0.0)))
        all_rows.extend(co.get("results", []))
        for rel_out, cif_text in co.get("relaxed_cifs", {}).items():
            dest = out_dir / rel_out
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(cif_text, encoding="utf-8")
            written_cifs += 1

    tcr_rmsds = [float(r["tcr_ca_rmsd_A"]) for r in all_rows if "tcr_ca_rmsd_A" in r]
    mean_tcr_rmsd = round(sum(tcr_rmsds) / len(tcr_rmsds), 4) if tcr_rmsds else 0.0
    max_tcr_rmsd = round(max(tcr_rmsds), 4) if tcr_rmsds else 0.0
    pep_pre = sum(int(r.get("tcr_pep_clashes_pre", 0)) for r in all_rows)
    pep_post = sum(int(r.get("tcr_pep_clashes_post", 0)) for r in all_rows)
    mhc_pre = sum(int(r.get("tcr_mhc_clashes_pre", 0)) for r in all_rows)
    mhc_post = sum(int(r.get("tcr_mhc_clashes_post", 0)) for r in all_rows)

    qc_path = out_dir / "openmm_relax_qc.json"
    qc_payload: dict[str, Any] = {
        "run_name": eff_run_name,
        "source_scaffolds_csv": str(scaffolds_path),
        "inline_cifs": inline_cifs,
        "platforms": sorted(platforms),
        "n_scaffolds": len(rows),
        "n_cifs_relaxed": len(all_rows),
        "n_local_cifs_written": written_cifs,
        "n_workers": len(chunks),
        "max_worker_sec": round(max_wall, 2),
        "sum_gpu_sec": round(sum_wall, 2),
        "estimated_cost_usd": round(total_cost, 4),
        "mean_tcr_ca_rmsd_A": mean_tcr_rmsd,
        "max_tcr_ca_rmsd_A": max_tcr_rmsd,
        "tcr_pep_clashes_pre": pep_pre,
        "tcr_pep_clashes_post": pep_post,
        "tcr_mhc_clashes_pre": mhc_pre,
        "tcr_mhc_clashes_post": mhc_post,
        "rows": all_rows,
    }
    qc_path.write_text(json.dumps(qc_payload, indent=2), encoding="utf-8")

    out_csv = out_dir / "dock_atlas_scaffolds.csv"
    rescored = False
    if inline_cifs:
        try:
            from tdesi.pipelines.dock_atlas import rescore_relaxed_dock_atlas
            from tdesi.pipelines.schemas import load_design_manifest

            design_manifest = load_design_manifest(manifest)
            with tempfile.TemporaryDirectory() as tmp:
                subset_csv = Path(tmp) / "scaffolds_subset.csv"
                with subset_csv.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=source_fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                rescore_relaxed_dock_atlas(
                    subset_csv,
                    out_dir,
                    design_manifest,
                    out_csv=out_csv,
                )
            rescored = True
        except ImportError:
            rescored = False

    if not rescored:
        _write_fallback_relaxed_csv(
            rows,
            out_dir,
            out_csv,
            inline_cifs=inline_cifs,
            eff_run_name=eff_run_name,
        )

    print(
        json.dumps(
            {
                "run_name": eff_run_name,
                "n_scaffolds": len(rows),
                "n_cifs_relaxed": len(all_rows),
                "mean_tcr_ca_rmsd_A": mean_tcr_rmsd,
                "max_tcr_ca_rmsd_A": max_tcr_rmsd,
                "tcr_pep_clashes_pre": pep_pre,
                "tcr_pep_clashes_post": pep_post,
                "tcr_mhc_clashes_pre": mhc_pre,
                "tcr_mhc_clashes_post": mhc_post,
                "estimated_cost_usd": round(total_cost, 4),
                "rescored": rescored,
                "qc_json": str(qc_path),
                "scaffolds_csv": str(out_csv),
                "local_out_dir": str(out_dir),
            },
            indent=2,
        )
    )
