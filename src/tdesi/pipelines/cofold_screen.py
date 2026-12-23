"""TCR-pMHC co-folding input builders, interface metrics, induced-fit scoring, and ranking.

Pure-Python/stdlib-importable by design: optional structural/numerical libraries (`numpy`,
`gemmi`, `yaml`) are imported lazily inside functions that need them so schema, input-builder,
PAE/geometry, scoring, and portfolio-selection tests run cleanly in minimal environments.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tdesi.assembly import assemble_alpha, assemble_beta
from tdesi.export import build_design_rows, write_design_csv
from tdesi.pipelines.msa_cache import (
    a3m_records_to_boltz_csv,
    parse_a3m_text,
    safe_gene_name,
    write_padded_candidate_a3m,
)
from tdesi.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
    EVALUATED_CANDIDATE_COLUMNS,
    AllConformerScoreRecord,
    ConformerSpec,
    DesignedCandidateRecord,
    DesignManifest,
    EvaluatedCandidateRecord,
    GeometryGates,
    TargetDesignSpec,
    load_design_manifest,
    resolve_conformer_path,
    to_design_candidates,
    write_records_csv,
)
from tdesi.reference import (
    TargetEpitope,
    TCRReference,
    load_reference,
    reference_with_targets,
)
from tdesi.validation import ValidationReport, validate_design_csv

# Standard HLA-A*02:01 alpha1 / alpha2 helix and groove-floor residue numbers (1-indexed chain A).
HLA_ALPHA1_HELIX_RANGE: tuple[int, int] = (50, 86)
HLA_ALPHA2_HELIX_RANGE: tuple[int, int] = (138, 176)
HLA_FLOOR_RESIDUES: frozenset[int] = frozenset(
    (*range(3, 13), *range(20, 31), *range(93, 104), *range(111, 121))
)
HLA_GROOVE_MAX_RESIDUE: int = 180

_HYDROPHOBIC_RESNAMES: frozenset[str] = frozenset(
    {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
)
_POLAR_HBOND_ELEMENTS: frozenset[str] = frozenset({"N", "O"})
_CDR3_HYDROPHOBIC_AAS: frozenset[str] = frozenset("AVILMFW")

# Supported co-folding engine identifiers.
SUPPORTED_ENGINES: tuple[str, ...] = ("boltz2_xray", "boltz2_md", "protenix")

ENGINE_BOLTZ_CONFIGS: dict[str, dict[str, Any]] = {
    "boltz2_xray": {
        "method": "x-ray diffraction",
        "step_scale": 1.5,
        "num_subsampled_msa": 1024,
    },
    "boltz2_md": {
        "method": "md",
        "step_scale": 1.2,
        "num_subsampled_msa": 512,
    },
}

DEFAULT_FINAL_SCORE_WEIGHTS: dict[str, float] = {
    "target_iptm": 3.0,
    "target_ipae_inv": 2.5,
    "delta_ipae": 3.5,
    "delta_iptm": 2.0,
    "decoy_penalty": 2.0,
    "delta_decoy_ipae": 1.2,
    "delta_decoy_pair_iptm": 6.0,
    "pep_contact_fraction": 1.5,
    # Canonical crossing angle is a binary permissive gate inside [25, 85] deg (Regime B3b).
    "crossing_angle_penalty": 0.0,
    # Empirical 141-complex HLA-A2 signaling potency & Regime D self-reactivity de-risking terms.
    "pep_contacts_bonus": 0.8,
    "pep_p4_p8_bonus": 0.8,
    "pep_hbonds_bonus": 0.4,
    "hydrophobic_mhc_penalty": 1.2,
    "hla_r65_penalty": 0.9,
    "mhc_alpha1_bias_penalty": 0.6,
    "tcr_com_x_bonus": 0.6,
    "cdr3b_hydrophobic_penalty": 0.6,
    "protenix_iptm": 1.5,
    "protenix_delta_ipae": 1.5,
}

# ---------------------------------------------------------------------------
# Pure-Python 3D vector helpers (no numpy dependency for core geometry math)
# ---------------------------------------------------------------------------

Vec3 = tuple[float, float, float]


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(_v_dot(a, a))


def _v_unit(a: Vec3) -> Vec3:
    n = _v_norm(a)
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero 3D vector.")
    return (a[0] / n, a[1] / n, a[2] / n)


def _v_mean(points: Sequence[Vec3]) -> Vec3:
    if not points:
        raise ValueError("Cannot compute centroid of empty point list.")
    n = float(len(points))
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def _v_dist_sq(a: Vec3, b: Vec3) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Dataclasses for job planning and structured metric outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CofoldJobSpec:
    """Single TCR-pMHC co-folding inference job (target, WT, decoy, or template-conditioned)."""

    job_id: str
    candidate_id: str
    target_id: str
    condition: str  # "target", "wt", "decoy:<id>", or "template:<conformer_id>"
    conformer_id: str | None
    is_wt: bool
    peptide: str
    engine: str
    method: str | None
    groove_only: bool
    include_b2m: bool
    template_cif_path: str | None
    input_path: str
    cdr3_alpha_range: tuple[int, int]  # 0-based [start, end) inside Chain D
    cdr3_beta_range: tuple[int, int]  # 0-based [start, end) inside Chain E
    chain_lengths: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "condition": self.condition,
            "conformer_id": self.conformer_id,
            "is_wt": self.is_wt,
            "peptide": self.peptide,
            "engine": self.engine,
            "method": self.method,
            "groove_only": self.groove_only,
            "include_b2m": self.include_b2m,
            "template_cif_path": self.template_cif_path,
            "input_path": self.input_path,
            "cdr3_alpha_range": list(self.cdr3_alpha_range),
            "cdr3_beta_range": list(self.cdr3_beta_range),
            "chain_lengths": dict(self.chain_lengths),
        }


@dataclass(frozen=True)
class CofoldGeometryMetrics:
    """Canonical TCR-pMHC docking geometry and empirical signaling/autoreactivity metrics."""

    crossing_angle_deg: float
    incident_angle_deg: float
    canonical_polarity: bool
    pep_contacts: int
    mhc_contacts: int
    total_contacts: int
    pep_contact_fraction: float
    pep_contacts_p4_p8: int = 0
    hydrophobic_mhc: int = 0
    contacts_hla_r65: int = 0
    mhc_alpha1_fraction: float | None = None
    tcr_com_x_A: float | None = None
    tcr_com_z_A: float | None = None
    pep_hbonds: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "crossing_angle_deg": self.crossing_angle_deg,
            "incident_angle_deg": self.incident_angle_deg,
            "canonical_polarity": self.canonical_polarity,
            "pep_contacts": self.pep_contacts,
            "mhc_contacts": self.mhc_contacts,
            "total_contacts": self.total_contacts,
            "pep_contact_fraction": self.pep_contact_fraction,
            "pep_contacts_p4_p8": self.pep_contacts_p4_p8,
            "hydrophobic_mhc": self.hydrophobic_mhc,
            "contacts_hla_r65": self.contacts_hla_r65,
            "mhc_alpha1_fraction": self.mhc_alpha1_fraction,
            "tcr_com_x_A": self.tcr_com_x_A,
            "tcr_com_z_A": self.tcr_com_z_A,
            "pep_hbonds": self.pep_hbonds,
        }


MULTI_ENGINE_TIER_LABELS: dict[int, str] = {
    0: "DUAL_T0",
    1: "BOTH_GEOM_ANY_T0_DECOY",
    2: "BOTH_GEOM_ANY_T0",
    3: "BOTH_GEOM_T1",
    4: "SINGLE_OR_GEOM_FAIL",
}


@dataclass(frozen=True)
class MultiEngineScoringConfig:
    """Weights and guardrails for multi-engine consensus scoring and portfolio re-ranking."""

    xray_weight: float = 0.55
    md_weight: float = 0.45
    decoy_ipae_weight: float = 1.2
    decoy_pair_iptm_weight: float = 8.0
    template_ipae_weight: float = 0.8
    protenix_iptm_weight: float = 3.0
    protenix_delta_ipae_weight: float = 0.45
    protenix_delta_iptm_weight: float = 12.0
    triple_t0_bonus: float = 2.5
    protenix_t0_bonus: float = 1.5
    demote_cross_engine_geom_fail: bool = True
    protenix_geom_fail_penalty: float = -12.0
    protenix_rerank_scope: Literal["top50", "top100", "all", "none"] = "top100"


# ---------------------------------------------------------------------------
# 1. TCR-pMHC complex input builders & MSA cache planning
# ---------------------------------------------------------------------------


def _resolve_cdr3_indices_in_variable_domain(
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    ref: TCRReference,
) -> tuple[tuple[int, int], tuple[int, int], int, int]:
    """Return 0-based [start, end) CDR3 indices within variable domains D/E and their lengths."""
    alpha_var = assemble_alpha(v_alpha, cdr3_alpha, j_alpha, ref, include_constant=False)
    beta_var = assemble_beta(v_beta, cdr3_beta, j_beta, ref, include_constant=False)
    # V sequences end with conserved C; assembly concatenates V[:-1] + CDR3 + J[1:].
    cdr3a_start = len(ref.trav[v_alpha]) - 1
    cdr3a_end = cdr3a_start + len(cdr3_alpha)
    cdr3b_start = len(ref.trbv[v_beta]) - 1
    cdr3b_end = cdr3b_start + len(cdr3_beta)
    return (cdr3a_start, cdr3a_end), (cdr3b_start, cdr3b_end), len(alpha_var), len(beta_var)


def _format_boltz2_yaml(data: dict[str, Any], *, use_yaml_lib: bool = False) -> str:
    """Serialize a Boltz-2 v1 config dict cleanly without requiring PyYAML by default."""
    if use_yaml_lib:
        import yaml  # type: ignore[import-untyped]

        return str(yaml.safe_dump(data, sort_keys=False, default_flow_style=False))

    lines: list[str] = [f"version: {data['version']}", "sequences:"]
    for entry in data["sequences"]:
        prot = entry["protein"]
        lines.append("  - protein:")
        lines.append(f"      id: {prot['id']}")
        lines.append(f"      sequence: {prot['sequence']}")
        if "msa" in prot:
            lines.append(f"      msa: {prot['msa']}")

    templates = data.get("templates")
    if templates:
        lines.append("templates:")
        for tmpl in templates:
            lines.append(f"  - cif: {tmpl['cif']}")
            chain_id = tmpl.get("chain_id")
            if chain_id is not None:
                if isinstance(chain_id, list):
                    joined = ", ".join(str(c) for c in chain_id)
                    lines.append(f"    chain_id: [{joined}]")
                else:
                    lines.append(f"    chain_id: {chain_id}")
            if "force" in tmpl:
                lines.append(f"    force: {'true' if tmpl['force'] else 'false'}")
            if "threshold" in tmpl and tmpl["threshold"] is not None:
                lines.append(f"    threshold: {tmpl['threshold']}")
    return "\n".join(lines) + "\n"


def _resolve_chain_sequences(
    peptide: str,
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    *,
    ref: TCRReference | None = None,
    manifest: DesignManifest | None = None,
    hla_seq: str | None = None,
    b2m_seq: str | None = None,
    include_b2m: bool = True,
    groove_only: bool = False,
) -> tuple[TCRReference, str, str | None, str, str, str]:
    reference = ref or load_reference()
    if hla_seq is None or (include_b2m and not groove_only and b2m_seq is None):
        man = manifest or load_design_manifest()
        if hla_seq is None:
            hla_seq = man.hla_a0201_heavy_seq
        if b2m_seq is None:
            b2m_seq = man.human_b2m_seq

    final_hla = hla_seq[:HLA_GROOVE_MAX_RESIDUE] if groove_only else hla_seq
    final_b2m = None if (groove_only or not include_b2m) else b2m_seq
    pep_clean = peptide.strip().upper()
    alpha_var = assemble_alpha(
        v_alpha.strip(), cdr3_alpha.strip(), j_alpha.strip(), reference, include_constant=False
    )
    beta_var = assemble_beta(
        v_beta.strip(), cdr3_beta.strip(), j_beta.strip(), reference, include_constant=False
    )
    return reference, final_hla, final_b2m, pep_clean, alpha_var, beta_var


def build_boltz2_tcr_pmhc_yaml(
    peptide: str,
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    *,
    ref: TCRReference | None = None,
    manifest: DesignManifest | None = None,
    hla_seq: str | None = None,
    b2m_seq: str | None = None,
    include_b2m: bool = True,
    groove_only: bool = False,
    hla_msa_path: str | Path | None = None,
    b2m_msa_path: str | Path | None = None,
    alpha_msa_path: str | Path | None = None,
    beta_msa_path: str | Path | None = None,
    template_cif_path: str | Path | None = None,
    template_force: bool = False,
    template_threshold: float | None = None,
    use_msa_server: bool = False,
    use_yaml_lib: bool = False,
) -> str:
    """Build a Boltz-2 v1 YAML input for a 5-chain (or 4-chain groove-only) TCR-pMHC complex.

    Matches the exact `version: 1` / `sequences:` format used by `modal_apps/ensemble_boltz2.py`,
    with `msa: empty` for the 9-mer peptide chain C and optional `templates:` conditioning on the
    pMHC chains (`[A, B, C]` or `[A, C]` when `groove_only=True`). When `use_msa_server=True` and
    a non-peptide chain (A, B, D, E) has no cached MSA path, the `msa` key is omitted so Boltz-2
    populates it via `--use_msa_server`. Note that Boltz-2 selects `method="x-ray diffraction"` vs
    `method="md"` via the `boltz predict --method` CLI flag.
    """
    _, final_hla, final_b2m, pep_clean, alpha_var, beta_var = _resolve_chain_sequences(
        peptide,
        v_alpha,
        cdr3_alpha,
        j_alpha,
        v_beta,
        cdr3_beta,
        j_beta,
        ref=ref,
        manifest=manifest,
        hla_seq=hla_seq,
        b2m_seq=b2m_seq,
        include_b2m=include_b2m,
        groove_only=groove_only,
    )

    def _protein_entry(
        chain_id: str,
        seq: str,
        msa_path: str | Path | None,
        *,
        is_peptide: bool = False,
    ) -> dict[str, Any]:
        prot: dict[str, Any] = {"id": chain_id, "sequence": seq}
        if is_peptide:
            prot["msa"] = "empty"
        elif msa_path:
            prot["msa"] = str(msa_path)
        elif not use_msa_server:
            prot["msa"] = "empty"
        return {"protein": prot}

    sequences: list[dict[str, Any]] = [
        _protein_entry(CHAIN_HLA_HEAVY, final_hla, hla_msa_path)
    ]
    if final_b2m is not None:
        sequences.append(_protein_entry(CHAIN_B2M, final_b2m, b2m_msa_path))
    sequences.extend(
        [
            _protein_entry(CHAIN_PEPTIDE, pep_clean, None, is_peptide=True),
            _protein_entry(CHAIN_TCR_ALPHA, alpha_var, alpha_msa_path),
            _protein_entry(CHAIN_TCR_BETA, beta_var, beta_msa_path),
        ]
    )

    payload: dict[str, Any] = {"version": 1, "sequences": sequences}
    if template_cif_path is not None:
        tmpl_chains = (
            [CHAIN_HLA_HEAVY, CHAIN_B2M, CHAIN_PEPTIDE]
            if final_b2m is not None
            else [CHAIN_HLA_HEAVY, CHAIN_PEPTIDE]
        )
        tmpl_entry: dict[str, Any] = {
            "cif": str(template_cif_path),
            "chain_id": tmpl_chains,
        }
        if template_force:
            tmpl_entry["force"] = True
        if template_threshold is not None:
            tmpl_entry["threshold"] = float(template_threshold)
        payload["templates"] = [tmpl_entry]

    return _format_boltz2_yaml(payload, use_yaml_lib=use_yaml_lib)


def build_protenix_tcr_pmhc_json(
    job_name: str,
    peptide: str,
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    *,
    ref: TCRReference | None = None,
    manifest: DesignManifest | None = None,
    hla_seq: str | None = None,
    b2m_seq: str | None = None,
    include_b2m: bool = True,
    groove_only: bool = False,
    hla_unpaired_msa_path: str | Path | None = None,
    hla_paired_msa_path: str | Path | None = None,
    b2m_unpaired_msa_path: str | Path | None = None,
    b2m_paired_msa_path: str | Path | None = None,
    peptide_msa_path: str | Path | None = None,
    alpha_unpaired_msa_path: str | Path | None = None,
    alpha_paired_msa_path: str | Path | None = None,
    beta_unpaired_msa_path: str | Path | None = None,
    beta_paired_msa_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a single Protenix job dict matching `modal_apps/ensemble_protenix.py`.

    Uses single-sequence query A3M path for the 9-mer peptide when `peptide_msa_path` is supplied
    (avoiding Protenix's MMseqs2 `KeyError: 'status'` failure on short peptides).
    """
    _, final_hla, final_b2m, pep_clean, alpha_var, beta_var = _resolve_chain_sequences(
        peptide,
        v_alpha,
        cdr3_alpha,
        j_alpha,
        v_beta,
        cdr3_beta,
        j_beta,
        ref=ref,
        manifest=manifest,
        hla_seq=hla_seq,
        b2m_seq=b2m_seq,
        include_b2m=include_b2m,
        groove_only=groove_only,
    )

    def _chain(
        chain_id: str,
        seq: str,
        unpaired: str | Path | None = None,
        paired: str | Path | None = None,
    ) -> dict[str, Any]:
        block: dict[str, Any] = {
            "sequence": seq,
            "count": 1,
            "id": [chain_id],
        }
        if unpaired:
            block["unpairedMsaPath"] = str(unpaired)
        if paired:
            block["pairedMsaPath"] = str(paired)
        return {"proteinChain": block}

    chains: list[dict[str, Any]] = [
        _chain(CHAIN_HLA_HEAVY, final_hla, hla_unpaired_msa_path, hla_paired_msa_path)
    ]
    if final_b2m is not None:
        chains.append(
            _chain(CHAIN_B2M, final_b2m, b2m_unpaired_msa_path, b2m_paired_msa_path)
        )
    chains.extend(
        [
            _chain(CHAIN_PEPTIDE, pep_clean, peptide_msa_path, peptide_msa_path),
            _chain(CHAIN_TCR_ALPHA, alpha_var, alpha_unpaired_msa_path, alpha_paired_msa_path),
            _chain(CHAIN_TCR_BETA, beta_var, beta_unpaired_msa_path, beta_paired_msa_path),
        ]
    )
    return {"name": job_name, "sequences": chains}


def build_boltz2_cli_command(
    input_path: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    *,
    engine: str = "boltz2_xray",
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    seed: int = 101,
    num_workers: int = 2,
    use_msa_server: bool = False,
) -> list[str]:
    """Construct a `boltz predict` CLI command matching `modal_apps/ensemble_boltz2.py`."""
    if engine not in ENGINE_BOLTZ_CONFIGS:
        raise ValueError(
            f"Unsupported Boltz-2 engine {engine!r}; expected one of {list(ENGINE_BOLTZ_CONFIGS)}."
        )
    cfg = ENGINE_BOLTZ_CONFIGS[engine]
    cmd = [
        "boltz",
        "predict",
        str(input_path),
        "--out_dir",
        str(out_dir),
        "--cache",
        str(cache_dir),
        "--model",
        "boltz2",
        "--method",
        str(cfg["method"]),
        "--diffusion_samples",
        str(diffusion_samples),
        "--max_parallel_samples",
        str(diffusion_samples),
        "--recycling_steps",
        str(recycling_steps),
        "--sampling_steps",
        str(sampling_steps),
        "--step_scale",
        str(cfg["step_scale"]),
        "--subsample_msa",
        "--num_subsampled_msa",
        str(cfg["num_subsampled_msa"]),
        "--seed",
        str(seed),
        "--write_full_pae",
        "--output_format",
        "mmcif",
        "--num_workers",
        str(num_workers),
        "--override",
    ]
    if use_msa_server:
        cmd.append("--use_msa_server")
    return cmd


def build_protenix_cli_command(
    input_json: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = "protenix_base_default_v1.0.0",
    seeds: Sequence[int] = (101,),
    n_sample: int = 5,
    use_msa: bool = True,
    need_atom_confidence: bool = True,
    allow_unsafe_single_seq: bool = False,
) -> list[str]:
    """Construct a `protenix pred` CLI command matching `modal_apps/ensemble_protenix.py`.

    Raises ValueError if `use_msa=False` with a non-ESM checkpoint unless
    `allow_unsafe_single_seq=True`, because non-ESM checkpoints fail to fold
    5-chain TCR-pMHC complexes without MSAs (ipTM ~0.18).
    """
    if not use_msa and "esm" not in model_name.lower() and not allow_unsafe_single_seq:
        raise ValueError(
            f"Refusing to run non-ESM Protenix checkpoint {model_name!r} with use_msa=False: "
            "non-ESM Protenix checkpoints (`protenix_base_default_v1.0.0`) fail to fold "
            "5-chain TCR-pMHC complexes without MSAs (ipTM ~0.18). "
            "Provide cached MSAs with `use_msa=True`, select an ESM checkpoint "
            "(e.g. `protenix_base_esm_v1.0.0`), or pass `allow_unsafe_single_seq=True`."
        )
    cmd = [
        "protenix",
        "pred",
        "-i",
        str(input_json),
        "-o",
        str(out_dir),
        "-n",
        model_name,
        "-s",
        ",".join(str(s) for s in seeds),
        "-e",
        str(n_sample),
        "--use_msa",
        "true" if use_msa else "false",
        "--use_default_params",
        "true",
        "--dtype",
        "bf16",
        "--trimul_kernel",
        "cuequivariance",
        "--triatt_kernel",
        "cuequivariance",
    ]
    if need_atom_confidence:
        cmd.extend(["--need_atom_confidence", "true"])
    return cmd


def build_v_gene_msa_cache_plan(
    trav_genes: Sequence[str] | None = None,
    trbv_genes: Sequence[str] | None = None,
    *,
    ref: TCRReference | None = None,
    manifest: DesignManifest | None = None,
    cache_dir: str | Path = "msas",
) -> dict[str, Any]:
    """Create a deterministic cache plan for HLA/B2M and per-TRAV/TRBV germline MSAs."""
    reference = ref or load_reference()
    man = manifest or load_design_manifest()
    root = Path(cache_dir)

    selected_trav = sorted(set(trav_genes)) if trav_genes is not None else sorted(reference.trav)
    selected_trbv = sorted(set(trbv_genes)) if trbv_genes is not None else sorted(reference.trbv)

    for g in selected_trav:
        if g not in reference.trav:
            raise KeyError(f"Unknown TCRAFT TRAV gene: {g!r}")
    for g in selected_trbv:
        if g not in reference.trbv:
            raise KeyError(f"Unknown TCRAFT TRBV gene: {g!r}")

    def _safe_name(gene: str) -> str:
        return gene.replace("/", "_").replace("*", "_")

    v_entries: list[dict[str, str]] = []
    for g in selected_trav:
        safe = _safe_name(g)
        v_entries.append(
            {
                "gene": g,
                "chain": "alpha",
                "sequence": reference.trav[g],
                "unpaired_a3m": str(root / "v_genes" / f"{safe}_unpaired.a3m"),
                "paired_a3m": str(root / "v_genes" / f"{safe}_paired.a3m"),
                "boltz_csv": str(root / "v_genes" / f"{safe}.csv"),
            }
        )
    for g in selected_trbv:
        safe = _safe_name(g)
        v_entries.append(
            {
                "gene": g,
                "chain": "beta",
                "sequence": reference.trbv[g],
                "unpaired_a3m": str(root / "v_genes" / f"{safe}_unpaired.a3m"),
                "paired_a3m": str(root / "v_genes" / f"{safe}_paired.a3m"),
                "boltz_csv": str(root / "v_genes" / f"{safe}.csv"),
            }
        )

    return {
        "schema_version": "1.0.0",
        "cache_dir": str(root),
        "mhc_chains": {
            "hla_a0201_heavy": {
                "sequence": man.hla_a0201_heavy_seq,
                "unpaired_a3m": str(root / "heavy_unpaired.a3m"),
                "paired_a3m": str(root / "heavy_paired.a3m"),
                "boltz_csv": str(root / "heavy.csv"),
            },
            "human_b2m": {
                "sequence": man.human_b2m_seq,
                "unpaired_a3m": str(root / "b2m_unpaired.a3m"),
                "paired_a3m": str(root / "b2m_paired.a3m"),
                "boltz_csv": str(root / "b2m.csv"),
            },
        },
        "peptide_policy": "empty_or_single_sequence_query",
        "n_trav_genes": len(selected_trav),
        "n_trbv_genes": len(selected_trbv),
        "v_genes": v_entries,
    }


def _find_cached_msa(msa_dir: Path | None, rel_candidates: Sequence[str]) -> Path | None:
    if msa_dir is None:
        return None
    for rel in rel_candidates:
        cand = msa_dir / rel
        if cand.is_file():
            return cand
    return None


def reference_for_manifest(
    manifest: DesignManifest,
    ref: TCRReference | None = None,
) -> TCRReference:
    """Build a ``TCRReference`` scoped to the targets and sizing caps in ``manifest``."""
    base_ref = ref or load_reference()
    targets = tuple(
        TargetEpitope(
            epitope_number=ts.epitope_number,
            peptide=ts.peptide,
            hla_allele=ts.hla_allele,
        )
        for ts in sorted(manifest.targets.values(), key=lambda t: t.epitope_number)
    )
    return reference_with_targets(
        base_ref,
        targets,
        max_designs_per_target=manifest.budget_guardrails.target_submission_count_per_epitope,
    )


def _resolve_cofold_conformer_path(
    conformer: ConformerSpec,
    target_id: str,
    targets_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
) -> Path:
    """Resolve a conformer structure path checking local_path, targets_dir, and cache_dir."""
    t_dir = Path(targets_dir)
    if conformer.local_path:
        return resolve_conformer_path(
            conformer,
            cache_dir if cache_dir is not None else t_dir,
            target_id,
            manifest_dir=manifest_dir,
        )
    conf_name = Path(conformer.modal_path).name if conformer.modal_path else ""
    if conf_name:
        flat = t_dir / conf_name
        if flat.is_file():
            return flat
        nested = t_dir / target_id / conf_name
        if nested.is_file():
            return nested
        if cache_dir is not None:
            cached = resolve_conformer_path(
                conformer, cache_dir, target_id, manifest_dir=manifest_dir
            )
            if cached.is_file():
                return cached
        return nested
    return resolve_conformer_path(
        conformer,
        cache_dir if cache_dir is not None else t_dir,
        target_id,
        manifest_dir=manifest_dir,
    )


def prepare_cofold_jobs(
    candidates: Sequence[DesignedCandidateRecord],
    manifest: DesignManifest,
    out_dir: str | Path,
    *,
    ref: TCRReference | None = None,
    engines: Sequence[str] = ("boltz2_xray", "boltz2_md"),
    include_decoys: bool = True,
    groove_only: bool = False,
    msa_dir: str | Path | None = None,
    targets_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    template_matrix: bool = False,
    template_top_k: int = 20,
    max_candidates_per_target: int | None = None,
    max_candidates_by_target: Mapping[str, int] | None = None,
    use_target_pool_multipliers: bool = False,
    use_msa_server: bool = False,
    protenix_model: str = "protenix_base_default_v1.0.0",
    allow_unsafe_protenix_single_seq: bool = False,
) -> list[CofoldJobSpec]:
    """Generate paired (Target, WT, optional decoys, optional 7x template) co-fold job inputs."""
    reference = ref or load_reference()
    root = Path(out_dir)
    inputs_root = root / "inputs"
    msa_root = Path(msa_dir) if msa_dir else None
    t_root = Path(targets_dir) if targets_dir else Path(manifest.local_cache_dir) / "targets"

    for eng in engines:
        if eng not in SUPPORTED_ENGINES:
            raise ValueError(f"Unknown engine {eng!r}; expected subset of {SUPPORTED_ENGINES}.")

    # Optionally cap candidates per target, stratified round-robin across design_conformer_id
    # with a soft cap of 2 candidates per scaffold_id on the primary pass and clean backfill.
    by_target: dict[str, list[DesignedCandidateRecord]] = {}
    for cand in candidates:
        by_target.setdefault(cand.target_id, []).append(cand)
    selected: list[DesignedCandidateRecord] = []
    for tid, group in by_target.items():
        if max_candidates_by_target is not None and tid in max_candidates_by_target:
            cap: int | None = int(max_candidates_by_target[tid])
        elif (
            use_target_pool_multipliers
            and max_candidates_per_target is not None
            and tid in manifest.targets
        ):
            cap = max(
                1, round(max_candidates_per_target * manifest.targets[tid].generation_multiplier)
            )
        else:
            cap = max_candidates_per_target

        if cap is None:
            selected.extend(
                sorted(group, key=lambda c: (-c.composite_gen_score, c.candidate_id))
            )
            continue

        by_conf: dict[str, list[DesignedCandidateRecord]] = {}
        for cand in group:
            by_conf.setdefault(cand.design_conformer_id, []).append(cand)
        conf_keys = sorted(by_conf.keys())
        for conf_id in conf_keys:
            by_conf[conf_id].sort(key=lambda c: (-c.composite_gen_score, c.candidate_id))

        picked: list[DesignedCandidateRecord] = []
        picked_ids: set[str] = set()
        scaffold_counts: Counter[str] = Counter()

        # Primary pass: round-robin across conformers with soft cap of 2 per scaffold_id.
        while len(picked) < cap:
            made_progress = False
            for conf_id in conf_keys:
                if len(picked) >= cap:
                    break
                for cand in by_conf[conf_id]:
                    if cand.candidate_id in picked_ids:
                        continue
                    if scaffold_counts[cand.scaffold_id] >= 2:
                        continue
                    picked.append(cand)
                    picked_ids.add(cand.candidate_id)
                    scaffold_counts[cand.scaffold_id] += 1
                    made_progress = True
                    break
            if not made_progress:
                break

        # Backfill pass: fill remaining slots round-robin without scaffold cap.
        while len(picked) < cap:
            made_progress = False
            for conf_id in conf_keys:
                if len(picked) >= cap:
                    break
                for cand in by_conf[conf_id]:
                    if cand.candidate_id in picked_ids:
                        continue
                    picked.append(cand)
                    picked_ids.add(cand.candidate_id)
                    made_progress = True
                    break
            if not made_progress:
                break

        selected.extend(picked)

    # Identify finalist IDs for optional 7x all-conformer template co-folding.
    template_finalists: set[str] = set()
    if template_matrix:
        for tid in by_target:
            ordered = [c for c in selected if c.target_id == tid]
            for c in ordered[:template_top_k]:
                template_finalists.add(c.candidate_id)

    hla_boltz_csv = _find_cached_msa(msa_root, ("heavy.csv",))
    b2m_boltz_csv = _find_cached_msa(msa_root, ("b2m.csv",))
    hla_u_a3m = _find_cached_msa(msa_root, ("heavy_unpaired.a3m",))
    hla_p_a3m = _find_cached_msa(msa_root, ("heavy_paired.a3m",))
    b2m_u_a3m = _find_cached_msa(msa_root, ("b2m_unpaired.a3m",))
    b2m_p_a3m = _find_cached_msa(msa_root, ("b2m_paired.a3m",))

    has_boltz_engine = any(eng in ENGINE_BOLTZ_CONFIGS for eng in engines)
    if msa_root is not None and has_boltz_engine:
        if hla_boltz_csv is None and hla_u_a3m is not None:
            target_hla_csv = msa_root / "heavy.csv"
            a3m_records_to_boltz_csv(
                parse_a3m_text(hla_u_a3m.read_text(encoding="utf-8")),
                target_hla_csv,
            )
            hla_boltz_csv = target_hla_csv
        if b2m_boltz_csv is None and b2m_u_a3m is not None:
            target_b2m_csv = msa_root / "b2m.csv"
            a3m_records_to_boltz_csv(
                parse_a3m_text(b2m_u_a3m.read_text(encoding="utf-8")),
                target_b2m_csv,
            )
            b2m_boltz_csv = target_b2m_csv

    include_b2m = not groove_only
    require_protenix_msa = (
        "protenix" in engines
        and not use_msa_server
        and "esm" not in protenix_model.lower()
        and not allow_unsafe_protenix_single_seq
    )

    def _raise_missing_protenix_msa(missing_items: Sequence[str]) -> None:
        raise ValueError(
            f"Missing required Protenix unpaired A3M MSA(s) for non-ESM model "
            f"{protenix_model!r}: {', '.join(missing_items)}. "
            "Non-ESM Protenix checkpoints (`protenix_base_default_v1.0.0`) fail to fold "
            "5-chain TCR-pMHC complexes without MSAs (ipTM ~0.18). "
            "Pass `--msa-dir` with cached A3Ms, run with `--build-msa-cache --fetch-missing-msas`, "
            "select an ESM model (e.g. `protenix_base_esm_v1.0.0`), or pass "
            "`--allow-unsafe-protenix-single-seq` to override."
        )

    if require_protenix_msa:
        missing_core: list[str] = []
        if hla_u_a3m is None:
            missing_core.append("heavy_unpaired.a3m")
        if include_b2m and b2m_u_a3m is None:
            missing_core.append("b2m_unpaired.a3m")
        if missing_core:
            _raise_missing_protenix_msa(missing_core)

    pep_msa_dir = inputs_root / "peptide_a3m"
    if "protenix" in engines:
        pep_msa_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[CofoldJobSpec] = []
    protenix_batch_payloads: list[dict[str, Any]] = []
    n_heavy = HLA_GROOVE_MAX_RESIDUE if groove_only else len(manifest.hla_a0201_heavy_seq)
    n_b2m = 0 if groove_only else len(manifest.human_b2m_seq)

    for cand in selected:
        tspec = manifest.targets[cand.target_id]
        cdr3a_rng, cdr3b_rng, len_alpha, len_beta = _resolve_cdr3_indices_in_variable_domain(
            cand.V_alpha,
            cand.CDR3_alpha,
            cand.J_alpha,
            cand.V_beta,
            cand.CDR3_beta,
            cand.J_beta,
            reference,
        )

        # Paired conditions: Target + WT (when provided) + optional unrelated decoys.
        conditions: list[tuple[str, str | None, bool, str, str | None]] = [
            ("target", cand.design_conformer_id, False, tspec.peptide, None),
        ]
        if tspec.wt_peptide.strip():
            conditions.append(("wt", tspec.wt_id, True, tspec.wt_peptide, None))
        if include_decoys:
            for dec in manifest.unrelated_decoys:
                conditions.append((f"decoy:{dec.decoy_id}", dec.decoy_id, False, dec.peptide, None))

        if cand.candidate_id in template_finalists:
            for conf in tspec.conformers:
                tmpl_path = _resolve_cofold_conformer_path(
                    conf,
                    tspec.target_id,
                    t_root,
                    cache_dir=manifest.local_cache_dir,
                    manifest_dir=manifest_dir,
                )
                conditions.append(
                    (
                        f"template:{conf.conformer_id}",
                        conf.conformer_id,
                        conf.is_wt,
                        conf.peptide,
                        str(tmpl_path),
                    )
                )

        va_safe = safe_gene_name(cand.V_alpha)
        vb_safe = safe_gene_name(cand.V_beta)
        va_csv = _find_cached_msa(msa_root, (f"v_genes/{va_safe}.csv",))
        vb_csv = _find_cached_msa(msa_root, (f"v_genes/{vb_safe}.csv",))
        va_u = _find_cached_msa(msa_root, (f"v_genes/{va_safe}_unpaired.a3m",))
        vb_u = _find_cached_msa(msa_root, (f"v_genes/{vb_safe}_unpaired.a3m",))

        cand_au = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_alpha_unpaired.a3m",))
        cand_ap = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_alpha_paired.a3m",))
        cand_bu = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_beta_unpaired.a3m",))
        cand_bp = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_beta_paired.a3m",))
        cand_a_csv = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_alpha.csv",))
        cand_b_csv = _find_cached_msa(msa_root, (f"chains/{cand.candidate_id}_beta.csv",))

        need_padded_a3m = "protenix" in engines or (has_boltz_engine and cand_a_csv is None)
        need_padded_b3m = "protenix" in engines or (has_boltz_engine and cand_b_csv is None)
        if msa_root is not None:
            if need_padded_a3m and cand_au is None and va_u is not None:
                v_recs = parse_a3m_text(va_u.read_text(encoding="utf-8"))
                alpha_var = assemble_alpha(
                    cand.V_alpha, cand.CDR3_alpha, cand.J_alpha, reference, include_constant=False
                )
                target_au = msa_root / "chains" / f"{cand.candidate_id}_alpha_unpaired.a3m"
                target_ap = msa_root / "chains" / f"{cand.candidate_id}_alpha_paired.a3m"
                write_padded_candidate_a3m(
                    v_recs,
                    len(reference.trav[cand.V_alpha]),
                    alpha_var,
                    target_au,
                    target_ap,
                )
                cand_au, cand_ap = target_au, target_ap
            if need_padded_b3m and cand_bu is None and vb_u is not None:
                v_recs = parse_a3m_text(vb_u.read_text(encoding="utf-8"))
                beta_var = assemble_beta(
                    cand.V_beta, cand.CDR3_beta, cand.J_beta, reference, include_constant=False
                )
                target_bu = msa_root / "chains" / f"{cand.candidate_id}_beta_unpaired.a3m"
                target_bp = msa_root / "chains" / f"{cand.candidate_id}_beta_paired.a3m"
                write_padded_candidate_a3m(
                    v_recs,
                    len(reference.trbv[cand.V_beta]),
                    beta_var,
                    target_bu,
                    target_bp,
                )
                cand_bu, cand_bp = target_bu, target_bp

            if has_boltz_engine:
                if cand_a_csv is None and cand_au is not None:
                    target_a_csv = msa_root / "chains" / f"{cand.candidate_id}_alpha.csv"
                    a3m_records_to_boltz_csv(
                        parse_a3m_text(cand_au.read_text(encoding="utf-8")),
                        target_a_csv,
                    )
                    cand_a_csv = target_a_csv
                if cand_b_csv is None and cand_bu is not None:
                    target_b_csv = msa_root / "chains" / f"{cand.candidate_id}_beta.csv"
                    a3m_records_to_boltz_csv(
                        parse_a3m_text(cand_bu.read_text(encoding="utf-8")),
                        target_b_csv,
                    )
                    cand_b_csv = target_b_csv

        boltz_alpha_csv = cand_a_csv if cand_a_csv is not None else va_csv
        boltz_beta_csv = cand_b_csv if cand_b_csv is not None else vb_csv

        if require_protenix_msa:
            missing_cand: list[str] = []
            if cand_au is None:
                missing_cand.append(f"{cand.candidate_id} alpha ({cand.V_alpha})")
            if cand_bu is None:
                missing_cand.append(f"{cand.candidate_id} beta ({cand.V_beta})")
            if missing_cand:
                _raise_missing_protenix_msa(missing_cand)

        for cond, conf_id, is_wt, pep, tmpl_cif in conditions:
            cond_slug = cond.replace(":", "_")
            chain_lengths: dict[str, int] = {CHAIN_HLA_HEAVY: n_heavy}
            if include_b2m:
                chain_lengths[CHAIN_B2M] = n_b2m
            chain_lengths[CHAIN_PEPTIDE] = len(pep)
            chain_lengths[CHAIN_TCR_ALPHA] = len_alpha
            chain_lengths[CHAIN_TCR_BETA] = len_beta

            for eng in engines:
                # Template-matrix runs are Boltz-2-specific (Protenix CLI doesn't take Boltz YAML).
                if tmpl_cif is not None and eng == "protenix":
                    continue
                job_id = f"{cand.candidate_id}__{cond_slug}__{eng}"

                if eng in ENGINE_BOLTZ_CONFIGS:
                    eng_dir = inputs_root / eng
                    eng_dir.mkdir(parents=True, exist_ok=True)
                    yaml_path = eng_dir / f"{job_id}.yaml"
                    yaml_text = build_boltz2_tcr_pmhc_yaml(
                        peptide=pep,
                        v_alpha=cand.V_alpha,
                        cdr3_alpha=cand.CDR3_alpha,
                        j_alpha=cand.J_alpha,
                        v_beta=cand.V_beta,
                        cdr3_beta=cand.CDR3_beta,
                        j_beta=cand.J_beta,
                        ref=reference,
                        manifest=manifest,
                        include_b2m=include_b2m,
                        groove_only=groove_only,
                        hla_msa_path=hla_boltz_csv,
                        b2m_msa_path=b2m_boltz_csv,
                        alpha_msa_path=boltz_alpha_csv,
                        beta_msa_path=boltz_beta_csv,
                        template_cif_path=tmpl_cif,
                        template_force=tmpl_cif is not None,
                        use_msa_server=use_msa_server,
                    )
                    yaml_path.write_text(yaml_text, encoding="utf-8")
                    input_path = str(yaml_path)
                    method = str(ENGINE_BOLTZ_CONFIGS[eng]["method"])
                else:
                    eng_dir = inputs_root / "protenix"
                    eng_dir.mkdir(parents=True, exist_ok=True)
                    pep_a3m = pep_msa_dir / f"{pep}.a3m"
                    if not pep_a3m.exists():
                        pep_a3m.write_text(f">query\n{pep}\n", encoding="utf-8")
                    job_json = build_protenix_tcr_pmhc_json(
                        job_name=job_id,
                        peptide=pep,
                        v_alpha=cand.V_alpha,
                        cdr3_alpha=cand.CDR3_alpha,
                        j_alpha=cand.J_alpha,
                        v_beta=cand.V_beta,
                        cdr3_beta=cand.CDR3_beta,
                        j_beta=cand.J_beta,
                        ref=reference,
                        manifest=manifest,
                        include_b2m=include_b2m,
                        groove_only=groove_only,
                        hla_unpaired_msa_path=hla_u_a3m,
                        hla_paired_msa_path=hla_p_a3m,
                        b2m_unpaired_msa_path=b2m_u_a3m,
                        b2m_paired_msa_path=b2m_p_a3m,
                        peptide_msa_path=pep_a3m,
                        alpha_unpaired_msa_path=cand_au,
                        alpha_paired_msa_path=cand_ap,
                        beta_unpaired_msa_path=cand_bu,
                        beta_paired_msa_path=cand_bp,
                    )
                    protenix_batch_payloads.append(job_json)
                    job_json_path = eng_dir / f"{job_id}.json"
                    job_json_path.write_text(json.dumps([job_json], indent=2), encoding="utf-8")
                    input_path = str(job_json_path)
                    method = None

                jobs.append(
                    CofoldJobSpec(
                        job_id=job_id,
                        candidate_id=cand.candidate_id,
                        target_id=cand.target_id,
                        condition=cond,
                        conformer_id=conf_id,
                        is_wt=is_wt,
                        peptide=pep,
                        engine=eng,
                        method=method,
                        groove_only=groove_only,
                        include_b2m=include_b2m,
                        template_cif_path=tmpl_cif,
                        input_path=input_path,
                        cdr3_alpha_range=cdr3a_rng,
                        cdr3_beta_range=cdr3b_rng,
                        chain_lengths=chain_lengths,
                    )
                )

    if protenix_batch_payloads:
        batch_path = inputs_root / "protenix_batch.json"
        batch_path.write_text(json.dumps(protenix_batch_payloads, indent=2), encoding="utf-8")

    plan_path = root / "cofold_jobs.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps([j.to_dict() for j in jobs], indent=2),
        encoding="utf-8",
    )
    return jobs


# ---------------------------------------------------------------------------
# 2. Confidence, interface geometry, peptide-focus & induced-fit metrics
# ---------------------------------------------------------------------------


def _load_pae_matrix(pae_source: Any) -> Any:
    """Return a 2D indexable PAE matrix from a Path (.npz/.json), ndarray, or nested list."""
    if isinstance(pae_source, (str, Path)):
        p = Path(pae_source)
        if p.suffix.lower() == ".npz":
            import numpy as np  # type: ignore[import-not-found]

            data = np.load(p)
            key = "pae" if "pae" in data.files else data.files[0]
            return data[key]
        if p.suffix.lower() == ".json":
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                if "token_pair_pae" in loaded:
                    return loaded["token_pair_pae"]
                if "pae" in loaded:
                    return loaded["pae"]
            return loaded
        raise ValueError(f"Unsupported PAE file format: {p}")
    return pae_source


def extract_protenix_pae_to_npz(
    full_data_json: Path | str,
    dest_npz: Path | str,
) -> Path | None:
    """Extract `token_pair_pae` (or `pae`) from Protenix full-data JSON to float32 `.npz`."""
    src = Path(full_data_json)
    if not src.is_file():
        return None
    loaded = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    key = (
        "token_pair_pae"
        if "token_pair_pae" in loaded
        else ("pae" if "pae" in loaded else None)
    )
    if key is None:
        return None

    import numpy as np  # type: ignore[import-not-found]

    dest = Path(dest_npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(loaded[key], dtype=np.float32)
    np.savez_compressed(dest, pae=arr)
    return dest


def extract_cdr3_pep_ipae(
    pae_source: Any,
    chain_lengths: Mapping[str, int],
    cdr3_alpha_range: tuple[int, int],
    cdr3_beta_range: tuple[int, int],
) -> dict[str, float]:
    """Compute symmetrized peptide (C) <-> CDR3alpha/beta (D/E) interface PAE metrics.

    Accepts a `.npz`/`.json` path, a 2D `numpy.ndarray`, or a nested Python sequence without
    requiring `numpy` unless reading `.npz`.
    """
    pae = _load_pae_matrix(pae_source)
    n_rows = len(pae)
    n_cols = len(pae[0]) if n_rows > 0 else 0

    n_heavy = int(chain_lengths[CHAIN_HLA_HEAVY])
    n_b2m = int(chain_lengths.get(CHAIN_B2M, 0))
    n_pep = int(chain_lengths[CHAIN_PEPTIDE])
    n_alpha = int(chain_lengths[CHAIN_TCR_ALPHA])
    n_beta = int(chain_lengths[CHAIN_TCR_BETA])

    pep_start = n_heavy + n_b2m
    alpha_start = pep_start + n_pep
    beta_start = alpha_start + n_alpha
    total_len = beta_start + n_beta
    if n_rows < total_len or n_cols < total_len:
        raise ValueError(
            f"PAE matrix shape ({n_rows}, {n_cols}) smaller than expected chain total {total_len}."
        )

    pep_idx = list(range(pep_start, pep_start + n_pep))
    cdr3a_idx = list(range(alpha_start + cdr3_alpha_range[0], alpha_start + cdr3_alpha_range[1]))
    cdr3b_idx = list(range(beta_start + cdr3_beta_range[0], beta_start + cdr3_beta_range[1]))
    cdr3_idx = cdr3a_idx + cdr3b_idx
    pmhc_idx = list(range(0, alpha_start))
    tcr_idx = list(range(alpha_start, total_len))

    def _mean_block(rows: Sequence[int], cols: Sequence[int]) -> float:
        total = 0.0
        count = 0
        for r in rows:
            row_vals = pae[r]
            for c in cols:
                total += float(row_vals[c])
                count += 1
        if count == 0:
            raise ValueError("Empty PAE index slice.")
        return total / count

    def _sym_mean(a: Sequence[int], b: Sequence[int]) -> float:
        return 0.5 * (_mean_block(a, b) + _mean_block(b, a))

    pep_to_cdr3 = _mean_block(pep_idx, cdr3_idx)
    cdr3_to_pep = _mean_block(cdr3_idx, pep_idx)
    return {
        "cdr3_pep_ipae": round(0.5 * (pep_to_cdr3 + cdr3_to_pep), 4),
        "cdr3a_pep_ipae": round(_sym_mean(pep_idx, cdr3a_idx), 4),
        "cdr3b_pep_ipae": round(_sym_mean(pep_idx, cdr3b_idx), 4),
        "pep_to_cdr3_ipae": round(pep_to_cdr3, 4),
        "cdr3_to_pep_ipae": round(cdr3_to_pep, 4),
        "tcr_pmhc_ipae": round(_sym_mean(pmhc_idx, tcr_idx), 4),
    }


def extract_pep_tcr_pair_iptm(
    conf_data: Mapping[str, Any],
    *,
    include_b2m: bool = True,
) -> float | None:
    """Compute symmetrized peptide <-> TCR (alpha/beta) pairwise ipTM from confidence JSON.

    Supports both:
    - Boltz-2 `pair_chains_iptm` (dict-of-dicts keyed by string or int chain indices)
    - Protenix `chain_pair_iptm` (2D list `[N][N]`)

    Chain index convention:
    - 5-chain (`include_b2m=True`): 0=HLA, 1=B2M, 2=peptide, 3=TCR_alpha, 4=TCR_beta
    - 4-chain (`include_b2m=False`): 0=HLA, 1=peptide, 2=TCR_alpha, 3=TCR_beta
    """
    pep_idx = 2 if include_b2m else 1
    a_idx = pep_idx + 1
    b_idx = pep_idx + 2
    pairs = ((pep_idx, a_idx), (a_idx, pep_idx), (pep_idx, b_idx), (b_idx, pep_idx))

    boltz_mat = conf_data.get("pair_chains_iptm")
    if isinstance(boltz_mat, Mapping):
        vals: list[float] = []
        for r, c in pairs:
            row = boltz_mat.get(str(r)) if str(r) in boltz_mat else boltz_mat.get(r)
            if not isinstance(row, Mapping):
                return None
            raw = row.get(str(c)) if str(c) in row else row.get(c)
            if raw is None or isinstance(raw, bool):
                return None
            try:
                vals.append(float(raw))
            except (TypeError, ValueError):
                return None
        return round(0.25 * sum(vals), 4)

    prot_mat = conf_data.get("chain_pair_iptm")
    if isinstance(prot_mat, Sequence) and not isinstance(prot_mat, (str, bytes)):
        vals = []
        for r, c in pairs:
            if not (0 <= r < len(prot_mat)):
                return None
            row = prot_mat[r]
            if not (isinstance(row, Sequence) and not isinstance(row, (str, bytes))):
                return None
            if not (0 <= c < len(row)):
                return None
            raw = row[c]
            if raw is None or isinstance(raw, bool):
                return None
            try:
                vals.append(float(raw))
            except (TypeError, ValueError):
                return None
        return round(0.25 * sum(vals), 4)

    return None


def compute_docking_geometry_from_coords(
    alpha1_ca: Sequence[Vec3],
    alpha2_ca: Sequence[Vec3],
    peptide_ca: Sequence[Vec3],
    va_ca: Sequence[Vec3],
    vb_ca: Sequence[Vec3],
    *,
    va_cdr_ca: Sequence[Vec3] | None = None,
    vb_cdr_ca: Sequence[Vec3] | None = None,
) -> tuple[float, float, bool]:
    """Compute `(crossing_angle_deg, incident_angle_deg, canonical_polarity)` in pure Python.

    Polarity is canonical when TCR Valpha sits closer to HLA alpha2 and Vbeta closer to HLA alpha1
    (invariant across crossing angles). Crossing angle is the signed angle from the peptide N->C
    groove axis to the Valpha->Vbeta vector projected into the MHC groove plane (positive for
    canonical polarity; typical TCR3d range 25-90 deg, mean ~67.9 deg).
    """
    a1_com = _v_mean(alpha1_ca)
    a2_com = _v_mean(alpha2_ca)
    groove_com = _v_scale(_v_add(a1_com, a2_com), 0.5)
    pep_n_to_c = _v_sub(peptide_ca[-1], peptide_ca[0])
    u_mhc = _v_unit(pep_n_to_c)

    # Project alpha2 -> alpha1 vector orthogonal to the peptide N->C groove axis.
    raw_cross = _v_sub(a1_com, a2_com)
    proj_on_u = _v_scale(u_mhc, _v_dot(raw_cross, u_mhc))
    v_cross = _v_unit(_v_sub(raw_cross, proj_on_u))

    va_com = _v_mean(va_ca)
    vb_com = _v_mean(vb_ca)
    tcr_com = _v_scale(_v_add(va_com, vb_com), 0.5)

    # Canonical polarity: Valpha over alpha2, Vbeta over alpha1.
    d_canon = _v_norm(_v_sub(va_com, a2_com)) + _v_norm(_v_sub(vb_com, a1_com))
    d_swap = _v_norm(_v_sub(va_com, a1_com)) + _v_norm(_v_sub(vb_com, a2_com))
    canonical_polarity = d_canon < d_swap

    # Crossing angle in groove plane (positive when Vbeta is on the alpha1 side of groove).
    v_tcr = _v_sub(vb_com, va_com)
    cx = _v_dot(v_tcr, u_mhc)
    cy = _v_dot(v_tcr, v_cross)
    crossing_angle_deg = math.degrees(math.atan2(cy, cx))

    # MHC groove normal oriented toward the TCR center of mass.
    n_mhc = _v_unit(_v_cross(u_mhc, v_cross))
    if _v_dot(n_mhc, _v_sub(tcr_com, groove_com)) < 0.0:
        n_mhc = _v_scale(n_mhc, -1.0)

    # TCR axis points from CDR interface toward the V-domain distal region (or fallback COM vector).
    if va_cdr_ca and vb_cdr_ca:
        cdr_com = _v_mean(list(va_cdr_ca) + list(vb_cdr_ca))
        tcr_vec = _v_sub(tcr_com, cdr_com)
        if _v_norm(tcr_vec) < 1e-6:
            tcr_vec = _v_sub(tcr_com, groove_com)
    else:
        tcr_vec = _v_sub(tcr_com, groove_com)

    n_tcr = _v_unit(tcr_vec)
    cos_inc = _clamp(_v_dot(n_mhc, n_tcr), -1.0, 1.0)
    incident_angle_deg = math.degrees(math.acos(cos_inc))

    return (
        round(crossing_angle_deg, 3),
        round(incident_angle_deg, 3),
        canonical_polarity,
    )


def compute_pep_contact_fraction_from_atoms(
    tcr_atoms: Sequence[Vec3],
    pep_atoms: Sequence[Vec3],
    mhc_atoms: Sequence[Vec3],
    *,
    cutoff_angstrom: float = 4.5,
) -> tuple[int, int, int, float]:
    """Return `(pep_contacts, mhc_contacts, total_contacts, pep_contact_fraction)`."""
    cut_sq = cutoff_angstrom * cutoff_angstrom
    pep_contacts = 0
    for ta in tcr_atoms:
        for pa in pep_atoms:
            if _v_dist_sq(ta, pa) <= cut_sq:
                pep_contacts += 1

    mhc_contacts = 0
    for ta in tcr_atoms:
        for ma in mhc_atoms:
            if _v_dist_sq(ta, ma) <= cut_sq:
                mhc_contacts += 1

    total = pep_contacts + mhc_contacts
    frac = (pep_contacts / total) if total > 0 else 0.0
    return pep_contacts, mhc_contacts, total, round(frac, 4)


def compute_tcr_com_footprint(
    alpha1_ca: Sequence[Vec3],
    alpha2_ca: Sequence[Vec3],
    peptide_ca: Sequence[Vec3],
    va_ca: Sequence[Vec3],
    vb_ca: Sequence[Vec3],
    *,
    floor_ca: Sequence[Vec3] | None = None,
) -> tuple[float, float]:
    """Compute `(tcr_com_x_A, tcr_com_z_A)` in the canonical MHC groove frame.

    - `+x` points N->C along the peptide groove axis (central/C-terminal agonists: `+3..+8 A`).
    - `+z` points upward from the MHC beta-sheet floor through the alpha1/alpha2 helices
      (canonical agonists: `+21..+27 A`; side-binding `6UZ1` falls below `+15 A` / negative).
    """
    a1_com = _v_mean(alpha1_ca)
    a2_com = _v_mean(alpha2_ca)
    groove_com = _v_scale(_v_add(a1_com, a2_com), 0.5)
    u_mhc = _v_unit(_v_sub(peptide_ca[-1], peptide_ca[0]))
    raw_cross = _v_sub(a1_com, a2_com)
    v_cross = _v_unit(_v_sub(raw_cross, _v_scale(u_mhc, _v_dot(raw_cross, u_mhc))))
    n_mhc = _v_unit(_v_cross(u_mhc, v_cross))

    va_com = _v_mean(va_ca)
    vb_com = _v_mean(vb_ca)
    tcr_com = _v_scale(_v_add(va_com, vb_com), 0.5)

    if floor_ca:
        floor_com = _v_mean(floor_ca)
        if _v_dot(n_mhc, _v_sub(groove_com, floor_com)) < 0.0:
            n_mhc = _v_scale(n_mhc, -1.0)
        z_ref = floor_com
    else:
        if _v_dot(n_mhc, _v_sub(tcr_com, groove_com)) < 0.0:
            n_mhc = _v_scale(n_mhc, -1.0)
        z_ref = groove_com

    com_x = _v_dot(_v_sub(tcr_com, groove_com), u_mhc)
    com_z = _v_dot(_v_sub(tcr_com, z_ref), n_mhc)
    return round(com_x, 3), round(com_z, 3)


def compute_empirical_interface_metrics(
    tcr_atoms: Sequence[tuple[Vec3, str, str]],
    pep_atoms: Sequence[tuple[Vec3, int, str]],
    mhc_atoms: Sequence[tuple[Vec3, int, str, bool]],
    *,
    cutoff_angstrom: float = 4.5,
    hbond_cutoff_angstrom: float = 3.5,
) -> dict[str, Any]:
    """Compute empirical HLA-A2 signaling and autoreactivity contact metrics in pure Python.

    Inputs:
    - `tcr_atoms`: `(coords, resname_upper, element_upper)` for TCR Vα/Vβ heavy atoms
    - `pep_atoms`: `(coords, pep_pos_1based, element_upper)` for peptide heavy atoms
    - `mhc_atoms`: `(coords, seqid, resname_upper, is_hla_heavy)` for MHC (HLA + optional B2M) atoms
    """
    cut = cutoff_angstrom
    cut_sq = cut * cut
    hb_cut_sq = hbond_cutoff_angstrom * hbond_cutoff_angstrom

    pep_contacts = 0
    pep_contacts_p4_p8 = 0
    pep_hbonds = 0
    for (tx, ty, tz), _tres, telem in tcr_atoms:
        t_polar = telem in _POLAR_HBOND_ELEMENTS
        for (px, py, pz), ppos, pelem in pep_atoms:
            dx = tx - px
            if dx > cut or dx < -cut:
                continue
            dy = ty - py
            if dy > cut or dy < -cut:
                continue
            dz = tz - pz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 <= cut_sq:
                pep_contacts += 1
                if 4 <= ppos <= 8:
                    pep_contacts_p4_p8 += 1
                if d2 <= hb_cut_sq and t_polar and pelem in _POLAR_HBOND_ELEMENTS:
                    pep_hbonds += 1

    mhc_contacts = 0
    hydrophobic_mhc = 0
    contacts_hla_r65 = 0
    a1_contacts = 0
    a2_contacts = 0
    if mhc_atoms and tcr_atoms:
        minx = min(a[0][0] for a in mhc_atoms) - cut
        maxx = max(a[0][0] for a in mhc_atoms) + cut
        miny = min(a[0][1] for a in mhc_atoms) - cut
        maxy = max(a[0][1] for a in mhc_atoms) + cut
        minz = min(a[0][2] for a in mhc_atoms) - cut
        maxz = max(a[0][2] for a in mhc_atoms) + cut
        tcr_near = [
            (tx, ty, tz, tres in _HYDROPHOBIC_RESNAMES)
            for (tx, ty, tz), tres, _telem in tcr_atoms
            if minx <= tx <= maxx and miny <= ty <= maxy and minz <= tz <= maxz
        ]
        for (mx, my, mz), mseq, mres, is_hla in mhc_atoms:
            m_hyd = mres in _HYDROPHOBIC_RESNAMES
            is_r65 = is_hla and mseq == 65
            is_a1 = is_hla and HLA_ALPHA1_HELIX_RANGE[0] <= mseq <= HLA_ALPHA1_HELIX_RANGE[1]
            is_a2 = is_hla and HLA_ALPHA2_HELIX_RANGE[0] <= mseq <= HLA_ALPHA2_HELIX_RANGE[1]
            for tx, ty, tz, t_hyd in tcr_near:
                dx = tx - mx
                if dx > cut or dx < -cut:
                    continue
                dy = ty - my
                if dy > cut or dy < -cut:
                    continue
                dz = tz - mz
                if dx * dx + dy * dy + dz * dz <= cut_sq:
                    mhc_contacts += 1
                    if m_hyd and t_hyd:
                        hydrophobic_mhc += 1
                    if is_r65:
                        contacts_hla_r65 += 1
                    if is_a1:
                        a1_contacts += 1
                    if is_a2:
                        a2_contacts += 1

    total = pep_contacts + mhc_contacts
    frac = round(pep_contacts / total, 4) if total > 0 else 0.0
    helix_total = a1_contacts + a2_contacts
    a1_frac = round(a1_contacts / helix_total, 4) if helix_total > 0 else None
    return {
        "pep_contacts": pep_contacts,
        "mhc_contacts": mhc_contacts,
        "total_contacts": total,
        "pep_contact_fraction": frac,
        "pep_contacts_p4_p8": pep_contacts_p4_p8,
        "hydrophobic_mhc": hydrophobic_mhc,
        "contacts_hla_r65": contacts_hla_r65,
        "mhc_alpha1_fraction": a1_frac,
        "pep_hbonds": pep_hbonds,
    }


def _read_gemmi_structure(struct_path: str | Path) -> Any:
    import gemmi  # type: ignore[import-not-found]

    p = Path(struct_path)
    if p.suffix.lower() in (".cif", ".mmcif"):
        doc = gemmi.cif.read(str(p))
        return gemmi.make_structure_from_block(doc.sole_block())
    return gemmi.read_structure(str(p))


def _chain_heavy_atoms(chain: Any) -> list[Vec3]:
    coords: list[Vec3] = []
    for res in chain:
        for atom in res:
            if atom.element.name == "H":
                continue
            coords.append((float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
    return coords


def _chain_annotated_heavy_atoms(
    chain: Any,
    *,
    is_hla_heavy: bool = False,
) -> list[tuple[Vec3, int, str, str, bool]]:
    """Return `(coords, seqid_or_idx, resname_upper, element_upper, is_hla_heavy)` for a chain."""
    atoms: list[tuple[Vec3, int, str, str, bool]] = []
    for idx, res in enumerate(chain.get_polymer(), start=1):
        seq_num = int(res.seqid.num) if res.seqid.num is not None else idx
        resname = str(res.name).strip().upper()
        for atom in res:
            elem = str(atom.element.name).strip().upper()
            if elem == "H":
                continue
            atoms.append(
                (
                    (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)),
                    seq_num,
                    resname,
                    elem,
                    is_hla_heavy,
                )
            )
    return atoms


def _chain_ca_by_seqid(chain: Any) -> dict[int, Vec3]:
    ca_map: dict[int, Vec3] = {}
    for idx, res in enumerate(chain.get_polymer(), start=1):
        ca = res.find_atom("CA", "*")
        if ca is None:
            continue
        seq_num = int(res.seqid.num) if res.seqid.num is not None else idx
        ca_map[seq_num] = (float(ca.pos.x), float(ca.pos.y), float(ca.pos.z))
    return ca_map


def compute_cofold_geometry_and_contacts(
    structure_path: str | Path,
    *,
    cdr3_alpha_range: tuple[int, int] | None = None,
    cdr3_beta_range: tuple[int, int] | None = None,
    contact_cutoff: float = 4.5,
) -> CofoldGeometryMetrics:
    """Compute docking geometry and empirical signaling/self-reactivity contacts from a CIF."""
    st = _read_gemmi_structure(structure_path)
    model = st[0]
    chains = {ch.name: ch for ch in model}
    for req in (CHAIN_HLA_HEAVY, CHAIN_PEPTIDE, CHAIN_TCR_ALPHA, CHAIN_TCR_BETA):
        if req not in chains:
            raise ValueError(f"Structure {structure_path} is missing required chain {req!r}.")

    a_ca = _chain_ca_by_seqid(chains[CHAIN_HLA_HEAVY])
    c_ca_map = _chain_ca_by_seqid(chains[CHAIN_PEPTIDE])
    d_ca_map = _chain_ca_by_seqid(chains[CHAIN_TCR_ALPHA])
    e_ca_map = _chain_ca_by_seqid(chains[CHAIN_TCR_BETA])

    alpha1_ca = [
        p
        for num, p in a_ca.items()
        if HLA_ALPHA1_HELIX_RANGE[0] <= num <= HLA_ALPHA1_HELIX_RANGE[1]
    ]
    alpha2_ca = [
        p
        for num, p in a_ca.items()
        if HLA_ALPHA2_HELIX_RANGE[0] <= num <= HLA_ALPHA2_HELIX_RANGE[1]
    ]
    floor_ca = [p for num, p in a_ca.items() if num in HLA_FLOOR_RESIDUES]
    pep_ca = [c_ca_map[k] for k in sorted(c_ca_map)]
    va_ca = [d_ca_map[k] for k in sorted(d_ca_map)]
    vb_ca = [e_ca_map[k] for k in sorted(e_ca_map)]

    va_cdr_ca: list[Vec3] | None = None
    vb_cdr_ca: list[Vec3] | None = None
    if cdr3_alpha_range is not None:
        s0, s1 = cdr3_alpha_range
        va_cdr_ca = va_ca[s0:s1] or None
    if cdr3_beta_range is not None:
        s0, s1 = cdr3_beta_range
        vb_cdr_ca = vb_ca[s0:s1] or None

    crossing, incident, polarity = compute_docking_geometry_from_coords(
        alpha1_ca,
        alpha2_ca,
        pep_ca,
        va_ca,
        vb_ca,
        va_cdr_ca=va_cdr_ca,
        vb_cdr_ca=vb_cdr_ca,
    )
    com_x, com_z = compute_tcr_com_footprint(
        alpha1_ca,
        alpha2_ca,
        pep_ca,
        va_ca,
        vb_ca,
        floor_ca=floor_ca or None,
    )

    tcr_ann = _chain_annotated_heavy_atoms(chains[CHAIN_TCR_ALPHA]) + _chain_annotated_heavy_atoms(
        chains[CHAIN_TCR_BETA]
    )
    tcr_atoms = [(coords, resname, elem) for coords, _seq, resname, elem, _is_h in tcr_ann]

    # Index peptide positions 1..N in polymer order so P4..P8 stays exact across seqid offsets.
    pep_atoms: list[tuple[Vec3, int, str]] = []
    for pep_pos, res in enumerate(chains[CHAIN_PEPTIDE].get_polymer(), start=1):
        for atom in res:
            elem = str(atom.element.name).strip().upper()
            if elem == "H":
                continue
            coords = (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z))
            pep_atoms.append((coords, pep_pos, elem))

    mhc_ann = _chain_annotated_heavy_atoms(chains[CHAIN_HLA_HEAVY], is_hla_heavy=True)
    if CHAIN_B2M in chains:
        mhc_ann.extend(_chain_annotated_heavy_atoms(chains[CHAIN_B2M], is_hla_heavy=False))
    mhc_atoms = [(coords, seq, resname, is_h) for coords, seq, resname, _elem, is_h in mhc_ann]

    iface = compute_empirical_interface_metrics(
        tcr_atoms,
        pep_atoms,
        mhc_atoms,
        cutoff_angstrom=contact_cutoff,
    )
    return CofoldGeometryMetrics(
        crossing_angle_deg=crossing,
        incident_angle_deg=incident,
        canonical_polarity=polarity,
        pep_contacts=iface["pep_contacts"],
        mhc_contacts=iface["mhc_contacts"],
        total_contacts=iface["total_contacts"],
        pep_contact_fraction=iface["pep_contact_fraction"],
        pep_contacts_p4_p8=iface["pep_contacts_p4_p8"],
        hydrophobic_mhc=iface["hydrophobic_mhc"],
        contacts_hla_r65=iface["contacts_hla_r65"],
        mhc_alpha1_fraction=iface["mhc_alpha1_fraction"],
        tcr_com_x_A=com_x,
        tcr_com_z_A=com_z,
        pep_hbonds=iface["pep_hbonds"],
    )


def _kabsch_rmsd_after_groove_fit(
    mobile_groove: Any,
    ref_groove: Any,
    mobile_pep: Any,
    ref_pep: Any,
) -> float:
    """Superpose mobile onto ref using groove C-alpha atoms and return peptide RMSD (Angstrom)."""
    import numpy as np  # type: ignore[import-not-found]

    mob_mu = mobile_groove.mean(axis=0)
    ref_mu = ref_groove.mean(axis=0)
    p = mobile_groove - mob_mu
    q = ref_groove - ref_mu
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    diag = np.array([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = (vt.T @ np.diag(diag)) @ u.T
    pep_aligned = (mobile_pep - mob_mu) @ rot.T + ref_mu
    diff = pep_aligned - ref_pep
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def assign_induced_fit_conformer(
    cofold_structure_path: str | Path,
    target_spec: TargetDesignSpec,
    targets_dir: str | Path,
    *,
    candidate_id: str = "",
    eval_stage: str = "cofold_induced_fit",
    include_wt: bool = False,
    cofold_iptm: float | None = None,
    cofold_cdr3_pep_ipae: float | None = None,
    conformer_paths: Mapping[str, str | Path] | None = None,
    engine: str = "",
    cache_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
) -> tuple[str | None, float | None, list[AllConformerScoreRecord]]:
    """Superpose a co-folded pMHC onto target conformers (groove res 1-180) and measure pep RMSD.

    Returns `(nearest_conformer_id, nearest_pep_rmsd, all_conformer_score_records)`.
    """
    import numpy as np  # type: ignore[import-not-found]

    t_dir = Path(targets_dir)
    mob_st = _read_gemmi_structure(cofold_structure_path)
    mob_model = mob_st[0]
    mob_a = _chain_ca_by_seqid(mob_model[CHAIN_HLA_HEAVY])
    mob_c = _chain_ca_by_seqid(mob_model[CHAIN_PEPTIDE])

    conformers = (
        target_spec.conformers if include_wt else target_spec.positive_eval_conformers
    )
    records: list[AllConformerScoreRecord] = []
    nearest_id: str | None = None
    nearest_rmsd: float | None = None

    for conf in conformers:
        if conformer_paths and conf.conformer_id in conformer_paths:
            ref_path = Path(conformer_paths[conf.conformer_id])
        else:
            ref_path = _resolve_cofold_conformer_path(
                conf,
                target_spec.target_id,
                t_dir,
                cache_dir=cache_dir,
                manifest_dir=manifest_dir,
            )
        if not ref_path.is_file():
            continue

        ref_st = _read_gemmi_structure(ref_path)
        ref_model = ref_st[0]
        ref_a = _chain_ca_by_seqid(ref_model[CHAIN_HLA_HEAVY])
        ref_c = _chain_ca_by_seqid(ref_model[CHAIN_PEPTIDE])

        common_groove = sorted(
            r for r in set(mob_a) & set(ref_a) if 1 <= r <= HLA_GROOVE_MAX_RESIDUE
        )
        common_pep = sorted(set(mob_c) & set(ref_c))
        if len(common_groove) < 10 or len(common_pep) < 5:
            continue

        rmsd = _kabsch_rmsd_after_groove_fit(
            np.array([mob_a[r] for r in common_groove], dtype=float),
            np.array([ref_a[r] for r in common_groove], dtype=float),
            np.array([mob_c[r] for r in common_pep], dtype=float),
            np.array([ref_c[r] for r in common_pep], dtype=float),
        )
        rmsd = round(rmsd, 4)

        records.append(
            AllConformerScoreRecord(
                candidate_id=candidate_id,
                target_id=target_spec.target_id,
                eval_conformer_id=conf.conformer_id,
                is_wt=conf.is_wt,
                eval_stage=eval_stage,
                cofold_iptm=cofold_iptm,
                cofold_cdr3_pep_ipae=cofold_cdr3_pep_ipae,
                cofold_pep_rmsd_to_conformer=rmsd,
                engine=engine,
            )
        )
        if not conf.is_wt and (nearest_rmsd is None or rmsd < nearest_rmsd):
            nearest_rmsd = rmsd
            nearest_id = conf.conformer_id

    return nearest_id, nearest_rmsd, records


def evaluate_cofold_pair(
    candidate: DesignedCandidateRecord,
    target_metrics: Mapping[str, Any],
    wt_metrics: Mapping[str, Any] | None = None,
    *,
    decoy_metrics: Sequence[Mapping[str, Any]] | None = None,
    protenix_target_metrics: Mapping[str, Any] | None = None,
    protenix_wt_metrics: Mapping[str, Any] | None = None,
    gates: GeometryGates | None = None,
    score_weights: Mapping[str, float] | None = None,
) -> EvaluatedCandidateRecord:
    """Combine Target, WT, optional decoy, and Protenix co-fold metrics into one record."""
    target_iptm = _opt_float(target_metrics.get("iptm"))
    target_ipae = _opt_float(target_metrics.get("cdr3_pep_ipae"))
    target_pep_tcr_iptm = _opt_float(target_metrics.get("pep_tcr_pair_iptm"))

    wt_iptm = _opt_float(wt_metrics.get("iptm")) if wt_metrics else None
    wt_ipae = _opt_float(wt_metrics.get("cdr3_pep_ipae")) if wt_metrics else None
    wt_pep_tcr_iptm = _opt_float(wt_metrics.get("pep_tcr_pair_iptm")) if wt_metrics else None

    delta_ipae = (
        round(wt_ipae - target_ipae, 4)
        if (wt_ipae is not None and target_ipae is not None)
        else None
    )
    delta_iptm = (
        round(target_iptm - wt_iptm, 4)
        if (target_iptm is not None and wt_iptm is not None)
        else None
    )

    decoy_iptms = [
        v for dm in (decoy_metrics or []) if (v := _opt_float(dm.get("iptm"))) is not None
    ]
    decoy_max_iptm = max(decoy_iptms) if decoy_iptms else None

    decoy_ipaes = [
        v for dm in (decoy_metrics or []) if (v := _opt_float(dm.get("cdr3_pep_ipae"))) is not None
    ]
    decoy_min_cdr3_pep_ipae = min(decoy_ipaes) if decoy_ipaes else None
    delta_decoy_ipae = (
        round(decoy_min_cdr3_pep_ipae - target_ipae, 4)
        if (decoy_min_cdr3_pep_ipae is not None and target_ipae is not None)
        else None
    )

    decoy_pair_iptms = [
        v
        for dm in (decoy_metrics or [])
        if (v := _opt_float(dm.get("pep_tcr_pair_iptm"))) is not None
    ]
    decoy_max_pep_tcr_iptm = max(decoy_pair_iptms) if decoy_pair_iptms else None
    delta_decoy_pair_iptm = (
        round(target_pep_tcr_iptm - decoy_max_pep_tcr_iptm, 4)
        if (target_pep_tcr_iptm is not None and decoy_max_pep_tcr_iptm is not None)
        else None
    )

    prot_iptm = (
        _opt_float(protenix_target_metrics.get("iptm")) if protenix_target_metrics else None
    )
    prot_wt_iptm = (
        _opt_float(protenix_wt_metrics.get("iptm")) if protenix_wt_metrics else None
    )
    prot_delta_iptm = (
        round(prot_iptm - prot_wt_iptm, 4)
        if (prot_iptm is not None and prot_wt_iptm is not None)
        else None
    )
    prot_t_ipae = (
        _opt_float(protenix_target_metrics.get("cdr3_pep_ipae"))
        if protenix_target_metrics
        else None
    )
    prot_w_ipae = (
        _opt_float(protenix_wt_metrics.get("cdr3_pep_ipae")) if protenix_wt_metrics else None
    )
    prot_delta_ipae = (
        round(prot_w_ipae - prot_t_ipae, 4)
        if (prot_w_ipae is not None and prot_t_ipae is not None)
        else None
    )

    prot_geom_pass: bool | None = None
    if protenix_target_metrics and any(
        protenix_target_metrics.get(k) is not None
        for k in (
            "crossing_angle_deg",
            "incident_angle_deg",
            "canonical_polarity",
            "pep_contact_fraction",
            "tcr_com_x_A",
            "tcr_com_z_A",
        )
    ):
        prot_geom_rec = EvaluatedCandidateRecord(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            Epitope=candidate.Epitope,
            V_alpha=candidate.V_alpha,
            V_beta=candidate.V_beta,
            CDR3_alpha=candidate.CDR3_alpha,
            CDR3_beta=candidate.CDR3_beta,
            J_alpha=candidate.J_alpha,
            J_beta=candidate.J_beta,
            design_conformer_id=candidate.design_conformer_id,
            scaffold_id=candidate.scaffold_id,
            crossing_angle_deg=_opt_float(protenix_target_metrics.get("crossing_angle_deg")),
            incident_angle_deg=_opt_float(protenix_target_metrics.get("incident_angle_deg")),
            canonical_polarity=bool(protenix_target_metrics.get("canonical_polarity", True)),
            pep_contact_fraction=_opt_float(protenix_target_metrics.get("pep_contact_fraction")),
            tcr_com_x_A=_opt_float(protenix_target_metrics.get("tcr_com_x_A")),
            tcr_com_z_A=_opt_float(protenix_target_metrics.get("tcr_com_z_A")),
        )
        prot_geom_pass, _ = passes_cofold_gates(
            prot_geom_rec, gates, require_wt_specificity=False
        )

    prot_tier0: bool | None = (
        bool(prot_geom_pass and prot_delta_ipae > 0.0 and prot_delta_iptm > 0.0)
        if (
            prot_geom_pass is not None
            and prot_delta_ipae is not None
            and prot_delta_iptm is not None
        )
        else None
    )

    cdr3b_hyd = _opt_float(target_metrics.get("cdr3b_hydrophobic_frac"))
    if cdr3b_hyd is None and candidate.CDR3_beta:
        cdr3b_hyd = _cdr3_hydrophobic_frac(candidate.CDR3_beta)

    rec = EvaluatedCandidateRecord(
        candidate_id=candidate.candidate_id,
        target_id=candidate.target_id,
        Epitope=candidate.Epitope,
        V_alpha=candidate.V_alpha,
        V_beta=candidate.V_beta,
        CDR3_alpha=candidate.CDR3_alpha,
        CDR3_beta=candidate.CDR3_beta,
        J_alpha=candidate.J_alpha,
        J_beta=candidate.J_beta,
        design_conformer_id=candidate.design_conformer_id,
        scaffold_id=candidate.scaffold_id,
        target_iptm=target_iptm,
        target_cdr3_pep_ipae=target_ipae,
        target_pep_tcr_iptm=target_pep_tcr_iptm,
        wt_iptm=wt_iptm,
        wt_cdr3_pep_ipae=wt_ipae,
        wt_pep_tcr_iptm=wt_pep_tcr_iptm,
        delta_ipae_wt_minus_target=delta_ipae,
        delta_iptm_target_minus_wt=delta_iptm,
        decoy_max_iptm=decoy_max_iptm,
        decoy_min_cdr3_pep_ipae=decoy_min_cdr3_pep_ipae,
        delta_decoy_ipae=delta_decoy_ipae,
        decoy_max_pep_tcr_iptm=decoy_max_pep_tcr_iptm,
        delta_decoy_pair_iptm=delta_decoy_pair_iptm,
        crossing_angle_deg=_opt_float(target_metrics.get("crossing_angle_deg")),
        incident_angle_deg=_opt_float(target_metrics.get("incident_angle_deg")),
        canonical_polarity=bool(target_metrics.get("canonical_polarity", True)),
        pep_contact_fraction=_opt_float(target_metrics.get("pep_contact_fraction")),
        pep_contacts=_opt_int(target_metrics.get("pep_contacts")),
        pep_contacts_p4_p8=_opt_int(target_metrics.get("pep_contacts_p4_p8")),
        hydrophobic_mhc=_opt_int(target_metrics.get("hydrophobic_mhc")),
        contacts_hla_r65=_opt_int(target_metrics.get("contacts_hla_r65")),
        mhc_alpha1_fraction=_opt_float(target_metrics.get("mhc_alpha1_fraction")),
        tcr_com_x_A=_opt_float(target_metrics.get("tcr_com_x_A")),
        tcr_com_z_A=_opt_float(target_metrics.get("tcr_com_z_A")),
        pep_hbonds=_opt_int(target_metrics.get("pep_hbonds")),
        cdr3b_hydrophobic_frac=cdr3b_hyd,
        induced_fit_nearest_conformer=target_metrics.get("induced_fit_nearest_conformer"),
        induced_fit_pep_rmsd=_opt_float(target_metrics.get("induced_fit_pep_rmsd")),
        protenix_iptm=prot_iptm,
        protenix_wt_iptm=prot_wt_iptm,
        protenix_delta_iptm=prot_delta_iptm,
        protenix_delta_ipae=prot_delta_ipae,
        protenix_geom_pass=prot_geom_pass,
        protenix_tier0=prot_tier0,
        n_diffusion_samples=_opt_int(target_metrics.get("n_diffusion_samples")),
        final_score=0.0,
        Rank=None,
    )
    score = compute_final_score(rec, gates=gates, weights=score_weights)
    return _replace_record(rec, final_score=score)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _cdr3_hydrophobic_frac(cdr3: str) -> float:
    clean = cdr3.strip().upper()
    inner = clean[1:-1] if len(clean) >= 3 else clean
    if not inner:
        return 0.0
    return round(sum(1 for aa in inner if aa in _CDR3_HYDROPHOBIC_AAS) / len(inner), 4)


def _replace_record(rec: EvaluatedCandidateRecord, **updates: Any) -> EvaluatedCandidateRecord:
    data = {col: getattr(rec, col) for col in EVALUATED_CANDIDATE_COLUMNS}
    data.update(updates)
    return EvaluatedCandidateRecord(**data)


# ---------------------------------------------------------------------------
# 3. Composite scoring, negative filtering & diversified 200-slot portfolio
# ---------------------------------------------------------------------------


def passes_cofold_gates(
    record: EvaluatedCandidateRecord,
    gates: GeometryGates | None = None,
    *,
    require_wt_specificity: bool = True,
) -> tuple[bool, list[str]]:
    """Evaluate hard signaling-geometry, peptide-focus, and WT-specificity gates."""
    g = gates or GeometryGates()
    reasons: list[str] = []

    if g.require_canonical_polarity and not record.canonical_polarity:
        reasons.append("non_canonical_polarity")

    if record.crossing_angle_deg is not None and not (
        g.crossing_angle_min_deg <= record.crossing_angle_deg <= g.crossing_angle_max_deg
    ):
        reasons.append("crossing_angle_out_of_range")

    if (
        record.incident_angle_deg is not None
        and record.incident_angle_deg > g.incident_angle_max_deg
    ):
        reasons.append("incident_angle_too_high")

    if (
        record.pep_contact_fraction is not None
        and record.pep_contact_fraction < g.min_pep_contact_fraction
    ):
        reasons.append("low_pep_contact_fraction")

    if record.tcr_com_x_A is not None and record.tcr_com_x_A < g.tcr_com_x_min_A:
        reasons.append("tcr_com_x_too_nterm")

    if record.tcr_com_z_A is not None and record.tcr_com_z_A < g.tcr_com_z_min_A:
        reasons.append("tcr_com_z_side_binding")

    if require_wt_specificity:
        if (
            record.delta_ipae_wt_minus_target is not None
            and record.delta_ipae_wt_minus_target <= 0.0
        ):
            reasons.append("wt_ipae_not_worse_than_target")
        if (
            record.target_iptm is not None
            and record.wt_iptm is not None
            and record.wt_iptm >= record.target_iptm
        ):
            reasons.append("wt_iptm_ge_target")

    return len(reasons) == 0, reasons


def _candidate_tier(record: EvaluatedCandidateRecord, gates: GeometryGates) -> int:
    """Priority tier: 0 = clean specific hit, 1 = WT fallback (geom OK), 2 = geom/focus fallback."""
    pass_all, _ = passes_cofold_gates(record, gates, require_wt_specificity=True)
    if pass_all:
        return 0
    pass_geom, _ = passes_cofold_gates(record, gates, require_wt_specificity=False)
    if pass_geom:
        return 1
    return 2


def _continuous_single_engine_score(
    record: EvaluatedCandidateRecord,
    gates: GeometryGates | None = None,
    weights: Mapping[str, float] | None = None,
    *,
    include_decoy: bool = True,
    include_protenix: bool = True,
) -> float:
    """Compute continuous single-engine score (excluding monotonic gate-tier offsets)."""
    g = gates or GeometryGates()
    w = dict(DEFAULT_FINAL_SCORE_WEIGHTS)
    if weights:
        w.update(weights)

    score = 0.0
    if record.target_iptm is not None:
        score += w["target_iptm"] * record.target_iptm
    if record.target_cdr3_pep_ipae is not None:
        inv_ipae = _clamp((20.0 - record.target_cdr3_pep_ipae) / 20.0, 0.0, 1.0)
        score += w["target_ipae_inv"] * inv_ipae
    if record.delta_ipae_wt_minus_target is not None:
        score += w["delta_ipae"] * (_clamp(record.delta_ipae_wt_minus_target, -10.0, 10.0) / 5.0)
    if record.delta_iptm_target_minus_wt is not None:
        score += w["delta_iptm"] * _clamp(record.delta_iptm_target_minus_wt, -1.0, 1.0)
    if include_decoy:
        if record.delta_decoy_ipae is not None or record.delta_decoy_pair_iptm is not None:
            if record.delta_decoy_ipae is not None:
                score += w["delta_decoy_ipae"] * (_clamp(record.delta_decoy_ipae, -4.0, 4.0) / 2.0)
            if record.delta_decoy_pair_iptm is not None:
                score += w["delta_decoy_pair_iptm"] * _clamp(
                    record.delta_decoy_pair_iptm, -0.15, 0.15
                )
        elif record.decoy_max_iptm is not None:
            score -= w["decoy_penalty"] * max(0.0, record.decoy_max_iptm - 0.5)
    if record.pep_contact_fraction is not None:
        score += w["pep_contact_fraction"] * _clamp(record.pep_contact_fraction, 0.0, 1.0)
    if record.crossing_angle_deg is not None and w["crossing_angle_penalty"] != 0.0:
        score -= w["crossing_angle_penalty"] * abs(
            record.crossing_angle_deg - g.crossing_angle_ideal_deg
        )

    # Empirical signaling potency & Regime D self-reactivity de-risking terms.
    if record.pep_contacts is not None:
        score += w["pep_contacts_bonus"] * _clamp(record.pep_contacts / 120.0, 0.0, 1.25)
    if record.pep_contacts_p4_p8 is not None:
        score += w["pep_p4_p8_bonus"] * _clamp(record.pep_contacts_p4_p8 / 80.0, 0.0, 1.25)
    if record.pep_hbonds is not None:
        score += w["pep_hbonds_bonus"] * _clamp(record.pep_hbonds / 7.0, 0.0, 1.25)
    if record.hydrophobic_mhc is not None:
        score -= w["hydrophobic_mhc_penalty"] * _clamp(
            (record.hydrophobic_mhc - 25.0) / 25.0, 0.0, 2.0
        )
    if record.contacts_hla_r65 is not None:
        score -= w["hla_r65_penalty"] * _clamp((record.contacts_hla_r65 - 25.0) / 25.0, 0.0, 2.0)
    if record.mhc_alpha1_fraction is not None:
        score -= w["mhc_alpha1_bias_penalty"] * _clamp(
            (record.mhc_alpha1_fraction - 0.62) / 0.20, 0.0, 1.5
        )
    if record.tcr_com_x_A is not None:
        cx = record.tcr_com_x_A
        if 3.0 <= cx <= 8.0:
            score += w["tcr_com_x_bonus"]
        elif 1.5 <= cx < 3.0:
            score += w["tcr_com_x_bonus"] * ((cx - 1.5) / 1.5)
        elif 8.0 < cx <= 11.0:
            score += w["tcr_com_x_bonus"] * (1.0 - (cx - 8.0) / 3.0)
        elif cx < 1.5:
            score -= w["tcr_com_x_bonus"] * _clamp((1.5 - cx) / 4.0, 0.0, 1.5)
    if record.cdr3b_hydrophobic_frac is not None:
        score -= w["cdr3b_hydrophobic_penalty"] * _clamp(
            (record.cdr3b_hydrophobic_frac - 0.42) / 0.15, 0.0, 1.5
        )

    if include_protenix:
        if record.protenix_iptm is not None:
            score += w["protenix_iptm"] * record.protenix_iptm
        if record.protenix_delta_ipae is not None:
            score += w["protenix_delta_ipae"] * (
                _clamp(record.protenix_delta_ipae, -10.0, 10.0) / 5.0
            )
    return score


def compute_final_score(
    record: EvaluatedCandidateRecord,
    *,
    gates: GeometryGates | None = None,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Compute composite ranking score (higher is better) with monotonic gate-tier separation."""
    g = gates or GeometryGates()
    score = _continuous_single_engine_score(record, g, weights)

    # Apply explicit tier offset so clean specific hits always outrank fallbacks.
    tier = _candidate_tier(record, g)
    if tier == 1:
        score -= 100.0
    elif tier == 2:
        score -= 200.0
    return round(score, 6)


def _allocate_basin_quotas(total: int, portfolio_weights: Mapping[str, float]) -> dict[str, int]:
    """Allocate integer slot quotas summing exactly to `total` via largest-remainder rounding."""
    if total <= 0 or not portfolio_weights:
        return {}
    weight_sum = sum(max(0.0, float(v)) for v in portfolio_weights.values())
    if weight_sum <= 0.0:
        return {}
    raw = {k: (max(0.0, float(v)) / weight_sum) * total for k, v in portfolio_weights.items()}
    floored = {k: int(math.floor(val)) for k, val in raw.items()}
    remainder = total - sum(floored.values())
    order = sorted(raw.keys(), key=lambda k: (-(raw[k] - floored[k]), k))
    for k in order[:remainder]:
        floored[k] += 1
    return floored


def _record_basin(rec: EvaluatedCandidateRecord, weighted_basins: set[str]) -> str:
    if rec.design_conformer_id in weighted_basins:
        return rec.design_conformer_id
    if rec.induced_fit_nearest_conformer in weighted_basins:
        return rec.induced_fit_nearest_conformer
    return rec.design_conformer_id or "other"


def _tcr_design_key(rec: EvaluatedCandidateRecord) -> tuple[str, str, str, str, str, str]:
    return (rec.V_alpha, rec.V_beta, rec.CDR3_alpha, rec.CDR3_beta, rec.J_alpha, rec.J_beta)


def _select_portfolio_for_target(
    pool: Sequence[EvaluatedCandidateRecord],
    tspec: TargetDesignSpec,
    gates: GeometryGates,
    *,
    target_cap: int,
    guar_cap: int,
    max_per_scaffold: int,
    max_per_v_pair: int,
) -> list[EvaluatedCandidateRecord]:
    weighted_basins = set(tspec.portfolio_weights)
    chosen: list[EvaluatedCandidateRecord] = []
    chosen_ids: set[str] = set()
    scaffold_counts: Counter[str] = Counter()
    v_pair_counts: Counter[tuple[str, str]] = Counter()
    basin_counts: Counter[str] = Counter()

    def _try_pick(rec: EvaluatedCandidateRecord, *, enforce_caps: bool) -> bool:
        if rec.candidate_id in chosen_ids:
            return False
        if enforce_caps:
            if scaffold_counts[rec.scaffold_id] >= max_per_scaffold:
                return False
            if v_pair_counts[(rec.V_alpha, rec.V_beta)] >= max_per_v_pair:
                return False
        chosen.append(rec)
        chosen_ids.add(rec.candidate_id)
        scaffold_counts[rec.scaffold_id] += 1
        v_pair_counts[(rec.V_alpha, rec.V_beta)] += 1
        basin_counts[_record_basin(rec, weighted_basins)] += 1
        return True

    def _fill_stage(
        tier_pool: Sequence[EvaluatedCandidateRecord],
        stage_target: int,
        enforce_caps: bool,
    ) -> None:
        if len(chosen) >= stage_target or not tier_pool:
            return
        quotas = _allocate_basin_quotas(stage_target, tspec.portfolio_weights)
        # First satisfy positive-basin quotas with best candidates in this tier.
        for basin, quota in quotas.items():
            for rec in tier_pool:
                if len(chosen) >= stage_target or basin_counts[basin] >= quota:
                    break
                if _record_basin(rec, weighted_basins) == basin:
                    _try_pick(rec, enforce_caps=enforce_caps)
        # Then fill remaining stage slots in this tier strictly by score order.
        for rec in tier_pool:
            if len(chosen) >= stage_target:
                break
            _try_pick(rec, enforce_caps=enforce_caps)

    # Strictly prioritize Tier 0 (clean specific hits) over Tier 1 (WT fallback) over Tier 2.
    for tier in (0, 1, 2):
        tier_pool = [r for r in pool if _candidate_tier(r, gates) == tier]
        if not tier_pool:
            continue
        _fill_stage(tier_pool, guar_cap, enforce_caps=True)
        _fill_stage(tier_pool, guar_cap, enforce_caps=False)
        _fill_stage(tier_pool, target_cap, enforce_caps=True)
        _fill_stage(tier_pool, target_cap, enforce_caps=False)
        if len(chosen) >= target_cap:
            break

    return [_replace_record(rec, Rank=rank) for rank, rec in enumerate(chosen, start=1)]


def select_ranked_portfolio(
    records: Sequence[EvaluatedCandidateRecord],
    manifest: DesignManifest,
    *,
    max_per_target: int | None = None,
    guaranteed_per_target: int | None = None,
    max_per_scaffold: int = 8,
    max_per_v_pair: int = 12,
    recompute_scores: bool = True,
    score_weights: Mapping[str, float] | None = None,
    include_fallbacks: bool = True,
) -> list[EvaluatedCandidateRecord]:
    """Select, diversify, basin-balance, deduplicate, and rank up to 200 designs per target."""
    target_cap = (
        max_per_target
        if max_per_target is not None
        else manifest.budget_guardrails.target_submission_count_per_epitope
    )
    guar_cap = (
        guaranteed_per_target
        if guaranteed_per_target is not None
        else manifest.budget_guardrails.guaranteed_tested_per_epitope
    )
    guar_cap = min(guar_cap, target_cap)
    gates = manifest.geometry_gates

    # Group by target and optionally recompute final_score consistently.
    by_target: dict[str, list[EvaluatedCandidateRecord]] = {}
    for rec in records:
        scored = (
            _replace_record(
                rec,
                final_score=compute_final_score(rec, gates=gates, weights=score_weights),
            )
            if recompute_scores
            else rec
        )
        by_target.setdefault(scored.target_id, []).append(scored)

    all_selected: list[EvaluatedCandidateRecord] = []

    for tid in sorted(by_target):
        tspec = manifest.targets[tid]
        # 1. Deduplicate exact (V_alpha, V_beta, CDR3_alpha, CDR3_beta, J_alpha, J_beta) tuples.
        best_by_key: dict[tuple[str, ...], EvaluatedCandidateRecord] = {}
        for rec in by_target[tid]:
            if not include_fallbacks and _candidate_tier(rec, gates) > 0:
                continue
            key = _tcr_design_key(rec)
            prev = best_by_key.get(key)
            if prev is None or (rec.final_score, -len(rec.candidate_id), rec.candidate_id) > (
                prev.final_score,
                -len(prev.candidate_id),
                prev.candidate_id,
            ):
                best_by_key[key] = rec

        pool = sorted(
            best_by_key.values(),
            key=lambda r: (_candidate_tier(r, gates), -r.final_score, r.candidate_id),
        )
        all_selected.extend(
            _select_portfolio_for_target(
                pool,
                tspec,
                gates,
                target_cap=target_cap,
                guar_cap=guar_cap,
                max_per_scaffold=max_per_scaffold,
                max_per_v_pair=max_per_v_pair,
            )
        )

    return all_selected


def summarize_template_matrix(
    all_conf_rows: Sequence[AllConformerScoreRecord],
) -> dict[str, dict[str, float | None]]:
    """Summarize template-conditioned cross-matrix scores per candidate.

    Filters rows where `eval_stage == "cofold_template"` (or contains `"template"`).
    Positive `template_delta_ipae` (`min_wt_ipae - min_mut_ipae`) indicates the mutant
    achieves lower interface PAE than every WT conformer; positive `template_delta_iptm`
    (`max_mut_iptm - max_wt_iptm`) indicates higher mutant confidence than every WT conformer.
    """
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in all_conf_rows:
        stage = row.eval_stage.strip().lower()
        if stage != "cofold_template" and "template" not in stage:
            continue
        bucket = grouped.setdefault(
            row.candidate_id,
            {"mut_ipae": [], "wt_ipae": [], "mut_iptm": [], "wt_iptm": []},
        )
        prefix = "wt" if row.is_wt else "mut"
        if row.cofold_cdr3_pep_ipae is not None:
            bucket[f"{prefix}_ipae"].append(float(row.cofold_cdr3_pep_ipae))
        if row.cofold_iptm is not None:
            bucket[f"{prefix}_iptm"].append(float(row.cofold_iptm))

    summary: dict[str, dict[str, float | None]] = {}
    for cid, vals in grouped.items():
        mut_ipaes = vals["mut_ipae"]
        wt_ipaes = vals["wt_ipae"]
        mut_iptms = vals["mut_iptm"]
        wt_iptms = vals["wt_iptm"]

        min_mut_ipae = round(min(mut_ipaes), 4) if mut_ipaes else None
        min_wt_ipae = round(min(wt_ipaes), 4) if wt_ipaes else None
        delta_ipae = (
            round(min(wt_ipaes) - min(mut_ipaes), 4) if (mut_ipaes and wt_ipaes) else None
        )
        max_mut_iptm = round(max(mut_iptms), 4) if mut_iptms else None
        max_wt_iptm = round(max(wt_iptms), 4) if wt_iptms else None
        delta_iptm = (
            round(max(mut_iptms) - max(wt_iptms), 4) if (mut_iptms and wt_iptms) else None
        )
        summary[cid] = {
            "tmpl_min_mut_ipae": min_mut_ipae,
            "tmpl_min_wt_ipae": min_wt_ipae,
            "template_delta_ipae": delta_ipae,
            "tmpl_max_mut_iptm": max_mut_iptm,
            "tmpl_max_wt_iptm": max_wt_iptm,
            "template_delta_iptm": delta_iptm,
        }
    return summary


def merge_multi_engine_records(
    xray_records: Sequence[EvaluatedCandidateRecord],
    md_records: Sequence[EvaluatedCandidateRecord] = (),
    *,
    decoy_records: Sequence[EvaluatedCandidateRecord] | None = None,
    decoy_metrics_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    template_rows: Sequence[AllConformerScoreRecord] | None = None,
    protenix_records: Sequence[EvaluatedCandidateRecord] | None = None,
    gates: GeometryGates | None = None,
    config: MultiEngineScoringConfig | None = None,
) -> tuple[list[EvaluatedCandidateRecord], dict[str, dict[str, Any]]]:
    """Merge X-ray, MD, decoy, template-matrix, and Protenix-MSA candidate records.

    Stores Boltz-only multi-engine consensus score (`continuous_boltz_score - 100 * tier`) in
    `rec.final_score` and stores `protenix_bonus` separately in `meta_by_id[candidate_id]` so
    `select_multi_engine_portfolio` can apply Protenix re-ranking strictly within
    `config.protenix_rerank_scope` without introducing missing-data bias on unscored ranks.
    """
    g = gates or GeometryGates()
    cfg = config or MultiEngineScoringConfig()

    xray_by_id = {r.candidate_id: r for r in xray_records}
    md_by_id = {r.candidate_id: r for r in md_records}
    decoy_rec_by_id = {r.candidate_id: r for r in (decoy_records or ())}
    decoy_json_by_id = dict(decoy_metrics_by_id or {})
    tmpl_by_id = summarize_template_matrix(template_rows) if template_rows else {}
    prot_by_id = {r.candidate_id: r for r in (protenix_records or ())}

    has_md_cohort = len(md_by_id) > 0

    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for r in xray_records:
        if r.candidate_id not in seen_ids:
            ordered_ids.append(r.candidate_id)
            seen_ids.add(r.candidate_id)
    for r in md_records:
        if r.candidate_id not in seen_ids:
            ordered_ids.append(r.candidate_id)
            seen_ids.add(r.candidate_id)

    merged: list[EvaluatedCandidateRecord] = []
    meta_by_id: dict[str, dict[str, Any]] = {}

    for cid in ordered_ids:
        xr = xray_by_id.get(cid)
        md = md_by_id.get(cid)
        base = xr if xr is not None else md
        assert base is not None

        xray_score = (
            _continuous_single_engine_score(
                xr, g, include_decoy=False, include_protenix=False
            )
            if xr is not None
            else None
        )
        md_score = (
            _continuous_single_engine_score(
                md, g, include_decoy=False, include_protenix=False
            )
            if md is not None
            else None
        )
        xray_tier = _candidate_tier(xr, g) if xr is not None else None
        md_tier = _candidate_tier(md, g) if md is not None else None

        if xray_score is not None and md_score is not None:
            w_sum = cfg.xray_weight + cfg.md_weight
            if w_sum > 0.0:
                boltz_cont = (
                    cfg.xray_weight * xray_score + cfg.md_weight * md_score
                ) / w_sum
            else:
                boltz_cont = 0.5 * (xray_score + md_score)
        elif xray_score is not None:
            boltz_cont = xray_score
        elif md_score is not None:
            boltz_cont = md_score
        else:
            boltz_cont = 0.0

        # Interface decoy metrics (from decoy_records, decoy_metrics_by_id, or base fields).
        dec_rec = decoy_rec_by_id.get(cid)
        dec_json = decoy_json_by_id.get(cid)

        decoy_max_iptm = base.decoy_max_iptm
        decoy_min_ipae = base.decoy_min_cdr3_pep_ipae
        delta_decoy_ipae = base.delta_decoy_ipae
        decoy_max_pair_iptm = base.decoy_max_pep_tcr_iptm
        delta_decoy_pair_iptm = base.delta_decoy_pair_iptm

        if dec_rec is not None:
            if dec_rec.decoy_max_iptm is not None:
                decoy_max_iptm = dec_rec.decoy_max_iptm
            if dec_rec.decoy_min_cdr3_pep_ipae is not None:
                decoy_min_ipae = dec_rec.decoy_min_cdr3_pep_ipae
            if dec_rec.delta_decoy_ipae is not None:
                delta_decoy_ipae = dec_rec.delta_decoy_ipae
            if dec_rec.decoy_max_pep_tcr_iptm is not None:
                decoy_max_pair_iptm = dec_rec.decoy_max_pep_tcr_iptm
            if dec_rec.delta_decoy_pair_iptm is not None:
                delta_decoy_pair_iptm = dec_rec.delta_decoy_pair_iptm

        if dec_json is not None:
            if dec_json.get("decoy_min_ipae") is not None:
                decoy_min_ipae = _opt_float(dec_json.get("decoy_min_ipae"))
            elif dec_json.get("decoy_min_cdr3_pep_ipae") is not None:
                decoy_min_ipae = _opt_float(dec_json.get("decoy_min_cdr3_pep_ipae"))
            if dec_json.get("delta_decoy_ipae") is not None:
                delta_decoy_ipae = _opt_float(dec_json.get("delta_decoy_ipae"))
            if dec_json.get("decoy_max_pair_iptm") is not None:
                decoy_max_pair_iptm = _opt_float(dec_json.get("decoy_max_pair_iptm"))
            elif dec_json.get("decoy_max_pep_tcr_iptm") is not None:
                decoy_max_pair_iptm = _opt_float(dec_json.get("decoy_max_pep_tcr_iptm"))
            if dec_json.get("delta_decoy_pair_iptm") is not None:
                delta_decoy_pair_iptm = _opt_float(dec_json.get("delta_decoy_pair_iptm"))
            if dec_json.get("decoy_max_iptm") is not None:
                decoy_max_iptm = _opt_float(dec_json.get("decoy_max_iptm"))
            else:
                dec_iptms = [
                    v
                    for key in ("decoy_3rew_iptm", "decoy_7zuc_iptm")
                    if (v := _opt_float(dec_json.get(key))) is not None
                ]
                if dec_iptms:
                    decoy_max_iptm = max(dec_iptms)

        decoy_evaluated = bool(
            dec_rec is not None
            or dec_json is not None
            or decoy_min_ipae is not None
            or delta_decoy_ipae is not None
            or decoy_max_iptm is not None
        )
        decoy_score = 0.0
        if delta_decoy_ipae is not None:
            decoy_score += cfg.decoy_ipae_weight * (_clamp(delta_decoy_ipae, -4.0, 4.0) / 2.0)
        if delta_decoy_pair_iptm is not None:
            decoy_score += cfg.decoy_pair_iptm_weight * _clamp(
                delta_decoy_pair_iptm, -0.15, 0.15
            )

        # Template-matrix specificity term.
        tmpl_info = tmpl_by_id.get(cid)
        template_delta_ipae = (
            tmpl_info["template_delta_ipae"]
            if tmpl_info is not None and tmpl_info.get("template_delta_ipae") is not None
            else base.template_delta_ipae
        )
        template_score = (
            cfg.template_ipae_weight * (_clamp(template_delta_ipae, -4.0, 4.0) / 2.0)
            if template_delta_ipae is not None
            else 0.0
        )

        # Multi-engine Boltz-2 portfolio tier.
        if not has_md_cohort:
            dual_t0 = xray_tier == 0
            if xray_tier == 0:
                portfolio_tier = 0
            elif xray_tier == 1:
                portfolio_tier = 3
            else:
                portfolio_tier = 4
        elif xray_tier is not None and md_tier is not None:
            dual_t0 = xray_tier == 0 and md_tier == 0
            if dual_t0:
                portfolio_tier = 0
            elif xray_tier <= 1 and md_tier <= 1 and (xray_tier == 0 or md_tier == 0):
                portfolio_tier = 1 if decoy_evaluated else 2
            elif xray_tier == 1 and md_tier == 1:
                portfolio_tier = 3
            else:
                portfolio_tier = 4
        else:
            dual_t0 = False
            portfolio_tier = 4

        boltz_cont_total = boltz_cont + decoy_score + template_score
        boltz_score = round(boltz_cont_total - 100.0 * portfolio_tier, 6)

        # Protenix-MSA orthogonal confirmation (stored as bonus for within-scope re-ranking).
        px = prot_by_id.get(cid)
        prot_iptm: float | None = base.protenix_iptm
        prot_wt_iptm: float | None = base.protenix_wt_iptm
        prot_d_ipae: float | None = base.protenix_delta_ipae
        prot_d_iptm: float | None = base.protenix_delta_iptm
        prot_geom_pass: bool | None = base.protenix_geom_pass
        prot_tier0: bool | None = base.protenix_tier0
        triple_t0: bool | None = base.triple_engine_t0
        protenix_bonus = 0.0

        if px is not None:
            prot_iptm = px.protenix_iptm if px.protenix_iptm is not None else px.target_iptm
            prot_wt_iptm = px.protenix_wt_iptm if px.protenix_wt_iptm is not None else px.wt_iptm
            prot_d_ipae = (
                px.protenix_delta_ipae
                if px.protenix_delta_ipae is not None
                else px.delta_ipae_wt_minus_target
            )
            if px.protenix_delta_iptm is not None:
                prot_d_iptm = px.protenix_delta_iptm
            elif px.delta_iptm_target_minus_wt is not None:
                prot_d_iptm = px.delta_iptm_target_minus_wt
            elif prot_iptm is not None and prot_wt_iptm is not None:
                prot_d_iptm = round(prot_iptm - prot_wt_iptm, 4)

            if px.protenix_geom_pass is not None:
                prot_geom_pass = px.protenix_geom_pass
            elif any(
                getattr(px, k) is not None
                for k in (
                    "crossing_angle_deg",
                    "incident_angle_deg",
                    "pep_contact_fraction",
                    "tcr_com_x_A",
                    "tcr_com_z_A",
                )
            ):
                prot_geom_pass, _ = passes_cofold_gates(px, g, require_wt_specificity=False)

            if px.protenix_tier0 is not None:
                prot_tier0 = px.protenix_tier0
            elif (
                prot_geom_pass is not None
                and prot_d_ipae is not None
                and prot_d_iptm is not None
            ):
                prot_tier0 = bool(
                    prot_geom_pass and prot_d_ipae > 0.0 and prot_d_iptm > 0.0
                )

            if prot_tier0 is not None:
                triple_t0 = bool(dual_t0 and prot_tier0)

            term_iptm = (
                cfg.protenix_iptm_weight * (prot_iptm - 0.80)
                if prot_iptm is not None
                else 0.0
            )
            term_dipae = (
                cfg.protenix_delta_ipae_weight * _clamp(prot_d_ipae, -4.0, 6.0)
                if prot_d_ipae is not None
                else 0.0
            )
            term_diptm = (
                cfg.protenix_delta_iptm_weight * _clamp(prot_d_iptm, -0.08, 0.10)
                if prot_d_iptm is not None
                else 0.0
            )
            if triple_t0:
                tier_bonus = cfg.triple_t0_bonus
            elif prot_tier0:
                tier_bonus = cfg.protenix_t0_bonus
            elif prot_geom_pass is False:
                tier_bonus = cfg.protenix_geom_fail_penalty
            else:
                tier_bonus = 0.0
            protenix_bonus = round(term_iptm + term_dipae + term_diptm + tier_bonus, 6)

        rec = _replace_record(
            base,
            decoy_max_iptm=decoy_max_iptm,
            decoy_min_cdr3_pep_ipae=decoy_min_ipae,
            delta_decoy_ipae=delta_decoy_ipae,
            decoy_max_pep_tcr_iptm=decoy_max_pair_iptm,
            delta_decoy_pair_iptm=delta_decoy_pair_iptm,
            template_delta_ipae=template_delta_ipae,
            protenix_iptm=prot_iptm,
            protenix_wt_iptm=prot_wt_iptm,
            protenix_delta_ipae=prot_d_ipae,
            protenix_delta_iptm=prot_d_iptm,
            protenix_geom_pass=prot_geom_pass,
            protenix_tier0=prot_tier0,
            triple_engine_t0=triple_t0,
            final_score=boltz_score,
            Rank=None,
        )
        merged.append(rec)
        meta_by_id[cid] = {
            "portfolio_tier": portfolio_tier,
            "portfolio_tier_label": MULTI_ENGINE_TIER_LABELS[portfolio_tier],
            "xray_tier": xray_tier,
            "md_tier": md_tier,
            "xray_score": round(xray_score, 6) if xray_score is not None else None,
            "md_score": round(md_score, 6) if md_score is not None else None,
            "decoy_evaluated": decoy_evaluated,
            "decoy_score": round(decoy_score, 6),
            "template_score": round(template_score, 6),
            "template_delta_iptm": (
                tmpl_info.get("template_delta_iptm") if tmpl_info is not None else None
            ),
            "dual_t0": dual_t0,
            "boltz_score": boltz_score,
            "protenix_evaluated": px is not None,
            "protenix_geom_pass": prot_geom_pass,
            "protenix_tier0": prot_tier0,
            "triple_engine_t0": triple_t0,
            "protenix_bonus": protenix_bonus,
        }

    return merged, meta_by_id


def _select_multi_engine_portfolio_for_target(
    records: Sequence[EvaluatedCandidateRecord],
    tspec: TargetDesignSpec,
    gates: GeometryGates,
    cfg: MultiEngineScoringConfig,
    *,
    meta_by_id: Mapping[str, Mapping[str, Any]] | None,
    target_cap: int,
    guar_cap: int,
    max_per_scaffold: int,
    max_per_v_pair: int,
) -> list[EvaluatedCandidateRecord]:
    def _portfolio_tier(rec: EvaluatedCandidateRecord) -> int:
        if meta_by_id and rec.candidate_id in meta_by_id:
            raw_t = meta_by_id[rec.candidate_id].get("portfolio_tier")
            if raw_t is not None:
                return int(raw_t)
        single_t = _candidate_tier(rec, gates)
        return 0 if single_t == 0 else (3 if single_t == 1 else 4)

    def _boltz_score(rec: EvaluatedCandidateRecord) -> float:
        if meta_by_id and rec.candidate_id in meta_by_id:
            raw_s = meta_by_id[rec.candidate_id].get("boltz_score")
            if raw_s is not None:
                return float(raw_s)
        return float(rec.final_score)

    weighted_basins = set(tspec.portfolio_weights)

    # Deduplicate exact (V_alpha, V_beta, CDR3_alpha, CDR3_beta, J_alpha, J_beta) tuples.
    best_by_key: dict[tuple[str, ...], EvaluatedCandidateRecord] = {}
    for rec in records:
        key = _tcr_design_key(rec)
        prev = best_by_key.get(key)
        cur_rank_key = (
            -_portfolio_tier(rec),
            _boltz_score(rec),
            -len(rec.candidate_id),
            rec.candidate_id,
        )
        if prev is None or cur_rank_key > (
            -_portfolio_tier(prev),
            _boltz_score(prev),
            -len(prev.candidate_id),
            prev.candidate_id,
        ):
            best_by_key[key] = rec

    pool = sorted(
        best_by_key.values(),
        key=lambda r: (_portfolio_tier(r), -_boltz_score(r), r.candidate_id),
    )
    by_tier: dict[int, list[EvaluatedCandidateRecord]] = {t: [] for t in range(5)}
    for r in pool:
        by_tier.setdefault(_portfolio_tier(r), []).append(r)

    chosen: list[EvaluatedCandidateRecord] = []
    chosen_ids: set[str] = set()
    scaffold_counts: Counter[str] = Counter()
    v_pair_counts: Counter[tuple[str, str]] = Counter()
    basin_counts: Counter[str] = Counter()

    def _try_pick(rec: EvaluatedCandidateRecord, *, enforce_caps: bool) -> bool:
        if rec.candidate_id in chosen_ids:
            return False
        if enforce_caps:
            if scaffold_counts[rec.scaffold_id] >= max_per_scaffold:
                return False
            if v_pair_counts[(rec.V_alpha, rec.V_beta)] >= max_per_v_pair:
                return False
        chosen.append(rec)
        chosen_ids.add(rec.candidate_id)
        scaffold_counts[rec.scaffold_id] += 1
        v_pair_counts[(rec.V_alpha, rec.V_beta)] += 1
        basin_counts[_record_basin(rec, weighted_basins)] += 1
        return True

    def _fill_stage(stage_target: int) -> None:
        if len(chosen) >= stage_target:
            return
        stage_quotas = _allocate_basin_quotas(stage_target, tspec.portfolio_weights)

        # Primary pass: honor target basin quotas strictly across tiers 0..4.
        if stage_quotas:
            for enforce_caps in (True, False):
                if len(chosen) >= stage_target:
                    break
                for tier in sorted(by_tier):
                    tier_pool = by_tier[tier]
                    if not tier_pool:
                        continue
                    for basin, quota in stage_quotas.items():
                        for rec in tier_pool:
                            if len(chosen) >= stage_target or basin_counts[basin] >= quota:
                                break
                            if _record_basin(rec, weighted_basins) == basin:
                                _try_pick(rec, enforce_caps=enforce_caps)

        # Backfill pass: if any basin ran dry (or no weights given), fill in strict tier order.
        for enforce_caps in (True, False):
            if len(chosen) >= stage_target:
                break
            for tier in sorted(by_tier):
                for rec in by_tier[tier]:
                    if len(chosen) >= stage_target:
                        break
                    _try_pick(rec, enforce_caps=enforce_caps)

    # Independently balance Ranks 1..guar_cap and then Ranks guar_cap+1..target_cap.
    _fill_stage(guar_cap)
    if target_cap > guar_cap:
        _fill_stage(target_cap)

    # Apply within-scope Protenix-MSA re-ranking strictly inside the first `scope` picks.
    if cfg.protenix_rerank_scope == "top50":
        scope = min(50, len(chosen))
    elif cfg.protenix_rerank_scope == "top100":
        scope = min(100, len(chosen))
    elif cfg.protenix_rerank_scope == "all":
        scope = len(chosen)
    else:
        scope = 0

    if scope > 0:
        head = chosen[:scope]
        tail = chosen[scope:]

        def _rerank_key(rec: EvaluatedCandidateRecord) -> tuple[int, float, str]:
            meta = meta_by_id.get(rec.candidate_id, {}) if meta_by_id else {}
            b_sc = _boltz_score(rec)
            px_bonus = float(meta.get("protenix_bonus", 0.0))
            geom_pass = rec.protenix_geom_pass
            if geom_pass is None and "protenix_geom_pass" in meta:
                geom_pass = meta["protenix_geom_pass"]
            fail_flag = (
                1 if (cfg.demote_cross_engine_geom_fail and geom_pass is False) else 0
            )
            return (fail_flag, -(b_sc + px_bonus), rec.candidate_id)

        reranked_head: list[EvaluatedCandidateRecord] = []
        for rec in sorted(head, key=_rerank_key):
            meta = meta_by_id.get(rec.candidate_id, {}) if meta_by_id else {}
            b_sc = _boltz_score(rec)
            px_bonus = float(meta.get("protenix_bonus", 0.0))
            reranked_head.append(
                _replace_record(rec, final_score=round(b_sc + px_bonus, 6))
            )
        chosen = reranked_head + tail

    return [_replace_record(rec, Rank=rank) for rank, rec in enumerate(chosen, start=1)]


def select_multi_engine_portfolio(
    records: Sequence[EvaluatedCandidateRecord],
    manifest: DesignManifest,
    *,
    meta_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    config: MultiEngineScoringConfig | None = None,
    max_per_target: int | None = None,
    guaranteed_per_target: int | None = None,
    max_per_scaffold: int = 8,
    max_per_v_pair: int = 12,
) -> list[EvaluatedCandidateRecord]:
    """Select diversified, basin-balanced multi-engine portfolio with scoped Protenix re-ranking.

    Guarantees exact independent basin balancing in BOTH Ranks `1..guaranteed_per_target` and
    Ranks `1..max_per_target` (for 1, 2, or N basins), respects `max_per_scaffold` /
    `max_per_v_pair` diversity caps with dry-basin fallback, and applies Protenix-MSA re-ranking
    strictly within the first `scope` selected designs per target so ranks beyond `scope` suffer
    zero missing-data bias and basin/diversity invariants remain 100% preserved.
    """
    cfg = config or MultiEngineScoringConfig()
    scope_keys = ("top50", "top100", "all", "none")
    if cfg.protenix_rerank_scope not in scope_keys:
        raise ValueError(
            f"Unsupported protenix_rerank_scope {cfg.protenix_rerank_scope!r}; "
            f"expected one of {scope_keys}."
        )

    target_cap = (
        max_per_target
        if max_per_target is not None
        else manifest.budget_guardrails.target_submission_count_per_epitope
    )
    guar_cap = (
        guaranteed_per_target
        if guaranteed_per_target is not None
        else manifest.budget_guardrails.guaranteed_tested_per_epitope
    )
    guar_cap = min(guar_cap, target_cap)
    gates = manifest.geometry_gates

    by_target: dict[str, list[EvaluatedCandidateRecord]] = {}
    for rec in records:
        by_target.setdefault(rec.target_id, []).append(rec)

    all_selected: list[EvaluatedCandidateRecord] = []
    for tid in sorted(by_target):
        all_selected.extend(
            _select_multi_engine_portfolio_for_target(
                by_target[tid],
                manifest.targets[tid],
                gates,
                cfg,
                meta_by_id=meta_by_id,
                target_cap=target_cap,
                guar_cap=guar_cap,
                max_per_scaffold=max_per_scaffold,
                max_per_v_pair=max_per_v_pair,
            )
        )

    return all_selected


def export_validated_designs(
    ranked_records: Sequence[EvaluatedCandidateRecord],
    manifest: DesignManifest,
    output_csv_path: str | Path,
    *,
    evaluated_csv_path: str | Path | None = None,
    all_conformer_scores: Iterable[AllConformerScoreRecord] | None = None,
    all_conformer_csv_path: str | Path | None = None,
    ref: TCRReference | None = None,
    check_developability: bool = True,
) -> tuple[Path, ValidationReport]:
    """Write evaluated CSV (optional), build assembled design CSV for `team_slug`, and validate."""
    effective_ref = reference_for_manifest(manifest, ref)

    if evaluated_csv_path is not None:
        write_records_csv(ranked_records, evaluated_csv_path, EVALUATED_CANDIDATE_COLUMNS)

    if all_conformer_scores is not None and all_conformer_csv_path is not None:
        write_records_csv(
            all_conformer_scores, all_conformer_csv_path, ALL_CONFORMER_SCORE_COLUMNS
        )

    design_rows = build_design_rows(
        to_design_candidates(ranked_records),
        prefix=manifest.team_slug,
        ref=effective_ref,
        auto_rank=False,
    )
    out_path = write_design_csv(design_rows, output_csv_path)
    report = validate_design_csv(
        out_path,
        ref=effective_ref,
        expected_prefix=manifest.team_slug,
        require_single_prefix=True,
        check_developability=check_developability,
    )
    return out_path, report


_BOLTZ_MODEL_IDX_RE = re.compile(r"(?:^|_)model_(\d+)\.(?:cif|json|npz)$")
_PROTENIX_SAMPLE_IDX_RE = re.compile(r"(?:^|_)sample_(\d+)\.(?:cif|json|npz)$")
_MULTI_SAMPLE_AGG_KEYS: tuple[str, ...] = (
    "iptm",
    "cdr3_pep_ipae",
    "cdr3a_pep_ipae",
    "cdr3b_pep_ipae",
    "tcr_pmhc_ipae",
    "pep_tcr_pair_iptm",
)


def _index_files(paths: Iterable[Path], pattern: re.Pattern[str]) -> dict[int, Path]:
    indexed: dict[int, Path] = {}
    for p in sorted(paths):
        m = pattern.search(p.name)
        if m is not None:
            idx = int(m.group(1))
            indexed.setdefault(idx, p)
    return indexed


def _discover_job_samples(
    job: CofoldJobSpec,
    job_out: Path,
) -> list[tuple[int, Path, Path | None, Path | None]]:
    """Discover diffusion samples as sorted `(sample_idx, cif_path, conf_path, pae_path)` tuples."""
    if not job_out.is_dir():
        return []

    if job.engine in ENGINE_BOLTZ_CONFIGS:
        cif_by_idx = _index_files(job_out.glob("*_model_*.cif"), _BOLTZ_MODEL_IDX_RE)
        conf_by_idx = _index_files(job_out.glob("confidence_*_model_*.json"), _BOLTZ_MODEL_IDX_RE)
        pae_by_idx = _index_files(job_out.glob("pae_*_model_*.npz"), _BOLTZ_MODEL_IDX_RE)
        for idx, p in _index_files(job_out.glob("*pae*_model_*.json"), _BOLTZ_MODEL_IDX_RE).items():
            pae_by_idx.setdefault(idx, p)
        if cif_by_idx:
            first_idx = min(cif_by_idx)
            if not conf_by_idx:
                legacy_conf = sorted(job_out.glob("confidence_*.json"))
                if legacy_conf:
                    conf_by_idx[first_idx] = legacy_conf[0]
            if not pae_by_idx:
                legacy_pae = sorted(job_out.glob("pae_*.npz")) or sorted(
                    job_out.glob("*pae*.json")
                )
                if legacy_pae:
                    pae_by_idx[first_idx] = legacy_pae[0]
            return [
                (idx, cif_by_idx[idx], conf_by_idx.get(idx), pae_by_idx.get(idx))
                for idx in sorted(cif_by_idx)
            ]
        return []

    # Protenix sample discovery (`*sample_<idx>.*` with legacy `pae_<job_id>.npz` fallback for 0).
    cif_by_idx = _index_files(job_out.glob("*sample_*.cif"), _PROTENIX_SAMPLE_IDX_RE)
    if not cif_by_idx:
        return []
    conf_by_idx = _index_files(
        job_out.glob("*summary_confidence_sample_*.json"), _PROTENIX_SAMPLE_IDX_RE
    )
    pae_by_idx = _index_files(job_out.glob("pae_*_sample_*.npz"), _PROTENIX_SAMPLE_IDX_RE)
    for idx, p in _index_files(
        job_out.glob("*pae*_sample_*.json"), _PROTENIX_SAMPLE_IDX_RE
    ).items():
        pae_by_idx.setdefault(idx, p)
    for idx, p in _index_files(
        job_out.glob("*full_data_sample_*.json"), _PROTENIX_SAMPLE_IDX_RE
    ).items():
        pae_by_idx.setdefault(idx, p)

    if 0 in cif_by_idx and 0 not in pae_by_idx:
        single_pae = job_out / f"pae_{job.job_id}.npz"
        if single_pae.is_file():
            pae_by_idx[0] = single_pae
        else:
            unindexed_pae = [
                p
                for p in sorted(job_out.glob("pae_*.npz"))
                if _PROTENIX_SAMPLE_IDX_RE.search(p.name) is None
            ]
            if unindexed_pae:
                pae_by_idx[0] = unindexed_pae[0]
    if not conf_by_idx and len(cif_by_idx) == 1:
        legacy_conf = sorted(job_out.glob("*summary_confidence_*.json"))
        if legacy_conf:
            conf_by_idx[min(cif_by_idx)] = legacy_conf[0]

    return [
        (idx, cif_by_idx[idx], conf_by_idx.get(idx), pae_by_idx.get(idx))
        for idx in sorted(cif_by_idx)
    ]


def score_completed_jobs(
    jobs: Sequence[CofoldJobSpec],
    candidates: Sequence[DesignedCandidateRecord],
    results_dir: str | Path,
    manifest: DesignManifest,
    *,
    targets_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    contact_cutoff: float = 4.5,
    sample_agg: Literal["model_0", "median", "mean"] = "median",
) -> tuple[list[EvaluatedCandidateRecord], list[AllConformerScoreRecord]]:
    """Aggregate finished co-fold prediction directories into evaluated & all-conformer records."""
    if sample_agg not in ("model_0", "median", "mean"):
        raise ValueError(
            f"Unsupported sample_agg {sample_agg!r}; expected one of ('model_0', 'median', 'mean')."
        )

    res_root = Path(results_dir)
    t_root = Path(targets_dir) if targets_dir else Path(manifest.local_cache_dir) / "targets"
    cand_by_id = {c.candidate_id: c for c in candidates}

    job_metrics: dict[str, dict[str, Any]] = {}
    all_conf_rows: list[AllConformerScoreRecord] = []

    for job in jobs:
        if job.candidate_id not in cand_by_id:
            continue
        job_out = res_root / job.engine / job.job_id
        samples = _discover_job_samples(job, job_out)
        if not samples:
            continue

        n_samples = len(samples)
        eval_samples = samples[:1] if (n_samples == 1 or sample_agg == "model_0") else samples

        per_sample: list[tuple[int, Path, dict[str, Any]]] = []
        for idx, s_cif, s_conf, s_pae in eval_samples:
            conf_data: dict[str, Any] = {}
            if s_conf is not None:
                conf_data = json.loads(s_conf.read_text(encoding="utf-8"))
            s_metrics: dict[str, Any] = {
                "iptm": _opt_float(conf_data.get("iptm")),
                "pep_tcr_pair_iptm": extract_pep_tcr_pair_iptm(
                    conf_data, include_b2m=job.include_b2m
                ),
                "ranking_score": _opt_float(
                    conf_data.get("confidence_score", conf_data.get("ranking_score"))
                ),
            }
            if s_pae is not None:
                s_metrics.update(
                    extract_cdr3_pep_ipae(
                        s_pae,
                        job.chain_lengths,
                        job.cdr3_alpha_range,
                        job.cdr3_beta_range,
                    )
                )
            per_sample.append((idx, s_cif, s_metrics))

        metrics: dict[str, Any] = dict(per_sample[0][2])
        metrics["n_diffusion_samples"] = n_samples

        if len(per_sample) > 1 and sample_agg in ("median", "mean"):
            agg_fn = statistics.median if sample_agg == "median" else statistics.fmean
            for key in _MULTI_SAMPLE_AGG_KEYS:
                vals = [float(sm[key]) for _, _, sm in per_sample if sm.get(key) is not None]
                if vals:
                    metrics[key] = round(float(agg_fn(vals)), 6)

        # Docking geometry & peptide contact fraction on target complexes.
        if job.condition == "target":
            tspec = manifest.targets[job.target_id]
            if len(per_sample) == 1:
                rep_cif = per_sample[0][1]
                geom = compute_cofold_geometry_and_contacts(
                    rep_cif,
                    cdr3_alpha_range=job.cdr3_alpha_range,
                    cdr3_beta_range=job.cdr3_beta_range,
                    contact_cutoff=contact_cutoff,
                )
                metrics.update(geom.to_dict())

                nearest_id, nearest_rmsd, conf_rows = assign_induced_fit_conformer(
                    rep_cif,
                    tspec,
                    t_root,
                    candidate_id=job.candidate_id,
                    eval_stage="cofold_induced_fit",
                    include_wt=True,
                    cofold_iptm=metrics.get("iptm"),
                    cofold_cdr3_pep_ipae=metrics.get("cdr3_pep_ipae"),
                    engine=job.engine,
                    cache_dir=manifest.local_cache_dir,
                    manifest_dir=manifest_dir,
                )
                metrics["induced_fit_nearest_conformer"] = nearest_id
                metrics["induced_fit_pep_rmsd"] = nearest_rmsd
                all_conf_rows.extend(conf_rows)
            else:
                cand = cand_by_id[job.candidate_id]
                rep_cif = per_sample[0][1]
                rep_geom: CofoldGeometryMetrics | None = None
                fallback_geom: CofoldGeometryMetrics | None = None
                passing_geoms: list[tuple[float, int, Path, CofoldGeometryMetrics]] = []
                for idx, s_cif, s_metrics in per_sample:
                    try:
                        geom = compute_cofold_geometry_and_contacts(
                            s_cif,
                            cdr3_alpha_range=job.cdr3_alpha_range,
                            cdr3_beta_range=job.cdr3_beta_range,
                            contact_cutoff=contact_cutoff,
                        )
                    except ImportError:
                        rep_geom = None
                        fallback_geom = None
                        passing_geoms.clear()
                        break
                    if fallback_geom is None:
                        fallback_geom = geom
                    tmp_rec = EvaluatedCandidateRecord(
                        candidate_id=cand.candidate_id,
                        target_id=cand.target_id,
                        Epitope=cand.Epitope,
                        V_alpha=cand.V_alpha,
                        V_beta=cand.V_beta,
                        CDR3_alpha=cand.CDR3_alpha,
                        CDR3_beta=cand.CDR3_beta,
                        J_alpha=cand.J_alpha,
                        J_beta=cand.J_beta,
                        design_conformer_id=cand.design_conformer_id,
                        scaffold_id=cand.scaffold_id,
                        crossing_angle_deg=geom.crossing_angle_deg,
                        incident_angle_deg=geom.incident_angle_deg,
                        canonical_polarity=geom.canonical_polarity,
                        pep_contact_fraction=geom.pep_contact_fraction,
                        tcr_com_x_A=geom.tcr_com_x_A,
                        tcr_com_z_A=geom.tcr_com_z_A,
                    )
                    geom_ok, _ = passes_cofold_gates(
                        tmp_rec, manifest.geometry_gates, require_wt_specificity=False
                    )
                    if geom_ok:
                        s_iptm = s_metrics.get("iptm")
                        score_key = -(float(s_iptm) if s_iptm is not None else -1.0)
                        passing_geoms.append((score_key, idx, s_cif, geom))

                if passing_geoms:
                    passing_geoms.sort(key=lambda item: (item[0], item[1]))
                    _, _, rep_cif, rep_geom = passing_geoms[0]
                else:
                    rep_geom = fallback_geom

                if rep_geom is not None:
                    metrics.update(rep_geom.to_dict())
                    nearest_id, nearest_rmsd, conf_rows = assign_induced_fit_conformer(
                        rep_cif,
                        tspec,
                        t_root,
                        candidate_id=job.candidate_id,
                        eval_stage="cofold_induced_fit",
                        include_wt=True,
                        cofold_iptm=metrics.get("iptm"),
                        cofold_cdr3_pep_ipae=metrics.get("cdr3_pep_ipae"),
                        engine=job.engine,
                        cache_dir=manifest.local_cache_dir,
                        manifest_dir=manifest_dir,
                    )
                    metrics["induced_fit_nearest_conformer"] = nearest_id
                    metrics["induced_fit_pep_rmsd"] = nearest_rmsd
                    all_conf_rows.extend(conf_rows)

        elif job.condition.startswith("template:") and job.conformer_id is not None:
            all_conf_rows.append(
                AllConformerScoreRecord(
                    candidate_id=job.candidate_id,
                    target_id=job.target_id,
                    eval_conformer_id=job.conformer_id,
                    is_wt=job.is_wt,
                    eval_stage="cofold_template",
                    cofold_iptm=metrics.get("iptm"),
                    cofold_cdr3_pep_ipae=metrics.get("cdr3_pep_ipae"),
                    engine=job.engine,
                )
            )

        job_metrics[job.job_id] = metrics

    # Group metrics by candidate and pair primary Boltz-2 (xray preferred, else md) with Protenix.
    evaluated: list[EvaluatedCandidateRecord] = []
    for cand in candidates:
        cid = cand.candidate_id
        cand_jobs = [j for j in jobs if j.candidate_id == cid and j.job_id in job_metrics]
        if not cand_jobs:
            continue

        primary_target: dict[str, Any] | None = None
        primary_wt: dict[str, Any] | None = None
        decoy_list: list[dict[str, Any]] = []
        prot_target: dict[str, Any] | None = None
        prot_wt: dict[str, Any] | None = None

        for eng_pref in ("boltz2_xray", "boltz2_md"):
            if primary_target is None:
                for j in cand_jobs:
                    if j.engine == eng_pref and j.condition == "target":
                        primary_target = job_metrics[j.job_id]
                        break
            if primary_wt is None:
                for j in cand_jobs:
                    if j.engine == eng_pref and j.condition == "wt":
                        primary_wt = job_metrics[j.job_id]
                        break
        for j in cand_jobs:
            if j.engine in ("boltz2_xray", "boltz2_md") and j.condition.startswith("decoy:"):
                decoy_list.append(job_metrics[j.job_id])
            elif j.engine == "protenix" and j.condition == "target":
                prot_target = job_metrics[j.job_id]
            elif j.engine == "protenix" and j.condition == "wt":
                prot_wt = job_metrics[j.job_id]

        if primary_target is None and prot_target is not None:
            primary_target = prot_target
            primary_wt = prot_wt

        if primary_target is None:
            continue

        evaluated.append(
            evaluate_cofold_pair(
                cand,
                primary_target,
                primary_wt,
                decoy_metrics=decoy_list,
                protenix_target_metrics=prot_target,
                protenix_wt_metrics=prot_wt,
                gates=manifest.geometry_gates,
            )
        )

    return evaluated, all_conf_rows
