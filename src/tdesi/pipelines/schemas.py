"""Shared manifest loader and inter-stage CSV/JSON schemas for TCR design pipelines.

Stdlib-only by design so every pipeline stage, Modal container, RunPod batch runner,
and unit test imports a single source of truth without heavy dependencies.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, Literal, TypeVar

from tdesi.export import DesignCandidate

# Canonical 5-chain coordinate convention for docked and co-folded TCR-pMHC complexes.
CHAIN_HLA_HEAVY = "A"
CHAIN_B2M = "B"
CHAIN_PEPTIDE = "C"
CHAIN_TCR_ALPHA = "D"
CHAIN_TCR_BETA = "E"

ConformerRole = Literal["positive_design", "positive_eval", "negative_eval"]

CORE_DOCK_ATLAS_COLUMNS: tuple[str, ...] = (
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
)

DOCK_ATLAS_COLUMNS: tuple[str, ...] = CORE_DOCK_ATLAS_COLUMNS + (
    "v_alpha_identity",
    "v_beta_identity",
    "germline_repacked",
)

DESIGNED_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "target_id",
    "Epitope",
    "design_conformer_id",
    "scaffold_id",
    "design_engine",
    "V_alpha",
    "J_alpha",
    "CDR3_alpha",
    "V_beta",
    "J_beta",
    "CDR3_beta",
    "mpnn_target_ll",
    "mpnn_wt_ll",
    "mpnn_mhc_ll",
    "mpnn_contrast_score",
    "hermes_target_score",
    "hermes_wt_max_score",
    "hermes_contrast_score",
    "vdj_log_pgen",
    "dev_warnings_count",
    "composite_gen_score",
)

CORE_ALL_CONFORMER_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "target_id",
    "eval_conformer_id",
    "is_wt",
    "eval_stage",
    "score_mpnn_ll",
    "score_hermes",
    "score_clashes",
    "cofold_iptm",
    "cofold_cdr3_pep_ipae",
    "cofold_pep_rmsd_to_conformer",
)

ALL_CONFORMER_SCORE_COLUMNS: tuple[str, ...] = CORE_ALL_CONFORMER_COLUMNS + ("engine",)

CORE_EVALUATED_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "target_id",
    "Epitope",
    "V_alpha",
    "V_beta",
    "CDR3_alpha",
    "CDR3_beta",
    "J_alpha",
    "J_beta",
    "design_conformer_id",
    "scaffold_id",
    "target_iptm",
    "target_cdr3_pep_ipae",
    "wt_iptm",
    "wt_cdr3_pep_ipae",
    "delta_ipae_wt_minus_target",
    "delta_iptm_target_minus_wt",
    "decoy_max_iptm",
    "crossing_angle_deg",
    "incident_angle_deg",
    "canonical_polarity",
    "pep_contact_fraction",
    "pep_contacts",
    "pep_contacts_p4_p8",
    "hydrophobic_mhc",
    "contacts_hla_r65",
    "mhc_alpha1_fraction",
    "tcr_com_x_A",
    "tcr_com_z_A",
    "pep_hbonds",
    "cdr3b_hydrophobic_frac",
    "induced_fit_nearest_conformer",
    "induced_fit_pep_rmsd",
    "protenix_iptm",
    "protenix_delta_ipae",
    "final_score",
    "Rank",
)

EVALUATED_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "target_id",
    "Epitope",
    "V_alpha",
    "V_beta",
    "CDR3_alpha",
    "CDR3_beta",
    "J_alpha",
    "J_beta",
    "design_conformer_id",
    "scaffold_id",
    "target_iptm",
    "target_cdr3_pep_ipae",
    "target_pep_tcr_iptm",
    "wt_iptm",
    "wt_cdr3_pep_ipae",
    "wt_pep_tcr_iptm",
    "delta_ipae_wt_minus_target",
    "delta_iptm_target_minus_wt",
    "decoy_max_iptm",
    "decoy_min_cdr3_pep_ipae",
    "delta_decoy_ipae",
    "decoy_max_pep_tcr_iptm",
    "delta_decoy_pair_iptm",
    "crossing_angle_deg",
    "incident_angle_deg",
    "canonical_polarity",
    "pep_contact_fraction",
    "pep_contacts",
    "pep_contacts_p4_p8",
    "hydrophobic_mhc",
    "contacts_hla_r65",
    "mhc_alpha1_fraction",
    "tcr_com_x_A",
    "tcr_com_z_A",
    "pep_hbonds",
    "cdr3b_hydrophobic_frac",
    "induced_fit_nearest_conformer",
    "induced_fit_pep_rmsd",
    "template_delta_ipae",
    "protenix_iptm",
    "protenix_wt_iptm",
    "protenix_delta_iptm",
    "protenix_delta_ipae",
    "protenix_geom_pass",
    "protenix_tier0",
    "triple_engine_t0",
    "n_diffusion_samples",
    "final_score",
    "Rank",
)


def _fmt_val(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _parse_opt_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    return None if s == "" else float(s)


def _parse_opt_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip()
    return None if s == "" else int(s)


def _parse_bool(raw: str | bool | None) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "y"}


def _parse_opt_bool(raw: str | bool | None) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    s = raw.strip().lower()
    if s == "":
        return None
    return s in {"1", "true", "yes", "y"}


def _parse_opt_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    return None if s == "" else s


@dataclass(frozen=True)
class ConformerSpec:
    """Single predicted pMHC conformer used for design conditioning or evaluation."""

    conformer_id: str
    peptide: str
    role: ConformerRole
    is_wt: bool
    source_tool: str
    modal_path: str = ""
    local_path: str = ""
    notes: str = ""


@dataclass(frozen=True)
class TargetDesignSpec:
    """Target specification bundling positive design, positive eval, and WT negative conformers."""

    target_id: str
    epitope_number: int
    peptide: str
    wt_id: str
    wt_peptide: str
    hla_allele: str
    portfolio_weights: dict[str, float]
    conformers: tuple[ConformerSpec, ...]
    generation_multiplier: float = 1.0

    @property
    def positive_design_conformers(self) -> tuple[ConformerSpec, ...]:
        return tuple(c for c in self.conformers if c.role == "positive_design")

    @property
    def positive_eval_conformers(self) -> tuple[ConformerSpec, ...]:
        return tuple(c for c in self.conformers if not c.is_wt)

    @property
    def negative_eval_conformers(self) -> tuple[ConformerSpec, ...]:
        return tuple(c for c in self.conformers if c.is_wt)

    def conformer_by_id(self, conformer_id: str) -> ConformerSpec:
        for c in self.conformers:
            if c.conformer_id == conformer_id:
                return c
        raise KeyError(f"Unknown conformer_id {conformer_id!r} for target {self.target_id!r}")


@dataclass(frozen=True)
class UnrelatedDecoySpec:
    """Unrelated HLA-A*02:01 decoy peptide used to catch pan-HLA sticky TCRs."""

    decoy_id: str
    peptide: str
    pdb_id: str
    notes: str = ""


@dataclass(frozen=True)
class GeometryGates:
    """Canonical TCR-pMHC signaling-geometry acceptance thresholds."""

    crossing_angle_min_deg: float = 25.0
    crossing_angle_max_deg: float = 85.0
    crossing_angle_ideal_deg: float = 50.0
    incident_angle_max_deg: float = 25.0
    require_canonical_polarity: bool = True
    min_pep_contact_fraction: float = 0.25
    tcr_com_x_min_A: float = -2.0
    tcr_com_z_min_A: float = 15.0


@dataclass(frozen=True)
class ContrastiveDefaults:
    """Default weights for contrastive logit-difference CDR3 generation."""

    lambda_wt: float = 0.7
    lambda_mhc: float = 0.4
    gamma_repertoire: float = 0.25
    temperature: float = 0.2
    n_samples_per_scaffold: int = 100


@dataclass(frozen=True)
class BudgetGuardrails:
    """Smoke-test and design export sizing constraints."""

    modal_smoke_max_candidates_per_target: int = 30
    target_submission_count_per_epitope: int = 5
    guaranteed_tested_per_epitope: int = 5


@dataclass(frozen=True)
class DesignManifest:
    """Top-level manifest shared across dock_atlas, contrastive_design, and cofold_screen."""

    schema_version: str
    team_slug: str
    team_display_name: str
    modal_runs_volume: str
    modal_weights_volume: str
    local_cache_dir: str
    chain_convention: dict[str, str]
    hla_a0201_heavy_seq: str
    human_b2m_seq: str
    targets: dict[str, TargetDesignSpec]
    unrelated_decoys: tuple[UnrelatedDecoySpec, ...]
    geometry_gates: GeometryGates
    contrastive_defaults: ContrastiveDefaults
    budget_guardrails: BudgetGuardrails


def default_manifest_path() -> Path:
    """Resolve manifest path from ``TDESI_MANIFEST_PATH`` or local ``tdesi_manifest.json``."""
    env_path = os.environ.get("TDESI_MANIFEST_PATH")
    if env_path:
        return Path(env_path)
    return Path.cwd() / "tdesi_manifest.json"


def resolve_conformer_path(
    conformer: ConformerSpec,
    cache_dir: Path | str,
    target_id: str,
    manifest_dir: Path | str | None = None,
) -> Path:
    """Resolve a conformer structure path, preferring explicit ``local_path`` over cache."""
    if conformer.local_path:
        lp = Path(conformer.local_path)
        if lp.is_absolute():
            return lp
        if manifest_dir is not None:
            candidate = Path(manifest_dir) / lp
            if candidate.exists():
                return candidate
        return Path.cwd() / lp
    return Path(cache_dir) / "targets" / target_id / Path(conformer.modal_path).name


def load_design_manifest(path: Path | str | None = None) -> DesignManifest:
    """Load and parse a TCR design pipeline manifest JSON."""
    resolved = Path(path).resolve() if path else default_manifest_path().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Design manifest not found: {resolved}. "
            "Pass --manifest <path>, set TDESI_MANIFEST_PATH, or create one with `tdesi init`."
        )
    raw = json.loads(resolved.read_text(encoding="utf-8"))

    targets: dict[str, TargetDesignSpec] = {}
    for tid, tdata in raw["targets"].items():
        conformers = tuple(
            ConformerSpec(
                conformer_id=str(c["conformer_id"]),
                peptide=str(c["peptide"]),
                role=c["role"],
                is_wt=bool(c["is_wt"]),
                source_tool=str(c["source_tool"]),
                modal_path=str(c.get("modal_path", "")),
                local_path=str(c.get("local_path", "")),
                notes=str(c.get("notes", "")),
            )
            for c in tdata["conformers"]
        )
        targets[tid] = TargetDesignSpec(
            target_id=str(tdata["target_id"]),
            epitope_number=int(tdata["epitope_number"]),
            peptide=str(tdata["peptide"]),
            wt_id=str(tdata["wt_id"]),
            wt_peptide=str(tdata["wt_peptide"]),
            hla_allele=str(tdata["hla_allele"]),
            portfolio_weights={str(k): float(v) for k, v in tdata["portfolio_weights"].items()},
            conformers=conformers,
            generation_multiplier=float(tdata.get("generation_multiplier", 1.0)),
        )

    decoys = tuple(
        UnrelatedDecoySpec(
            decoy_id=str(d["decoy_id"]),
            peptide=str(d["peptide"]),
            pdb_id=str(d["pdb_id"]),
            notes=str(d.get("notes", "")),
        )
        for d in raw.get("unrelated_decoys", [])
    )

    g = raw.get("geometry_gates", {})
    c = raw.get("contrastive_defaults", {})
    b = raw.get("budget_guardrails", {})

    return DesignManifest(
        schema_version=str(raw["schema_version"]),
        team_slug=str(raw["team_slug"]),
        team_display_name=str(raw["team_display_name"]),
        modal_runs_volume=str(raw["modal_runs_volume"]),
        modal_weights_volume=str(raw["modal_weights_volume"]),
        local_cache_dir=str(raw["local_cache_dir"]),
        chain_convention={str(k): str(v) for k, v in raw["chain_convention"].items()},
        hla_a0201_heavy_seq=str(raw["hla_a0201_heavy_seq"]),
        human_b2m_seq=str(raw["human_b2m_seq"]),
        targets=targets,
        unrelated_decoys=decoys,
        geometry_gates=GeometryGates(
            crossing_angle_min_deg=float(g.get("crossing_angle_min_deg", 25.0)),
            crossing_angle_max_deg=float(g.get("crossing_angle_max_deg", 85.0)),
            crossing_angle_ideal_deg=float(g.get("crossing_angle_ideal_deg", 50.0)),
            incident_angle_max_deg=float(g.get("incident_angle_max_deg", 25.0)),
            require_canonical_polarity=bool(g.get("require_canonical_polarity", True)),
            min_pep_contact_fraction=float(g.get("min_pep_contact_fraction", 0.25)),
            tcr_com_x_min_A=float(g.get("tcr_com_x_min_A", -2.0)),
            tcr_com_z_min_A=float(g.get("tcr_com_z_min_A", 15.0)),
        ),
        contrastive_defaults=ContrastiveDefaults(
            lambda_wt=float(c.get("lambda_wt", 0.7)),
            lambda_mhc=float(c.get("lambda_mhc", 0.4)),
            gamma_repertoire=float(c.get("gamma_repertoire", 0.25)),
            temperature=float(c.get("temperature", 0.2)),
            n_samples_per_scaffold=int(c.get("n_samples_per_scaffold", 100)),
        ),
        budget_guardrails=BudgetGuardrails(
            modal_smoke_max_candidates_per_target=int(
                b.get("modal_smoke_max_candidates_per_target", 30)
            ),
            target_submission_count_per_epitope=int(
                b.get("target_submission_count_per_epitope", 5)
            ),
            guaranteed_tested_per_epitope=int(b.get("guaranteed_tested_per_epitope", 5)),
        ),
    )


@dataclass(frozen=True)
class ScaffoldRecord:
    """Single docked TCRAFT germline scaffold row (`dock_atlas_scaffolds.csv`)."""

    scaffold_id: str
    target_id: str
    positive_conformer_id: str
    pdb_id: str
    v_alpha: str
    j_alpha: str
    v_beta: str
    j_beta: str
    template_cdr3_alpha: str
    template_cdr3_beta: str
    cdr3a_len: int
    cdr3b_len: int
    crossing_angle_deg: float
    incident_angle_deg: float
    canonical_polarity: bool
    germline_pep_clashes: int
    germline_pep_contacts: int
    germline_score: float
    docked_target_cif: str
    docked_wt_cifs_json: str
    docked_mhc_only_cif: str
    v_alpha_identity: float | None = None
    v_beta_identity: float | None = None
    germline_repacked: bool = False

    def to_csv_row(self) -> dict[str, str]:
        return {col: _fmt_val(getattr(self, col)) for col in DOCK_ATLAS_COLUMNS}

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> ScaffoldRecord:
        return cls(
            scaffold_id=row["scaffold_id"].strip(),
            target_id=row["target_id"].strip(),
            positive_conformer_id=row["positive_conformer_id"].strip(),
            pdb_id=row["pdb_id"].strip(),
            v_alpha=row["v_alpha"].strip(),
            j_alpha=row["j_alpha"].strip(),
            v_beta=row["v_beta"].strip(),
            j_beta=row["j_beta"].strip(),
            template_cdr3_alpha=row["template_cdr3_alpha"].strip(),
            template_cdr3_beta=row["template_cdr3_beta"].strip(),
            cdr3a_len=int(row["cdr3a_len"]),
            cdr3b_len=int(row["cdr3b_len"]),
            crossing_angle_deg=float(row["crossing_angle_deg"]),
            incident_angle_deg=float(row["incident_angle_deg"]),
            canonical_polarity=_parse_bool(row["canonical_polarity"]),
            germline_pep_clashes=int(row["germline_pep_clashes"]),
            germline_pep_contacts=int(row["germline_pep_contacts"]),
            germline_score=float(row["germline_score"]),
            docked_target_cif=row["docked_target_cif"].strip(),
            docked_wt_cifs_json=row["docked_wt_cifs_json"].strip(),
            docked_mhc_only_cif=row["docked_mhc_only_cif"].strip(),
            v_alpha_identity=_parse_opt_float(row.get("v_alpha_identity")),
            v_beta_identity=_parse_opt_float(row.get("v_beta_identity")),
            germline_repacked=_parse_bool(row.get("germline_repacked", "false")),
        )


@dataclass(frozen=True)
class DesignedCandidateRecord:
    """Single CDR3-designed candidate row (`designed_candidates.csv`)."""

    candidate_id: str
    target_id: str
    Epitope: str
    design_conformer_id: str
    scaffold_id: str
    design_engine: str
    V_alpha: str
    J_alpha: str
    CDR3_alpha: str
    V_beta: str
    J_beta: str
    CDR3_beta: str
    mpnn_target_ll: float | None = None
    mpnn_wt_ll: float | None = None
    mpnn_mhc_ll: float | None = None
    mpnn_contrast_score: float | None = None
    hermes_target_score: float | None = None
    hermes_wt_max_score: float | None = None
    hermes_contrast_score: float | None = None
    vdj_log_pgen: float | None = None
    dev_warnings_count: int = 0
    composite_gen_score: float = 0.0

    def to_csv_row(self) -> dict[str, str]:
        return {col: _fmt_val(getattr(self, col)) for col in DESIGNED_CANDIDATE_COLUMNS}

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> DesignedCandidateRecord:
        return cls(
            candidate_id=row["candidate_id"].strip(),
            target_id=row["target_id"].strip(),
            Epitope=row["Epitope"].strip(),
            design_conformer_id=row["design_conformer_id"].strip(),
            scaffold_id=row["scaffold_id"].strip(),
            design_engine=row["design_engine"].strip(),
            V_alpha=row["V_alpha"].strip(),
            J_alpha=row["J_alpha"].strip(),
            CDR3_alpha=row["CDR3_alpha"].strip(),
            V_beta=row["V_beta"].strip(),
            J_beta=row["J_beta"].strip(),
            CDR3_beta=row["CDR3_beta"].strip(),
            mpnn_target_ll=_parse_opt_float(row.get("mpnn_target_ll")),
            mpnn_wt_ll=_parse_opt_float(row.get("mpnn_wt_ll")),
            mpnn_mhc_ll=_parse_opt_float(row.get("mpnn_mhc_ll")),
            mpnn_contrast_score=_parse_opt_float(row.get("mpnn_contrast_score")),
            hermes_target_score=_parse_opt_float(row.get("hermes_target_score")),
            hermes_wt_max_score=_parse_opt_float(row.get("hermes_wt_max_score")),
            hermes_contrast_score=_parse_opt_float(row.get("hermes_contrast_score")),
            vdj_log_pgen=_parse_opt_float(row.get("vdj_log_pgen")),
            dev_warnings_count=int(row.get("dev_warnings_count") or 0),
            composite_gen_score=float(row.get("composite_gen_score") or 0.0),
        )


@dataclass(frozen=True)
class AllConformerScoreRecord:
    """Long-form cross-conformer diagnostic score row (`all_conformer_scores.csv`)."""

    candidate_id: str
    target_id: str
    eval_conformer_id: str
    is_wt: bool
    eval_stage: str
    score_mpnn_ll: float | None = None
    score_hermes: float | None = None
    score_clashes: int | None = None
    cofold_iptm: float | None = None
    cofold_cdr3_pep_ipae: float | None = None
    cofold_pep_rmsd_to_conformer: float | None = None
    engine: str = ""

    def to_csv_row(self) -> dict[str, str]:
        return {col: _fmt_val(getattr(self, col)) for col in ALL_CONFORMER_SCORE_COLUMNS}

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> AllConformerScoreRecord:
        return cls(
            candidate_id=row["candidate_id"].strip(),
            target_id=row["target_id"].strip(),
            eval_conformer_id=row["eval_conformer_id"].strip(),
            is_wt=_parse_bool(row["is_wt"]),
            eval_stage=row["eval_stage"].strip(),
            score_mpnn_ll=_parse_opt_float(row.get("score_mpnn_ll")),
            score_hermes=_parse_opt_float(row.get("score_hermes")),
            score_clashes=_parse_opt_int(row.get("score_clashes")),
            cofold_iptm=_parse_opt_float(row.get("cofold_iptm")),
            cofold_cdr3_pep_ipae=_parse_opt_float(row.get("cofold_cdr3_pep_ipae")),
            cofold_pep_rmsd_to_conformer=_parse_opt_float(row.get("cofold_pep_rmsd_to_conformer")),
            engine=(row.get("engine") or "").strip(),
        )


@dataclass(frozen=True)
class EvaluatedCandidateRecord:
    """Evaluated and ranked candidate row (`evaluated_candidates.csv`)."""

    candidate_id: str
    target_id: str
    Epitope: str
    V_alpha: str
    V_beta: str
    CDR3_alpha: str
    CDR3_beta: str
    J_alpha: str
    J_beta: str
    design_conformer_id: str
    scaffold_id: str
    target_iptm: float | None = None
    target_cdr3_pep_ipae: float | None = None
    target_pep_tcr_iptm: float | None = None
    wt_iptm: float | None = None
    wt_cdr3_pep_ipae: float | None = None
    wt_pep_tcr_iptm: float | None = None
    delta_ipae_wt_minus_target: float | None = None
    delta_iptm_target_minus_wt: float | None = None
    decoy_max_iptm: float | None = None
    decoy_min_cdr3_pep_ipae: float | None = None
    delta_decoy_ipae: float | None = None
    decoy_max_pep_tcr_iptm: float | None = None
    delta_decoy_pair_iptm: float | None = None
    crossing_angle_deg: float | None = None
    incident_angle_deg: float | None = None
    canonical_polarity: bool = True
    pep_contact_fraction: float | None = None
    pep_contacts: int | None = None
    pep_contacts_p4_p8: int | None = None
    hydrophobic_mhc: int | None = None
    contacts_hla_r65: int | None = None
    mhc_alpha1_fraction: float | None = None
    tcr_com_x_A: float | None = None
    tcr_com_z_A: float | None = None
    pep_hbonds: int | None = None
    cdr3b_hydrophobic_frac: float | None = None
    induced_fit_nearest_conformer: str | None = None
    induced_fit_pep_rmsd: float | None = None
    template_delta_ipae: float | None = None
    protenix_iptm: float | None = None
    protenix_wt_iptm: float | None = None
    protenix_delta_iptm: float | None = None
    protenix_delta_ipae: float | None = None
    protenix_geom_pass: bool | None = None
    protenix_tier0: bool | None = None
    triple_engine_t0: bool | None = None
    n_diffusion_samples: int | None = None
    final_score: float = 0.0
    Rank: int | None = None

    def to_csv_row(self) -> dict[str, str]:
        return {col: _fmt_val(getattr(self, col)) for col in EVALUATED_CANDIDATE_COLUMNS}

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> EvaluatedCandidateRecord:
        return cls(
            candidate_id=row["candidate_id"].strip(),
            target_id=row["target_id"].strip(),
            Epitope=row["Epitope"].strip(),
            V_alpha=row["V_alpha"].strip(),
            V_beta=row["V_beta"].strip(),
            CDR3_alpha=row["CDR3_alpha"].strip(),
            CDR3_beta=row["CDR3_beta"].strip(),
            J_alpha=row["J_alpha"].strip(),
            J_beta=row["J_beta"].strip(),
            design_conformer_id=row["design_conformer_id"].strip(),
            scaffold_id=row["scaffold_id"].strip(),
            target_iptm=_parse_opt_float(row.get("target_iptm")),
            target_cdr3_pep_ipae=_parse_opt_float(row.get("target_cdr3_pep_ipae")),
            target_pep_tcr_iptm=_parse_opt_float(row.get("target_pep_tcr_iptm")),
            wt_iptm=_parse_opt_float(row.get("wt_iptm")),
            wt_cdr3_pep_ipae=_parse_opt_float(row.get("wt_cdr3_pep_ipae")),
            wt_pep_tcr_iptm=_parse_opt_float(row.get("wt_pep_tcr_iptm")),
            delta_ipae_wt_minus_target=_parse_opt_float(row.get("delta_ipae_wt_minus_target")),
            delta_iptm_target_minus_wt=_parse_opt_float(row.get("delta_iptm_target_minus_wt")),
            decoy_max_iptm=_parse_opt_float(row.get("decoy_max_iptm")),
            decoy_min_cdr3_pep_ipae=_parse_opt_float(row.get("decoy_min_cdr3_pep_ipae")),
            delta_decoy_ipae=_parse_opt_float(row.get("delta_decoy_ipae")),
            decoy_max_pep_tcr_iptm=_parse_opt_float(row.get("decoy_max_pep_tcr_iptm")),
            delta_decoy_pair_iptm=_parse_opt_float(row.get("delta_decoy_pair_iptm")),
            crossing_angle_deg=_parse_opt_float(row.get("crossing_angle_deg")),
            incident_angle_deg=_parse_opt_float(row.get("incident_angle_deg")),
            canonical_polarity=_parse_bool(row.get("canonical_polarity", "true")),
            pep_contact_fraction=_parse_opt_float(row.get("pep_contact_fraction")),
            pep_contacts=_parse_opt_int(row.get("pep_contacts")),
            pep_contacts_p4_p8=_parse_opt_int(row.get("pep_contacts_p4_p8")),
            hydrophobic_mhc=_parse_opt_int(row.get("hydrophobic_mhc")),
            contacts_hla_r65=_parse_opt_int(row.get("contacts_hla_r65")),
            mhc_alpha1_fraction=_parse_opt_float(row.get("mhc_alpha1_fraction")),
            tcr_com_x_A=_parse_opt_float(row.get("tcr_com_x_A")),
            tcr_com_z_A=_parse_opt_float(row.get("tcr_com_z_A")),
            pep_hbonds=_parse_opt_int(row.get("pep_hbonds")),
            cdr3b_hydrophobic_frac=_parse_opt_float(row.get("cdr3b_hydrophobic_frac")),
            induced_fit_nearest_conformer=_parse_opt_str(
                row.get("induced_fit_nearest_conformer")
            ),
            induced_fit_pep_rmsd=_parse_opt_float(row.get("induced_fit_pep_rmsd")),
            template_delta_ipae=_parse_opt_float(row.get("template_delta_ipae")),
            protenix_iptm=_parse_opt_float(row.get("protenix_iptm")),
            protenix_wt_iptm=_parse_opt_float(row.get("protenix_wt_iptm")),
            protenix_delta_iptm=_parse_opt_float(row.get("protenix_delta_iptm")),
            protenix_delta_ipae=_parse_opt_float(row.get("protenix_delta_ipae")),
            protenix_geom_pass=_parse_opt_bool(row.get("protenix_geom_pass")),
            protenix_tier0=_parse_opt_bool(row.get("protenix_tier0")),
            triple_engine_t0=_parse_opt_bool(row.get("triple_engine_t0")),
            n_diffusion_samples=_parse_opt_int(row.get("n_diffusion_samples")),
            final_score=float(row.get("final_score") or 0.0),
            Rank=_parse_opt_int(row.get("Rank")),
        )

    def to_design_candidate(self) -> DesignCandidate:
        """Convert to a DesignCandidate for TCRAFT assembly."""
        return DesignCandidate(
            v_alpha=self.V_alpha,
            v_beta=self.V_beta,
            cdr3_alpha=self.CDR3_alpha,
            cdr3_beta=self.CDR3_beta,
            j_alpha=self.J_alpha,
            j_beta=self.J_beta,
            epitope=self.Epitope,
            rank=self.Rank,
        )


RecordT = TypeVar(
    "RecordT",
    ScaffoldRecord,
    DesignedCandidateRecord,
    AllConformerScoreRecord,
    EvaluatedCandidateRecord,
)


def write_records_csv(
    records: Iterable[RecordT],
    output_path: Path | str,
    columns: Sequence[str],
) -> Path:
    """Write typed schema records to UTF-8 CSV (no BOM, LF newlines)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())
    return out


def read_records_csv(
    path: Path | str,
    record_cls: type[RecordT],
    required_columns: Sequence[str] | None = None,
) -> list[RecordT]:
    """Read typed schema records from CSV and validate required header columns."""
    p = Path(path)
    expected = (
        set(required_columns)
        if required_columns is not None
        else {
            f.name
            for f in fields(record_cls)
            if f.default is MISSING and f.default_factory is MISSING
        }
    )
    items: list[RecordT] = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty: {p}")
        missing = sorted(expected - set(reader.fieldnames))
        if missing:
            raise ValueError(f"CSV {p} is missing required columns: {missing}")
        for row in reader:
            items.append(record_cls.from_csv_row(row))
    return items


def to_design_candidates(
    records: Iterable[EvaluatedCandidateRecord],
) -> list[DesignCandidate]:
    """Convert evaluated candidate records to `DesignCandidate` items for TCRAFT assembly."""
    return [r.to_design_candidate() for r in records]
