"""Contrastive atlas-guided TCR CDR3 generation pipeline.

Pure-Python/stdlib-importable core that combines inverse-folding log-probabilities
across a target pMHC conformer, its wild-type (WT) self-peptide twin conformers,
an MHC-only decoy complex, and a V(D)J repertoire nativeness prior:

    L_tilde(i, a) = agg_target(logP(a | target_k))
                    - lambda_wt * agg_wt(logP(a | wt_m))
                    - lambda_mhc * logP(a | mhc_only)
                    + gamma_repertoire * logP_prior(a)

Heavy optional dependencies (`numpy`, `torch`, `gemmi`, `olga`, `hermes`) are
imported lazily inside runtime methods so importing this module and running
pure-math or mock-backend unit tests require zero GPU packages.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import numbers
import random
import re
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from tdesi.assembly import assemble_tcr
from tdesi.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
    DESIGNED_CANDIDATE_COLUMNS,
    AllConformerScoreRecord,
    DesignedCandidateRecord,
    DesignManifest,
    ScaffoldRecord,
    TargetDesignSpec,
    write_records_csv,
)
from tdesi.reference import (
    CANONICAL_AMINO_ACIDS,
    TCRReference,
    load_reference,
)

logger = logging.getLogger(__name__)

# Canonical 20-amino-acid ordering matching ProteinMPNN / LigandMPNN logits.
AA_ALPHABET: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: dict[str, int] = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
NUM_AA: int = len(AA_ALPHABET)

# Developability motif regexes matching tdesi.validation.
NGLYC_PATTERN: re.Pattern[str] = re.compile(r"N[^P][ST]")
HOMOPOLYMER_PATTERN: re.Pattern[str] = re.compile(r"(.)\1{3,}")
# Soft chemical degradation motifs tracked for soluble biologics (not hard warnings).
DEAMIDATION_PATTERN: re.Pattern[str] = re.compile(r"N[GS]")
ISOMERIZATION_PATTERN: re.Pattern[str] = re.compile(r"DG")

WtAggMode = Literal["max", "mean"]
ModelType = Literal["ligand_mpnn", "soluble_mpnn", "protein_mpnn"]
SamplingMode = Literal["independent", "joint_autoregressive"]

DEFAULT_MPNN_CHECKPOINTS: dict[str, str] = {
    "ligand_mpnn": "ligandmpnn_v_32_020_25.pt",
    "soluble_mpnn": "solublempnn_v_48_020.pt",
    "protein_mpnn": "proteinmpnn_v_48_020.pt",
}

# Canonical human TCR CDR3 interior amino-acid log-frequency biases derived
# from public TCRα/β junction distributions (used as a fallback prior when
# OLGA is unavailable, and as the additive per-position prior vector).
_ALPHA_GENERAL_WEIGHTS: dict[str, float] = {
    "A": 0.080,
    "C": 0.002,
    "D": 0.055,
    "E": 0.045,
    "F": 0.025,
    "G": 0.135,
    "H": 0.015,
    "I": 0.025,
    "K": 0.050,
    "L": 0.055,
    "M": 0.015,
    "N": 0.065,
    "P": 0.035,
    "Q": 0.045,
    "R": 0.050,
    "S": 0.105,
    "T": 0.075,
    "V": 0.048,
    "W": 0.010,
    "Y": 0.065,
}
_BETA_GENERAL_WEIGHTS: dict[str, float] = {
    "A": 0.065,
    "C": 0.002,
    "D": 0.055,
    "E": 0.060,
    "F": 0.030,
    "G": 0.155,
    "H": 0.015,
    "I": 0.020,
    "K": 0.025,
    "L": 0.060,
    "M": 0.012,
    "N": 0.040,
    "P": 0.048,
    "Q": 0.055,
    "R": 0.060,
    "S": 0.105,
    "T": 0.068,
    "V": 0.040,
    "W": 0.015,
    "Y": 0.070,
}
_ALPHA_NTERM_BOOST: dict[str, float] = {"A": 2.4, "V": 2.0, "S": 1.6, "L": 1.3}
_BETA_NTERM_BOOST: dict[str, float] = {"A": 2.4, "S": 2.6, "G": 1.3}
_ALPHA_CTERM_BOOST: dict[str, float] = {"K": 1.8, "L": 1.7, "T": 1.5, "N": 1.5, "Y": 1.4, "I": 1.3}
_BETA_CTERM_BOOST: dict[str, float] = {"E": 1.9, "Q": 1.9, "Y": 1.8, "T": 1.5, "G": 1.3, "F": 1.4}

# Simple physicochemical tables for lightweight 3D proxy scoring.
_AA_CHARGE: dict[str, float] = {
    "R": 1.0,
    "K": 1.0,
    "H": 0.25,
    "D": -1.0,
    "E": -1.0,
}
_AA_HYDROPHOBICITY: dict[str, float] = {
    "A": 0.62,
    "C": 0.29,
    "D": -0.90,
    "E": -0.74,
    "F": 1.19,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "K": -1.50,
    "L": 1.06,
    "M": 0.64,
    "N": -0.78,
    "P": 0.12,
    "Q": -0.85,
    "R": -2.53,
    "S": -0.18,
    "T": -0.05,
    "V": 1.08,
    "W": 0.81,
    "Y": 0.26,
}
_AA_VOLUME: dict[str, float] = {
    "G": 60.1,
    "A": 88.6,
    "S": 89.0,
    "C": 108.5,
    "D": 111.1,
    "P": 112.7,
    "N": 114.1,
    "T": 116.1,
    "E": 138.4,
    "V": 140.0,
    "Q": 143.8,
    "H": 153.2,
    "M": 162.9,
    "I": 166.7,
    "L": 166.7,
    "K": 168.6,
    "R": 173.4,
    "F": 189.9,
    "Y": 193.6,
    "W": 227.8,
}

# Three-letter to one-letter amino acid code map for structure parsing.
_THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


# ---------------------------------------------------------------------------
# Pure-Python probability & contrastive logit-difference math
# ---------------------------------------------------------------------------


def log_softmax_row(logits: Sequence[float]) -> list[float]:
    """Compute numerically stable natural-log softmax over a 1D vector."""
    if not logits:
        raise ValueError("Cannot compute log_softmax of an empty vector.")
    finite_vals = [float(v) for v in logits if math.isfinite(float(v))]
    if not finite_vals:
        raise ValueError("Cannot compute log_softmax when all entries are non-finite.")
    max_val = max(finite_vals)
    sum_exp = sum(math.exp(float(v) - max_val) for v in logits if math.isfinite(float(v)))
    log_z = max_val + math.log(sum_exp)
    return [float(v) - log_z if math.isfinite(float(v)) else -math.inf for v in logits]


def softmax_row(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled categorical probabilities over a 1D vector.

    Non-finite entries (e.g. ``-inf`` masks) receive probability ``0.0``.
    If ``temperature <= 0``, returns a one-hot distribution on the argmax.
    """
    if not logits:
        raise ValueError("Cannot compute softmax of an empty vector.")
    finite_indices = [i for i, v in enumerate(logits) if math.isfinite(float(v))]
    if not finite_indices:
        raise ValueError("Cannot compute softmax when all entries are masked/non-finite.")

    if temperature <= 0.0:
        best_idx = max(finite_indices, key=lambda i: float(logits[i]))
        return [1.0 if i == best_idx else 0.0 for i in range(len(logits))]

    scaled = [float(logits[i]) / temperature for i in finite_indices]
    max_scaled = max(scaled)
    exp_vals = [math.exp(s - max_scaled) for s in scaled]
    total = sum(exp_vals)
    probs = [0.0] * len(logits)
    for idx, ev in zip(finite_indices, exp_vals, strict=True):
        probs[idx] = ev / total
    return probs


def normalize_log_probs(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Normalize each row of an ``[L, 20]`` logit/log-prob matrix with ``log_softmax``."""
    out: list[list[float]] = []
    for row_idx, row in enumerate(matrix):
        if len(row) != NUM_AA:
            raise ValueError(f"Expected {NUM_AA} AA entries at row {row_idx}, got {len(row)}.")
        out.append(log_softmax_row(row))
    return out


def _is_2d_matrix(data: Sequence[Any]) -> bool:
    if len(data) == 0:
        raise ValueError("Expected non-empty logit/log-probability matrix.")
    first = data[0]
    if len(first) == 0:
        raise ValueError("Expected non-empty inner logit row.")
    return isinstance(first[0], numbers.Real)


def _normalize_target_states(
    target_log_probs: Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]],
    target_weights: Sequence[float] | None,
    *,
    normalize_inputs: bool,
) -> list[list[float]]:
    if _is_2d_matrix(target_log_probs):
        mat_2d = target_log_probs  # type: ignore[assignment]
        return (
            normalize_log_probs(mat_2d)
            if normalize_inputs
            else [[float(x) for x in row] for row in mat_2d]
        )

    states_raw: Sequence[Sequence[Sequence[float]]] = target_log_probs  # type: ignore[assignment]
    if not states_raw:
        raise ValueError("target_log_probs must contain at least one target conformer matrix.")
    states = [
        normalize_log_probs(m) if normalize_inputs else [[float(x) for x in row] for row in m]
        for m in states_raw
    ]
    n_states = len(states)
    n_pos = len(states[0])
    for s_idx, st in enumerate(states):
        if len(st) != n_pos or any(len(r) != NUM_AA for r in st):
            raise ValueError(
                f"Target conformer matrix {s_idx} shape mismatch; expected ({n_pos}, {NUM_AA})."
            )

    if target_weights is None:
        weights = [1.0 / n_states] * n_states
    else:
        if len(target_weights) != n_states:
            raise ValueError(
                f"target_weights length ({len(target_weights)}) must match "
                f"number of target states ({n_states})."
            )
        w_sum = sum(float(w) for w in target_weights)
        if w_sum <= 0.0:
            raise ValueError("target_weights must sum to a positive value.")
        weights = [float(w) / w_sum for w in target_weights]

    return [
        [sum(weights[s] * states[s][i][a] for s in range(n_states)) for a in range(NUM_AA)]
        for i in range(n_pos)
    ]


def _validate_shape(mat: Sequence[Sequence[float]], n_pos: int, label: str) -> None:
    if len(mat) != n_pos:
        raise ValueError(f"{label} length ({len(mat)}) does not match target length ({n_pos}).")
    for i, row in enumerate(mat):
        if len(row) != NUM_AA:
            raise ValueError(f"{label} row {i} has {len(row)} entries; expected {NUM_AA}.")


def compute_contrastive_logits(
    target_log_probs: Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]],
    wt_log_probs_list: Sequence[Sequence[Sequence[float]]],
    mhc_log_probs: Sequence[Sequence[float]] | None = None,
    prior_log_probs: Sequence[Sequence[float]] | None = None,
    *,
    lambda_wt: float = 0.7,
    lambda_mhc: float = 0.4,
    gamma_repertoire: float = 0.25,
    wt_agg: WtAggMode = "max",
    target_weights: Sequence[float] | None = None,
    disallow_internal_cys: bool = True,
    forbidden_aas: Collection[str] = (),
    normalize_inputs: bool = True,
    margin_anchored: bool = False,
) -> list[list[float]]:
    """Combine target, WT, MHC-only, and repertoire prior log-probabilities.

    Implements at each designable interior CDR3 position ``i`` and amino acid ``a``:

    - Classic form (``margin_anchored=False``):
        L_tilde(i, a) = agg_target(logP(a | target_k))
                        - lambda_wt * agg_wt(logP(a | wt_m))
                        - lambda_mhc * logP(a | mhc_only)
                        + gamma_repertoire * logP_prior(a)
    - Margin-anchored form (``margin_anchored=True``):
        L_tilde(i, a) = agg_target(logP(a | target_k))
                        + lambda_wt * (target - agg_wt(wt))
                        + lambda_mhc * (target - mhc_only)
                        + gamma_repertoire * logP_prior(a)
      which preserves a constant ``+1.0`` foldability anchor on ``target`` even when
      ``lambda_wt + lambda_mhc > 1.0``.

    Parameters
    ----------
    target_log_probs:
        Either a single 2D matrix ``[L, 20]`` or a 3D stack of target conformer
        matrices ``[K, L, 20]`` for positive multi-state averaging.
    wt_log_probs_list:
        Sequence of WT conformer matrices ``[M, L, 20]``. May be empty.
    mhc_log_probs:
        Optional MHC-only decoy matrix ``[L, 20]``.
    prior_log_probs:
        Optional repertoire nativeness log-prob matrix ``[L, 20]``.
    wt_agg:
        ``"max"`` (worst-case WT suppression across conformers) or ``"mean"``.
    disallow_internal_cys:
        When ``True``, masks cysteine (``C``) to ``-inf`` at all interior positions.
    forbidden_aas:
        Additional one-letter amino acids masked to ``-inf`` at all interior positions.
    normalize_inputs:
        Apply ``log_softmax`` row-wise to raw logits before combining.
    margin_anchored:
        When ``True``, add ``lambda_wt * (target - wt) + lambda_mhc * (target - mhc)``
        to ``target`` so sum of weights on baseline log-likelihood is always ``+1.0``.
    """
    if wt_agg not in {"max", "mean"}:
        raise ValueError(f"Unsupported wt_agg={wt_agg!r}; expected 'max' or 'mean'.")

    target_mat = _normalize_target_states(
        target_log_probs, target_weights, normalize_inputs=normalize_inputs
    )
    n_pos = len(target_mat)

    wt_mats: list[list[list[float]]] = []
    for idx, wt_raw in enumerate(wt_log_probs_list):
        wt_m = (
            normalize_log_probs(wt_raw)
            if normalize_inputs
            else [[float(x) for x in r] for r in wt_raw]
        )
        _validate_shape(wt_m, n_pos, f"wt_log_probs_list[{idx}]")
        wt_mats.append(wt_m)

    mhc_mat: list[list[float]] | None = None
    if mhc_log_probs is not None:
        mhc_mat = (
            normalize_log_probs(mhc_log_probs)
            if normalize_inputs
            else [[float(x) for x in r] for r in mhc_log_probs]
        )
        _validate_shape(mhc_mat, n_pos, "mhc_log_probs")

    prior_mat: list[list[float]] | None = None
    if prior_log_probs is not None:
        prior_mat = (
            normalize_log_probs(prior_log_probs)
            if normalize_inputs
            else [[float(x) for x in r] for r in prior_log_probs]
        )
        _validate_shape(prior_mat, n_pos, "prior_log_probs")

    masked_indices: set[int] = set()
    if disallow_internal_cys:
        masked_indices.add(AA_TO_IDX["C"])
    for aa in forbidden_aas:
        aa_up = aa.strip().upper()
        if aa_up not in AA_TO_IDX:
            raise ValueError(f"Unknown amino acid in forbidden_aas: {aa!r}")
        masked_indices.add(AA_TO_IDX[aa_up])
    if len(masked_indices) >= NUM_AA:
        raise ValueError("All 20 amino acids are masked; cannot compute contrastive logits.")

    combined: list[list[float]] = []
    for i in range(n_pos):
        row: list[float] = []
        for a in range(NUM_AA):
            if a in masked_indices:
                row.append(-math.inf)
                continue
            t_val = target_mat[i][a]
            val = t_val
            if wt_mats:
                wt_vals = [wm[i][a] for wm in wt_mats]
                wt_term = max(wt_vals) if wt_agg == "max" else sum(wt_vals) / len(wt_vals)
                val += lambda_wt * (t_val - wt_term) if margin_anchored else -lambda_wt * wt_term
            if mhc_mat is not None:
                mhc_val = mhc_mat[i][a]
                val += (
                    lambda_mhc * (t_val - mhc_val) if margin_anchored else -lambda_mhc * mhc_val
                )
            if prior_mat is not None:
                val += gamma_repertoire * prior_mat[i][a]
            row.append(val)
        combined.append(row)
    return combined


# ---------------------------------------------------------------------------
# Developability & TCRAFT constraint checking + contrastive sampling
# ---------------------------------------------------------------------------


_CDR3_HYDROPHOBIC_AAS: frozenset[str] = frozenset("AVILMFW")
_CDR3_GLY_PRO_AAS: frozenset[str] = frozenset("GP")
_CDR3_FUNCTIONAL_CONTACT_AAS: frozenset[str] = frozenset("DEHKNQRSTYWF")


def compute_cdr3_hydrophobic_fraction(cdr3: str) -> float:
    """Return nonpolar hydrophobic fraction (`A,V,I,L,M,F,W`) of the CDR3 interior."""
    inner = cdr3.strip().upper()[1:-1] if len(cdr3.strip()) >= 3 else cdr3.strip().upper()
    if not inner:
        return 0.0
    return round(sum(1 for aa in inner if aa in _CDR3_HYDROPHOBIC_AAS) / len(inner), 4)


def compute_cdr3_gly_pro_fraction(cdr3: str) -> float:
    """Return Gly/Pro fraction of the CDR3 interior (excluding conserved V/J anchors)."""
    inner = cdr3.strip().upper()[1:-1] if len(cdr3.strip()) >= 3 else cdr3.strip().upper()
    if not inner:
        return 0.0
    return round(sum(1 for aa in inner if aa in _CDR3_GLY_PRO_AAS) / len(inner), 4)


@dataclass(frozen=True)
class DevelopabilityCheck:
    """Result of checking a single CDR3 sequence against TCRAFT and developability rules."""

    cdr3: str
    is_valid_tcraft: bool
    has_internal_cys: bool
    has_nglyc: bool
    has_homopolymer: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    hydrophobic_frac: float = 0.0
    gly_pro_frac: float = 0.0
    has_high_hydrophobicity: bool = False
    is_poly_gly_pro_depleted: bool = False
    soft_liability_motifs: tuple[str, ...] = ()
    soft_liability_count: int = 0

    @property
    def warnings_count(self) -> int:
        return len(self.warnings)

    @property
    def passes_clean(self) -> bool:
        return self.is_valid_tcraft and len(self.warnings) == 0


def filter_developability_and_tcraft(
    cdr3: str,
    *,
    chain: Literal["alpha", "beta"] | None = None,
    v_gene: str | None = None,
    j_gene: str | None = None,
    ref: TCRReference | None = None,
    expected_v_anchor: str | None = None,
    expected_j_anchor: str | None = None,
    min_length: int = 10,
    max_length: int = 18,
    disallow_internal_cys: bool = True,
    disallow_nglyc: bool = True,
    disallow_homopolymer: bool = True,
    max_cdr3b_hydrophobic_frac: float | None = 0.45,
    max_cdr3b_gly_pro_frac: float | None = 0.55,
    min_cdr3b_functional_residues: int = 2,
) -> DevelopabilityCheck:
    """Validate one CDR3 against TCRAFT length/anchor rules and empirical developability filters.

    For `chain == "beta"`, applies two empirically grounded HLA-A*02:01 guards:
    - `HIGH_CDR3B_HYDROPHOBICITY`: nonpolar hydrophobic interior fraction > 0.45
      (enriched in Self-TAA / self-reactive TCRs, Cliff's delta = +0.48, q = 4e-4).
    - `POLY_GLY_PRO_DEPLETED`: Gly/Pro interior fraction > 0.55 or fewer than 2
      polar/charged/aromatic contact residues (rejecting 9ZEP/9ZER/9ZES-style
      non-signaling poly-Gly germline clamps).

    Also tracks soft soluble-biologic chemical degradation motifs (`DEAMIDATION_NG`,
    `DEAMIDATION_NS`, `ISOMERIZATION_DG`) separately in `soft_liability_motifs` and
    `soft_liability_count` without adding them to hard `warnings`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if ref is not None:
        min_length = ref.cdr3_min_length
        max_length = ref.cdr3_max_length
        if expected_v_anchor is None and chain is not None and v_gene is not None:
            expected_v_anchor = ref.expected_v_anchor(chain, v_gene)
        if expected_j_anchor is None and chain is not None and j_gene is not None:
            expected_j_anchor = ref.expected_j_anchor(chain, j_gene)

    if not cdr3:
        errors.append("EMPTY_CDR3")
    else:
        bad_chars = sorted(set(cdr3) - CANONICAL_AMINO_ACIDS)
        if bad_chars:
            errors.append(f"INVALID_CHARS:{''.join(bad_chars)}")
        if not (min_length <= len(cdr3) <= max_length):
            errors.append(f"INVALID_LENGTH:{len(cdr3)}")
        if expected_v_anchor is not None and cdr3[0] != expected_v_anchor:
            errors.append(f"INVALID_V_ANCHOR:{cdr3[0]}!={expected_v_anchor}")
        if expected_j_anchor is not None and cdr3[-1] != expected_j_anchor:
            errors.append(f"INVALID_J_ANCHOR:{cdr3[-1]}!={expected_j_anchor}")

    has_internal_cys = len(cdr3) >= 3 and ("C" in cdr3[1:-1])
    has_nglyc = bool(NGLYC_PATTERN.search(cdr3))
    has_homopolymer = bool(HOMOPOLYMER_PATTERN.search(cdr3))

    cdr3_upper = cdr3.strip().upper()
    soft_motifs: list[str] = []
    for match in DEAMIDATION_PATTERN.finditer(cdr3_upper):
        motif = match.group(0)
        soft_motifs.append("DEAMIDATION_NG" if motif == "NG" else "DEAMIDATION_NS")
    for _match in ISOMERIZATION_PATTERN.finditer(cdr3_upper):
        soft_motifs.append("ISOMERIZATION_DG")

    hydro_frac = compute_cdr3_hydrophobic_fraction(cdr3)
    gp_frac = compute_cdr3_gly_pro_fraction(cdr3)
    inner = cdr3_upper[1:-1] if len(cdr3_upper) >= 3 else cdr3_upper
    n_functional = sum(1 for aa in inner if aa in _CDR3_FUNCTIONAL_CONTACT_AAS)

    has_high_hydro = (
        chain == "beta"
        and max_cdr3b_hydrophobic_frac is not None
        and len(inner) >= 4
        and hydro_frac > max_cdr3b_hydrophobic_frac
    )
    is_poly_gp_depleted = (
        chain == "beta"
        and len(inner) >= 6
        and (
            (max_cdr3b_gly_pro_frac is not None and gp_frac > max_cdr3b_gly_pro_frac)
            or (min_cdr3b_functional_residues > 0 and n_functional < min_cdr3b_functional_residues)
        )
    )

    if has_internal_cys and disallow_internal_cys:
        warnings.append("INTERNAL_CYSTEINE")
    if has_nglyc and disallow_nglyc:
        warnings.append("N_GLYCOSYLATION_MOTIF")
    if has_homopolymer and disallow_homopolymer:
        warnings.append("HOMOPOLYMER_RUN")
    if has_high_hydro:
        warnings.append("HIGH_CDR3B_HYDROPHOBICITY")
    if is_poly_gp_depleted:
        warnings.append("POLY_GLY_PRO_DEPLETED")

    return DevelopabilityCheck(
        cdr3=cdr3,
        is_valid_tcraft=len(errors) == 0,
        has_internal_cys=has_internal_cys,
        has_nglyc=has_nglyc,
        has_homopolymer=has_homopolymer,
        warnings=tuple(warnings),
        errors=tuple(errors),
        hydrophobic_frac=hydro_frac,
        gly_pro_frac=gp_frac,
        has_high_hydrophobicity=has_high_hydro,
        is_poly_gly_pro_depleted=is_poly_gp_depleted,
        soft_liability_motifs=tuple(soft_motifs),
        soft_liability_count=len(soft_motifs),
    )


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    cum = 0.0
    last_nonzero = 0
    for idx, p in enumerate(probs):
        if p > 0.0:
            last_nonzero = idx
            cum += p
            if u <= cum:
                return idx
    return last_nonzero


def _mask_step_for_motifs(
    probs: Sequence[float],
    prefix: str,
    *,
    disallow_nglyc: bool,
    disallow_homopolymer: bool,
) -> Sequence[float]:
    """Zero out amino acids that would immediately create an unwanted motif."""
    if not disallow_nglyc and not disallow_homopolymer:
        return probs
    blocked: set[int] = set()
    if disallow_nglyc and len(prefix) >= 2 and prefix[-2] == "N" and prefix[-1] != "P":
        blocked.add(AA_TO_IDX["S"])
        blocked.add(AA_TO_IDX["T"])
    if (
        disallow_homopolymer
        and len(prefix) >= 3
        and prefix[-1] == prefix[-2] == prefix[-3]
        and prefix[-1] in AA_TO_IDX
    ):
        blocked.add(AA_TO_IDX[prefix[-1]])
    if not blocked:
        return probs
    filtered = [0.0 if i in blocked else p for i, p in enumerate(probs)]
    total = sum(filtered)
    if total <= 0.0:
        return probs
    return [p / total for p in filtered]


def sample_contrastive_cdr3(
    contrastive_logits: Sequence[Sequence[float]],
    n_samples: int,
    *,
    v_anchor: str = "C",
    j_anchor: str = "F",
    temperature: float = 0.2,
    seed: int = 42,
    min_length: int = 10,
    max_length: int = 18,
    disallow_internal_cys: bool = True,
    disallow_nglyc: bool = True,
    disallow_homopolymer: bool = True,
    deduplicate: bool = True,
    max_attempt_factor: int = 25,
    min_attempts: int = 200,
    rng: random.Random | None = None,
) -> list[str]:
    """Sample valid, anchor-locked CDR3 sequences from contrastive interior logits.

    Conserved N-terminal ``v_anchor`` (``C``) and C-terminal ``j_anchor``
    (``F`` or ``W``) are locked 100% verbatim; only the interior slice of length
    ``len(contrastive_logits)`` is sampled.
    """
    if n_samples <= 0:
        return []
    total_len = len(contrastive_logits) + 2
    if not (min_length <= total_len <= max_length):
        raise ValueError(
            f"CDR3 total length {total_len} (interior {len(contrastive_logits)} + 2 anchors) "
            f"must be between {min_length} and {max_length} aa."
        )
    if v_anchor not in CANONICAL_AMINO_ACIDS or j_anchor not in CANONICAL_AMINO_ACIDS:
        raise ValueError(f"Anchors must be canonical amino acids; got {v_anchor!r}, {j_anchor!r}.")

    cys_idx = AA_TO_IDX["C"]
    probs_per_pos = [
        softmax_row(
            [
                -math.inf if (disallow_internal_cys and a == cys_idx) else float(v)
                for a, v in enumerate(row)
            ],
            temperature=temperature,
        )
        for row in contrastive_logits
    ]
    local_rng = rng if rng is not None else random.Random(seed)
    max_attempts = 1 if temperature <= 0.0 else max(min_attempts, n_samples * max_attempt_factor)

    results: list[str] = []
    seen: set[str] = set()
    for _ in range(max_attempts):
        if len(results) >= n_samples:
            break
        chars = [v_anchor]
        prefix = v_anchor
        for pos_probs in probs_per_pos:
            step_probs = _mask_step_for_motifs(
                pos_probs,
                prefix,
                disallow_nglyc=disallow_nglyc,
                disallow_homopolymer=disallow_homopolymer,
            )
            aa = AA_ALPHABET[_sample_categorical(step_probs, local_rng)]
            chars.append(aa)
            prefix += aa
        chars.append(j_anchor)
        seq = "".join(chars)

        if deduplicate and seq in seen:
            continue
        chk = filter_developability_and_tcraft(
            seq,
            expected_v_anchor=v_anchor,
            expected_j_anchor=j_anchor,
            min_length=min_length,
            max_length=max_length,
            disallow_internal_cys=disallow_internal_cys,
            disallow_nglyc=disallow_nglyc,
            disallow_homopolymer=disallow_homopolymer,
        )
        if not chk.passes_clean:
            continue
        seen.add(seq)
        results.append(seq)
    return results


def compute_sequence_mean_ll(
    cdr3_alpha: str,
    cdr3_beta: str,
    alpha_log_probs: Sequence[Sequence[float]],
    beta_log_probs: Sequence[Sequence[float]],
) -> float:
    """Compute mean per-residue log-likelihood over interior CDR3α/β residues."""
    a_int = cdr3_alpha[1:-1]
    b_int = cdr3_beta[1:-1]
    if len(a_int) != len(alpha_log_probs):
        raise ValueError(
            f"CDR3_alpha interior length {len(a_int)} != alpha_log_probs length "
            f"{len(alpha_log_probs)}."
        )
    if len(b_int) != len(beta_log_probs):
        raise ValueError(
            f"CDR3_beta interior length {len(b_int)} != beta_log_probs length "
            f"{len(beta_log_probs)}."
        )
    total = 0.0
    count = 0
    for i, aa in enumerate(a_int):
        total += float(alpha_log_probs[i][AA_TO_IDX[aa]])
        count += 1
    for i, aa in enumerate(b_int):
        total += float(beta_log_probs[i][AA_TO_IDX[aa]])
        count += 1
    return total / count if count else 0.0


# ---------------------------------------------------------------------------
# Structure span helpers & WT JSON parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CDR3ResidueSpan:
    """Designable interior CDR3 residue slice on TCR chain D (alpha) or E (beta)."""

    chain: str
    start_idx: int
    end_idx: int
    v_anchor: str
    j_anchor: str
    template_cdr3: str

    @property
    def interior_length(self) -> int:
        return self.end_idx - self.start_idx


def parse_wt_cifs_json(raw: str) -> dict[str, str]:
    """Parse ``ScaffoldRecord.docked_wt_cifs_json`` (JSON list or dict) into ``{id: path}``."""
    text = (raw or "").strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if isinstance(parsed, Mapping):
        return {str(k): str(v) for k, v in parsed.items() if str(v).strip()}
    if isinstance(parsed, list):
        out: dict[str, str] = {}
        for item in parsed:
            p_str = str(item).strip()
            if p_str:
                out[Path(p_str).stem] = p_str
        return out
    raise ValueError(f"Expected JSON object or list for docked_wt_cifs_json, got {type(parsed)}.")


def locate_cdr3_span(
    chain_seq: str,
    template_cdr3: str,
    chain_id: str,
    v_anchor: str,
    j_anchor: str,
) -> CDR3ResidueSpan:
    """Locate the interior designable CDR3 span inside a full TCR chain sequence."""
    if len(template_cdr3) < 3:
        raise ValueError(f"template_cdr3 too short to expose interior residues: {template_cdr3!r}")
    pos = chain_seq.find(template_cdr3)
    if pos < 0:
        raise ValueError(
            f"Could not locate template CDR3 {template_cdr3!r} inside chain {chain_id} "
            f"(length {len(chain_seq)})."
        )
    return CDR3ResidueSpan(
        chain=chain_id,
        start_idx=pos + 1,
        end_idx=pos + len(template_cdr3) - 1,
        v_anchor=v_anchor,
        j_anchor=j_anchor,
        template_cdr3=template_cdr3,
    )


def _extract_chain_sequences_gemmi(cif_path: Path) -> dict[str, str]:
    import gemmi

    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        raise ValueError(f"Structure contains no models: {cif_path}")
    model = structure[0]
    seqs: dict[str, str] = {}
    for chain in model:
        aa_chars: list[str] = []
        for res in chain:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            aa_chars.append(_THREE_TO_ONE.get(res.name.upper(), "X"))
        if aa_chars:
            seqs[chain.name] = "".join(aa_chars)
    return seqs


def get_cdr3_spans_for_scaffold(
    scaffold: ScaffoldRecord,
    ref: TCRReference,
    *,
    allow_synthetic: bool = True,
) -> tuple[CDR3ResidueSpan, CDR3ResidueSpan]:
    """Return ``(cdr3a_span, cdr3b_span)`` with TCRAFT-locked boundary anchors."""
    va_anchor = ref.expected_v_anchor("alpha", scaffold.v_alpha)
    ja_anchor = ref.expected_j_anchor("alpha", scaffold.j_alpha)
    vb_anchor = ref.expected_v_anchor("beta", scaffold.v_beta)
    jb_anchor = ref.expected_j_anchor("beta", scaffold.j_beta)

    cif_path = Path(scaffold.docked_target_cif) if scaffold.docked_target_cif else None
    if cif_path is not None and cif_path.is_file():
        try:
            chain_seqs = _extract_chain_sequences_gemmi(cif_path)
            if CHAIN_TCR_ALPHA in chain_seqs and CHAIN_TCR_BETA in chain_seqs:
                span_a = locate_cdr3_span(
                    chain_seqs[CHAIN_TCR_ALPHA],
                    scaffold.template_cdr3_alpha,
                    CHAIN_TCR_ALPHA,
                    va_anchor,
                    ja_anchor,
                )
                span_b = locate_cdr3_span(
                    chain_seqs[CHAIN_TCR_BETA],
                    scaffold.template_cdr3_beta,
                    CHAIN_TCR_BETA,
                    vb_anchor,
                    jb_anchor,
                )
                return span_a, span_b
        except ImportError:
            if not allow_synthetic:
                raise
            logger.debug(
                "gemmi unavailable; using synthetic CDR3 spans for %s", scaffold.scaffold_id
            )

    if not allow_synthetic:
        raise FileNotFoundError(
            f"Cannot locate CDR3 spans from missing docked_target_cif: {scaffold.docked_target_cif}"
        )

    span_a = CDR3ResidueSpan(
        chain=CHAIN_TCR_ALPHA,
        start_idx=1,
        end_idx=max(1, scaffold.cdr3a_len - 1),
        v_anchor=va_anchor,
        j_anchor=ja_anchor,
        template_cdr3=scaffold.template_cdr3_alpha,
    )
    span_b = CDR3ResidueSpan(
        chain=CHAIN_TCR_BETA,
        start_idx=1,
        end_idx=max(1, scaffold.cdr3b_len - 1),
        v_anchor=vb_anchor,
        j_anchor=jb_anchor,
        template_cdr3=scaffold.template_cdr3_beta,
    )
    return span_a, span_b


# ---------------------------------------------------------------------------
# Modular backend protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class InverseFoldingScorer(Protocol):
    """Protocol for structure-conditioned inverse-folding CDR3 log-prob scorers."""

    @property
    def engine_name(self) -> str: ...

    def score_cdr3_position_log_probs(
        self,
        cif_path: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> tuple[list[list[float]], list[list[float]]]: ...

    def score_sequence_log_likelihood(
        self,
        cif_path: str,
        cdr3_alpha: str,
        cdr3_beta: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> float: ...


@runtime_checkable
class Physics3DScorer(Protocol):
    """Protocol for 3D physics / holographic interface scorers."""

    @property
    def engine_name(self) -> str: ...

    @property
    def is_proxy(self) -> bool: ...

    def score_complex(
        self,
        cif_path: str,
        cdr3_alpha: str,
        cdr3_beta: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> tuple[float, int]: ...


@runtime_checkable
class RepertoirePrior(Protocol):
    """Protocol for human TCR V(D)J nativeness priors."""

    @property
    def name(self) -> str: ...

    @property
    def is_fallback(self) -> bool: ...

    def positional_log_probs(
        self,
        chain: Literal["alpha", "beta"],
        length: int,
        v_gene: str | None = None,
        j_gene: str | None = None,
    ) -> list[list[float]]: ...

    def score_pair_log_pgen(
        self,
        cdr3_alpha: str,
        cdr3_beta: str,
        v_alpha: str | None = None,
        j_alpha: str | None = None,
        v_beta: str | None = None,
        j_beta: str | None = None,
    ) -> float: ...


@runtime_checkable
class BackboneRemodeler(Protocol):
    """Protocol for pluggable CDR3 loop-length remodeling (e.g. RFdiffusion / BoltzGen)."""

    def remodel_cdr3_backbones(
        self,
        scaffold: ScaffoldRecord,
        target_lengths: Sequence[tuple[int, int]],
    ) -> list[ScaffoldRecord]: ...


# ---------------------------------------------------------------------------
# Inverse-folding backends (LigandMPNN + deterministic CPU mock)
# ---------------------------------------------------------------------------


def _interleaved_cdr3_schedule(
    len_a: int, len_b: int
) -> list[tuple[Literal["alpha", "beta"], int]]:
    """Build deterministic interleaved CDR3α/β interior decoding steps."""
    schedule: list[tuple[Literal["alpha", "beta"], int]] = []
    max_len = max(len_a, len_b)
    for idx in range(max_len):
        if idx < len_a:
            schedule.append(("alpha", idx))
        if idx < len_b:
            schedule.append(("beta", idx))
    return schedule


def _deterministic_logit_row(tag: str, salt: int) -> list[float]:
    digest = hashlib.sha256(f"{tag}:{salt}".encode()).digest()
    vals: list[float] = []
    for i in range(NUM_AA):
        b = digest[i % len(digest)]
        vals.append((b / 255.0 - 0.5) * 4.0)
    return vals


class MockInverseFoldingBackend:
    """Deterministic pure-Python inverse-folding scorer for tests and dry runs."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._cache: dict[tuple[str, int, int], tuple[list[list[float]], list[list[float]]]] = {}

    @property
    def engine_name(self) -> str:
        return "mock_mpnn"

    def score_cdr3_position_log_probs(
        self,
        cif_path: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> tuple[list[list[float]], list[list[float]]]:
        key = (str(cif_path), cdr3a_span.interior_length, cdr3b_span.interior_length)
        if key in self._cache:
            return self._cache[key]

        name_lower = Path(cif_path).name.lower() if cif_path else ""
        # Inject realistic shared HLA baseline + WT/target-specific shifts so
        # contrastive subtraction measurably changes ranked residue preferences.
        is_wt = "wt" in name_lower
        is_mhc_only = "mhc" in name_lower and not is_wt
        shared_tag = "shared_mhc_pocket"

        def _build_chain(chain: str, length: int) -> list[list[float]]:
            rows: list[list[float]] = []
            for i in range(length):
                base = _deterministic_logit_row(f"{shared_tag}:{chain}:{i}", self._seed)
                specific = _deterministic_logit_row(f"{cif_path}:{chain}:{i}", self._seed + 17)
                if is_mhc_only:
                    raw = [b + 0.2 * s for b, s in zip(base, specific, strict=True)]
                elif is_wt:
                    raw = [0.6 * b + 0.9 * s for b, s in zip(base, specific, strict=True)]
                else:
                    raw = [0.5 * b + 1.3 * s for b, s in zip(base, specific, strict=True)]
                # Slightly favor canonical CDR3 loop residues (G, S, Y, A, T, D, Q, R, L)
                for aa, bonus in (
                    ("G", 0.5),
                    ("S", 0.4),
                    ("Y", 0.35),
                    ("A", 0.3),
                    ("T", 0.3),
                    ("L", 0.25),
                    ("R", 0.2),
                    ("D", 0.2),
                    ("Q", 0.2),
                ):
                    raw[AA_TO_IDX[aa]] += bonus
                rows.append(log_softmax_row(raw))
            return rows

        result = (
            _build_chain(cdr3a_span.chain, cdr3a_span.interior_length),
            _build_chain(cdr3b_span.chain, cdr3b_span.interior_length),
        )
        self._cache[key] = result
        return result

    def score_sequence_log_likelihood(
        self,
        cif_path: str,
        cdr3_alpha: str,
        cdr3_beta: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> float:
        alpha_lp, beta_lp = self.score_cdr3_position_log_probs(cif_path, cdr3a_span, cdr3b_span)
        return compute_sequence_mean_ll(cdr3_alpha, cdr3_beta, alpha_lp, beta_lp)

    def sample_joint_contrastive_pairs(
        self,
        target_cifs: Sequence[str],
        wt_cifs: Sequence[str],
        mhc_cif: str | None,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
        n_samples: int,
        *,
        target_weights: Sequence[float] | None = None,
        prior_lp_a: Sequence[Sequence[float]] | None = None,
        prior_lp_b: Sequence[Sequence[float]] | None = None,
        lambda_wt: float = 0.7,
        lambda_mhc: float = 0.4,
        gamma_repertoire: float = 0.25,
        wt_agg: WtAggMode = "max",
        temperature: float = 0.2,
        seed: int = 42,
        margin_anchored: bool = True,
        min_length: int = 10,
        max_length: int = 18,
        disallow_internal_cys: bool = True,
        disallow_nglyc: bool = True,
        disallow_homopolymer: bool = True,
        max_cdr3b_hydrophobic_frac: float | None = 0.45,
        max_cdr3b_gly_pro_frac: float | None = 0.55,
    ) -> list[tuple[str, str]]:
        """Simulate interleaved α+β autoregressive contrastive decoding on CPU."""
        if n_samples <= 0:
            return []
        if not target_cifs:
            raise ValueError("target_cifs must contain at least one structure path.")

        len_a = cdr3a_span.interior_length
        len_b = cdr3b_span.interior_length
        if not (min_length <= len_a + 2 <= max_length):
            raise ValueError(
                f"CDR3 alpha total length {len_a + 2} must be between "
                f"{min_length} and {max_length}."
            )
        if not (min_length <= len_b + 2 <= max_length):
            raise ValueError(
                f"CDR3 beta total length {len_b + 2} must be between {min_length} and {max_length}."
            )

        t_lp_a_list: list[list[list[float]]] = []
        t_lp_b_list: list[list[list[float]]] = []
        for t_cif in target_cifs:
            ta, tb = self.score_cdr3_position_log_probs(t_cif, cdr3a_span, cdr3b_span)
            t_lp_a_list.append(ta)
            t_lp_b_list.append(tb)

        w_lp_a_list: list[list[list[float]]] = []
        w_lp_b_list: list[list[list[float]]] = []
        for w_cif in wt_cifs:
            wa, wb = self.score_cdr3_position_log_probs(w_cif, cdr3a_span, cdr3b_span)
            w_lp_a_list.append(wa)
            w_lp_b_list.append(wb)

        m_lp_a: list[list[float]] | None = None
        m_lp_b: list[list[float]] | None = None
        if mhc_cif:
            m_lp_a, m_lp_b = self.score_cdr3_position_log_probs(mhc_cif, cdr3a_span, cdr3b_span)

        eff_weights = target_weights if len(t_lp_a_list) > 1 else None
        base_a = compute_contrastive_logits(
            t_lp_a_list if len(t_lp_a_list) > 1 else t_lp_a_list[0],
            w_lp_a_list,
            m_lp_a,
            prior_lp_a,
            lambda_wt=lambda_wt,
            lambda_mhc=lambda_mhc,
            gamma_repertoire=gamma_repertoire,
            wt_agg=wt_agg,
            target_weights=eff_weights,
            disallow_internal_cys=disallow_internal_cys,
            normalize_inputs=False,
            margin_anchored=margin_anchored,
        )
        base_b = compute_contrastive_logits(
            t_lp_b_list if len(t_lp_b_list) > 1 else t_lp_b_list[0],
            w_lp_b_list,
            m_lp_b,
            prior_lp_b,
            lambda_wt=lambda_wt,
            lambda_mhc=lambda_mhc,
            gamma_repertoire=gamma_repertoire,
            wt_agg=wt_agg,
            target_weights=eff_weights,
            disallow_internal_cys=disallow_internal_cys,
            normalize_inputs=False,
            margin_anchored=margin_anchored,
        )

        schedule = _interleaved_cdr3_schedule(len_a, len_b)
        rng = random.Random(seed)
        max_attempts = 1 if temperature <= 0.0 else max(300, n_samples * 35)
        results: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        for _ in range(max_attempts):
            if len(results) >= n_samples:
                break
            alpha_chars: list[str] = []
            beta_chars: list[str] = []
            prefix_a = cdr3a_span.v_anchor
            prefix_b = cdr3b_span.v_anchor
            for chain, pos in schedule:
                base_row = base_a[pos] if chain == "alpha" else base_b[pos]
                partner_last = (
                    (beta_chars[-1] if beta_chars else "")
                    if chain == "alpha"
                    else (alpha_chars[-1] if alpha_chars else "")
                )
                # Deterministic mild coupling from the partner loop's most recent residue.
                if partner_last:
                    coupling = _deterministic_logit_row(
                        f"couple:{chain}:{pos}:{partner_last}", self._seed + 31
                    )
                    coupled_row = [
                        (float(bv) + 0.15 * cv if math.isfinite(float(bv)) else -math.inf)
                        for bv, cv in zip(base_row, coupling, strict=True)
                    ]
                else:
                    coupled_row = list(base_row)

                probs = softmax_row(coupled_row, temperature=temperature)
                prefix = prefix_a if chain == "alpha" else prefix_b
                step_probs = _mask_step_for_motifs(
                    probs,
                    prefix,
                    disallow_nglyc=disallow_nglyc,
                    disallow_homopolymer=disallow_homopolymer,
                )
                aa = AA_ALPHABET[_sample_categorical(step_probs, rng)]
                if chain == "alpha":
                    alpha_chars.append(aa)
                    prefix_a += aa
                else:
                    beta_chars.append(aa)
                    prefix_b += aa

            cdr3_a = cdr3a_span.v_anchor + "".join(alpha_chars) + cdr3a_span.j_anchor
            cdr3_b = cdr3b_span.v_anchor + "".join(beta_chars) + cdr3b_span.j_anchor
            pair = (cdr3_a, cdr3_b)
            if pair in seen:
                continue

            chk_a = filter_developability_and_tcraft(
                cdr3_a,
                chain="alpha",
                expected_v_anchor=cdr3a_span.v_anchor,
                expected_j_anchor=cdr3a_span.j_anchor,
                min_length=min_length,
                max_length=max_length,
                disallow_internal_cys=disallow_internal_cys,
                disallow_nglyc=disallow_nglyc,
                disallow_homopolymer=disallow_homopolymer,
            )
            chk_b = filter_developability_and_tcraft(
                cdr3_b,
                chain="beta",
                expected_v_anchor=cdr3b_span.v_anchor,
                expected_j_anchor=cdr3b_span.j_anchor,
                min_length=min_length,
                max_length=max_length,
                disallow_internal_cys=disallow_internal_cys,
                disallow_nglyc=disallow_nglyc,
                disallow_homopolymer=disallow_homopolymer,
                max_cdr3b_hydrophobic_frac=max_cdr3b_hydrophobic_frac,
                max_cdr3b_gly_pro_frac=max_cdr3b_gly_pro_frac,
            )
            if not (chk_a.passes_clean and chk_b.passes_clean):
                continue

            seen.add(pair)
            results.append(pair)
        return results


class LigandMPNNBackend:
    """Modular LigandMPNN wrapper extracting masked CDR3α/β conditional log-probabilities.

    Operates on the canonical 5-chain docked/co-folded `.cif` convention:
    Chain A (HLA heavy), Chain B (β2m), Chain C (peptide), Chain D (TCRα), Chain E (TCRβ).
    Only the interior CDR3α/β positions (between conserved ``C`` and ``F``/``W`` anchors)
    on Chains D and E are marked as designable.
    """

    # LigandMPNN uses the same 20 canonical AA order + 'X' at index 20.
    _LIGANDMPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

    def __init__(
        self,
        weights_dir: str | Path = "/weights/ligandmpnn",
        checkpoint_name: str | None = None,
        model_type: str = "ligand_mpnn",
        device: str | None = None,
        ligandmpnn_repo_dir: str | Path | None = None,
        seed: int = 42,
        use_cache: bool = True,
    ) -> None:
        if model_type not in DEFAULT_MPNN_CHECKPOINTS:
            raise ValueError(
                f"Unsupported model_type={model_type!r}; expected one of "
                f"{sorted(DEFAULT_MPNN_CHECKPOINTS)}."
            )
        self.weights_dir = Path(weights_dir)
        self.model_type = model_type
        self.checkpoint_name = checkpoint_name or DEFAULT_MPNN_CHECKPOINTS[model_type]
        self.device_override = device
        self.ligandmpnn_repo_dir = Path(ligandmpnn_repo_dir) if ligandmpnn_repo_dir else None
        self.seed = seed
        self.use_cache = use_cache
        self._model: Any | None = None
        self._device: Any | None = None
        self._data_utils: Any | None = None
        self._model_utils: Any | None = None
        self._cache: dict[
            tuple[str, int, int, int, int], tuple[list[list[float]], list[list[float]]]
        ] = {}

    @property
    def engine_name(self) -> str:
        return self.model_type.replace("_", "")

    def _resolve_checkpoint(self) -> Path:
        candidates = [
            self.weights_dir / self.checkpoint_name,
            self.weights_dir / "model_params" / self.checkpoint_name,
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"LigandMPNN checkpoint {self.checkpoint_name!r} not found under {self.weights_dir}. "
            "Download weights into /weights/ligandmpnn or pass --weights-dir."
        )

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        import os
        import sys

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for LigandMPNNBackend. Install torch or use --backend mock."
            ) from exc

        repo_dir = self.ligandmpnn_repo_dir
        if repo_dir is None:
            env_repo = os.environ.get("LIGANDMPNN_REPO_DIR")
            if env_repo:
                repo_dir = Path(env_repo)
            elif Path("/opt/LigandMPNN").is_dir():
                repo_dir = Path("/opt/LigandMPNN")
        if repo_dir is not None and repo_dir.is_dir() and str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        try:
            import data_utils  # type: ignore[import-not-found]
            import model_utils  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Could not import LigandMPNN (`model_utils`, `data_utils`). "
                "Set LIGANDMPNN_REPO_DIR or run inside the Modal image "
                "(`modal_apps/tcr_design_gen.py`)."
            ) from exc

        if self._model is None:
            ckpt_path = self._resolve_checkpoint()
            device_str = self.device_override or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device = torch.device(device_str)
            checkpoint = torch.load(str(ckpt_path), map_location=self._device, weights_only=False)
            is_ligand = self.model_type == "ligand_mpnn"
            default_edges = 32 if is_ligand else 48
            k_neighbors = int(checkpoint.get("num_edges", default_edges))
            # Match upstream dauparas/LigandMPNN/run.py lines 68-88:
            # non-ligand checkpoints (soluble_mpnn / protein_mpnn) use atom_context_num=1
            # and disable side-chain atom context.
            atom_context_num = int(checkpoint.get("atom_context_num", 25)) if is_ligand else 1
            model = model_utils.ProteinMPNN(
                node_features=128,
                edge_features=128,
                hidden_dim=128,
                num_encoder_layers=3,
                num_decoder_layers=3,
                k_neighbors=k_neighbors,
                device=self._device,
                model_type=self.model_type,
                atom_context_num=atom_context_num,
                ligand_mpnn_use_side_chain_context=is_ligand,
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self._device)
            model.eval()
            self._model = model
        self._data_utils = data_utils
        self._model_utils = model_utils
        return self._model, self._device, data_utils

    def _convert_cif_to_pdb_and_map(
        self, cif_path: Path, cdr3a_span: CDR3ResidueSpan, cdr3b_span: CDR3ResidueSpan
    ) -> tuple[str, list[str], list[str]]:
        """Convert a 5-chain `.cif` into PDB text and return LigandMPNN residue keys."""
        import tempfile

        try:
            import gemmi
        except ImportError as exc:
            raise ImportError(
                "gemmi is required to parse .cif structures for LigandMPNNBackend."
            ) from exc

        structure = gemmi.read_structure(str(cif_path))
        if len(structure) == 0:
            raise ValueError(f"Structure contains no models: {cif_path}")
        model = structure[0]
        present_chains = {chain.name for chain in model}
        required_chains = {CHAIN_HLA_HEAVY, CHAIN_B2M, CHAIN_TCR_ALPHA, CHAIN_TCR_BETA}
        missing = sorted(required_chains - present_chains)
        if missing:
            raise ValueError(
                f"Structure {cif_path} is missing required chains {missing} "
                f"(found {sorted(present_chains)})."
            )

        def _polymer_res_keys(chain_name: str, span: CDR3ResidueSpan) -> list[str]:
            chain = model.find_chain(chain_name)
            poly_res = [r for r in chain if r.entity_type == gemmi.EntityType.Polymer]
            if span.end_idx > len(poly_res):
                raise ValueError(
                    f"CDR3 span [{span.start_idx}:{span.end_idx}] exceeds chain {chain_name} "
                    f"polymer length {len(poly_res)} in {cif_path}."
                )
            keys: list[str] = []
            for res in poly_res[span.start_idx : span.end_idx]:
                ins = res.seqid.icode.strip() if res.seqid.icode else ""
                keys.append(f"{chain_name}{res.seqid.num}{ins}")
            return keys

        keys_a = _polymer_res_keys(cdr3a_span.chain, cdr3a_span)
        keys_b = _polymer_res_keys(cdr3b_span.chain, cdr3b_span)

        # Remove unrelated waters/junk while keeping HLA, B2M, peptide (if present), and TCR.
        allowed_chains = {
            CHAIN_HLA_HEAVY,
            CHAIN_B2M,
            CHAIN_PEPTIDE,
            CHAIN_TCR_ALPHA,
            CHAIN_TCR_BETA,
        }
        keep_struct = structure.clone()
        keep_model = keep_struct[0]
        for idx in range(len(keep_model) - 1, -1, -1):
            if keep_model[idx].name not in allowed_chains:
                del keep_model[idx]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as tf:
            pdb_path = tf.name
        keep_struct.write_minimal_pdb(pdb_path)
        return pdb_path, keys_a, keys_b

    def score_cdr3_position_log_probs(
        self,
        cif_path: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> tuple[list[list[float]], list[list[float]]]:
        path = Path(cif_path)
        cache_key = (
            str(path.resolve()) if path.exists() else str(cif_path),
            cdr3a_span.start_idx,
            cdr3a_span.end_idx,
            cdr3b_span.start_idx,
            cdr3b_span.end_idx,
        )
        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key]
        if not path.is_file():
            raise FileNotFoundError(f"Structure CIF not found for LigandMPNN scoring: {cif_path}")

        import torch

        model, device, data_utils = self._ensure_loaded()
        pdb_path, keys_a, keys_b = self._convert_cif_to_pdb_and_map(path, cdr3a_span, cdr3b_span)
        try:
            protein_dict, _, _, icodes, _ = data_utils.parse_PDB(
                pdb_path,
                device=device,
                chains=[],
                parse_all_atoms=self.model_type == "ligand_mpnn",
                parse_atoms_with_zero_occupancy=False,
            )
            encoded_residues = [
                f"{protein_dict['chain_letters'][idx]}{int(protein_dict['R_idx'][idx])}{icodes[idx]}"
                for idx in range(len(protein_dict["R_idx"]))
            ]
            res_to_pos = {k: idx for idx, k in enumerate(encoded_residues)}
            design_set = set(keys_a) | set(keys_b)

            # Mask ONLY interior CDR3α/β residues on Chains D & E (1 = designable, 0 = fixed).
            chain_mask = torch.tensor(
                [1.0 if k in design_set else 0.0 for k in encoded_residues],
                dtype=torch.float32,
                device=device,
            )
            protein_dict["chain_mask"] = chain_mask

            feature_dict = data_utils.featurize(
                protein_dict,
                cutoff_for_score=8.0,
                use_atom_context=self.model_type == "ligand_mpnn",
                number_of_ligand_atoms=25,
                model_type=self.model_type,
            )
            # Mask native template CDR3 residue identities so epitope template biases do not leak.
            n_res = len(encoded_residues)
            s_masked = feature_dict["S"].clone()
            for idx in range(n_res):
                if chain_mask[idx] == 1.0:
                    s_masked[:, idx] = 20  # 'X'
            feature_dict["S"] = s_masked

            n_order_samples = 4
            feature_dict["batch_size"] = n_order_samples
            feature_dict["symmetry_residues"] = [[]]
            # Random decoding orders with fixed seed over designable positions.
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            randn = torch.randn([n_order_samples, n_res], generator=gen, device=device)
            feature_dict["randn"] = randn

            with torch.no_grad():
                output = model.score(feature_dict, use_sequence=True)
            lp = output["log_probs"]
            log_probs_tensor = (
                torch.logsumexp(lp, dim=0) - math.log(lp.shape[0])
            ).detach().cpu()  # [L, 21]

            def _extract_span(keys: list[str]) -> list[list[float]]:
                rows: list[list[float]] = []
                for k in keys:
                    if k not in res_to_pos:
                        raise KeyError(
                            f"CDR3 residue key {k!r} missing after LigandMPNN PDB parse of "
                            f"{cif_path}."
                        )
                    vec_20 = [float(log_probs_tensor[res_to_pos[k], a]) for a in range(NUM_AA)]
                    rows.append(log_softmax_row(vec_20))
                return rows

            result = (_extract_span(keys_a), _extract_span(keys_b))
        finally:
            Path(pdb_path).unlink(missing_ok=True)

        if self.use_cache:
            self._cache[cache_key] = result
        return result

    def score_sequence_log_likelihood(
        self,
        cif_path: str,
        cdr3_alpha: str,
        cdr3_beta: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> float:
        alpha_lp, beta_lp = self.score_cdr3_position_log_probs(cif_path, cdr3a_span, cdr3b_span)
        return compute_sequence_mean_ll(cdr3_alpha, cdr3_beta, alpha_lp, beta_lp)

    def _encode_fixed_twin(
        self,
        cif_path: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
        schedule: Sequence[tuple[Literal["alpha", "beta"], int]],
    ) -> dict[str, Any]:
        """Encode one twin CIF once and run Phase 1 fixed-residue decoding at B=1."""
        import torch

        path = Path(cif_path)
        if not path.is_file():
            raise FileNotFoundError(f"Structure CIF not found for LigandMPNN decoding: {cif_path}")

        model, device, data_utils = self._ensure_loaded()
        cat_neighbors_nodes = self._model_utils.cat_neighbors_nodes
        is_ligand = self.model_type == "ligand_mpnn"

        pdb_path, keys_a, keys_b = self._convert_cif_to_pdb_and_map(path, cdr3a_span, cdr3b_span)
        try:
            protein_dict, _, _, icodes, _ = data_utils.parse_PDB(
                pdb_path,
                device=device,
                chains=[],
                parse_all_atoms=is_ligand,
                parse_atoms_with_zero_occupancy=False,
            )
            encoded_residues = [
                f"{protein_dict['chain_letters'][idx]}{int(protein_dict['R_idx'][idx])}{icodes[idx]}"
                for idx in range(len(protein_dict["R_idx"]))
            ]
            res_to_pos = {k: idx for idx, k in enumerate(encoded_residues)}
            design_set = set(keys_a) | set(keys_b)

            chain_mask = torch.tensor(
                [1.0 if k in design_set else 0.0 for k in encoded_residues],
                dtype=torch.float32,
                device=device,
            )
            protein_dict["chain_mask"] = chain_mask

            feature_dict = data_utils.featurize(
                protein_dict,
                cutoff_for_score=8.0,
                use_atom_context=is_ligand,
                number_of_ligand_atoms=25,
                model_type=self.model_type,
            )
            n_res = len(encoded_residues)

            # Map synchronized interleaved (chain, offset) schedule onto this twin's indices.
            design_indices: list[int] = []
            for chain, offset in schedule:
                key = keys_a[offset] if chain == "alpha" else keys_b[offset]
                if key not in res_to_pos:
                    raise KeyError(
                        f"CDR3 residue key {key!r} missing after LigandMPNN PDB parse of "
                        f"{cif_path}."
                    )
                design_indices.append(res_to_pos[key])
            design_pos_set = set(design_indices)
            fixed_indices = [idx for idx in range(n_res) if idx not in design_pos_set]

            # Mask native template CDR3 identities so epitope template biases cannot leak.
            s_true = feature_dict["S"].clone()
            for idx in design_indices:
                s_true[:, idx] = 20  # 'X'
            feature_dict["S"] = s_true
            feature_dict["batch_size"] = 1
            feature_dict["symmetry_residues"] = [[]]
            feature_dict["randn"] = torch.zeros([1, n_res], device=device)

            with torch.no_grad():
                h_v, h_e, e_idx = model.encode(feature_dict)
                h_v = h_v[:1]
                h_e = h_e[:1]
                e_idx = e_idx[:1]
                mask = feature_dict["mask"][:1].float()
                s_true = s_true[:1].long()

                # Build exact causal decoding order: all fixed positions first, then
                # synchronized interleaved CDR3α+β interior positions.
                order_list = fixed_indices + design_indices
                decoding_order = torch.tensor([order_list], dtype=torch.long, device=device)
                mask_size = e_idx.shape[1]
                perm = torch.nn.functional.one_hot(decoding_order, num_classes=mask_size).float()
                tri_strict = 1.0 - torch.triu(
                    torch.ones(mask_size, mask_size, device=device, dtype=torch.float32)
                )
                order_mask_backward = torch.einsum("ij,biq,bjp->bqp", tri_strict, perm, perm)
                mask_attend = torch.gather(order_mask_backward, 2, e_idx).unsqueeze(-1)
                mask_1d = mask.view([1, mask_size, 1, 1])
                mask_bw = mask_1d * mask_attend
                mask_fw = mask_1d * (1.0 - mask_attend)

                h_s = torch.zeros_like(h_v)
                s_seq = torch.zeros((1, mask_size), dtype=torch.long, device=device)
                h_v_stack = [h_v] + [
                    torch.zeros_like(h_v, device=device) for _ in model.decoder_layers
                ]

                h_ex_encoder = cat_neighbors_nodes(torch.zeros_like(h_s), h_e, e_idx)
                h_exv_encoder = cat_neighbors_nodes(h_v, h_ex_encoder, e_idx)
                h_exv_encoder_fw = mask_fw * h_exv_encoder

                # Phase 1: Decode all fixed residues once at B=1 (mathematically identical
                # to running at full batch size B since fixed context is shared, and ~B× faster).
                for pos in fixed_indices:
                    e_idx_t = e_idx[:, pos : pos + 1, :]
                    h_e_t = h_e[:, pos : pos + 1, :, :]
                    h_es_t = cat_neighbors_nodes(h_s, h_e_t, e_idx_t)
                    h_exv_enc_t = h_exv_encoder_fw[:, pos : pos + 1, :, :]
                    mask_t = mask[:, pos : pos + 1]
                    mask_bw_t = mask_bw[:, pos : pos + 1, :, :]
                    for layer_idx, layer in enumerate(model.decoder_layers):
                        h_esv_dec_t = cat_neighbors_nodes(h_v_stack[layer_idx], h_es_t, e_idx_t)
                        h_v_t = h_v_stack[layer_idx][:, pos : pos + 1, :]
                        h_esv_t = mask_bw_t * h_esv_dec_t + h_exv_enc_t
                        h_v_stack[layer_idx + 1][:, pos : pos + 1, :] = layer(
                            h_v_t, h_esv_t, mask_V=mask_t
                        )
                    s_t = s_true[:, pos]
                    s_seq[:, pos] = s_t
                    h_s[:, pos, :] = model.W_s(s_t)

            return {
                "h_v_stack_1": h_v_stack,
                "h_s_1": h_s,
                "s_1": s_seq,
                "h_e_1": h_e,
                "e_idx_1": e_idx,
                "mask_1": mask,
                "mask_bw_1": mask_bw,
                "h_exv_encoder_fw_1": h_exv_encoder_fw,
                "design_indices": design_indices,
            }
        finally:
            Path(pdb_path).unlink(missing_ok=True)

    def sample_joint_contrastive_pairs(
        self,
        target_cifs: Sequence[str],
        wt_cifs: Sequence[str],
        mhc_cif: str | None,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
        n_samples: int,
        *,
        target_weights: Sequence[float] | None = None,
        prior_lp_a: Sequence[Sequence[float]] | None = None,
        prior_lp_b: Sequence[Sequence[float]] | None = None,
        lambda_wt: float = 0.7,
        lambda_mhc: float = 0.4,
        gamma_repertoire: float = 0.25,
        wt_agg: WtAggMode = "max",
        temperature: float = 0.2,
        seed: int = 42,
        margin_anchored: bool = True,
        min_length: int = 10,
        max_length: int = 18,
        disallow_internal_cys: bool = True,
        disallow_nglyc: bool = True,
        disallow_homopolymer: bool = True,
        max_cdr3b_hydrophobic_frac: float | None = 0.45,
        max_cdr3b_gly_pro_frac: float | None = 0.55,
    ) -> list[tuple[str, str]]:
        """Jointly decode CDR3α+β via synchronized multi-twin autoregressive contrastive steps.

        Each unique CIF across target, WT, and MHC-only twins is encoded once and decoded
        through its fixed residues at batch size ``B=1`` (Phase 1). Phase 2 expands only the
        mutable decoder buffers to batch size ``B`` (keeping 4D encoder tensors at ``B=1`` with
        zero-copy ``.expand`` slicing) and steps through interleaved CDR3α/β interior positions
        so the α–β loop interface co-adapts step-by-step under contrastive subtraction.
        """
        if n_samples <= 0:
            return []
        if not target_cifs:
            raise ValueError("target_cifs must contain at least one structure path.")
        if wt_agg not in {"max", "mean"}:
            raise ValueError(f"Unsupported wt_agg={wt_agg!r}; expected 'max' or 'mean'.")

        len_a = cdr3a_span.interior_length
        len_b = cdr3b_span.interior_length
        if not (min_length <= len_a + 2 <= max_length):
            raise ValueError(
                f"CDR3 alpha total length {len_a + 2} must be between "
                f"{min_length} and {max_length}."
            )
        if not (min_length <= len_b + 2 <= max_length):
            raise ValueError(
                f"CDR3 beta total length {len_b + 2} must be between {min_length} and {max_length}."
            )

        import torch

        model, device, _ = self._ensure_loaded()
        cat_neighbors_nodes = self._model_utils.cat_neighbors_nodes

        if target_weights is None:
            norm_t_weights = [1.0 / len(target_cifs)] * len(target_cifs)
        else:
            if len(target_weights) != len(target_cifs):
                raise ValueError(
                    f"target_weights length ({len(target_weights)}) must match "
                    f"target_cifs length ({len(target_cifs)})."
                )
            w_sum = sum(float(w) for w in target_weights)
            if w_sum <= 0.0:
                raise ValueError("target_weights must sum to a positive value.")
            norm_t_weights = [float(w) / w_sum for w in target_weights]

        schedule = _interleaved_cdr3_schedule(len_a, len_b)
        active_mhc = mhc_cif if (mhc_cif and Path(mhc_cif).is_file()) else None

        # Encode every unique CIF ONCE and run Phase 1 (fixed residues at B=1).
        unique_cifs: list[str] = []
        for c in (*target_cifs, *wt_cifs, *((active_mhc,) if active_mhc else ())):
            if c not in unique_cifs:
                unique_cifs.append(c)

        twin_states: dict[str, dict[str, Any]] = {
            c: self._encode_fixed_twin(c, cdr3a_span, cdr3b_span, schedule) for c in unique_cifs
        }

        prior_a_t = (
            torch.tensor(prior_lp_a, dtype=torch.float32, device=device)
            if prior_lp_a is not None
            else None
        )
        prior_b_t = (
            torch.tensor(prior_lp_b, dtype=torch.float32, device=device)
            if prior_lp_b is not None
            else None
        )

        # Oversample in parallel in capped batches so L4 VRAM stays tiny (<1 GB).
        if temperature <= 0.0:
            batch_size = 1
            max_waves = 1
        else:
            batch_size = min(160, max(n_samples * 3, 64))
            max_waves = 3

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        cys_idx = AA_TO_IDX["C"]
        s_idx = AA_TO_IDX["S"]
        t_idx = AA_TO_IDX["T"]

        results: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        with torch.no_grad():
            for _wave in range(max_waves):
                if len(results) >= n_samples:
                    break
                added_in_wave = 0

                # Allocate mutable decoder buffers per unique CIF at batch size B.
                # 4D encoder tensors remain at B=1 and are slice-expanded with zero copy.
                buffers: dict[str, dict[str, Any]] = {}
                for c, st in twin_states.items():
                    buffers[c] = {
                        "h_v_stack": [
                            hv.repeat(batch_size, 1, 1).clone() for hv in st["h_v_stack_1"]
                        ],
                        "h_s": st["h_s_1"].repeat(batch_size, 1, 1).clone(),
                        "s_seq": st["s_1"].repeat(batch_size, 1).clone(),
                    }

                chosen_a: list[list[str]] = [[""] * len_a for _ in range(batch_size)]
                chosen_b: list[list[str]] = [[""] * len_b for _ in range(batch_size)]

                for step_k, (chain, offset) in enumerate(schedule):
                    # One forward decoder step per unique twin at its mapped residue index.
                    twin_lps: dict[str, Any] = {}
                    for c, st in twin_states.items():
                        buf = buffers[c]
                        pos = st["design_indices"][step_k]
                        e_idx_t = st["e_idx_1"][:, pos : pos + 1, :].expand(batch_size, -1, -1)
                        h_e_t = st["h_e_1"][:, pos : pos + 1, :, :].expand(batch_size, -1, -1, -1)
                        h_es_t = cat_neighbors_nodes(buf["h_s"], h_e_t, e_idx_t)
                        h_exv_enc_t = st["h_exv_encoder_fw_1"][:, pos : pos + 1, :, :].expand(
                            batch_size, -1, -1, -1
                        )
                        mask_t = st["mask_1"][:, pos : pos + 1].expand(batch_size, -1)
                        mask_bw_t = st["mask_bw_1"][:, pos : pos + 1, :, :].expand(
                            batch_size, -1, -1, -1
                        )
                        h_v_stack = buf["h_v_stack"]
                        for layer_idx, layer in enumerate(model.decoder_layers):
                            h_esv_dec_t = cat_neighbors_nodes(h_v_stack[layer_idx], h_es_t, e_idx_t)
                            h_v_t = h_v_stack[layer_idx][:, pos : pos + 1, :]
                            h_esv_t = mask_bw_t * h_esv_dec_t + h_exv_enc_t
                            h_v_stack[layer_idx + 1][:, pos : pos + 1, :] = layer(
                                h_v_t, h_esv_t, mask_V=mask_t
                            )
                        h_v_final = h_v_stack[-1][:, pos, :]
                        logits_21 = model.W_out(h_v_final)
                        twin_lps[c] = torch.log_softmax(logits_21[:, :NUM_AA], dim=-1)

                    # Contrastive logit combination matching compute_contrastive_logits().
                    ll_t = torch.zeros((batch_size, NUM_AA), dtype=torch.float32, device=device)
                    for t_cif, t_w in zip(target_cifs, norm_t_weights, strict=True):
                        ll_t = ll_t + t_w * twin_lps[t_cif]

                    combined = ll_t.clone()
                    if wt_cifs:
                        wt_stack = torch.stack([twin_lps[w_cif] for w_cif in wt_cifs], dim=0)
                        wt_term = (
                            wt_stack.max(dim=0).values if wt_agg == "max" else wt_stack.mean(dim=0)
                        )
                        if margin_anchored:
                            combined = combined + lambda_wt * (ll_t - wt_term)
                        else:
                            combined = combined - lambda_wt * wt_term

                    if active_mhc is not None:
                        mhc_lp = twin_lps[active_mhc]
                        if margin_anchored:
                            combined = combined + lambda_mhc * (ll_t - mhc_lp)
                        else:
                            combined = combined - lambda_mhc * mhc_lp

                    prior_t = prior_a_t if chain == "alpha" else prior_b_t
                    if prior_t is not None and gamma_repertoire != 0.0:
                        combined = combined + gamma_repertoire * prior_t[offset].unsqueeze(0)

                    # Hard motif & cysteine masks per sample.
                    if disallow_internal_cys:
                        combined[:, cys_idx] = float("-inf")

                    if disallow_nglyc or disallow_homopolymer:
                        chosen_chain = chosen_a if chain == "alpha" else chosen_b
                        v_anch = cdr3a_span.v_anchor if chain == "alpha" else cdr3b_span.v_anchor
                        for b_idx in range(batch_size):
                            row_seq = chosen_chain[b_idx]
                            prev_seq = v_anch + "".join(row_seq[:offset])
                            blocked: list[int] = []
                            if (
                                disallow_nglyc
                                and len(prev_seq) >= 2
                                and prev_seq[-2] == "N"
                                and prev_seq[-1] != "P"
                            ):
                                blocked.extend((s_idx, t_idx))
                            if (
                                disallow_homopolymer
                                and len(prev_seq) >= 3
                                and prev_seq[-1] == prev_seq[-2] == prev_seq[-3]
                                and prev_seq[-1] in AA_TO_IDX
                            ):
                                b_aa = AA_TO_IDX[prev_seq[-1]]
                                if b_aa not in blocked:
                                    blocked.append(b_aa)
                            if blocked:
                                prev_vals = combined[b_idx, blocked].clone()
                                combined[b_idx, blocked] = float("-inf")
                                if not torch.isfinite(combined[b_idx]).any():
                                    combined[b_idx, blocked] = prev_vals

                    if temperature <= 0.0:
                        aa_idx = torch.argmax(combined, dim=-1)
                    else:
                        probs = torch.softmax(combined / temperature, dim=-1)
                        aa_idx = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

                    aa_embed = model.W_s(aa_idx)
                    for c, st in twin_states.items():
                        buf = buffers[c]
                        pos = st["design_indices"][step_k]
                        buf["s_seq"][:, pos] = aa_idx
                        buf["h_s"][:, pos, :] = aa_embed

                    aa_indices_cpu = aa_idx.detach().cpu().tolist()
                    target_store = chosen_a if chain == "alpha" else chosen_b
                    for b_idx, a_i in enumerate(aa_indices_cpu):
                        target_store[b_idx][offset] = AA_ALPHABET[int(a_i)]

                # Validate and deduplicate sampled pairs.
                for b_idx in range(batch_size):
                    if len(results) >= n_samples:
                        break
                    cdr3_a = cdr3a_span.v_anchor + "".join(chosen_a[b_idx]) + cdr3a_span.j_anchor
                    cdr3_b = cdr3b_span.v_anchor + "".join(chosen_b[b_idx]) + cdr3b_span.j_anchor
                    pair = (cdr3_a, cdr3_b)
                    if pair in seen:
                        continue

                    chk_a = filter_developability_and_tcraft(
                        cdr3_a,
                        chain="alpha",
                        expected_v_anchor=cdr3a_span.v_anchor,
                        expected_j_anchor=cdr3a_span.j_anchor,
                        min_length=min_length,
                        max_length=max_length,
                        disallow_internal_cys=disallow_internal_cys,
                        disallow_nglyc=disallow_nglyc,
                        disallow_homopolymer=disallow_homopolymer,
                    )
                    chk_b = filter_developability_and_tcraft(
                        cdr3_b,
                        chain="beta",
                        expected_v_anchor=cdr3b_span.v_anchor,
                        expected_j_anchor=cdr3b_span.j_anchor,
                        min_length=min_length,
                        max_length=max_length,
                        disallow_internal_cys=disallow_internal_cys,
                        disallow_nglyc=disallow_nglyc,
                        disallow_homopolymer=disallow_homopolymer,
                        max_cdr3b_hydrophobic_frac=max_cdr3b_hydrophobic_frac,
                        max_cdr3b_gly_pro_frac=max_cdr3b_gly_pro_frac,
                    )
                    if not (chk_a.passes_clean and chk_b.passes_clean):
                        continue
                    seen.add(pair)
                    results.append(pair)
                    added_in_wave += 1

                if added_in_wave == 0:
                    break

        return results


# ---------------------------------------------------------------------------
# Physics 3D scorer (Hermes wrapper + lightweight contact/electrostatic proxy)
# ---------------------------------------------------------------------------


def _sequence_interface_proxy(
    cif_path: str,
    cdr3_alpha: str,
    cdr3_beta: str,
    peptide_seq: str | None = None,
) -> tuple[float, int]:
    """Lightweight deterministic contact/electrostatic/clash score without 3D libraries."""
    a_int = cdr3_alpha[1:-1] if len(cdr3_alpha) >= 3 else cdr3_alpha
    b_int = cdr3_beta[1:-1] if len(cdr3_beta) >= 3 else cdr3_beta
    loop = a_int + b_int

    if peptide_seq and len(peptide_seq) >= 5:
        pep_core = peptide_seq[3:-1]
    else:
        # Derive deterministic pseudo-peptide context from the conformer filename.
        digest = hashlib.sha256(Path(cif_path).name.encode()).digest()
        pep_core = "".join(AA_ALPHABET[b % NUM_AA] for b in digest[:5])

    cdr_charge = sum(_AA_CHARGE.get(aa, 0.0) for aa in loop)
    pep_charge = sum(_AA_CHARGE.get(aa, 0.0) for aa in pep_core)
    electrostatic = -0.35 * abs(cdr_charge + pep_charge)

    cdr_hydro = sum(_AA_HYDROPHOBICITY.get(aa, 0.0) for aa in loop) / max(1, len(loop))
    pep_hydro = sum(_AA_HYDROPHOBICITY.get(aa, 0.0) for aa in pep_core) / max(1, len(pep_core))
    hydro_pack = -0.6 * abs(cdr_hydro - pep_hydro)

    # Approximate contact complementarity using residue volume vs peptide core bulk.
    avg_vol = sum(_AA_VOLUME.get(aa, 130.0) for aa in loop) / max(1, len(loop))
    pep_vol = sum(_AA_VOLUME.get(aa, 130.0) for aa in pep_core) / max(1, len(pep_core))
    total_bulk = avg_vol + pep_vol
    clashes = int(max(0, round((total_bulk - 295.0) / 25.0)))
    contact_bonus = -0.02 * abs(total_bulk - 255.0)

    # Mild aromatic packing bonus when peptide core contains F/Y/W.
    pep_arom = sum(1 for aa in pep_core if aa in "FYW")
    cdr_arom = sum(1 for aa in loop if aa in "FYW")
    arom_bonus = 0.25 * min(pep_arom, cdr_arom)

    # Deterministic conformer-specific term so WT vs target conformers separate cleanly.
    h_bytes = hashlib.sha256(f"{Path(cif_path).name}:{cdr3_alpha}:{cdr3_beta}".encode()).digest()
    conf_jitter = (h_bytes[0] / 255.0 - 0.5) * 0.4

    score = electrostatic + hydro_pack + contact_bonus + arom_bonus + conf_jitter - 0.5 * clashes
    return (round(score, 6), clashes)


class HermesBackend:
    """Modular wrapper for `StatPhysBio/hermes` SO(3)-equivariant 3D holographic scoring.

    Falls back cleanly to a lightweight contact/electrostatic/clash proxy when
    `hermes` (or its weights under ``weights_dir``) is not installed locally,
    explicitly setting ``is_proxy=True`` and ``engine_name="contact_electrostatic_proxy"``.
    """

    def __init__(
        self,
        weights_dir: str | Path = "/weights/hermes",
        model_name: str = "hermes_py_050",
        use_hermes: bool = True,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.model_name = model_name
        self._hermes_scorer: Any | None = None
        self._using_hermes = False
        self._peptide_cache: dict[str, str] = {}
        self._struct_proxy_cache: dict[str, tuple[float, int, float]] = {}

        if use_hermes:
            self._try_init_hermes()

    def _try_init_hermes(self) -> None:
        try:
            import hermes  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("hermes package not installed; using contact/electrostatic proxy.")
            return
        if not self.weights_dir.is_dir():
            logger.debug(
                "hermes weights directory %s not found; using contact/electrostatic proxy.",
                self.weights_dir,
            )
            return
        try:
            loader = getattr(hermes, "load_model", None)
            if callable(loader):
                self._hermes_scorer = loader(self.model_name, model_dir=str(self.weights_dir))
                self._using_hermes = True
        except Exception as exc:  # pragma: no cover - depends on external hermes release
            logger.warning("Failed to initialize hermes (%s); falling back to proxy.", exc)
            self._using_hermes = False

    @property
    def engine_name(self) -> str:
        return "hermes" if self._using_hermes else "contact_electrostatic_proxy"

    @property
    def is_proxy(self) -> bool:
        return not self._using_hermes

    def _extract_structure_context(self, cif_path: str) -> tuple[str | None, float, int]:
        """Extract peptide sequence, local interface contact score, and backbone clashes."""
        if cif_path in self._struct_proxy_cache:
            base_score, base_clashes = self._struct_proxy_cache[cif_path][:2]
            return self._peptide_cache.get(cif_path), base_score, base_clashes

        p = Path(cif_path)
        if not p.is_file():
            return None, 0.0, 0

        try:
            import gemmi
        except ImportError:
            return None, 0.0, 0

        try:
            structure = gemmi.read_structure(str(p))
            if len(structure) == 0:
                return None, 0.0, 0
            model = structure[0]
            pep_chain = model.find_chain(CHAIN_PEPTIDE)
            pep_seq = None
            pep_ca_positions = []
            if pep_chain is not None:
                pep_res = [r for r in pep_chain if r.entity_type == gemmi.EntityType.Polymer]
                pep_seq = "".join(_THREE_TO_ONE.get(r.name.upper(), "X") for r in pep_res)
                for r in pep_res:
                    atom = r.find_atom("CA", "*")
                    if atom is not None:
                        pep_ca_positions.append(atom.pos)
            if pep_seq:
                self._peptide_cache[cif_path] = pep_seq

            tcr_ca_positions = []
            for cname in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA):
                tchain = model.find_chain(cname)
                if tchain is None:
                    continue
                for r in tchain:
                    if r.entity_type != gemmi.EntityType.Polymer:
                        continue
                    atom = r.find_atom("CA", "*")
                    if atom is not None:
                        tcr_ca_positions.append(atom.pos)

            contacts = 0
            clashes = 0
            for pp in pep_ca_positions:
                for tp in tcr_ca_positions:
                    d = pp.dist(tp)
                    if d < 3.8:
                        clashes += 1
                    elif d <= 8.0:
                        contacts += 1
            base_score = 0.05 * contacts - 0.5 * clashes
            self._struct_proxy_cache[cif_path] = (base_score, clashes, float(contacts))
            return pep_seq, base_score, clashes
        except Exception as exc:
            logger.debug("Proxy gemmi parse skipped for %s: %s", cif_path, exc)
            return None, 0.0, 0

    def score_complex(
        self,
        cif_path: str,
        cdr3_alpha: str,
        cdr3_beta: str,
        cdr3a_span: CDR3ResidueSpan,
        cdr3b_span: CDR3ResidueSpan,
    ) -> tuple[float, int]:
        if self._using_hermes and self._hermes_scorer is not None:  # pragma: no cover
            # Invoke StatPhysBio/hermes scorer on the 5-chain complex with designed CDR3s.
            score_fn = getattr(self._hermes_scorer, "score_mutation_set", None) or getattr(
                self._hermes_scorer, "score", None
            )
            if callable(score_fn):
                res = score_fn(
                    cif_path,
                    mutations={
                        cdr3a_span.chain: (cdr3a_span.start_idx, cdr3_alpha[1:-1]),
                        cdr3b_span.chain: (cdr3b_span.start_idx, cdr3_beta[1:-1]),
                    },
                )
                if isinstance(res, Mapping):
                    return float(res.get("score", 0.0)), int(res.get("clashes", 0))
                return float(res), 0

        pep_seq, geom_bonus, geom_clashes = self._extract_structure_context(cif_path)
        seq_score, seq_clashes = _sequence_interface_proxy(
            cif_path, cdr3_alpha, cdr3_beta, peptide_seq=pep_seq
        )
        return round(seq_score + geom_bonus, 6), geom_clashes + seq_clashes


# ---------------------------------------------------------------------------
# Repertoire nativeness prior (OLGA + canonical human CDR3 junction fallback)
# ---------------------------------------------------------------------------


def _build_canonical_junction_log_probs(
    chain: Literal["alpha", "beta"],
    interior_len: int,
) -> list[list[float]]:
    base = _ALPHA_GENERAL_WEIGHTS if chain == "alpha" else _BETA_GENERAL_WEIGHTS
    n_boost = _ALPHA_NTERM_BOOST if chain == "alpha" else _BETA_NTERM_BOOST
    c_boost = _ALPHA_CTERM_BOOST if chain == "alpha" else _BETA_CTERM_BOOST

    rows: list[list[float]] = []
    for i in range(interior_len):
        raw: list[float] = []
        for aa in AA_ALPHABET:
            w = base[aa]
            if i <= 1:
                w *= n_boost.get(aa, 1.0)
            if i >= max(0, interior_len - 2):
                w *= c_boost.get(aa, 1.0)
            raw.append(math.log(max(w, 1e-6)))
        rows.append(log_softmax_row(raw))
    return rows


class VDJNativenessPrior:
    """Human TCR V(D)J nativeness prior backed by OLGA when installed.

    Uses ``olga`` ``P_gen`` for sequence-level ``vdj_log_pgen`` scoring when
    available, and falls back cleanly to a canonical human CDR3 junctional
    log-likelihood model otherwise (never crashing on minimal environments).
    """

    def __init__(
        self,
        use_olga: bool = True,
        olga_models_dir: str | Path | None = None,
    ) -> None:
        self.olga_models_dir = Path(olga_models_dir) if olga_models_dir is not None else None
        self._olga_alpha: Any | None = None
        self._olga_beta: Any | None = None
        self._using_olga = False
        if use_olga:
            self._try_init_olga()

    def _try_init_olga(self) -> None:
        try:
            import olga.generation_probability as pgen  # type: ignore[import-not-found]
            import olga.load_model as load_model  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("olga package not installed; using canonical CDR3 junction prior.")
            return

        try:
            if self.olga_models_dir is not None:
                models_root = self.olga_models_dir
            else:
                import olga  # type: ignore[import-not-found]

                models_root = Path(olga.__file__).resolve().parent / "default_models"

            alpha_dir = models_root / "human_T_alpha"
            genomic_a = load_model.GenomicDataVJ()
            genomic_a.load_igor_genomic_data(
                str(alpha_dir / "model_params.txt"),
                str(alpha_dir / "V_gene_CDR3_anchors.csv"),
                str(alpha_dir / "J_gene_CDR3_anchors.csv"),
            )
            gen_a = load_model.GenerativeModelVJ()
            gen_a.load_and_process_igor_model(str(alpha_dir / "model_marginals.txt"))
            self._olga_alpha = pgen.GenerationProbabilityVJ(gen_a, genomic_a)

            beta_dir = models_root / "human_T_beta"
            genomic_b = load_model.GenomicDataVDJ()
            genomic_b.load_igor_genomic_data(
                str(beta_dir / "model_params.txt"),
                str(beta_dir / "V_gene_CDR3_anchors.csv"),
                str(beta_dir / "J_gene_CDR3_anchors.csv"),
            )
            gen_b = load_model.GenerativeModelVDJ()
            gen_b.load_and_process_igor_model(str(beta_dir / "model_marginals.txt"))
            self._olga_beta = pgen.GenerationProbabilityVDJ(gen_b, genomic_b)
            self._using_olga = True
        except Exception as exc:  # pragma: no cover - depends on external olga data files
            logger.warning("Failed to initialize OLGA models (%s); using fallback prior.", exc)
            self._using_olga = False

    @property
    def name(self) -> str:
        return "olga" if self._using_olga else "canonical_junction_prior"

    @property
    def is_fallback(self) -> bool:
        return not self._using_olga

    def positional_log_probs(
        self,
        chain: Literal["alpha", "beta"],
        length: int,
        v_gene: str | None = None,
        j_gene: str | None = None,
    ) -> list[list[float]]:
        """Return ``[length - 2, 20]`` positional log-probabilities for CDR3 interior."""
        del v_gene, j_gene
        if length < 3:
            raise ValueError(f"CDR3 length must be >= 3 to compute interior prior; got {length}.")
        return _build_canonical_junction_log_probs(chain, length - 2)

    def _fallback_chain_log_p(self, chain: Literal["alpha", "beta"], cdr3: str) -> float:
        pos_lp = _build_canonical_junction_log_probs(chain, len(cdr3) - 2)
        return sum(pos_lp[i][AA_TO_IDX[aa]] for i, aa in enumerate(cdr3[1:-1]))

    @staticmethod
    def _eval_olga_chain(
        model: Any, cdr3: str, v_gene: str | None, j_gene: str | None
    ) -> float:
        p = 0.0
        if v_gene or j_gene:
            try:
                p = float(model.compute_aa_CDR3_pgen(cdr3, v_gene, j_gene))
            except Exception as exc:
                logger.debug(
                    "OLGA gene-conditioned Pgen failed for %s (%s/%s): %s; retrying unmasked.",
                    cdr3,
                    v_gene,
                    j_gene,
                    exc,
                )
                p = 0.0
        if not math.isfinite(p) or p <= 0.0:
            try:
                p = float(model.compute_aa_CDR3_pgen(cdr3))
            except Exception as exc:
                logger.debug("OLGA unmasked Pgen failed for %s: %s", cdr3, exc)
                p = 0.0
        return p

    def score_pair_log_pgen(
        self,
        cdr3_alpha: str,
        cdr3_beta: str,
        v_alpha: str | None = None,
        j_alpha: str | None = None,
        v_beta: str | None = None,
        j_beta: str | None = None,
    ) -> float:
        """Return natural log of paired generation probability ``log(P_gen(a) * P_gen(b))``."""
        if self._using_olga and self._olga_alpha is not None and self._olga_beta is not None:
            pa = self._eval_olga_chain(self._olga_alpha, cdr3_alpha, v_alpha, j_alpha)
            pb = self._eval_olga_chain(self._olga_beta, cdr3_beta, v_beta, j_beta)
            return math.log(max(pa, 1e-30)) + math.log(max(pb, 1e-30))

        return self._fallback_chain_log_p("alpha", cdr3_alpha) + self._fallback_chain_log_p(
            "beta", cdr3_beta
        )


# ---------------------------------------------------------------------------
# Composite scoring, all-conformer diagnostic matrix, and pipeline runner
# ---------------------------------------------------------------------------


def compute_composite_gen_score(
    *,
    mpnn_contrast_score: float | None = None,
    hermes_contrast_score: float | None = None,
    vdj_log_pgen: float | None = None,
    dev_warnings_count: int = 0,
    soft_liability_count: int = 0,
    w_mpnn: float = 1.0,
    w_hermes: float = 0.5,
    w_pgen: float = 0.05,
    dev_warning_penalty: float = 1.5,
    soft_liability_penalty: float = 0.0,
    pgen_baseline: float = -20.0,
) -> float:
    """Compute composite ranking score combining contrastive, physics, prior, and penalties."""
    score = 0.0
    if mpnn_contrast_score is not None:
        score += w_mpnn * float(mpnn_contrast_score)
    if hermes_contrast_score is not None:
        score += w_hermes * float(hermes_contrast_score)
    if vdj_log_pgen is not None:
        score += w_pgen * (float(vdj_log_pgen) - pgen_baseline)
    score -= dev_warning_penalty * int(dev_warnings_count)
    score -= soft_liability_penalty * int(soft_liability_count)
    return round(score, 6)


def _resolve_conformer_cif(
    conformer_id: str,
    is_wt: bool,
    scaffold: ScaffoldRecord,
    conformer_modal_path: str,
    conformer_cifs_by_scaffold: Mapping[str, Mapping[str, str]] | None,
) -> str:
    if conformer_cifs_by_scaffold:
        scaf_map = conformer_cifs_by_scaffold.get(scaffold.scaffold_id, {})
        if conformer_id in scaf_map:
            return scaf_map[conformer_id]
    if conformer_id == scaffold.positive_conformer_id and scaffold.docked_target_cif:
        return scaffold.docked_target_cif
    if is_wt:
        wt_map = parse_wt_cifs_json(scaffold.docked_wt_cifs_json)
        if conformer_id in wt_map:
            return wt_map[conformer_id]
        for key, path_str in wt_map.items():
            if conformer_id in key or conformer_id in path_str:
                return path_str
    return conformer_modal_path


def score_candidates_all_conformers(
    candidates: Sequence[DesignedCandidateRecord],
    target_spec: TargetDesignSpec,
    scaffolds_by_id: Mapping[str, ScaffoldRecord],
    *,
    conformer_cifs_by_scaffold: Mapping[str, Mapping[str, str]] | None = None,
    if_scorer: InverseFoldingScorer | None = None,
    physics_scorer: Physics3DScorer | None = None,
    ref: TCRReference | None = None,
    eval_stage: str = "gen_fast_score",
    output_csv: Path | str | None = None,
) -> list[AllConformerScoreRecord]:
    """Score every candidate against ALL target and WT conformers in ``target_spec``.

    Emits long-form ``AllConformerScoreRecord`` rows with ``eval_stage="gen_fast_score"``
    suitable for fast cross-conformer specificity diagnostics before expensive co-folding.
    """
    reference = ref or load_reference()
    active_if = if_scorer or MockInverseFoldingBackend()
    active_phys = physics_scorer or HermesBackend(use_hermes=False)
    spans_cache: dict[str, tuple[CDR3ResidueSpan, CDR3ResidueSpan]] = {}

    records: list[AllConformerScoreRecord] = []
    for cand in candidates:
        if cand.target_id != target_spec.target_id:
            continue
        scaffold = scaffolds_by_id[cand.scaffold_id]
        if scaffold.scaffold_id not in spans_cache:
            spans_cache[scaffold.scaffold_id] = get_cdr3_spans_for_scaffold(
                scaffold, reference, allow_synthetic=True
            )
        span_a, span_b = spans_cache[scaffold.scaffold_id]

        for conf in target_spec.conformers:
            cif_path = _resolve_conformer_cif(
                conf.conformer_id,
                conf.is_wt,
                scaffold,
                conf.modal_path,
                conformer_cifs_by_scaffold,
            )
            mpnn_ll: float | None = None
            try:
                mpnn_ll = round(
                    active_if.score_sequence_log_likelihood(
                        cif_path, cand.CDR3_alpha, cand.CDR3_beta, span_a, span_b
                    ),
                    6,
                )
            except (FileNotFoundError, ValueError) as exc:
                logger.warning(
                    "Skipping MPNN all-conformer score for %s/%s (%s): %s",
                    cand.candidate_id,
                    conf.conformer_id,
                    cif_path,
                    exc,
                )

            hermes_score, clashes = active_phys.score_complex(
                cif_path, cand.CDR3_alpha, cand.CDR3_beta, span_a, span_b
            )
            records.append(
                AllConformerScoreRecord(
                    candidate_id=cand.candidate_id,
                    target_id=target_spec.target_id,
                    eval_conformer_id=conf.conformer_id,
                    is_wt=conf.is_wt,
                    eval_stage=eval_stage,
                    score_mpnn_ll=mpnn_ll,
                    score_hermes=hermes_score,
                    score_clashes=clashes,
                    cofold_iptm=None,
                    cofold_cdr3_pep_ipae=None,
                    cofold_pep_rmsd_to_conformer=None,
                )
            )

    if output_csv is not None:
        write_records_csv(records, output_csv, ALL_CONFORMER_SCORE_COLUMNS)
    return records


@dataclass(frozen=True)
class ContrastiveDesignConfig:
    """Hyperparameters controlling contrastive logit-difference CDR3 generation."""

    lambda_wt: float = 0.7
    lambda_mhc: float = 0.4
    gamma_repertoire: float = 0.25
    temperature: float = 0.2
    n_samples_per_scaffold: int = 100
    wt_agg: WtAggMode = "max"
    seed: int = 42
    disallow_internal_cys: bool = True
    disallow_nglyc: bool = True
    disallow_homopolymer: bool = True
    max_cdr3b_hydrophobic_frac: float | None = 0.45
    max_cdr3b_gly_pro_frac: float | None = 0.55
    score_all_conformers: bool = False
    max_candidates_per_target: int | None = None
    max_per_scaffold: int | None = 5
    use_target_pool_multipliers: bool = False
    target_pool_multipliers: dict[str, float] | None = None
    use_multistate_positive: bool = False
    margin_anchored: bool = True
    model_type: ModelType = "ligand_mpnn"
    sampling_mode: SamplingMode = "joint_autoregressive"
    w_mpnn: float = 1.0
    w_hermes: float = 0.5
    w_pgen: float = 0.05
    zero_proxy_weights: bool = True
    dev_warning_penalty: float = 1.5
    soft_liability_penalty: float = 0.0
    pgen_baseline: float = -20.0


@dataclass(frozen=True)
class ContrastiveDesignResult:
    """Outputs and summary metadata from a contrastive design pipeline run."""

    candidates: list[DesignedCandidateRecord]
    all_conformer_scores: list[AllConformerScoreRecord]
    designed_candidates_csv: Path
    all_conformer_scores_csv: Path | None
    summary_json: Path
    design_engine: str
    stats: dict[str, Any]


def _score_interior_against_logits(
    cdr3: str, contrastive_logits: Sequence[Sequence[float]]
) -> float:
    return sum(float(contrastive_logits[i][AA_TO_IDX[aa]]) for i, aa in enumerate(cdr3[1:-1]))


def _pair_sampled_cdr3s(
    alphas: Sequence[str],
    betas: Sequence[str],
    alpha_logits: Sequence[Sequence[float]],
    beta_logits: Sequence[Sequence[float]],
    target_count: int,
) -> list[tuple[str, str]]:
    """Pair sampled CDR3α and CDR3β sequences, prioritizing highest contrastive score sum."""
    if not alphas or not betas or target_count <= 0:
        return []
    ranked_a = sorted(
        alphas, key=lambda s: _score_interior_against_logits(s, alpha_logits), reverse=True
    )
    ranked_b = sorted(
        betas, key=lambda s: _score_interior_against_logits(s, beta_logits), reverse=True
    )

    # Start with diagonal diverse pairing if pools are large enough, then top-ranked combos.
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for a, b in zip(ranked_a, ranked_b, strict=False):
        if len(pairs) >= target_count:
            break
        pair = (a, b)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    if len(pairs) >= target_count:
        return pairs

    # Top up from Cartesian product ordered by combined contrastive logit score.
    all_extra: list[tuple[float, str, str]] = []
    scores_a = [_score_interior_against_logits(s, alpha_logits) for s in ranked_a]
    scores_b = [_score_interior_against_logits(s, beta_logits) for s in ranked_b]
    for a, sa in zip(ranked_a, scores_a, strict=True):
        for b, sb in zip(ranked_b, scores_b, strict=True):
            if (a, b) not in seen:
                all_extra.append((sa + sb, a, b))
    all_extra.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _, a, b in all_extra:
        if len(pairs) >= target_count:
            break
        pairs.append((a, b))
    return pairs


def run_contrastive_design_pipeline(
    manifest: DesignManifest,
    scaffolds: Sequence[ScaffoldRecord],
    out_dir: Path | str,
    *,
    config: ContrastiveDesignConfig | None = None,
    targets: Sequence[str] | None = None,
    if_scorer: InverseFoldingScorer | None = None,
    physics_scorer: Physics3DScorer | None = None,
    repertoire_prior: RepertoirePrior | None = None,
    ref: TCRReference | None = None,
    conformer_cifs_by_scaffold: Mapping[str, Mapping[str, str]] | None = None,
) -> ContrastiveDesignResult:
    """Execute end-to-end contrastive CDR3 design, scoring, validation, and CSV export."""
    t_start = time.perf_counter()
    cfg = config or ContrastiveDesignConfig()
    reference = ref or load_reference()
    active_if = if_scorer or MockInverseFoldingBackend(seed=cfg.seed)
    active_phys = physics_scorer or HermesBackend(use_hermes=True)
    active_prior = repertoire_prior or VDJNativenessPrior(use_olga=True)

    design_engine = f"{active_if.engine_name}+{active_phys.engine_name}"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    selected_targets = set(targets) if targets else set(manifest.targets)
    unknown_targets = sorted(selected_targets - set(manifest.targets))
    if unknown_targets:
        raise ValueError(f"Unknown target IDs requested: {unknown_targets}")

    filtered_scaffolds = [s for s in scaffolds if s.target_id in selected_targets]
    scaffolds_by_id = {s.scaffold_id: s for s in filtered_scaffolds}

    candidates_by_target: dict[str, list[DesignedCandidateRecord]] = {
        tid: [] for tid in sorted(selected_targets)
    }
    seen_design_keys: set[tuple[str, str, str, str, str, str, str]] = set()
    n_assembly_rejected = 0

    for scaf_idx, scaffold in enumerate(filtered_scaffolds):
        target_spec = manifest.targets[scaffold.target_id]
        span_a, span_b = get_cdr3_spans_for_scaffold(
            scaffold,
            reference,
            allow_synthetic=isinstance(active_if, MockInverseFoldingBackend),
        )

        # Positive target state(s)
        pos_cifs: list[tuple[str, float]] = []
        if cfg.use_multistate_positive:
            for conf in target_spec.positive_design_conformers:
                c_path = _resolve_conformer_cif(
                    conf.conformer_id,
                    False,
                    scaffold,
                    conf.modal_path,
                    conformer_cifs_by_scaffold,
                )
                if Path(c_path).is_file() or isinstance(active_if, MockInverseFoldingBackend):
                    pos_cifs.append(
                        (c_path, target_spec.portfolio_weights.get(conf.conformer_id, 1.0))
                    )
        if not pos_cifs:
            pos_cifs = [(scaffold.docked_target_cif, 1.0)]

        target_lp_a_list: list[list[list[float]]] = []
        target_lp_b_list: list[list[list[float]]] = []
        target_weights: list[float] = []
        for p_cif, p_w in pos_cifs:
            a_lp, b_lp = active_if.score_cdr3_position_log_probs(p_cif, span_a, span_b)
            target_lp_a_list.append(a_lp)
            target_lp_b_list.append(b_lp)
            target_weights.append(p_w)

        # Negative WT twin conformers
        wt_map = parse_wt_cifs_json(scaffold.docked_wt_cifs_json)
        wt_cifs = list(wt_map.values())
        if not wt_cifs and isinstance(active_if, MockInverseFoldingBackend):
            wt_cifs = [c.modal_path for c in target_spec.negative_eval_conformers]

        wt_lp_a_list: list[list[list[float]]] = []
        wt_lp_b_list: list[list[list[float]]] = []
        for w_cif in wt_cifs:
            wa_lp, wb_lp = active_if.score_cdr3_position_log_probs(w_cif, span_a, span_b)
            wt_lp_a_list.append(wa_lp)
            wt_lp_b_list.append(wb_lp)

        # Negative MHC-only decoy
        mhc_cif = scaffold.docked_mhc_only_cif or ""
        mhc_lp_a: list[list[float]] | None = None
        mhc_lp_b: list[list[float]] | None = None
        if mhc_cif and (
            Path(mhc_cif).is_file() or isinstance(active_if, MockInverseFoldingBackend)
        ):
            mhc_lp_a, mhc_lp_b = active_if.score_cdr3_position_log_probs(mhc_cif, span_a, span_b)

        # Repertoire nativeness priors
        prior_lp_a = active_prior.positional_log_probs(
            "alpha", scaffold.cdr3a_len, scaffold.v_alpha, scaffold.j_alpha
        )
        prior_lp_b = active_prior.positional_log_probs(
            "beta", scaffold.cdr3b_len, scaffold.v_beta, scaffold.j_beta
        )

        joint_fn = getattr(active_if, "sample_joint_contrastive_pairs", None)
        if cfg.sampling_mode == "joint_autoregressive" and callable(joint_fn):
            pairs = joint_fn(
                [p_cif for p_cif, _ in pos_cifs],
                wt_cifs,
                mhc_cif if mhc_lp_a is not None else None,
                span_a,
                span_b,
                cfg.n_samples_per_scaffold,
                target_weights=target_weights if len(pos_cifs) > 1 else None,
                prior_lp_a=prior_lp_a,
                prior_lp_b=prior_lp_b,
                lambda_wt=cfg.lambda_wt,
                lambda_mhc=cfg.lambda_mhc,
                gamma_repertoire=cfg.gamma_repertoire,
                wt_agg=cfg.wt_agg,
                temperature=cfg.temperature,
                seed=cfg.seed + scaf_idx * 1009,
                margin_anchored=cfg.margin_anchored,
                min_length=reference.cdr3_min_length,
                max_length=reference.cdr3_max_length,
                disallow_internal_cys=cfg.disallow_internal_cys,
                disallow_nglyc=cfg.disallow_nglyc,
                disallow_homopolymer=cfg.disallow_homopolymer,
                max_cdr3b_hydrophobic_frac=cfg.max_cdr3b_hydrophobic_frac,
                max_cdr3b_gly_pro_frac=cfg.max_cdr3b_gly_pro_frac,
            )
        else:
            if cfg.sampling_mode == "joint_autoregressive":
                logger.debug(
                    "Scorer %s does not implement sample_joint_contrastive_pairs; "
                    "falling back to independent sampling.",
                    active_if.engine_name,
                )
            contrast_a = compute_contrastive_logits(
                target_lp_a_list if len(target_lp_a_list) > 1 else target_lp_a_list[0],
                wt_lp_a_list,
                mhc_lp_a,
                prior_lp_a,
                lambda_wt=cfg.lambda_wt,
                lambda_mhc=cfg.lambda_mhc,
                gamma_repertoire=cfg.gamma_repertoire,
                wt_agg=cfg.wt_agg,
                target_weights=target_weights if len(target_lp_a_list) > 1 else None,
                disallow_internal_cys=cfg.disallow_internal_cys,
                normalize_inputs=False,
                margin_anchored=cfg.margin_anchored,
            )
            contrast_b = compute_contrastive_logits(
                target_lp_b_list if len(target_lp_b_list) > 1 else target_lp_b_list[0],
                wt_lp_b_list,
                mhc_lp_b,
                prior_lp_b,
                lambda_wt=cfg.lambda_wt,
                lambda_mhc=cfg.lambda_mhc,
                gamma_repertoire=cfg.gamma_repertoire,
                wt_agg=cfg.wt_agg,
                target_weights=target_weights if len(target_lp_b_list) > 1 else None,
                disallow_internal_cys=cfg.disallow_internal_cys,
                normalize_inputs=False,
                margin_anchored=cfg.margin_anchored,
            )

            alphas = sample_contrastive_cdr3(
                contrast_a,
                cfg.n_samples_per_scaffold,
                v_anchor=span_a.v_anchor,
                j_anchor=span_a.j_anchor,
                temperature=cfg.temperature,
                seed=cfg.seed + scaf_idx * 1009,
                min_length=reference.cdr3_min_length,
                max_length=reference.cdr3_max_length,
                disallow_internal_cys=cfg.disallow_internal_cys,
                disallow_nglyc=cfg.disallow_nglyc,
                disallow_homopolymer=cfg.disallow_homopolymer,
            )
            betas = sample_contrastive_cdr3(
                contrast_b,
                cfg.n_samples_per_scaffold,
                v_anchor=span_b.v_anchor,
                j_anchor=span_b.j_anchor,
                temperature=cfg.temperature,
                seed=cfg.seed + scaf_idx * 1009 + 503,
                min_length=reference.cdr3_min_length,
                max_length=reference.cdr3_max_length,
                disallow_internal_cys=cfg.disallow_internal_cys,
                disallow_nglyc=cfg.disallow_nglyc,
                disallow_homopolymer=cfg.disallow_homopolymer,
            )

            pairs = _pair_sampled_cdr3s(
                alphas, betas, contrast_a, contrast_b, cfg.n_samples_per_scaffold
            )
        w_sum = sum(target_weights)
        norm_t_weights = [w / w_sum for w in target_weights]

        for p_idx, (cdr3_a, cdr3_b) in enumerate(pairs):
            dedup_key = (
                scaffold.target_id,
                scaffold.v_alpha,
                scaffold.j_alpha,
                cdr3_a,
                scaffold.v_beta,
                scaffold.j_beta,
                cdr3_b,
            )
            if dedup_key in seen_design_keys:
                continue

            try:
                assemble_tcr(
                    scaffold.v_alpha,
                    cdr3_a,
                    scaffold.j_alpha,
                    scaffold.v_beta,
                    cdr3_b,
                    scaffold.j_beta,
                    ref=reference,
                    strict=True,
                )
            except (KeyError, ValueError) as exc:
                n_assembly_rejected += 1
                logger.warning("Rejected invalid TCR assembly on %s: %s", scaffold.scaffold_id, exc)
                continue

            seen_design_keys.add(dedup_key)

            mpnn_target_ll = sum(
                nw * compute_sequence_mean_ll(cdr3_a, cdr3_b, t_a, t_b)
                for nw, t_a, t_b in zip(
                    norm_t_weights, target_lp_a_list, target_lp_b_list, strict=True
                )
            )
            if wt_lp_a_list:
                wt_lls = [
                    compute_sequence_mean_ll(cdr3_a, cdr3_b, w_a, w_b)
                    for w_a, w_b in zip(wt_lp_a_list, wt_lp_b_list, strict=True)
                ]
                mpnn_wt_ll: float | None = (
                    max(wt_lls) if cfg.wt_agg == "max" else sum(wt_lls) / len(wt_lls)
                )
            else:
                mpnn_wt_ll = None

            mpnn_mhc_ll: float | None = (
                compute_sequence_mean_ll(cdr3_a, cdr3_b, mhc_lp_a, mhc_lp_b)
                if mhc_lp_a is not None and mhc_lp_b is not None
                else None
            )
            if cfg.margin_anchored:
                if mpnn_wt_ll is None and mpnn_mhc_ll is None:
                    mpnn_contrast = mpnn_target_ll
                else:
                    mpnn_contrast = 0.0
                    if mpnn_wt_ll is not None:
                        mpnn_contrast += cfg.lambda_wt * (mpnn_target_ll - mpnn_wt_ll)
                    if mpnn_mhc_ll is not None:
                        mpnn_contrast += cfg.lambda_mhc * (mpnn_target_ll - mpnn_mhc_ll)
            else:
                mpnn_contrast = mpnn_target_ll
                if mpnn_wt_ll is not None:
                    mpnn_contrast -= cfg.lambda_wt * mpnn_wt_ll
                if mpnn_mhc_ll is not None:
                    mpnn_contrast -= cfg.lambda_mhc * mpnn_mhc_ll

            hermes_target, _ = active_phys.score_complex(
                pos_cifs[0][0], cdr3_a, cdr3_b, span_a, span_b
            )
            if wt_cifs:
                hermes_wt_scores = [
                    active_phys.score_complex(w_cif, cdr3_a, cdr3_b, span_a, span_b)[0]
                    for w_cif in wt_cifs
                ]
                hermes_wt_max: float | None = max(hermes_wt_scores)
                hermes_contrast = hermes_target - cfg.lambda_wt * hermes_wt_max
            else:
                hermes_wt_max = None
                hermes_contrast = hermes_target

            vdj_log_pgen = active_prior.score_pair_log_pgen(
                cdr3_a,
                cdr3_b,
                scaffold.v_alpha,
                scaffold.j_alpha,
                scaffold.v_beta,
                scaffold.j_beta,
            )

            chk_a = filter_developability_and_tcraft(
                cdr3_a,
                chain="alpha",
                v_gene=scaffold.v_alpha,
                j_gene=scaffold.j_alpha,
                ref=reference,
                disallow_internal_cys=True,
                disallow_nglyc=True,
                disallow_homopolymer=True,
            )
            chk_b = filter_developability_and_tcraft(
                cdr3_b,
                chain="beta",
                v_gene=scaffold.v_beta,
                j_gene=scaffold.j_beta,
                ref=reference,
                disallow_internal_cys=True,
                disallow_nglyc=True,
                disallow_homopolymer=True,
                max_cdr3b_hydrophobic_frac=cfg.max_cdr3b_hydrophobic_frac,
                max_cdr3b_gly_pro_frac=cfg.max_cdr3b_gly_pro_frac,
            )
            dev_warnings = chk_a.warnings_count + chk_b.warnings_count
            soft_liabilities = chk_a.soft_liability_count + chk_b.soft_liability_count

            eff_w_hermes = (
                0.0 if (cfg.zero_proxy_weights and active_phys.is_proxy) else cfg.w_hermes
            )
            eff_w_pgen = (
                0.0 if (cfg.zero_proxy_weights and active_prior.is_fallback) else cfg.w_pgen
            )
            comp_score = compute_composite_gen_score(
                mpnn_contrast_score=mpnn_contrast,
                hermes_contrast_score=hermes_contrast,
                vdj_log_pgen=vdj_log_pgen,
                dev_warnings_count=dev_warnings,
                soft_liability_count=soft_liabilities,
                w_mpnn=cfg.w_mpnn,
                w_hermes=eff_w_hermes,
                w_pgen=eff_w_pgen,
                dev_warning_penalty=cfg.dev_warning_penalty,
                soft_liability_penalty=cfg.soft_liability_penalty,
                pgen_baseline=cfg.pgen_baseline,
            )

            cand_id = f"{scaffold.target_id}_{scaffold.scaffold_id}_{p_idx:04d}"
            candidates_by_target[scaffold.target_id].append(
                DesignedCandidateRecord(
                    candidate_id=cand_id,
                    target_id=scaffold.target_id,
                    Epitope=target_spec.peptide,
                    design_conformer_id=scaffold.positive_conformer_id,
                    scaffold_id=scaffold.scaffold_id,
                    design_engine=design_engine,
                    V_alpha=scaffold.v_alpha,
                    J_alpha=scaffold.j_alpha,
                    CDR3_alpha=cdr3_a,
                    V_beta=scaffold.v_beta,
                    J_beta=scaffold.j_beta,
                    CDR3_beta=cdr3_b,
                    mpnn_target_ll=round(mpnn_target_ll, 6),
                    mpnn_wt_ll=round(mpnn_wt_ll, 6) if mpnn_wt_ll is not None else None,
                    mpnn_mhc_ll=round(mpnn_mhc_ll, 6) if mpnn_mhc_ll is not None else None,
                    mpnn_contrast_score=round(mpnn_contrast, 6),
                    hermes_target_score=round(hermes_target, 6),
                    hermes_wt_max_score=round(hermes_wt_max, 6)
                    if hermes_wt_max is not None
                    else None,
                    hermes_contrast_score=round(hermes_contrast, 6),
                    vdj_log_pgen=round(vdj_log_pgen, 6),
                    dev_warnings_count=dev_warnings,
                    composite_gen_score=comp_score,
                )
            )

    all_candidates: list[DesignedCandidateRecord] = []
    for tid in sorted(candidates_by_target):
        pool = candidates_by_target[tid]
        target_cap: int | None = cfg.max_candidates_per_target
        if target_cap is not None:
            mult: float | None = None
            if cfg.target_pool_multipliers is not None and tid in cfg.target_pool_multipliers:
                mult = float(cfg.target_pool_multipliers[tid])
            elif cfg.use_target_pool_multipliers and tid in manifest.targets:
                mult = float(manifest.targets[tid].generation_multiplier)
            if mult is not None:
                target_cap = max(1, round(target_cap * mult))
        if target_cap is None or len(pool) <= target_cap:
            ranked = sorted(pool, key=lambda c: (-c.composite_gen_score, c.candidate_id))
        else:
            # Stratify round-robin across positive design conformers with a soft per-scaffold
            # cap on the primary pass so no single scaffold monopolizes a conformer basin.
            by_conf: dict[str, list[DesignedCandidateRecord]] = {}
            for cand in pool:
                by_conf.setdefault(cand.design_conformer_id, []).append(cand)
            conf_queues = {
                cid: sorted(items, key=lambda c: (-c.composite_gen_score, c.candidate_id))
                for cid, items in by_conf.items()
            }
            conf_order = sorted(conf_queues)
            chosen: list[DesignedCandidateRecord] = []
            chosen_ids: set[str] = set()
            scaf_counts: dict[str, int] = {}
            for enforce_scaf_cap in (True, False):
                if len(chosen) >= target_cap:
                    break
                cursors = dict.fromkeys(conf_order, 0)
                while len(chosen) < target_cap:
                    progressed = False
                    for cid in conf_order:
                        if len(chosen) >= target_cap:
                            break
                        q = conf_queues[cid]
                        idx = cursors[cid]
                        while idx < len(q):
                            cand = q[idx]
                            idx += 1
                            if cand.candidate_id in chosen_ids:
                                continue
                            if (
                                enforce_scaf_cap
                                and cfg.max_per_scaffold is not None
                                and scaf_counts.get(cand.scaffold_id, 0) >= cfg.max_per_scaffold
                            ):
                                continue
                            chosen.append(cand)
                            chosen_ids.add(cand.candidate_id)
                            scaf_counts[cand.scaffold_id] = (
                                scaf_counts.get(cand.scaffold_id, 0) + 1
                            )
                            progressed = True
                            break
                        cursors[cid] = idx
                    if not progressed:
                        break
            ranked = sorted(chosen, key=lambda c: (-c.composite_gen_score, c.candidate_id))
        all_candidates.extend(ranked)

    designed_csv = write_records_csv(
        all_candidates, out_path / "designed_candidates.csv", DESIGNED_CANDIDATE_COLUMNS
    )

    all_conf_records: list[AllConformerScoreRecord] = []
    all_conf_csv: Path | None = None
    if cfg.score_all_conformers:
        for tid in sorted(selected_targets):
            all_conf_records.extend(
                score_candidates_all_conformers(
                    all_candidates,
                    manifest.targets[tid],
                    scaffolds_by_id,
                    conformer_cifs_by_scaffold=conformer_cifs_by_scaffold,
                    if_scorer=active_if,
                    physics_scorer=active_phys,
                    ref=reference,
                    eval_stage="gen_fast_score",
                )
            )
        all_conf_csv = write_records_csv(
            all_conf_records,
            out_path / "all_conformer_scores.csv",
            ALL_CONFORMER_SCORE_COLUMNS,
        )

    elapsed = round(time.perf_counter() - t_start, 3)
    per_target_counts = {
        tid: sum(1 for c in all_candidates if c.target_id == tid)
        for tid in sorted(selected_targets)
    }
    stats: dict[str, Any] = {
        "design_engine": design_engine,
        "if_engine": active_if.engine_name,
        "physics_engine": active_phys.engine_name,
        "physics_is_proxy": active_phys.is_proxy,
        "repertoire_prior": active_prior.name,
        "repertoire_prior_is_fallback": active_prior.is_fallback,
        "effective_weights": {
            "w_mpnn": cfg.w_mpnn,
            "w_hermes": 0.0 if (cfg.zero_proxy_weights and active_phys.is_proxy) else cfg.w_hermes,
            "w_pgen": 0.0 if (cfg.zero_proxy_weights and active_prior.is_fallback) else cfg.w_pgen,
        },
        "n_scaffolds_processed": len(filtered_scaffolds),
        "n_candidates_total": len(all_candidates),
        "n_candidates_per_target": per_target_counts,
        "n_all_conformer_rows": len(all_conf_records),
        "n_assembly_rejected": n_assembly_rejected,
        "elapsed_sec": elapsed,
        "config": asdict(cfg),
    }
    summary_path = out_path / "contrastive_design_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return ContrastiveDesignResult(
        candidates=all_candidates,
        all_conformer_scores=all_conf_records,
        designed_candidates_csv=designed_csv,
        all_conformer_scores_csv=all_conf_csv,
        summary_json=summary_path,
        design_engine=design_engine,
        stats=stats,
    )


__all__ = [
    "AA_ALPHABET",
    "AA_TO_IDX",
    "BackboneRemodeler",
    "CDR3ResidueSpan",
    "ContrastiveDesignConfig",
    "ContrastiveDesignResult",
    "DEAMIDATION_PATTERN",
    "DEFAULT_MPNN_CHECKPOINTS",
    "DevelopabilityCheck",
    "HOMOPOLYMER_PATTERN",
    "HermesBackend",
    "ISOMERIZATION_PATTERN",
    "InverseFoldingScorer",
    "LigandMPNNBackend",
    "MockInverseFoldingBackend",
    "ModelType",
    "NGLYC_PATTERN",
    "NUM_AA",
    "Physics3DScorer",
    "RepertoirePrior",
    "SamplingMode",
    "VDJNativenessPrior",
    "WtAggMode",
    "compute_composite_gen_score",
    "compute_contrastive_logits",
    "compute_sequence_mean_ll",
    "filter_developability_and_tcraft",
    "get_cdr3_spans_for_scaffold",
    "locate_cdr3_span",
    "log_softmax_row",
    "normalize_log_probs",
    "parse_wt_cifs_json",
    "run_contrastive_design_pipeline",
    "sample_contrastive_cdr3",
    "score_candidates_all_conformers",
    "softmax_row",
]
