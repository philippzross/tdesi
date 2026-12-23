"""TCR chain assembly utilities following TCRAFT germline scaffold rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tdesi.reference import (
    CANONICAL_AMINO_ACIDS,
    TCRReference,
    load_reference,
)


@dataclass(frozen=True)
class AssembledTCR:
    """Assembled paired alpha/beta TCR sequences (variable domains and full chains)."""

    v_alpha: str
    cdr3_alpha: str
    j_alpha: str
    v_beta: str
    cdr3_beta: str
    j_beta: str
    alpha_variable: str
    beta_variable: str
    alpha_full: str
    beta_full: str


def _validate_cdr3_for_assembly(
    chain: Literal["alpha", "beta"],
    v_gene: str,
    cdr3: str,
    j_gene: str,
    ref: TCRReference,
) -> None:
    if not cdr3:
        raise ValueError(f"CDR3_{chain} cannot be empty.")

    invalid_chars = sorted(set(cdr3) - CANONICAL_AMINO_ACIDS)
    if invalid_chars:
        raise ValueError(
            f"CDR3_{chain} ({cdr3!r}) contains non-canonical amino acid characters: {invalid_chars}"
        )

    if not (ref.cdr3_min_length <= len(cdr3) <= ref.cdr3_max_length):
        raise ValueError(
            f"CDR3_{chain} ({cdr3!r}) length is {len(cdr3)}; "
            f"must be between {ref.cdr3_min_length} and {ref.cdr3_max_length} amino acids."
        )

    v_anchor = ref.expected_v_anchor(chain, v_gene)
    if cdr3[0] != v_anchor:
        raise ValueError(
            f"CDR3_{chain} ({cdr3!r}) must start with conserved {v_anchor!r} from {v_gene}."
        )

    j_anchor = ref.expected_j_anchor(chain, j_gene)
    if cdr3[-1] != j_anchor:
        raise ValueError(
            f"CDR3_{chain} ({cdr3!r}) must end with conserved {j_anchor!r} from {j_gene}."
        )


def _assemble_chain(
    chain: Literal["alpha", "beta"],
    v_gene: str,
    cdr3: str,
    j_gene: str,
    ref: TCRReference,
    *,
    include_constant: bool,
    strict: bool,
) -> str:
    v_map = ref.trav if chain == "alpha" else ref.trbv
    j_map = ref.traj if chain == "alpha" else ref.trbj
    const_seq = ref.trac if chain == "alpha" else ref.trbc

    if v_gene not in v_map:
        raise KeyError(f"Unknown TCRAFT V_{chain} gene: {v_gene!r}")
    if j_gene not in j_map:
        raise KeyError(f"Unknown TCRAFT J_{chain} gene: {j_gene!r}")

    if strict:
        _validate_cdr3_for_assembly(chain, v_gene, cdr3, j_gene, ref)

    # V sequences end with conserved C and J sequences start with conserved F/W;
    # strip both boundary anchors before concatenating CDR3 so neither is duplicated.
    v_prefix = v_map[v_gene][:-1]
    j_suffix = j_map[j_gene][1:]
    variable = f"{v_prefix}{cdr3}{j_suffix}"
    return f"{variable}{const_seq}" if include_constant else variable


def assemble_alpha(
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    ref: TCRReference | None = None,
    *,
    include_constant: bool = True,
    strict: bool = True,
) -> str:
    """Assemble TCR alpha chain as TRAV[:-1] + CDR3_alpha + TRAJ[1:] (+ TRAC)."""
    reference = ref or load_reference()
    return _assemble_chain(
        "alpha",
        v_alpha,
        cdr3_alpha,
        j_alpha,
        reference,
        include_constant=include_constant,
        strict=strict,
    )


def assemble_beta(
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    ref: TCRReference | None = None,
    *,
    include_constant: bool = True,
    strict: bool = True,
) -> str:
    """Assemble TCR beta chain as TRBV[:-1] + CDR3_beta + TRBJ[1:] (+ TRBC)."""
    reference = ref or load_reference()
    return _assemble_chain(
        "beta",
        v_beta,
        cdr3_beta,
        j_beta,
        reference,
        include_constant=include_constant,
        strict=strict,
    )


def assemble_tcr(
    v_alpha: str,
    cdr3_alpha: str,
    j_alpha: str,
    v_beta: str,
    cdr3_beta: str,
    j_beta: str,
    ref: TCRReference | None = None,
    *,
    strict: bool = True,
) -> AssembledTCR:
    """Assemble both variable-domain and full-length alpha/beta TCR chains."""
    reference = ref or load_reference()
    alpha_var = assemble_alpha(
        v_alpha, cdr3_alpha, j_alpha, reference, include_constant=False, strict=strict
    )
    beta_var = assemble_beta(
        v_beta, cdr3_beta, j_beta, reference, include_constant=False, strict=strict
    )
    return AssembledTCR(
        v_alpha=v_alpha,
        cdr3_alpha=cdr3_alpha,
        j_alpha=j_alpha,
        v_beta=v_beta,
        cdr3_beta=cdr3_beta,
        j_beta=j_beta,
        alpha_variable=alpha_var,
        beta_variable=beta_var,
        alpha_full=f"{alpha_var}{reference.trac}",
        beta_full=f"{beta_var}{reference.trbc}",
    )
