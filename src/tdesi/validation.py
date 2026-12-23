"""Strict TCRAFT sequence, anchor, ranking, and developability validator."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tdesi.assembly import assemble_alpha, assemble_beta
from tdesi.reference import (
    CANONICAL_AMINO_ACIDS,
    DESIGN_COLUMNS,
    TCRReference,
    load_reference,
)

_NGLYC_RE = re.compile(r"N[^P][ST]")
_HOMOPOLYMER_RE = re.compile(r"(.)\1{3,}")


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation error or developability warning."""

    severity: Literal["error", "warning"]
    row: int | None
    field: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a TCR design CSV or row list."""

    errors: tuple[ValidationIssue, ...]
    warnings: tuple[ValidationIssue, ...]
    summary: dict[str, Any]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "summary": self.summary,
            "errors": [
                {
                    "row": i.row,
                    "field": i.field,
                    "code": i.code,
                    "message": i.message,
                }
                for i in self.errors
            ],
            "warnings": [
                {
                    "row": i.row,
                    "field": i.field,
                    "code": i.code,
                    "message": i.message,
                }
                for i in self.warnings
            ],
        }

    def format_text(self) -> str:
        lines: list[str] = []
        status = "VALID" if self.is_valid else "INVALID"
        lines.append(
            f"Design CSV status: {status} "
            f"({len(self.errors)} errors, {len(self.warnings)} warnings)"
        )
        lines.append(f"Total designs: {self.summary.get('total_rows', 0)}")
        per_ep = self.summary.get("designs_per_epitope", {})
        if per_ep:
            counts_str = ", ".join(f"{ep}={cnt}" for ep, cnt in sorted(per_ep.items()))
            lines.append(f"Designs per epitope: {counts_str}")
        prefixes = self.summary.get("prefixes", [])
        if prefixes:
            lines.append(f"Run prefix(es): {', '.join(prefixes)}")

        if self.errors:
            lines.append("\nErrors:")
            for issue in self.errors:
                loc = f"row {issue.row}" if issue.row is not None else "file"
                fld = f" [{issue.field}]" if issue.field else ""
                lines.append(f"  - ({issue.code}) {loc}{fld}: {issue.message}")

        if self.warnings:
            lines.append("\nWarnings:")
            for issue in self.warnings:
                loc = f"row {issue.row}" if issue.row is not None else "file"
                fld = f" [{issue.field}]" if issue.field else ""
                lines.append(f"  - ({issue.code}) {loc}{fld}: {issue.message}")

        return "\n".join(lines)


def _check_developability(
    row_num: int,
    field: str,
    cdr3: str,
    warnings: list[ValidationIssue],
) -> None:
    if len(cdr3) >= 3 and "C" in cdr3[1:-1]:
        warnings.append(
            ValidationIssue(
                severity="warning",
                row=row_num,
                field=field,
                code="INTERNAL_CYSTEINE",
                message=(
                    f"{field} ({cdr3}) contains an internal cysteine, which may cause "
                    "aberrant disulfide pairing or reduce cell-surface expression."
                ),
            )
        )
    if _NGLYC_RE.search(cdr3):
        warnings.append(
            ValidationIssue(
                severity="warning",
                row=row_num,
                field=field,
                code="N_GLYCOSYLATION_MOTIF",
                message=(
                    f"{field} ({cdr3}) contains an N-linked glycosylation sequon (N-X-S/T, X!=P), "
                    "which can interfere with folding or pMHC binding."
                ),
            )
        )
    if _HOMOPOLYMER_RE.search(cdr3):
        warnings.append(
            ValidationIssue(
                severity="warning",
                row=row_num,
                field=field,
                code="HOMOPOLYMER_RUN",
                message=f"{field} ({cdr3}) contains a run of 4+ identical residues.",
            )
        )


def _check_gene(
    row_num: int,
    field: str,
    value: str,
    allowed: dict[str, str],
    errors: list[ValidationIssue],
) -> bool:
    if value in allowed:
        return True
    hint = ""
    if value != value.strip() and value.strip() in allowed:
        hint = " (contains leading/trailing whitespace)"
    elif "*" in value and value.split("*")[0] in allowed:
        hint = f" (strip allele suffix; use exact TCRAFT name {value.split('*')[0]!r})"
    errors.append(
        ValidationIssue(
            severity="error",
            row=row_num,
            field=field,
            code="INVALID_GENE",
            message=f"{value!r} is not in the permitted TCRAFT {field} list{hint}.",
        )
    )
    return False


def _check_cdr3(
    row_num: int,
    chain: Literal["alpha", "beta"],
    cdr3: str,
    v_gene: str,
    j_gene: str,
    v_ok: bool,
    j_ok: bool,
    ref: TCRReference,
    errors: list[ValidationIssue],
    warnings: list[ValidationIssue],
    check_developability: bool,
) -> bool:
    field = f"CDR3_{chain}"
    ok = True
    if not cdr3:
        errors.append(ValidationIssue("error", row_num, field, "EMPTY_CDR3", f"{field} is empty."))
        return False

    if cdr3 != cdr3.strip():
        errors.append(
            ValidationIssue(
                "error", row_num, field, "CDR3_WHITESPACE", f"{field} has surrounding whitespace."
            )
        )
        ok = False

    bad_chars = sorted(set(cdr3) - CANONICAL_AMINO_ACIDS)
    if bad_chars:
        errors.append(
            ValidationIssue(
                "error",
                row_num,
                field,
                "INVALID_CDR3_CHARS",
                f"{field} ({cdr3!r}) has non-canonical/lowercase amino acids: {bad_chars}.",
            )
        )
        ok = False

    if not (ref.cdr3_min_length <= len(cdr3) <= ref.cdr3_max_length):
        errors.append(
            ValidationIssue(
                "error",
                row_num,
                field,
                "INVALID_CDR3_LENGTH",
                f"{field} ({cdr3!r}) length is {len(cdr3)}; "
                f"must be {ref.cdr3_min_length}-{ref.cdr3_max_length} aa (inclusive of C and F/W).",
            )
        )
        ok = False

    expected_v = ref.expected_v_anchor(chain, v_gene) if v_ok else "C"
    if cdr3[0] != expected_v:
        errors.append(
            ValidationIssue(
                "error",
                row_num,
                field,
                "INVALID_CDR3_START",
                f"{field} ({cdr3!r}) must start with conserved {expected_v!r}.",
            )
        )
        ok = False

    if j_ok:
        expected_j = ref.expected_j_anchor(chain, j_gene)
        if cdr3[-1] != expected_j:
            errors.append(
                ValidationIssue(
                    "error",
                    row_num,
                    field,
                    "INVALID_CDR3_END",
                    f"{field} ({cdr3!r}) must end with conserved {expected_j!r} for {j_gene}.",
                )
            )
            ok = False

    if ok and check_developability:
        _check_developability(row_num, field, cdr3, warnings)
    return ok


def validate_design_rows(
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str] | None = None,
    ref: TCRReference | None = None,
    *,
    expected_prefix: str | None = None,
    require_single_prefix: bool = True,
    check_developability: bool = True,
) -> ValidationReport:
    """Validate TCR design rows against TCRAFT assembly, uniqueness, and target rules."""
    reference = ref or load_reference()
    prefix_re = re.compile(reference.prefix_pattern)
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if fieldnames is not None:
        if fieldnames and fieldnames[0].startswith("\ufeff"):
            errors.append(
                ValidationIssue(
                    "error",
                    1,
                    "header",
                    "UTF8_BOM",
                    "CSV contains a UTF-8 BOM prefix on the first header; save as plain UTF-8.",
                )
            )
        if tuple(fieldnames) != DESIGN_COLUMNS:
            errors.append(
                ValidationIssue(
                    "error",
                    1,
                    "header",
                    "INVALID_COLUMNS",
                    f"Header columns must exactly match {list(DESIGN_COLUMNS)}; "
                    f"got {list(fieldnames)}.",
                )
            )

    if not rows:
        errors.append(
            ValidationIssue(
                "error", None, None, "EMPTY_DESIGNS", "Design file contains zero design rows."
            )
        )
        return ValidationReport(
            errors=tuple(errors),
            warnings=tuple(warnings),
            summary={"total_rows": 0, "designs_per_epitope": {}, "prefixes": []},
        )

    seen_sample_ids: dict[str, int] = {}
    seen_prefixes: set[str] = set()
    inferred_ep_num: dict[str, str] = {}
    ranks_by_epitope: dict[str, list[tuple[int, int]]] = defaultdict(list)
    designs_by_epitope: dict[str, dict[tuple[str, ...], int]] = defaultdict(dict)
    design_epitopes: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    counts_by_epitope: dict[str, int] = defaultdict(int)

    for idx, raw_row in enumerate(rows, start=2):
        if None in raw_row:
            errors.append(
                ValidationIssue(
                    "error",
                    idx,
                    None,
                    "EXTRA_CSV_COLUMNS",
                    f"Row has extra columns beyond header: {raw_row[None]!r}.",
                )
            )

        def _get(col: str, _row: dict[str, Any] = raw_row) -> str:
            val = _row.get(col)
            return "" if val is None else str(val)

        sample_id = _get("Sample_id")
        v_alpha = _get("V_alpha")
        v_beta = _get("V_beta")
        cdr3_alpha = _get("CDR3_alpha")
        cdr3_beta = _get("CDR3_beta")
        j_alpha = _get("J_alpha")
        j_beta = _get("J_beta")
        alpha_seq = _get("Alpha Sequence")
        beta_seq = _get("Beta Sequence")
        epitope = _get("Epitope")
        rank_raw = _get("Rank")

        # 1. Genes
        va_ok = _check_gene(idx, "V_alpha", v_alpha, reference.trav, errors)
        vb_ok = _check_gene(idx, "V_beta", v_beta, reference.trbv, errors)
        ja_ok = _check_gene(idx, "J_alpha", j_alpha, reference.traj, errors)
        jb_ok = _check_gene(idx, "J_beta", j_beta, reference.trbj, errors)

        # 2. CDR3s
        _check_cdr3(
            idx,
            "alpha",
            cdr3_alpha,
            v_alpha,
            j_alpha,
            va_ok,
            ja_ok,
            reference,
            errors,
            warnings,
            check_developability,
        )
        _check_cdr3(
            idx,
            "beta",
            cdr3_beta,
            v_beta,
            j_beta,
            vb_ok,
            jb_ok,
            reference,
            errors,
            warnings,
            check_developability,
        )

        # 3. Exact assembled chain verification
        if va_ok and ja_ok:
            expected_alpha = assemble_alpha(
                v_alpha, cdr3_alpha, j_alpha, reference, include_constant=True, strict=False
            )
            if alpha_seq != expected_alpha:
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Alpha Sequence",
                        "ALPHA_ASSEMBLY_MISMATCH",
                        "Alpha Sequence does not exactly match TCRAFT assembly "
                        "TRAV[:-1] + CDR3_alpha + TRAJ[1:] + TRAC (check for framework edits "
                        "or duplicated C / F / W anchor residues).",
                    )
                )
        if vb_ok and jb_ok:
            expected_beta = assemble_beta(
                v_beta, cdr3_beta, j_beta, reference, include_constant=True, strict=False
            )
            if beta_seq != expected_beta:
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Beta Sequence",
                        "BETA_ASSEMBLY_MISMATCH",
                        "Beta Sequence does not exactly match TCRAFT assembly "
                        "TRBV[:-1] + CDR3_beta + TRBJ[1:] + TRBC (check for framework edits "
                        "or duplicated C / F anchor residues).",
                    )
                )

        # 4. Epitope
        epitope_ok = False
        expected_ep_num: str | None = None
        if reference.targets:
            target = reference.target_by_peptide.get(epitope)
            if target is None:
                valid_eps = sorted(reference.target_by_peptide)
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Epitope",
                        "INVALID_EPITOPE",
                        f"Epitope {epitope!r} is not in manifest targets; "
                        f"expected one of {valid_eps}.",
                    )
                )
            else:
                epitope_ok = True
                expected_ep_num = str(target.epitope_number)
                counts_by_epitope[epitope] += 1
        else:
            if not epitope or not (set(epitope) <= CANONICAL_AMINO_ACIDS):
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Epitope",
                        "INVALID_EPITOPE",
                        f"Epitope {epitope!r} must be a non-empty canonical peptide sequence.",
                    )
                )
            else:
                epitope_ok = True
                counts_by_epitope[epitope] += 1

        # 5. Rank
        rank_int: int | None = None
        if not re.fullmatch(r"[1-9][0-9]*", rank_raw):
            errors.append(
                ValidationIssue(
                    "error",
                    idx,
                    "Rank",
                    "INVALID_RANK",
                    f"Rank {rank_raw!r} must be a positive integer "
                    "without leading zeros or spaces.",
                )
            )
        else:
            rank_int = int(rank_raw)
            if epitope_ok:
                ranks_by_epitope[epitope].append((rank_int, idx))

        # 6. Sample_id
        if not sample_id:
            errors.append(
                ValidationIssue("error", idx, "Sample_id", "EMPTY_SAMPLE_ID", "Sample_id is empty.")
            )
        else:
            if sample_id in seen_sample_ids:
                first_row = seen_sample_ids[sample_id]
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Sample_id",
                        "DUPLICATE_SAMPLE_ID",
                        f"Duplicate Sample_id {sample_id!r} (first seen at row {first_row}).",
                    )
                )
            else:
                seen_sample_ids[sample_id] = idx

            parts = sample_id.split("_")
            if len(parts) != 3:
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        "Sample_id",
                        "INVALID_SAMPLE_ID_FORMAT",
                        f"Sample_id {sample_id!r} must have format `<prefix>_<epitope>_<rank>` "
                        "with exactly two underscores.",
                    )
                )
            else:
                prefix_part, ep_part, rank_part = parts
                if not prefix_re.fullmatch(prefix_part):
                    errors.append(
                        ValidationIssue(
                            "error",
                            idx,
                            "Sample_id",
                            "INVALID_PREFIX",
                            f"Prefix {prefix_part!r} in Sample_id must match "
                            f"{reference.prefix_pattern} (lowercase letters, digits, hyphens).",
                        )
                    )
                else:
                    seen_prefixes.add(prefix_part)
                    if expected_prefix is not None and prefix_part != expected_prefix:
                        errors.append(
                            ValidationIssue(
                                "error",
                                idx,
                                "Sample_id",
                                "UNEXPECTED_PREFIX",
                                f"Prefix {prefix_part!r} does not match "
                                f"expected prefix {expected_prefix!r}.",
                            )
                        )

                if expected_ep_num is not None and ep_part != expected_ep_num:
                    errors.append(
                        ValidationIssue(
                            "error",
                            idx,
                            "Sample_id",
                            "SAMPLE_ID_EPITOPE_MISMATCH",
                            f"Sample_id epitope number {ep_part!r} does not match "
                            f"Epitope {epitope!r} (expected {expected_ep_num!r}).",
                        )
                    )
                elif expected_ep_num is None and epitope_ok:
                    if not re.fullmatch(r"[1-9][0-9]*", ep_part):
                        errors.append(
                            ValidationIssue(
                                "error",
                                idx,
                                "Sample_id",
                                "SAMPLE_ID_EPITOPE_MISMATCH",
                                f"Sample_id epitope number {ep_part!r} must be a positive integer.",
                            )
                        )
                    elif epitope in inferred_ep_num and inferred_ep_num[epitope] != ep_part:
                        errors.append(
                            ValidationIssue(
                                "error",
                                idx,
                                "Sample_id",
                                "SAMPLE_ID_EPITOPE_MISMATCH",
                                f"Sample_id epitope number {ep_part!r} is inconsistent for "
                                f"Epitope {epitope!r} (expected {inferred_ep_num[epitope]!r}).",
                            )
                        )
                    else:
                        inferred_ep_num[epitope] = ep_part

                if rank_int is not None and rank_part != str(rank_int):
                    errors.append(
                        ValidationIssue(
                            "error",
                            idx,
                            "Sample_id",
                            "SAMPLE_ID_RANK_MISMATCH",
                            f"Sample_id rank {rank_part!r} does not match "
                            f"Rank column {rank_int!r}.",
                        )
                    )

        # 7. Duplicate TCR checks
        design_key = (v_alpha, cdr3_alpha, j_alpha, v_beta, cdr3_beta, j_beta)
        if epitope_ok:
            if design_key in designs_by_epitope[epitope]:
                first_row = designs_by_epitope[epitope][design_key]
                errors.append(
                    ValidationIssue(
                        "error",
                        idx,
                        None,
                        "DUPLICATE_DESIGN",
                        f"Identical TCR design for {epitope} already present at row {first_row}.",
                    )
                )
            else:
                designs_by_epitope[epitope][design_key] = idx
            design_epitopes[design_key].append((epitope, idx))

    # Cross-row checks: single prefix
    if require_single_prefix and len(seen_prefixes) > 1:
        errors.append(
            ValidationIssue(
                "error",
                None,
                "Sample_id",
                "MULTIPLE_PREFIXES",
                f"Multiple Sample_id prefixes found in one CSV: {sorted(seen_prefixes)}.",
            )
        )

    # Cross-row checks: per-epitope count cap and consecutive ranks 1..N without gaps/ties
    for epitope, count in sorted(counts_by_epitope.items()):
        if (
            reference.max_designs_per_target is not None
            and count > reference.max_designs_per_target
        ):
            errors.append(
                ValidationIssue(
                    "error",
                    None,
                    "Rank",
                    "EXCEEDS_MAX_DESIGNS",
                    f"Epitope {epitope} has {count} designs; maximum allowed is "
                    f"{reference.max_designs_per_target}.",
                )
            )

        rank_entries = ranks_by_epitope[epitope]
        rank_seen: dict[int, int] = {}
        for rank_val, row_num in rank_entries:
            if rank_val in rank_seen:
                errors.append(
                    ValidationIssue(
                        "error",
                        row_num,
                        "Rank",
                        "DUPLICATE_RANK",
                        f"Duplicate Rank {rank_val} for epitope {epitope} "
                        f"(first seen at row {rank_seen[rank_val]}).",
                    )
                )
            else:
                rank_seen[rank_val] = row_num

        if rank_entries and len(rank_seen) == len(rank_entries):
            expected_set = set(range(1, len(rank_entries) + 1))
            actual_set = set(rank_seen)
            if actual_set != expected_set:
                missing_ranks = sorted(expected_set - actual_set)[:5]
                extra_ranks = sorted(actual_set - expected_set)[:5]
                errors.append(
                    ValidationIssue(
                        "error",
                        None,
                        "Rank",
                        "NON_CONSECUTIVE_RANKS",
                        f"Ranks for epitope {epitope} must be consecutive 1..{len(rank_entries)} "
                        f"with no gaps (missing: {missing_ranks}, unexpected: {extra_ranks}).",
                    )
                )

    # Cross-epitope identical TCR warning
    for _, occurrences in design_epitopes.items():
        unique_eps = {ep for ep, _ in occurrences}
        if len(unique_eps) > 1:
            row_list = [r for _, r in occurrences]
            warnings.append(
                ValidationIssue(
                    "warning",
                    row_list[0],
                    None,
                    "CROSS_EPITOPE_DUPLICATE",
                    f"Identical TCR exported for multiple epitopes across rows {row_list}; "
                    "cross-reactive designs may fail specificity controls.",
                )
            )

    summary = {
        "total_rows": len(rows),
        "designs_per_epitope": dict(counts_by_epitope),
        "prefixes": sorted(seen_prefixes),
    }
    return ValidationReport(errors=tuple(errors), warnings=tuple(warnings), summary=summary)


def validate_design_csv(
    csv_path: Path | str,
    ref: TCRReference | None = None,
    *,
    expected_prefix: str | None = None,
    require_single_prefix: bool = True,
    check_developability: bool = True,
) -> ValidationReport:
    """Load a design CSV file and validate it against TCRAFT and manifest rules."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    return validate_design_rows(
        rows,
        fieldnames=fieldnames,
        ref=ref,
        expected_prefix=expected_prefix,
        require_single_prefix=require_single_prefix,
        check_developability=check_developability,
    )
