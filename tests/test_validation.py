"""Tests for TCRAFT design validation rules (manifest-scoped and standalone)."""

from __future__ import annotations

from tdesi.export import DesignCandidate, build_design_rows
from tdesi.reference import (
    DESIGN_COLUMNS,
    TargetEpitope,
    TCRReference,
    load_reference,
    reference_with_targets,
)
from tdesi.validation import validate_design_rows


def _scoped_ref(max_designs: int = 5) -> TCRReference:
    return reference_with_targets(
        load_reference(),
        (
            TargetEpitope(epitope_number=1, peptide="SLLMWITQC", hla_allele="HLA-A*02:01"),
            TargetEpitope(epitope_number=2, peptide="GILGFVFTL", hla_allele="HLA-A*02:01"),
        ),
        max_designs_per_target=max_designs,
    )


def _sample_valid_rows(ref: TCRReference | None = None) -> list[dict[str, str]]:
    eff_ref = ref or _scoped_ref()
    candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha="CAVRSSNDYKLSF",
            cdr3_beta="CASSPSGWEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="SLLMWITQC",
            rank=1,
        ),
        DesignCandidate(
            v_alpha="TRAV1-2",
            v_beta="TRBV6-5",
            cdr3_alpha="CAVRDSNYQLIW",
            cdr3_beta="CASSLGQAYEQYF",
            j_alpha="TRAJ33",
            j_beta="TRBJ2-7",
            epitope="1" if eff_ref.targets else "SLLMWITQC",
            rank=2,
        ),
        DesignCandidate(
            v_alpha="TRAV12-2",
            v_beta="TRBV19",
            cdr3_alpha="CAVNDYKLSF",
            cdr3_beta="CASSIRSSYEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="GILGFVFTL",
            rank=1,
        ),
    ]
    return build_design_rows(candidates, prefix="my-run-1", ref=eff_ref)


def test_valid_designs_pass_cleanly_with_manifest_targets() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    report = validate_design_rows(
        rows, fieldnames=DESIGN_COLUMNS, ref=ref, expected_prefix="my-run-1"
    )

    assert report.is_valid
    assert report.errors == ()
    assert report.warnings == ()
    assert report.summary["total_rows"] == 3
    assert report.summary["designs_per_epitope"] == {"SLLMWITQC": 2, "GILGFVFTL": 1}
    assert report.summary["prefixes"] == ["my-run-1"]


def test_standalone_validation_without_fixed_targets() -> None:
    base_ref = load_reference()
    rows = _sample_valid_rows(base_ref)
    report = validate_design_rows(
        rows, fieldnames=DESIGN_COLUMNS, ref=base_ref, expected_prefix="my-run-1"
    )
    assert report.is_valid
    assert report.summary["designs_per_epitope"] == {"SLLMWITQC": 2, "GILGFVFTL": 1}


def test_catches_duplicated_anchor_in_assembled_sequence() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    rows[0]["Alpha Sequence"] = rows[0]["Alpha Sequence"].replace("TYLCAV", "TYLCCAV")
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)

    assert not report.is_valid
    assert any(err.code == "ALPHA_ASSEMBLY_MISMATCH" for err in report.errors)


def test_catches_invalid_prefix_and_mismatched_sample_id() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    rows[0]["Sample_id"] = "BadPrefix_2_1"
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)

    codes = {err.code for err in report.errors}
    assert "INVALID_PREFIX" in codes
    assert "SAMPLE_ID_EPITOPE_MISMATCH" in codes


def test_catches_rank_gaps_and_ties() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    rows[1]["Rank"] = "3"
    rows[1]["Sample_id"] = "my-run-1_1_3"
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)

    assert any(err.code == "NON_CONSECUTIVE_RANKS" for err in report.errors)

    rows_tie = _sample_valid_rows(ref)
    rows_tie[1]["Rank"] = "1"
    rows_tie[1]["Sample_id"] = "my-run-1_1_1"
    report_tie = validate_design_rows(rows_tie, fieldnames=DESIGN_COLUMNS, ref=ref)
    codes = {err.code for err in report_tie.errors}
    assert "DUPLICATE_RANK" in codes
    assert "DUPLICATE_SAMPLE_ID" in codes


def test_catches_duplicate_design_within_epitope_and_warns_across_epitopes() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    dup = dict(rows[0])
    dup["Rank"] = "3"
    dup["Sample_id"] = "my-run-1_1_3"
    rows.append(dup)
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)
    assert any(err.code == "DUPLICATE_DESIGN" for err in report.errors)

    # Identical TCR across epitope 1 and epitope 2 -> warning (not error)
    cross = _sample_valid_rows(ref)
    for col in (
        "V_alpha",
        "V_beta",
        "CDR3_alpha",
        "CDR3_beta",
        "J_alpha",
        "J_beta",
        "Alpha Sequence",
        "Beta Sequence",
    ):
        cross[2][col] = cross[0][col]
    report_cross = validate_design_rows(cross, fieldnames=DESIGN_COLUMNS, ref=ref)
    assert report_cross.is_valid
    assert any(w.code == "CROSS_EPITOPE_DUPLICATE" for w in report_cross.warnings)


def test_catches_exceeding_max_designs_per_epitope() -> None:
    ref = _scoped_ref(max_designs=5)
    base_candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha=f"CAVR{aa}SDYKLSF",
            cdr3_beta="CASSPSGWEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="SLLMWITQC",
        )
        for aa in "ADEFGH"
    ]
    rows = build_design_rows(base_candidates, prefix="cap-test", ref=ref, auto_rank=True)
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)

    assert not report.is_valid
    assert any(err.code == "EXCEEDS_MAX_DESIGNS" for err in report.errors)


def test_developability_warnings_do_not_invalidate_designs() -> None:
    ref = _scoped_ref()
    candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha="CAVRCSSNDYKLSF",  # internal C
            cdr3_beta="CASSNSTGWEQYF",  # N-X-T glycosylation sequon
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="SLLMWITQC",
            rank=1,
        )
    ]
    rows = build_design_rows(candidates, prefix="dev-warn", ref=ref)
    report = validate_design_rows(rows, fieldnames=DESIGN_COLUMNS, ref=ref)

    assert report.is_valid
    warn_codes = {w.code for w in report.warnings}
    assert "INTERNAL_CYSTEINE" in warn_codes
    assert "N_GLYCOSYLATION_MOTIF" in warn_codes


def test_catches_allele_suffix_and_wrong_header_order() -> None:
    ref = _scoped_ref()
    rows = _sample_valid_rows(ref)
    rows[0]["V_alpha"] = "TRAV21*01"
    report = validate_design_rows(rows, fieldnames=list(reversed(DESIGN_COLUMNS)), ref=ref)
    codes = {err.code for err in report.errors}
    assert "INVALID_COLUMNS" in codes
    assert "INVALID_GENE" in codes
