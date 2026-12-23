"""Tests for TCR alpha/beta sequence assembly."""

from __future__ import annotations

import pytest

from tdesi.assembly import assemble_alpha, assemble_beta, assemble_tcr
from tdesi.reference import load_reference


def test_full_chain_assembly_matches_tcraft_concatenation() -> None:
    ref = load_reference()
    assembled = assemble_tcr(
        v_alpha="TRAV21",
        cdr3_alpha="CAVRSSNDYKLSF",
        j_alpha="TRAJ20",
        v_beta="TRBV12-3",
        cdr3_beta="CASSPSGWEQYF",
        j_beta="TRBJ2-7",
        ref=ref,
    )

    expected_alpha_var = ref.trav["TRAV21"][:-1] + "CAVRSSNDYKLSF" + ref.traj["TRAJ20"][1:]
    expected_beta_var = ref.trbv["TRBV12-3"][:-1] + "CASSPSGWEQYF" + ref.trbj["TRBJ2-7"][1:]
    assert assembled.alpha_variable == expected_alpha_var
    assert assembled.beta_variable == expected_beta_var
    assert assembled.alpha_full == expected_alpha_var + ref.trac
    assert assembled.beta_full == expected_beta_var + ref.trbc


@pytest.mark.parametrize("j_gene", ["TRAJ33", "TRAJ38", "TRAJ55"])
def test_w_anchor_traj_assembly_no_duplication(j_gene: str) -> None:
    ref = load_reference()
    cdr3 = "CAVRDSNYQLIW"
    seq = assemble_alpha("TRAV1-2", cdr3, j_gene, ref, include_constant=False)

    expected = ref.trav["TRAV1-2"][:-1] + cdr3 + ref.traj[j_gene][1:]
    assert seq == expected
    assert "CCAV" not in seq
    assert "WW" not in seq


def test_w_anchor_traj_rejects_f_ending_cdr3() -> None:
    with pytest.raises(ValueError, match="must end with conserved 'W'"):
        assemble_alpha("TRAV1-2", "CAVRDSNYQLIF", "TRAJ33")


def test_rejects_length_out_of_bounds() -> None:
    with pytest.raises(ValueError, match="between 10 and 18"):
        assemble_beta("TRBV12-3", "CASSLGYTF", "TRBJ1-1")  # length 9

    with pytest.raises(ValueError, match="between 10 and 18"):
        assemble_beta("TRBV12-3", "CASSAAAAAAAAAAAAQYF", "TRBJ2-7")  # length 19


def test_rejects_unknown_gene() -> None:
    with pytest.raises(KeyError, match="Unknown TCRAFT V_beta"):
        assemble_beta("TRBV12-3*01", "CASSPSGWEQYF", "TRBJ2-7")
