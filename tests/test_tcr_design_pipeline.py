"""Tests for the Contrastive Atlas-Guided TCR Design pipeline schemas, manifest, and stages."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tdesi.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
    CORE_ALL_CONFORMER_COLUMNS,
    CORE_DOCK_ATLAS_COLUMNS,
    CORE_EVALUATED_COLUMNS,
    DESIGNED_CANDIDATE_COLUMNS,
    DOCK_ATLAS_COLUMNS,
    EVALUATED_CANDIDATE_COLUMNS,
    AllConformerScoreRecord,
    ConformerSpec,
    DesignedCandidateRecord,
    EvaluatedCandidateRecord,
    ScaffoldRecord,
    default_manifest_path,
    load_design_manifest,
    read_records_csv,
    resolve_conformer_path,
    to_design_candidates,
    write_records_csv,
)
from tdesi.reference import load_reference


def _write_synthetic_two_target_manifest(dest: Path) -> Path:
    ref = load_reference()
    payload = {
        "schema_version": "1.0.0",
        "team_slug": "demo-tcr",
        "team_display_name": "Demo-TCR",
        "modal_runs_volume": "tdesi-runs",
        "modal_weights_volume": "tdesi-weights",
        "local_cache_dir": str(dest.parent / "cache"),
        "chain_convention": {
            "hla_heavy": "A",
            "b2m": "B",
            "peptide": "C",
            "tcr_alpha": "D",
            "tcr_beta": "E",
        },
        "hla_a0201_heavy_seq": ref.hla_a0201_heavy_seq,
        "human_b2m_seq": ref.human_b2m_seq,
        "targets": {
            "NEO1": {
                "target_id": "NEO1",
                "epitope_number": 1,
                "peptide": "SLLMWNYQC",
                "wt_id": "NEO1_WT",
                "wt_peptide": "SLLMWNNQC",
                "hla_allele": "HLA-A*02:01",
                "portfolio_weights": {"NEO1_MD0": 0.65, "NEO1_S1": 0.35},
                "generation_multiplier": 2.0,
                "conformers": [
                    {
                        "conformer_id": "NEO1_MD0",
                        "peptide": "SLLMWNYQC",
                        "role": "positive_design",
                        "is_wt": False,
                        "modal_path": "demo/NEO1_MD0.cif",
                        "source_tool": "boltz2_md",
                    },
                    {
                        "conformer_id": "NEO1_S1",
                        "peptide": "SLLMWNYQC",
                        "role": "positive_design",
                        "is_wt": False,
                        "modal_path": "demo/NEO1_S1.cif",
                        "source_tool": "protenix",
                    },
                    {
                        "conformer_id": "NEO1_S0",
                        "peptide": "SLLMWNYQC",
                        "role": "positive_eval",
                        "is_wt": False,
                        "modal_path": "demo/NEO1_S0.cif",
                        "source_tool": "boltz2_xray",
                    },
                    {
                        "conformer_id": "NEO1_S2",
                        "peptide": "SLLMWNYQC",
                        "role": "positive_eval",
                        "is_wt": False,
                        "modal_path": "demo/NEO1_S2.cif",
                        "source_tool": "protenix",
                    },
                    {
                        "conformer_id": "NEO1_WT_S1",
                        "peptide": "SLLMWNNQC",
                        "role": "negative_eval",
                        "is_wt": True,
                        "modal_path": "demo/NEO1_WT_S1.cif",
                        "source_tool": "protenix",
                    },
                    {
                        "conformer_id": "NEO1_WT_MD1",
                        "peptide": "SLLMWNNQC",
                        "role": "negative_eval",
                        "is_wt": True,
                        "modal_path": "demo/NEO1_WT_MD1.cif",
                        "source_tool": "boltz2_md",
                    },
                    {
                        "conformer_id": "NEO1_WT_S0",
                        "peptide": "SLLMWNNQC",
                        "role": "negative_eval",
                        "is_wt": True,
                        "modal_path": "demo/NEO1_WT_S0.cif",
                        "source_tool": "boltz2_xray",
                    },
                ],
            },
            "NEO2": {
                "target_id": "NEO2",
                "epitope_number": 2,
                "peptide": "GILGFVFFL",
                "wt_id": "NEO2_WT",
                "wt_peptide": "GILGFVFSL",
                "hla_allele": "HLA-A*02:01",
                "portfolio_weights": {"NEO2_M0": 0.55, "NEO2_M4": 0.45},
                "generation_multiplier": 1.0,
                "conformers": [
                    {
                        "conformer_id": "NEO2_M0",
                        "peptide": "GILGFVFFL",
                        "role": "positive_design",
                        "is_wt": False,
                        "modal_path": "demo/NEO2_M0.cif",
                        "source_tool": "esmfold2",
                    },
                    {
                        "conformer_id": "NEO2_M4",
                        "peptide": "GILGFVFFL",
                        "role": "positive_design",
                        "is_wt": False,
                        "modal_path": "demo/NEO2_M4.cif",
                        "source_tool": "boltz2_md",
                    },
                    {
                        "conformer_id": "NEO2_M1",
                        "peptide": "GILGFVFFL",
                        "role": "positive_eval",
                        "is_wt": False,
                        "modal_path": "demo/NEO2_M1.cif",
                        "source_tool": "boltz2_xray",
                    },
                    {
                        "conformer_id": "NEO2_M2",
                        "peptide": "GILGFVFFL",
                        "role": "positive_eval",
                        "is_wt": False,
                        "modal_path": "demo/NEO2_M2.cif",
                        "source_tool": "protenix",
                    },
                    {
                        "conformer_id": "NEO2_M3",
                        "peptide": "GILGFVFFL",
                        "role": "positive_eval",
                        "is_wt": False,
                        "modal_path": "demo/NEO2_M3.cif",
                        "source_tool": "protenix",
                    },
                    {
                        "conformer_id": "NEO2_WT_M0",
                        "peptide": "GILGFVFSL",
                        "role": "negative_eval",
                        "is_wt": True,
                        "modal_path": "demo/NEO2_WT_M0.cif",
                        "source_tool": "esmfold2",
                    },
                    {
                        "conformer_id": "NEO2_WT_M1",
                        "peptide": "GILGFVFSL",
                        "role": "negative_eval",
                        "is_wt": True,
                        "modal_path": "demo/NEO2_WT_M1.cif",
                        "source_tool": "boltz2_xray",
                    },
                ],
            },
        },
        "unrelated_decoys": [
            {
                "decoy_id": "3REW",
                "peptide": "CLGGLLTMV",
                "pdb_id": "3REW",
                "notes": "HLA-A*02:01 decoy.",
            },
            {
                "decoy_id": "7ZUC",
                "peptide": "LLLGIGILV",
                "pdb_id": "7ZUC",
                "notes": "HLA-A*02:01 decoy.",
            },
        ],
        "geometry_gates": {
            "crossing_angle_min_deg": 25.0,
            "crossing_angle_max_deg": 85.0,
            "crossing_angle_ideal_deg": 50.0,
            "incident_angle_max_deg": 25.0,
            "require_canonical_polarity": True,
            "min_pep_contact_fraction": 0.25,
            "tcr_com_x_min_A": -2.0,
            "tcr_com_z_min_A": 15.0,
        },
        "contrastive_defaults": {
            "lambda_wt": 0.7,
            "lambda_mhc": 0.4,
            "gamma_repertoire": 0.25,
            "temperature": 0.2,
            "n_samples_per_scaffold": 100,
        },
        "budget_guardrails": {
            "modal_smoke_max_candidates_per_target": 30,
            "target_submission_count_per_epitope": 200,
            "guaranteed_tested_per_epitope": 100,
        },
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


@pytest.fixture(autouse=True)
def _default_synthetic_manifest(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    manifest_dir = tmp_path_factory.mktemp("tdesi_manifest")
    manifest_path = _write_synthetic_two_target_manifest(manifest_dir / "tdesi_manifest.json")
    monkeypatch.setenv("TDESI_MANIFEST_PATH", str(manifest_path))
    return manifest_path


def test_load_design_manifest_matches_reference_and_conformers() -> None:
    manifest = load_design_manifest()

    assert manifest.team_slug == "demo-tcr"
    assert manifest.schema_version == "1.0.0"
    assert manifest.chain_convention == {
        "hla_heavy": CHAIN_HLA_HEAVY,
        "b2m": CHAIN_B2M,
        "peptide": CHAIN_PEPTIDE,
        "tcr_alpha": CHAIN_TCR_ALPHA,
        "tcr_beta": CHAIN_TCR_BETA,
    }
    assert set(manifest.targets.keys()) == {"NEO1", "NEO2"}
    assert manifest.budget_guardrails.target_submission_count_per_epitope == 200
    assert manifest.budget_guardrails.guaranteed_tested_per_epitope == 100

    t1 = manifest.targets["NEO1"]
    assert t1.epitope_number == 1
    assert t1.peptide == "SLLMWNYQC"
    assert t1.hla_allele == "HLA-A*02:01"
    assert t1.wt_peptide == "SLLMWNNQC"
    assert [c.conformer_id for c in t1.conformers] == [
        "NEO1_MD0",
        "NEO1_S1",
        "NEO1_S0",
        "NEO1_S2",
        "NEO1_WT_S1",
        "NEO1_WT_MD1",
        "NEO1_WT_S0",
    ]
    assert [c.conformer_id for c in t1.positive_design_conformers] == ["NEO1_MD0", "NEO1_S1"]
    assert [c.conformer_id for c in t1.positive_eval_conformers] == [
        "NEO1_MD0",
        "NEO1_S1",
        "NEO1_S0",
        "NEO1_S2",
    ]
    assert [c.conformer_id for c in t1.negative_eval_conformers] == [
        "NEO1_WT_S1",
        "NEO1_WT_MD1",
        "NEO1_WT_S0",
    ]
    assert math.isclose(sum(t1.portfolio_weights.values()), 1.0, rel_tol=1e-9)
    assert set(t1.portfolio_weights) == {c.conformer_id for c in t1.positive_design_conformers}
    assert all(c.peptide == t1.wt_peptide for c in t1.negative_eval_conformers)
    assert all(c.peptide == t1.peptide for c in t1.positive_eval_conformers)

    t2 = manifest.targets["NEO2"]
    assert t2.epitope_number == 2
    assert t2.peptide == "GILGFVFFL"
    assert t2.hla_allele == "HLA-A*02:01"
    assert t2.wt_peptide == "GILGFVFSL"
    assert [c.conformer_id for c in t2.conformers] == [
        "NEO2_M0",
        "NEO2_M4",
        "NEO2_M1",
        "NEO2_M2",
        "NEO2_M3",
        "NEO2_WT_M0",
        "NEO2_WT_M1",
    ]
    assert [c.conformer_id for c in t2.positive_design_conformers] == ["NEO2_M0", "NEO2_M4"]
    assert [c.conformer_id for c in t2.positive_eval_conformers] == [
        "NEO2_M0",
        "NEO2_M4",
        "NEO2_M1",
        "NEO2_M2",
        "NEO2_M3",
    ]
    assert [c.conformer_id for c in t2.negative_eval_conformers] == ["NEO2_WT_M0", "NEO2_WT_M1"]
    assert math.isclose(sum(t2.portfolio_weights.values()), 1.0, rel_tol=1e-9)
    assert set(t2.portfolio_weights) == {c.conformer_id for c in t2.positive_design_conformers}
    assert all(c.peptide == t2.wt_peptide for c in t2.negative_eval_conformers)
    assert all(c.peptide == t2.peptide for c in t2.positive_eval_conformers)

    assert t1.conformer_by_id("NEO1_MD0").source_tool == "boltz2_md"
    with pytest.raises(KeyError, match="NOPE"):
        t1.conformer_by_id("NOPE")


def test_load_design_manifest_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = default_manifest_path()
    data = json.loads(src.read_text(encoding="utf-8"))
    data["team_slug"] = "override-team"
    custom = tmp_path / "manifest.json"
    custom.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setenv("TDESI_MANIFEST_PATH", str(custom))
    loaded = load_design_manifest()
    assert loaded.team_slug == "override-team"


def test_scaffold_record_csv_roundtrip(tmp_path: Path) -> None:
    rec = ScaffoldRecord(
        scaffold_id="NEO1_MD0_1AO7",
        target_id="NEO1",
        positive_conformer_id="NEO1_MD0",
        pdb_id="1AO7",
        v_alpha="TRAV12-2",
        j_alpha="TRAJ24",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        template_cdr3_alpha="CAVTTDSWGKLQF",
        template_cdr3_beta="CASRPGLAGGRPEQYF",
        cdr3a_len=13,
        cdr3b_len=16,
        crossing_angle_deg=65.4,
        incident_angle_deg=12.3,
        canonical_polarity=True,
        germline_pep_clashes=0,
        germline_pep_contacts=14,
        germline_score=3.75,
        docked_target_cif="dock/NEO1_MD0_1AO7_target.cif",
        docked_wt_cifs_json=json.dumps({"NEO1_WT_S0": "dock/wt_s0.cif"}),
        docked_mhc_only_cif="dock/NEO1_MD0_1AO7_mhc.cif",
    )
    csv_path = tmp_path / "dock_atlas_scaffolds.csv"
    write_records_csv([rec], csv_path, DOCK_ATLAS_COLUMNS)
    loaded = read_records_csv(csv_path, ScaffoldRecord, DOCK_ATLAS_COLUMNS)

    assert loaded == [rec]


def test_designed_candidate_record_csv_roundtrip(tmp_path: Path) -> None:
    rec_full = DesignedCandidateRecord(
        candidate_id="cand_001",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="NEO1_MD0_1AO7",
        design_engine="ligandmpnn+hermes_proxy",
        V_alpha="TRAV12-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
        mpnn_target_ll=-1.23,
        mpnn_wt_ll=-2.45,
        mpnn_mhc_ll=-2.10,
        mpnn_contrast_score=1.325,
        hermes_target_score=0.85,
        hermes_wt_max_score=0.22,
        hermes_contrast_score=0.63,
        vdj_log_pgen=-8.4,
        dev_warnings_count=0,
        composite_gen_score=2.15,
    )
    rec_sparse = DesignedCandidateRecord(
        candidate_id="cand_002",
        target_id="NEO2",
        Epitope="GILGFVFFL",
        design_conformer_id="NEO2_M0",
        scaffold_id="NEO2_M0_3QEQ",
        design_engine="mock",
        V_alpha="TRAV21",
        J_alpha="TRAJ20",
        CDR3_alpha="CAVRSSNDYKLSF",
        V_beta="TRBV12-3",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSPSGWEQYF",
    )
    csv_path = tmp_path / "designed_candidates.csv"
    write_records_csv([rec_full, rec_sparse], csv_path, DESIGNED_CANDIDATE_COLUMNS)
    loaded = read_records_csv(csv_path, DesignedCandidateRecord, DESIGNED_CANDIDATE_COLUMNS)

    assert loaded == [rec_full, rec_sparse]


def test_all_conformer_score_record_csv_roundtrip(tmp_path: Path) -> None:
    rec_gen = AllConformerScoreRecord(
        candidate_id="cand_001",
        target_id="NEO1",
        eval_conformer_id="NEO1_WT_S0",
        is_wt=True,
        eval_stage="gen_fast_score",
        score_mpnn_ll=-2.31,
        score_hermes=0.12,
        score_clashes=2,
    )
    rec_cofold = AllConformerScoreRecord(
        candidate_id="cand_001",
        target_id="NEO1",
        eval_conformer_id="NEO1_MD0",
        is_wt=False,
        eval_stage="cofold_induced_fit",
        cofold_iptm=0.84,
        cofold_cdr3_pep_ipae=3.12,
        cofold_pep_rmsd_to_conformer=0.68,
    )
    csv_path = tmp_path / "all_conformer_scores.csv"
    write_records_csv([rec_gen, rec_cofold], csv_path, ALL_CONFORMER_SCORE_COLUMNS)
    loaded = read_records_csv(csv_path, AllConformerScoreRecord, ALL_CONFORMER_SCORE_COLUMNS)

    assert loaded == [rec_gen, rec_cofold]


def test_evaluated_candidate_record_csv_roundtrip_and_conversion(tmp_path: Path) -> None:
    rec = EvaluatedCandidateRecord(
        candidate_id="cand_001",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        V_alpha="TRAV1-2",
        V_beta="TRBV6-5",
        CDR3_alpha="CAVRDSNYQLIW",
        CDR3_beta="CASSLGQAYEQYF",
        J_alpha="TRAJ33",
        J_beta="TRBJ2-7",
        design_conformer_id="NEO1_MD0",
        scaffold_id="NEO1_MD0_1AO7",
        target_iptm=0.86,
        target_cdr3_pep_ipae=2.95,
        wt_iptm=0.62,
        wt_cdr3_pep_ipae=7.4,
        delta_ipae_wt_minus_target=4.45,
        delta_iptm_target_minus_wt=0.24,
        decoy_max_iptm=0.31,
        crossing_angle_deg=66.2,
        incident_angle_deg=11.0,
        canonical_polarity=True,
        pep_contact_fraction=0.42,
        induced_fit_nearest_conformer="NEO1_MD0",
        induced_fit_pep_rmsd=0.55,
        protenix_iptm=0.83,
        protenix_delta_ipae=3.9,
        final_score=1.92,
        Rank=1,
    )
    csv_path = tmp_path / "evaluated_candidates.csv"
    write_records_csv([rec], csv_path, EVALUATED_CANDIDATE_COLUMNS)
    loaded = read_records_csv(csv_path, EvaluatedCandidateRecord, EVALUATED_CANDIDATE_COLUMNS)

    assert loaded == [rec]

    sub_cands = to_design_candidates(loaded)
    assert len(sub_cands) == 1
    assert sub_cands[0].v_alpha == "TRAV1-2"
    assert sub_cands[0].j_alpha == "TRAJ33"
    assert sub_cands[0].cdr3_alpha == "CAVRDSNYQLIW"
    assert sub_cands[0].epitope == "SLLMWNYQC"
    assert sub_cands[0].rank == 1


def test_read_records_csv_errors_on_empty_or_missing_columns(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_records_csv(empty, ScaffoldRecord, DOCK_ATLAS_COLUMNS)

    bad = tmp_path / "bad.csv"
    bad.write_text("scaffold_id,target_id\ns1,YLS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_records_csv(bad, ScaffoldRecord, DOCK_ATLAS_COLUMNS)


def test_schema_v1_csv_backward_compatibility(tmp_path: Path) -> None:
    import csv

    def _write_core_csv(path: Path, columns: tuple[str, ...], row: dict[str, str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)

    # 1. ScaffoldRecord v1 CSV (omits v_alpha_identity, v_beta_identity, germline_repacked)
    assert set(CORE_DOCK_ATLAS_COLUMNS) < set(DOCK_ATLAS_COLUMNS)
    scaf_csv = tmp_path / "scaffolds_v1.csv"
    _write_core_csv(
        scaf_csv,
        CORE_DOCK_ATLAS_COLUMNS,
        {
            "scaffold_id": "S1",
            "target_id": "NEO1",
            "positive_conformer_id": "NEO1_MD0",
            "pdb_id": "1AO7",
            "v_alpha": "TRAV12-2",
            "j_alpha": "TRAJ24",
            "v_beta": "TRBV6-5",
            "j_beta": "TRBJ2-7",
            "template_cdr3_alpha": "CAVTTDSWGKLQF",
            "template_cdr3_beta": "CASRPGLAGGRPEQYF",
            "cdr3a_len": "13",
            "cdr3b_len": "16",
            "crossing_angle_deg": "65.0",
            "incident_angle_deg": "12.0",
            "canonical_polarity": "true",
            "germline_pep_clashes": "0",
            "germline_pep_contacts": "14",
            "germline_score": "3.5",
            "docked_target_cif": "dock/t.cif",
            "docked_wt_cifs_json": "{}",
            "docked_mhc_only_cif": "dock/m.cif",
        },
    )
    for req in (None, CORE_DOCK_ATLAS_COLUMNS):
        loaded_scaf = read_records_csv(scaf_csv, ScaffoldRecord, required_columns=req)
        assert len(loaded_scaf) == 1
        assert loaded_scaf[0].v_alpha_identity is None
        assert loaded_scaf[0].v_beta_identity is None
        assert loaded_scaf[0].germline_repacked is False

    # 2. AllConformerScoreRecord v1 CSV (omits engine)
    assert set(CORE_ALL_CONFORMER_COLUMNS) < set(ALL_CONFORMER_SCORE_COLUMNS)
    ac_csv = tmp_path / "all_conf_v1.csv"
    _write_core_csv(
        ac_csv,
        CORE_ALL_CONFORMER_COLUMNS,
        {
            "candidate_id": "c1",
            "target_id": "NEO1",
            "eval_conformer_id": "NEO1_MD0",
            "is_wt": "false",
            "eval_stage": "cofold_induced_fit",
            "score_mpnn_ll": "",
            "score_hermes": "",
            "score_clashes": "",
            "cofold_iptm": "0.81",
            "cofold_cdr3_pep_ipae": "3.4",
            "cofold_pep_rmsd_to_conformer": "0.7",
        },
    )
    for req in (None, CORE_ALL_CONFORMER_COLUMNS):
        loaded_ac = read_records_csv(ac_csv, AllConformerScoreRecord, required_columns=req)
        assert len(loaded_ac) == 1
        assert loaded_ac[0].engine == ""
        assert loaded_ac[0].cofold_iptm == pytest.approx(0.81)

    # 3. EvaluatedCandidateRecord v1 CSV (omits all 13 new optional v2 columns)
    assert set(CORE_EVALUATED_COLUMNS) < set(EVALUATED_CANDIDATE_COLUMNS)
    ev_row = {col: "" for col in CORE_EVALUATED_COLUMNS}
    ev_row.update(
        {
            "candidate_id": "c1",
            "target_id": "NEO1",
            "Epitope": "SLLMWNYQC",
            "V_alpha": "TRAV12-2",
            "V_beta": "TRBV6-5",
            "CDR3_alpha": "CAVRDSNYQLIW",
            "CDR3_beta": "CASSLGQAYEQYF",
            "J_alpha": "TRAJ33",
            "J_beta": "TRBJ2-7",
            "design_conformer_id": "NEO1_MD0",
            "scaffold_id": "S1",
            "target_iptm": "0.85",
            "canonical_polarity": "true",
            "final_score": "1.5",
            "Rank": "1",
        }
    )
    ev_csv = tmp_path / "eval_v1.csv"
    _write_core_csv(ev_csv, CORE_EVALUATED_COLUMNS, ev_row)
    for req in (None, CORE_EVALUATED_COLUMNS):
        loaded_ev = read_records_csv(ev_csv, EvaluatedCandidateRecord, required_columns=req)
        assert len(loaded_ev) == 1
        ev = loaded_ev[0]
        assert ev.target_pep_tcr_iptm is None
        assert ev.wt_pep_tcr_iptm is None
        assert ev.decoy_min_cdr3_pep_ipae is None
        assert ev.delta_decoy_ipae is None
        assert ev.decoy_max_pep_tcr_iptm is None
        assert ev.delta_decoy_pair_iptm is None
        assert ev.template_delta_ipae is None
        assert ev.protenix_wt_iptm is None
        assert ev.protenix_delta_iptm is None
        assert ev.protenix_geom_pass is None
        assert ev.protenix_tier0 is None
        assert ev.triple_engine_t0 is None
        assert ev.n_diffusion_samples is None


def test_schema_v2_csv_roundtrip_all_new_fields(tmp_path: Path) -> None:
    scaf = ScaffoldRecord(
        scaffold_id="S2",
        target_id="NEO1",
        positive_conformer_id="NEO1_MD0",
        pdb_id="1AO7",
        v_alpha="TRAV12-2",
        j_alpha="TRAJ24",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        template_cdr3_alpha="CAVTTDSWGKLQF",
        template_cdr3_beta="CASRPGLAGGRPEQYF",
        cdr3a_len=13,
        cdr3b_len=16,
        crossing_angle_deg=64.5,
        incident_angle_deg=11.2,
        canonical_polarity=True,
        germline_pep_clashes=0,
        germline_pep_contacts=15,
        germline_score=4.1,
        docked_target_cif="dock/t.cif",
        docked_wt_cifs_json="{}",
        docked_mhc_only_cif="dock/m.cif",
        v_alpha_identity=0.9825,
        v_beta_identity=0.9412,
        germline_repacked=True,
    )
    scaf_csv = tmp_path / "scaffolds_v2.csv"
    write_records_csv([scaf], scaf_csv, DOCK_ATLAS_COLUMNS)
    assert read_records_csv(scaf_csv, ScaffoldRecord, DOCK_ATLAS_COLUMNS) == [scaf]

    ac = AllConformerScoreRecord(
        candidate_id="c1",
        target_id="NEO1",
        eval_conformer_id="NEO1_MD0",
        is_wt=False,
        eval_stage="cofold_induced_fit",
        cofold_iptm=0.88,
        cofold_cdr3_pep_ipae=2.7,
        cofold_pep_rmsd_to_conformer=0.45,
        engine="boltz2_xray",
    )
    ac_csv = tmp_path / "all_conf_v2.csv"
    write_records_csv([ac], ac_csv, ALL_CONFORMER_SCORE_COLUMNS)
    assert read_records_csv(ac_csv, AllConformerScoreRecord, ALL_CONFORMER_SCORE_COLUMNS) == [ac]

    def _ev(cid: str, geom_pass: bool | None) -> EvaluatedCandidateRecord:
        return EvaluatedCandidateRecord(
            candidate_id=cid,
            target_id="NEO1",
            Epitope="SLLMWNYQC",
            V_alpha="TRAV12-2",
            V_beta="TRBV6-5",
            CDR3_alpha="CAVRDSNYQLIW",
            CDR3_beta="CASSLGQAYEQYF",
            J_alpha="TRAJ33",
            J_beta="TRBJ2-7",
            design_conformer_id="NEO1_MD0",
            scaffold_id="S2",
            target_iptm=0.88,
            target_cdr3_pep_ipae=2.5,
            target_pep_tcr_iptm=0.79,
            wt_iptm=0.61,
            wt_cdr3_pep_ipae=7.8,
            wt_pep_tcr_iptm=0.41,
            delta_ipae_wt_minus_target=5.3,
            delta_iptm_target_minus_wt=0.27,
            decoy_max_iptm=0.33,
            decoy_min_cdr3_pep_ipae=11.4,
            delta_decoy_ipae=8.9,
            decoy_max_pep_tcr_iptm=0.21,
            delta_decoy_pair_iptm=0.58,
            template_delta_ipae=4.2,
            protenix_iptm=0.86,
            protenix_wt_iptm=0.55,
            protenix_delta_iptm=0.31,
            protenix_delta_ipae=4.8,
            protenix_geom_pass=geom_pass,
            protenix_tier0=True if geom_pass is True else (False if geom_pass is False else None),
            triple_engine_t0=True if geom_pass is True else None,
            n_diffusion_samples=10,
            final_score=2.4,
            Rank=1,
        )

    ev_recs = [_ev("c_none", None), _ev("c_true", True), _ev("c_false", False)]
    ev_csv = tmp_path / "eval_v2.csv"
    write_records_csv(ev_recs, ev_csv, EVALUATED_CANDIDATE_COLUMNS)
    reloaded = read_records_csv(ev_csv, EvaluatedCandidateRecord, EVALUATED_CANDIDATE_COLUMNS)
    assert reloaded == ev_recs
    assert [r.protenix_geom_pass for r in reloaded] == [None, True, False]


def test_resolve_conformer_path_and_generation_multiplier(tmp_path: Path) -> None:
    # Absolute local_path takes precedence even when modal_path is set.
    abs_cif = (tmp_path / "abs_conf.cif").resolve()
    c_abs = ConformerSpec(
        conformer_id="C_ABS",
        peptide="SLLMWNYQC",
        role="positive_design",
        is_wt=False,
        source_tool="local",
        modal_path="/vol/ignored.cif",
        local_path=str(abs_cif),
    )
    assert resolve_conformer_path(c_abs, tmp_path / "cache", "NEO1") == abs_cif

    # Relative local_path resolves against manifest_dir when file exists there.
    manifest_dir = tmp_path / "manifests"
    rel_file = manifest_dir / "models" / "rel_conf.cif"
    rel_file.parent.mkdir(parents=True)
    rel_file.write_text("data_\n", encoding="utf-8")
    c_rel = ConformerSpec(
        conformer_id="C_REL",
        peptide="SLLMWNYQC",
        role="positive_design",
        is_wt=False,
        source_tool="local",
        local_path="models/rel_conf.cif",
    )
    assert resolve_conformer_path(c_rel, tmp_path / "cache", "NEO1", manifest_dir) == rel_file

    # Relative local_path not present under manifest_dir falls back to CWD / local_path.
    assert (
        resolve_conformer_path(c_rel, tmp_path / "cache", "NEO1", tmp_path / "empty_dir")
        == Path.cwd() / "models/rel_conf.cif"
    )

    # Empty local_path falls back to cache_dir / "targets" / target_id / basename(modal_path).
    c_modal = ConformerSpec(
        conformer_id="C_MOD",
        peptide="SLLMWNYQC",
        role="negative_eval",
        is_wt=True,
        source_tool="boltz2",
        modal_path="/runs/pmhc/NEO1_WT_S0.cif",
    )
    assert (
        resolve_conformer_path(c_modal, tmp_path / "cache", "NEO1")
        == tmp_path / "cache" / "targets" / "NEO1" / "NEO1_WT_S0.cif"
    )

    # Default manifest sets YLS=2.0 and AID=1.0; custom manifest preserves override.
    default_manifest = load_design_manifest()
    assert default_manifest.targets["NEO1"].generation_multiplier == 2.0
    assert default_manifest.targets["NEO2"].generation_multiplier == 1.0

    src = default_manifest_path()
    data = json.loads(src.read_text(encoding="utf-8"))
    data["targets"]["NEO1"]["generation_multiplier"] = 2.5
    data["targets"]["NEO1"]["conformers"][0].pop("modal_path")
    data["targets"]["NEO1"]["conformers"][0]["local_path"] = "local/yls_md0.cif"
    custom = tmp_path / "manifest_v2.json"
    custom.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_design_manifest(custom)
    assert loaded.targets["NEO1"].generation_multiplier == 2.5
    assert loaded.targets["NEO2"].generation_multiplier == 1.0
    assert loaded.targets["NEO1"].conformers[0].modal_path == ""
    assert loaded.targets["NEO1"].conformers[0].local_path == "local/yls_md0.cif"


# ---------------------------------------------------------------------------
# Stage 2: contrastive_design.py
# ---------------------------------------------------------------------------


def _const_row(val_map: dict[str, float], default: float = -3.0) -> list[float]:
    from tdesi.pipelines.contrastive_design import AA_ALPHABET

    return [val_map.get(aa, default) for aa in AA_ALPHABET]


def test_contrastive_logits_exact_formula_and_wt_agg() -> None:
    from tdesi.pipelines.contrastive_design import (
        AA_TO_IDX,
        compute_contrastive_logits,
    )

    target = [_const_row({"Y": 0.5, "A": -1.0, "C": 2.0})]
    wt1 = [_const_row({"Y": 0.2, "A": -0.5})]
    wt2 = [_const_row({"Y": -0.4, "A": 1.0})]
    mhc = [_const_row({"Y": -0.2, "A": 0.5})]
    prior = [_const_row({"Y": -1.2, "A": -0.8})]

    lam_wt, lam_mhc, gamma = 0.7, 0.4, 0.25

    res_max = compute_contrastive_logits(
        target,
        [wt1, wt2],
        mhc,
        prior,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        wt_agg="max",
        disallow_internal_cys=True,
        normalize_inputs=False,
    )
    res_mean = compute_contrastive_logits(
        target,
        [wt1, wt2],
        mhc,
        prior,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        wt_agg="mean",
        disallow_internal_cys=True,
        normalize_inputs=False,
    )

    y_idx = AA_TO_IDX["Y"]
    a_idx = AA_TO_IDX["A"]
    c_idx = AA_TO_IDX["C"]

    # Internal cysteine masked to -inf
    assert math.isinf(res_max[0][c_idx]) and res_max[0][c_idx] < 0
    assert math.isinf(res_mean[0][c_idx]) and res_mean[0][c_idx] < 0

    # Exact Target - lambda_wt * agg_wt(WT) - lambda_mhc * MHC + gamma * prior
    assert res_max[0][y_idx] == pytest.approx(0.5 - lam_wt * 0.2 - lam_mhc * (-0.2) + gamma * -1.2)
    assert res_max[0][a_idx] == pytest.approx(-1.0 - lam_wt * 1.0 - lam_mhc * 0.5 + gamma * -0.8)
    assert res_mean[0][y_idx] == pytest.approx(
        0.5 - lam_wt * ((0.2 - 0.4) / 2.0) - lam_mhc * (-0.2) + gamma * -1.2
    )
    assert res_mean[0][a_idx] == pytest.approx(
        -1.0 - lam_wt * ((-0.5 + 1.0) / 2.0) - lam_mhc * 0.5 + gamma * -0.8
    )

    # Multi-state positive averaging with weights (e.g. NEO1_MD0 0.65 / NEO1_S1 0.35)
    target_2 = [_const_row({"Y": 1.5, "A": -2.0})]
    res_multi = compute_contrastive_logits(
        [target, target_2],
        [wt1],
        mhc_log_probs=None,
        prior_log_probs=None,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        target_weights=[0.65, 0.35],
        wt_agg="max",
        normalize_inputs=False,
    )
    expected_y = (0.65 * 0.5 + 0.35 * 1.5) - lam_wt * 0.2
    assert res_multi[0][y_idx] == pytest.approx(expected_y)


def test_contrastive_sampling_anchors_w_traj_length_and_determinism() -> None:
    from tdesi.assembly import assemble_tcr
    from tdesi.pipelines.contrastive_design import (
        filter_developability_and_tcraft,
        sample_contrastive_cdr3,
    )

    ref = load_reference()
    assert set(ref.w_anchor_traj_genes) == {"TRAJ33", "TRAJ38", "TRAJ55"}

    # Interior length 10 -> total length 12 (valid for 10..18)
    logits = [
        _const_row({"G": 1.0, "S": 0.9, "A": 0.8, "Y": 0.7, "R": 0.6, "D": 0.5}) for _ in range(10)
    ]

    for j_gene in ("TRAJ33", "TRAJ38", "TRAJ55"):
        j_anchor = ref.expected_j_anchor("alpha", j_gene)
        assert j_anchor == "W"
        s1 = sample_contrastive_cdr3(
            logits, 8, v_anchor="C", j_anchor=j_anchor, temperature=0.8, seed=123
        )
        s2 = sample_contrastive_cdr3(
            logits, 8, v_anchor="C", j_anchor=j_anchor, temperature=0.8, seed=123
        )
        assert s1 == s2
        assert len(s1) == 8
        for cdr3a in s1:
            assert len(cdr3a) == 12
            assert cdr3a[0] == "C"
            assert cdr3a[-1] == "W"
            assert "C" not in cdr3a[1:-1]
            chk = filter_developability_and_tcraft(
                cdr3a, chain="alpha", v_gene="TRAV1-2", j_gene=j_gene, ref=ref
            )
            assert chk.passes_clean
            # Strict assembly succeeds with W-anchor TRAJ gene
            assembled = assemble_tcr(
                "TRAV1-2", cdr3a, j_gene, "TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref=ref
            )
            assert assembled.alpha_full.endswith(ref.trac)

    # Length bounds: 10..18 inclusive (interior 8..16)
    ok_min = sample_contrastive_cdr3(
        [_const_row({"A": 1.0, "G": 0.9}) for _ in range(8)],
        3,
        v_anchor="C",
        j_anchor="F",
        temperature=0.9,
        seed=7,
    )
    assert all(len(s) == 10 for s in ok_min)
    ok_max = sample_contrastive_cdr3(
        [_const_row({"A": 1.0, "G": 0.9}) for _ in range(16)],
        3,
        v_anchor="C",
        j_anchor="F",
        temperature=0.9,
        seed=7,
    )
    assert all(len(s) == 18 for s in ok_max)

    with pytest.raises(ValueError, match="must be between 10 and 18"):
        sample_contrastive_cdr3([_const_row({"A": 1.0}) for _ in range(7)], 1)
    with pytest.raises(ValueError, match="must be between 10 and 18"):
        sample_contrastive_cdr3([_const_row({"A": 1.0}) for _ in range(17)], 1)


def test_developability_filter_catches_cys_nglyc_and_homopolymer() -> None:
    from tdesi.pipelines.contrastive_design import filter_developability_and_tcraft

    c_chk = filter_developability_and_tcraft(
        "CAVRCSSDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert c_chk.has_internal_cys and "INTERNAL_CYSTEINE" in c_chk.warnings
    assert not c_chk.passes_clean

    n_chk = filter_developability_and_tcraft(
        "CAVRNSTDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert n_chk.has_nglyc and "N_GLYCOSYLATION_MOTIF" in n_chk.warnings
    assert not n_chk.passes_clean

    # Proline at X position blocks N-glycosylation sequon
    np_chk = filter_developability_and_tcraft(
        "CAVRNPSDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert not np_chk.has_nglyc
    assert np_chk.passes_clean

    h_chk = filter_developability_and_tcraft(
        "CAVGGGGDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert h_chk.has_homopolymer and "HOMOPOLYMER_RUN" in h_chk.warnings
    assert not h_chk.passes_clean

    bad_anchor = filter_developability_and_tcraft(
        "CAVRDSNYQLIF", expected_v_anchor="C", expected_j_anchor="W"
    )
    assert not bad_anchor.is_valid_tcraft
    assert any("INVALID_J_ANCHOR" in e for e in bad_anchor.errors)


def test_contrastive_design_pipeline_all_7_conformers_and_determinism(tmp_path: Path) -> None:
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        HermesBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )

    manifest = load_design_manifest()
    scaffolds = [
        ScaffoldRecord(
            scaffold_id="NEO1_MD0_TEST",
            target_id="NEO1",
            positive_conformer_id="NEO1_MD0",
            pdb_id="1AO7",
            v_alpha="TRAV1-2",
            j_alpha="TRAJ33",  # W-anchor!
            v_beta="TRBV6-5",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRDSNYQLIW",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=12,
            cdr3b_len=13,
            crossing_angle_deg=66.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=10,
            germline_score=3.0,
            docked_target_cif="nonexistent_yls_target.cif",
            docked_wt_cifs_json=json.dumps(
                {
                    c.conformer_id: f"{c.conformer_id}.cif"
                    for c in manifest.targets["NEO1"].negative_eval_conformers
                }
            ),
            docked_mhc_only_cif="nonexistent_yls_mhc.cif",
        ),
        ScaffoldRecord(
            scaffold_id="NEO2_M0_TEST",
            target_id="NEO2",
            positive_conformer_id="NEO2_M0",
            pdb_id="3QEQ",
            v_alpha="TRAV21",
            j_alpha="TRAJ20",
            v_beta="TRBV12-3",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRSSNDYKLSF",
            template_cdr3_beta="CASSPSGWEQYF",
            cdr3a_len=13,
            cdr3b_len=12,
            crossing_angle_deg=64.0,
            incident_angle_deg=14.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=9,
            germline_score=2.8,
            docked_target_cif="nonexistent_aid_target.cif",
            docked_wt_cifs_json=json.dumps(
                {
                    c.conformer_id: f"{c.conformer_id}.cif"
                    for c in manifest.targets["NEO2"].negative_eval_conformers
                }
            ),
            docked_mhc_only_cif="nonexistent_aid_mhc.cif",
        ),
    ]
    cfg = ContrastiveDesignConfig(
        n_samples_per_scaffold=4,
        temperature=0.6,
        seed=99,
        score_all_conformers=True,
    )
    r1 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "run1",
        config=cfg,
        if_scorer=MockInverseFoldingBackend(seed=99),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    r2 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "run2",
        config=cfg,
        if_scorer=MockInverseFoldingBackend(seed=99),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )

    assert len(r1.candidates) == 8  # 4 per scaffold × 2 targets
    assert [(c.CDR3_alpha, c.CDR3_beta) for c in r1.candidates] == [
        (c.CDR3_alpha, c.CDR3_beta) for c in r2.candidates
    ]
    yls_cands = [c for c in r1.candidates if c.target_id == "NEO1"]
    assert all(c.CDR3_alpha.startswith("C") and c.CDR3_alpha.endswith("W") for c in yls_cands)

    # All-conformer matrix: 7 conformers per target × 4 candidates per target = 28 each, 56 total
    assert r1.all_conformer_scores_csv is not None and r1.all_conformer_scores_csv.exists()
    loaded_scores = read_records_csv(
        r1.all_conformer_scores_csv, AllConformerScoreRecord, ALL_CONFORMER_SCORE_COLUMNS
    )
    assert len(loaded_scores) == 56
    yls_confs = {s.eval_conformer_id for s in loaded_scores if s.target_id == "NEO1"}
    aid_confs = {s.eval_conformer_id for s in loaded_scores if s.target_id == "NEO2"}
    assert yls_confs == {
        "NEO1_MD0",
        "NEO1_S1",
        "NEO1_S0",
        "NEO1_S2",
        "NEO1_WT_S1",
        "NEO1_WT_MD1",
        "NEO1_WT_S0",
    }
    assert aid_confs == {
        "NEO2_M0",
        "NEO2_M4",
        "NEO2_M1",
        "NEO2_M2",
        "NEO2_M3",
        "NEO2_WT_M0",
        "NEO2_WT_M1",
    }
    assert all(s.eval_stage == "gen_fast_score" for s in loaded_scores)


# ---------------------------------------------------------------------------
# Stage 1: dock_atlas.py
# ---------------------------------------------------------------------------


def _make_residue(
    chain_id: str,
    seqid: int,
    resname: str,
    aa: str,
    ca_xyz: tuple[float, float, float],
) -> object:
    from tdesi.pipelines.dock_atlas import AtomRecord, ResidueData

    x, y, z = ca_xyz
    return ResidueData(
        chain_id=chain_id,
        seqid=seqid,
        icode="",
        resname=resname,
        aa=aa,
        atoms=[
            AtomRecord(
                name="CA",
                element="C",
                resname=resname,
                seqid=seqid,
                icode="",
                chain_id=chain_id,
                x=x,
                y=y,
                z=z,
            )
        ],
    )


def _build_synthetic_tcr_pmhc(
    *,
    crossing_deg: float = 67.9,
    swap_polarity: bool = False,
    tilt_deg: float = 0.0,
    peptide_seq: str = "SLLMWNYQC",
) -> object:
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        HLA_ALPHA1_HELIX_RANGE,
        HLA_ALPHA2_HELIX_RANGE,
        HLA_FLOOR_RESIDUES,
        StructureData,
    )

    mhc_res = []
    # Build HLA-A*02:01 groove: floor at z=0, α1 helix at y=+7.5 z=8, α2 helix at y=-7.5 z=8.
    # Span 36 A along x (step 1.0) so variance(x) >> variance(y), matching real HLA grooves.
    for i in range(1, 181):
        if i in HLA_ALPHA1_HELIX_RANGE:
            x = -18.0 + 1.0 * (i - HLA_ALPHA1_HELIX_RANGE.start)
            ca = (x, 7.5, 8.0)
        elif i in HLA_ALPHA2_HELIX_RANGE:
            x = -18.0 + 1.0 * (i - HLA_ALPHA2_HELIX_RANGE.start)
            ca = (x, -7.5, 8.0)
        elif i in HLA_FLOOR_RESIDUES:
            x = -10.0 + 0.6 * (i % 30)
            ca = (x, 0.0, 0.0)
        else:
            ca = (-15.0 + 0.1 * i, 12.0 if i % 2 == 0 else -12.0, -2.0)
        mhc_res.append(_make_residue("A", i, "ALA", "A", ca))

    b2m_res = [
        _make_residue("B", i, "ALA", "A", (20.0 + 0.1 * i, 0.0, -10.0)) for i in range(1, 11)
    ]

    # Peptide runs N->C along +x at y=0, z=6.
    pep_res = [
        _make_residue("C", i + 1, AA1_TO_3[aa], aa, (-12.0 + 3.0 * i, 0.0, 6.0))
        for i, aa in enumerate(peptide_seq)
    ]

    # Place TCR Vα and Vβ centered above groove at z=24..34 tilted by tilt_deg toward +x.
    rad = math.radians(crossing_deg)
    dx = 8.0 * math.cos(rad)
    dy = 8.0 * math.sin(rad)
    tilt_rad = math.radians(tilt_deg)
    if swap_polarity:
        va_center = (dx, dy)
        vb_center = (-dx, -dy)
    else:
        va_center = (-dx, -dy)
        vb_center = (dx, dy)

    va_res = []
    vb_res = []
    for k in range(12):
        # z goes from 18 (CDR interface) to 40 (distal)
        dz = 2.0 * k
        x_shift = dz * math.sin(tilt_rad)
        z_pos = 18.0 + dz * math.cos(tilt_rad)
        va_res.append(
            _make_residue("D", k + 1, "GLY", "G", (va_center[0] + x_shift, va_center[1], z_pos))
        )
        vb_res.append(
            _make_residue("E", k + 1, "GLY", "G", (vb_center[0] + x_shift, vb_center[1], z_pos))
        )

    return StructureData(
        name="synthetic",
        chains={"A": mhc_res, "B": b2m_res, "C": pep_res, "D": va_res, "E": vb_res},
    )


def test_dock_atlas_gene_normalization_mapping_and_w_anchors() -> None:
    from tdesi.pipelines.dock_atlas import (
        map_to_tcraft_gene,
        normalize_imgt_gene,
        score_v_pair_expression_prior,
        validate_cdr3_anchors,
    )

    ref = load_reference()
    assert normalize_imgt_gene("TRAV12-2*01") == "TRAV12-2"
    assert normalize_imgt_gene("HUMAN_TRBJ02-07*02") == "TRBJ2-7"
    assert normalize_imgt_gene("TRAV14DV4*01") == "TRAV14/DV4"

    assert map_to_tcraft_gene("TRAV12-2*01", "trav", ref) == "TRAV12-2"
    assert map_to_tcraft_gene("TRAV14", "trav", ref) == "TRAV14/DV4"
    assert map_to_tcraft_gene("TRAJ04*01", "traj", ref) == "TRAJ4"
    assert map_to_tcraft_gene("TRBV06-05*01", "trbv", ref) == "TRBV6-5"
    assert map_to_tcraft_gene("TRBJ2-7*01", "trbj", ref) == "TRBJ2-7"
    assert map_to_tcraft_gene("TRAV999*01", "trav", ref) is None

    # W-anchor genes (TRAJ33, TRAJ38, TRAJ55)
    for j_gene in ("TRAJ33", "TRAJ38", "TRAJ55"):
        ok, reason = validate_cdr3_anchors("CAVRDSNYQLIW", "alpha", "TRAV1-2", j_gene, ref)
        assert ok and reason == "ok"
        bad_ok, bad_reason = validate_cdr3_anchors("CAVRDSNYQLIF", "alpha", "TRAV1-2", j_gene, ref)
        assert not bad_ok and "bad_j_anchor" in bad_reason

    # Length & anchor errors
    assert not validate_cdr3_anchors("CAVRSDW", "alpha", "TRAV1-2", "TRAJ33", ref)[0]
    assert not validate_cdr3_anchors("C" + "A" * 18 + "F", "alpha", "TRAV21", "TRAJ20", ref)[0]
    assert not validate_cdr3_anchors("AAVRSSNDYKLSF", "alpha", "TRAV21", "TRAJ20", ref)[0]

    # Preferred V pair gets higher prior than unknown pair
    hi = score_v_pair_expression_prior("TRAV12-2", "TRBV6-5", ref=ref)
    lo = score_v_pair_expression_prior("TRAV41", "TRBV13", ref=ref)
    assert hi > lo > 0.0


def test_dock_atlas_kabsch_geometry_gates_and_germline_fit() -> None:
    from tdesi.pipelines.dock_atlas import (
        apply_transform,
        compute_docking_geometry,
        kabsch_align,
        passes_geometry_gates,
        score_germline_fit,
    )
    from tdesi.pipelines.schemas import GeometryGates

    # Proper 90° Z-rotation + translation recovery
    pts = [(1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0), (1.0, 1.0, 1.0)]
    target_pts = [(-y + 5.0, x - 3.0, z + 2.0) for x, y, z in pts]
    rot, trans, rmsd = kabsch_align(pts, target_pts)
    assert rmsd == pytest.approx(0.0, abs=1e-6)
    det = (
        rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
        - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
        + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
    )
    assert det == pytest.approx(1.0, abs=1e-6)
    aligned = apply_transform(pts, rot, trans)
    for a, t in zip(aligned, target_pts, strict=True):
        assert math.dist(a, t) < 1e-6

    gates = GeometryGates()
    canon = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=False, tilt_deg=5.0)
    g_ok = compute_docking_geometry(canon)
    assert g_ok.canonical_polarity is True
    assert g_ok.crossing_angle_deg == pytest.approx(67.9, abs=0.5)
    assert g_ok.incident_angle_deg == pytest.approx(5.0, abs=0.5)
    assert passes_geometry_gates(
        g_ok.crossing_angle_deg, g_ok.incident_angle_deg, g_ok.canonical_polarity, gates
    )

    rev = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=True, tilt_deg=5.0)
    g_rev = compute_docking_geometry(rev)
    assert g_rev.canonical_polarity is False
    assert not passes_geometry_gates(
        g_rev.crossing_angle_deg, g_rev.incident_angle_deg, g_rev.canonical_polarity, gates
    )

    tilted = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=False, tilt_deg=45.0)
    g_tilt = compute_docking_geometry(tilted)
    assert g_tilt.incident_angle_deg > gates.incident_angle_max_deg
    assert not passes_geometry_gates(
        g_tilt.crossing_angle_deg, g_tilt.incident_angle_deg, g_tilt.canonical_polarity, gates
    )

    # Out-of-range crossing angle gate fail
    assert not passes_geometry_gates(15.0, 5.0, True, gates)
    assert not passes_geometry_gates(110.0, 5.0, True, gates)

    # Germline clash scoring strictly excludes CDR3 span
    pep = [_make_residue("C", 1, "TYR", "Y", (0.0, 0.0, 0.0))]
    tcr_a = [
        _make_residue("D", 1, "GLY", "G", (10.0, 0.0, 0.0)),  # far (non-CDR3)
        _make_residue("D", 2, "GLY", "G", (0.5, 0.0, 0.0)),  # deliberate clash inside CDR3
        _make_residue("D", 3, "GLY", "G", (3.5, 0.0, 0.0)),  # favorable germline contact
    ]
    tcr_b = [_make_residue("E", 1, "GLY", "G", (20.0, 0.0, 0.0))]
    fit_excl = score_germline_fit(tcr_a, tcr_b, pep, cdr3a_span=(1, 1), cdr3b_span=None)
    assert fit_excl.germline_pep_clashes == 0
    assert fit_excl.germline_pep_contacts == 1

    fit_incl = score_germline_fit(tcr_a, tcr_b, pep, cdr3a_span=None, cdr3b_span=None)
    assert fit_incl.germline_pep_clashes == 1
    assert fit_incl.germline_score < fit_excl.germline_score


def test_dock_atlas_build_docked_twins_and_scaffold_csv(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        StcrdabEntry,
        StructureData,
        build_docked_twins,
        read_structure,
        write_mmcif,
    )

    manifest = load_design_manifest()
    ref = load_reference()
    yls = manifest.targets["NEO1"]

    base_st = _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.peptide)
    alpha_seq = assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False)
    beta_seq = assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False)

    # Give D and E real TCRAFT variable-domain sequences positioned at canonical Vα/Vβ locations.
    rad = math.radians(67.9)
    dx, dy = 8.0 * math.cos(rad), 8.0 * math.sin(rad)
    va_res = [
        _make_residue("D", idx + 1, AA1_TO_3[aa], aa, (-dx, -dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(alpha_seq)
    ]
    vb_res = [
        _make_residue("E", idx + 1, AA1_TO_3[aa], aa, (dx, dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(beta_seq)
    ]
    target_st = StructureData(
        name="target_yls",
        chains={
            "A": base_st.chains["A"],
            "B": base_st.chains["B"],
            "C": base_st.chains["C"],
            "D": va_res,
            "E": vb_res,
        },
    )
    wt_structs = {
        c.conformer_id: _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.wt_peptide)
        for c in yls.negative_eval_conformers
    }
    entry = StcrdabEntry(
        pdb_id="1AO7",
        v_alpha="TRAV1-2*01",
        j_alpha="TRAJ33*01",
        v_beta="TRBV6-5*01",
        j_beta="TRBJ2-7*01",
        cdr3_alpha="CAVRDSNYQLIW",
        cdr3_beta="CASSLGQAYEQYF",
    )

    for mode in ("remove_peptide", "poly_ala_p4_p8"):
        out_dir = tmp_path / f"twins_{mode}"
        res = build_docked_twins(
            template_st=target_st,
            target_pmhc_st=target_st,
            wt_pmhc_structures=wt_structs,
            scaffold_id=f"NEO1_MD0_1AO7_{mode}",
            target_id="NEO1",
            conformer_id="NEO1_MD0",
            pdb_id="1AO7",
            out_dir=out_dir,
            template_chains={
                "mhc_chain": "A",
                "peptide_chain": "C",
                "alpha_chain": "D",
                "beta_chain": "E",
            },
            entry=entry,
            gates=manifest.geometry_gates,
            ref=ref,
            mhc_only_mode=mode,
        )
        assert res is not None
        rec, geom, _ = res
        assert geom.canonical_polarity is True
        assert rec.j_alpha == "TRAJ33"
        assert rec.template_cdr3_alpha.endswith("W")
        assert Path(rec.docked_target_cif).is_file()
        assert Path(rec.docked_mhc_only_cif).is_file()

        wt_map = json.loads(rec.docked_wt_cifs_json)
        assert set(wt_map.keys()) == {"NEO1_WT_S1", "NEO1_WT_MD1", "NEO1_WT_S0"}
        assert all(Path(p).is_file() for p in wt_map.values())

        mhc_only = read_structure(rec.docked_mhc_only_cif)
        if mode == "remove_peptide":
            assert "C" not in mhc_only.chains
        else:
            assert mhc_only.chain_sequence("C")[3:8] == "AAAAA"

        # Round-trip ScaffoldRecord CSV
        csv_path = out_dir / "dock_atlas_scaffolds.csv"
        write_records_csv([rec], csv_path, DOCK_ATLAS_COLUMNS)
        reloaded = read_records_csv(csv_path, ScaffoldRecord, DOCK_ATLAS_COLUMNS)
        assert reloaded == [rec]

    # Verify synthetic structure round-trips through write_mmcif -> read_structure
    cif_path = tmp_path / "rt.cif"
    write_mmcif(target_st, cif_path)
    parsed = read_structure(cif_path)
    assert set(parsed.chains.keys()) == {"A", "B", "C", "D", "E"}
    assert parsed.chain_sequence("C") == yls.peptide


def test_dock_atlas_metadata_fast_path_computes_real_identity() -> None:
    from tdesi.assembly import assemble_alpha
    from tdesi.pipelines.dock_atlas import extract_tcr_cdr3_and_genes

    ref = load_reference()
    v_gene = "TRAV1-2"
    j_gene = "TRAJ33"
    cdr3 = "CAVRDSNYQLIW"
    wt_alpha = assemble_alpha(v_gene, cdr3, j_gene, ref, include_constant=False)
    v_len = len(ref.trav[v_gene])

    # Mutate ~12% of non-anchor V-region residues (~88% identity) while keeping metadata valid.
    chars = list(wt_alpha)
    mut_count = max(1, round(0.12 * v_len))
    mutated_positions = 0
    for pos in range(5, v_len - 2, 6):
        if mutated_positions >= mut_count:
            break
        orig = chars[pos]
        chars[pos] = "A" if orig != "A" else "G"
        mutated_positions += 1
    mut_alpha = "".join(chars)
    expected_v_id = round((v_len - mutated_positions) / v_len, 4)
    assert 0.85 <= expected_v_id <= 0.90

    # Strict gate (0.95) rejects mutant even when STCRDab metadata supplies V/J/CDR3.
    rejected = extract_tcr_cdr3_and_genes(
        mut_alpha,
        "alpha",
        ref,
        metadata_v=f"{v_gene}*01",
        metadata_j=f"{j_gene}*01",
        metadata_cdr3=cdr3,
        min_v_identity=0.95,
    )
    assert rejected is None

    # Permissive threshold reports exact measured identity instead of hardcoded 1.0.
    accepted = extract_tcr_cdr3_and_genes(
        mut_alpha,
        "alpha",
        ref,
        metadata_v=f"{v_gene}*01",
        metadata_j=f"{j_gene}*01",
        metadata_cdr3=cdr3,
        min_v_identity=0.70,
    )
    assert accepted is not None
    assert accepted["v_gene"] == v_gene
    assert accepted["v_identity"] == pytest.approx(expected_v_id, abs=1e-3)
    assert accepted["v_identity"] < 0.95
    assert accepted["j_identity"] == pytest.approx(1.0, abs=1e-4)


def test_thread_tcr_to_wildtype_germline_prunes_and_preserves_cdr3() -> None:
    from tdesi.assembly import assemble_alpha
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        AtomRecord,
        ResidueData,
        thread_tcr_to_wildtype_germline,
    )

    ref = load_reference()
    v_gene = "TRAV1-2"
    j_gene = "TRAJ33"
    cdr3 = "CAVRDSNYQLIW"
    v_seq = ref.trav[v_gene]
    j_seq = ref.traj[j_gene]
    wt_alpha = assemble_alpha(v_gene, cdr3, j_gene, ref, include_constant=False)
    cdr3_start = len(v_seq) - 1
    cdr3_end = cdr3_start + len(cdr3) - 1

    # Pick one WT GLY position in V, one WT non-GLY (not G) in V, and one WT non-GLY in J.
    v_gly_idx = next(i for i in range(10, cdr3_start - 2) if v_seq[i] == "G")
    v_nongly_idx = next(i for i in range(10, cdr3_start - 2) if v_seq[i] not in {"G", "A", "C"})
    j_mut_idx = cdr3_end + 3
    j_wt_aa = j_seq[3]
    cdr3_int_idx = cdr3_start + 3

    def _rich_res(idx: int, aa: str) -> ResidueData:
        rn = AA1_TO_3[aa]
        atom_names = ("N", "CA", "C", "O", "CB", "CG", "CD")
        return ResidueData(
            chain_id="D",
            seqid=idx + 1,
            icode="",
            resname=rn,
            aa=aa,
            atoms=[
                AtomRecord(
                    name=nm,
                    element=nm[0],
                    resname=rn,
                    seqid=idx + 1,
                    icode="",
                    chain_id="D",
                    x=float(idx),
                    y=float(a_i),
                    z=1.0,
                )
                for a_i, nm in enumerate(atom_names)
            ],
        )

    residues = [_rich_res(i, aa) for i, aa in enumerate(wt_alpha)]
    # Introduce crystal mutations at v_gly_idx (-> ALA), v_nongly_idx (-> LEU), j_mut_idx (-> GLU).
    residues[v_gly_idx] = _rich_res(v_gly_idx, "A")
    residues[v_nongly_idx] = _rich_res(v_nongly_idx, "L")
    j_alt = "E" if j_wt_aa != "E" else "K"
    residues[j_mut_idx] = _rich_res(j_mut_idx, j_alt)
    # Give a CDR3 interior residue a distinctive sidechain atom to verify untouched copy.
    orig_cdr3_atom_names = [a.name for a in residues[cdr3_int_idx].atoms]

    threaded, n_mut = thread_tcr_to_wildtype_germline(
        residues,
        "alpha",
        v_gene,
        j_gene,
        (cdr3_start, cdr3_end),
        ref=ref,
    )
    assert n_mut == 3
    assert len(threaded) == len(residues)

    # WT GLY position: resname updated to GLY and only N, CA, C, O kept (CB pruned!).
    res_g = threaded[v_gly_idx]
    assert res_g.resname == "GLY" and res_g.aa == "G"
    assert {a.name for a in res_g.atoms} == {"N", "CA", "C", "O"}
    assert all(a.resname == "GLY" for a in res_g.atoms)

    # WT non-GLY V position: resname updated and only N, CA, C, O, CB kept.
    res_v = threaded[v_nongly_idx]
    assert res_v.resname == AA1_TO_3[v_seq[v_nongly_idx]] and res_v.aa == v_seq[v_nongly_idx]
    assert {a.name for a in res_v.atoms} == {"N", "CA", "C", "O", "CB"}
    assert all(a.resname == res_v.resname for a in res_v.atoms)

    # WT J position: resname updated and pruned cleanly.
    res_j = threaded[j_mut_idx]
    assert res_j.resname == AA1_TO_3[j_wt_aa] and res_j.aa == j_wt_aa
    expected_j_atoms = {"N", "CA", "C", "O"} if j_wt_aa == "G" else {"N", "CA", "C", "O", "CB"}
    assert {a.name for a in res_j.atoms} == expected_j_atoms

    # CDR3 interior untouched (all sidechain atoms preserved verbatim).
    assert [a.name for a in threaded[cdr3_int_idx].atoms] == orig_cdr3_atom_names
    assert threaded[cdr3_int_idx].resname == residues[cdr3_int_idx].resname
    # Caller input list was not mutated in place.
    assert residues[v_gly_idx].resname == "ALA"


def test_build_dock_atlas_clash_rejection_and_backfill_policy(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        StructureData,
        build_dock_atlas,
        local_conformer_path,
        write_mmcif,
    )

    manifest = load_design_manifest()
    ref = load_reference()
    yls = manifest.targets["NEO1"]

    base_st = _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.peptide)
    alpha_seq = assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False)
    beta_seq = assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False)

    rad = math.radians(67.9)
    dx, dy = 8.0 * math.cos(rad), 8.0 * math.sin(rad)

    def _make_template(name: str, *, clash_peptide: bool) -> StructureData:
        pep_ca = base_st.chains["C"][4].ca_coords()
        assert pep_ca is not None
        va_res = []
        for idx, aa in enumerate(alpha_seq):
            if clash_peptide and idx in (5, 6, 7):
                # Non-CDR3 germline residues overlapping peptide P5 (<2.5 A -> 3 clashes).
                xyz = (pep_ca[0] + 0.1 * (idx - 5), pep_ca[1], pep_ca[2])
            else:
                xyz = (-dx, -dy, 18.0 + 0.2 * idx)
            va_res.append(_make_residue("D", idx + 1, AA1_TO_3[aa], aa, xyz))
        vb_res = [
            _make_residue("E", idx + 1, AA1_TO_3[aa], aa, (dx, dy, 18.0 + 0.2 * idx))
            for idx, aa in enumerate(beta_seq)
        ]
        return StructureData(
            name=name,
            chains={
                "A": base_st.chains["A"],
                "B": base_st.chains["B"],
                "C": base_st.chains["C"],
                "D": va_res,
                "E": vb_res,
            },
        )

    out_dir = tmp_path / "atlas_run"
    for conf in yls.positive_design_conformers:
        write_mmcif(base_st, local_conformer_path(out_dir, "NEO1", conf))
    wt_st = _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.wt_peptide)
    for conf in yls.negative_eval_conformers:
        write_mmcif(wt_st, local_conformer_path(out_dir, "NEO1", conf))

    pdb_dir = tmp_path / "pdbs"
    write_mmcif(_make_template("1CLN", clash_peptide=False), pdb_dir / "1CLN.cif")
    write_mmcif(_make_template("2CLH", clash_peptide=True), pdb_dir / "2CLH.cif")

    meta_tsv = tmp_path / "meta.tsv"
    meta_tsv.write_text(
        "pdb\tv_alpha\tj_alpha\tv_beta\tj_beta\tcdr3_alpha\tcdr3_beta\t"
        "HLA\tresolution\tAchain\tBchain\tMHCchain\tantigen_chain\n"
        "1CLN\tTRAV1-2\tTRAJ33\tTRBV6-5\tTRBJ2-7\tCAVRDSNYQLIW\tCASSLGQAYEQYF\t"
        "HLA-A*02:01\t2.0\tD\tE\tA\tC\n"
        "2CLH\tTRAV1-2\tTRAJ33\tTRBV6-5\tTRBJ2-7\tCAVRDSNYQLIW\tCASSLGQAYEQYF\t"
        "HLA-A*02:01\t2.1\tD\tE\tA\tC\n",
        encoding="utf-8",
    )

    # Default strict policy: clashing template must NOT be backfilled even when top_k=2.
    strict_recs = build_dock_atlas(
        manifest,
        targets=["NEO1"],
        out_dir=out_dir,
        top_k_per_conformer=2,
        offline_pdb_dir=pdb_dir,
        offline_metadata=meta_tsv,
        min_v_identity=0.95,
        max_germline_clashes=1,
        allow_clashing_backfill=False,
        allow_network=False,
        ref=ref,
    )
    assert strict_recs
    assert {r.pdb_id for r in strict_recs} == {"1CLN"}
    assert all(r.germline_pep_clashes <= 1 for r in strict_recs)
    assert all(r.v_alpha_identity == pytest.approx(1.0) for r in strict_recs)
    assert all(r.v_beta_identity == pytest.approx(1.0) for r in strict_recs)
    assert all(r.germline_repacked is False for r in strict_recs)

    # Opt-in backfill allows clashing template when below top_k_per_conformer.
    backfill_recs = build_dock_atlas(
        manifest,
        targets=["NEO1"],
        out_dir=out_dir,
        top_k_per_conformer=2,
        offline_pdb_dir=pdb_dir,
        offline_metadata=meta_tsv,
        min_v_identity=0.95,
        max_germline_clashes=1,
        allow_clashing_backfill=True,
        allow_network=False,
        ref=ref,
    )
    assert {r.pdb_id for r in backfill_recs} == {"1CLN", "2CLH"}
    assert any(r.pdb_id == "2CLH" and r.germline_pep_clashes > 1 for r in backfill_recs)


def test_rescore_relaxed_dock_atlas_updates_scores_and_flag(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        StcrdabEntry,
        StructureData,
        build_docked_twins,
        rescore_relaxed_dock_atlas,
        write_mmcif,
    )

    manifest = load_design_manifest()
    ref = load_reference()
    yls = manifest.targets["NEO1"]

    base_st = _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.peptide)
    alpha_seq = assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False)
    beta_seq = assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False)
    rad = math.radians(67.9)
    dx, dy = 8.0 * math.cos(rad), 8.0 * math.sin(rad)
    va_res = [
        _make_residue("D", idx + 1, AA1_TO_3[aa], aa, (-dx, -dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(alpha_seq)
    ]
    vb_res = [
        _make_residue("E", idx + 1, AA1_TO_3[aa], aa, (dx, dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(beta_seq)
    ]
    tpl_st = StructureData(
        name="tpl",
        chains={
            "A": base_st.chains["A"],
            "B": base_st.chains["B"],
            "C": base_st.chains["C"],
            "D": va_res,
            "E": vb_res,
        },
    )
    wt_structs = {
        yls.negative_eval_conformers[0].conformer_id: _build_synthetic_tcr_pmhc(
            crossing_deg=67.9, peptide_seq=yls.wt_peptide
        )
    }
    entry = StcrdabEntry(
        pdb_id="1RLX",
        v_alpha="TRAV1-2",
        j_alpha="TRAJ33",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        cdr3_alpha="CAVRDSNYQLIW",
        cdr3_beta="CASSLGQAYEQYF",
    )

    out_dir = tmp_path / "orig"
    built = build_docked_twins(
        tpl_st,
        tpl_st,
        wt_structs,
        scaffold_id="NEO1_MD0_1RLX",
        target_id="NEO1",
        conformer_id="NEO1_MD0",
        pdb_id="1RLX",
        out_dir=out_dir,
        template_chains={
            "mhc_chain": "A",
            "peptide_chain": "C",
            "alpha_chain": "D",
            "beta_chain": "E",
        },
        entry=entry,
        ref=ref,
        gates=manifest.geometry_gates,
    )
    assert built is not None
    orig_rec = built[0]
    assert orig_rec.germline_repacked is False
    assert orig_rec.v_alpha_identity == pytest.approx(1.0)
    assert orig_rec.v_beta_identity == pytest.approx(1.0)

    scaf_csv = out_dir / "dock_atlas_scaffolds.csv"
    write_records_csv([orig_rec], scaf_csv, DOCK_ATLAS_COLUMNS)

    # Stage a relaxed twin directory where target gets a favorable non-CDR3 peptide contact.
    relaxed_dir = tmp_path / "relaxed"
    pep_ca = base_st.chains["C"][4].ca_coords()
    assert pep_ca is not None
    va_rel = list(va_res)
    va_rel[5] = _make_residue(
        "D",
        6,
        AA1_TO_3[alpha_seq[5]],
        alpha_seq[5],
        (pep_ca[0], pep_ca[1], pep_ca[2] + 3.6),
    )
    relaxed_target = StructureData(
        name="relaxed_target",
        chains={
            "A": base_st.chains["A"],
            "B": base_st.chains["B"],
            "C": base_st.chains["C"],
            "D": va_rel,
            "E": vb_res,
        },
    )
    relaxed_target_path = relaxed_dir / "docked" / "NEO1" / Path(orig_rec.docked_target_cif).name
    write_mmcif(relaxed_target, relaxed_target_path)
    relaxed_mhc_path = relaxed_dir / "docked" / "NEO1" / Path(orig_rec.docked_mhc_only_cif).name
    write_mmcif(relaxed_target, relaxed_mhc_path)

    rescored_csv = relaxed_dir / "dock_atlas_scaffolds_relaxed.csv"
    rescored = rescore_relaxed_dock_atlas(
        scaf_csv,
        relaxed_dir,
        manifest,
        out_csv=rescored_csv,
        ref=ref,
        max_germline_clashes=1,
    )
    assert len(rescored) == 1
    r = rescored[0]
    assert r.germline_repacked is True
    assert r.germline_pep_clashes == 0
    assert r.germline_pep_contacts > orig_rec.germline_pep_contacts
    assert r.docked_target_cif == str(relaxed_target_path)
    assert r.docked_mhc_only_cif == str(relaxed_mhc_path)
    assert read_records_csv(rescored_csv, ScaffoldRecord, DOCK_ATLAS_COLUMNS) == rescored


# ---------------------------------------------------------------------------
# Stage 3: cofold_screen.py & end-to-end submission validation
# ---------------------------------------------------------------------------


def test_cofold_input_builders_and_msa_plan() -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.cofold_screen import (
        build_boltz2_cli_command,
        build_boltz2_tcr_pmhc_yaml,
        build_protenix_cli_command,
        build_protenix_tcr_pmhc_json,
        build_v_gene_msa_cache_plan,
    )

    ref = load_reference()
    manifest = load_design_manifest()

    # Full 5-chain Boltz-2 YAML with W-anchor TRAJ33 and template conditioning
    yml = build_boltz2_tcr_pmhc_yaml(
        "SLLMWNYQC",
        "TRAV1-2",
        "CAVRDSNYQLIW",
        "TRAJ33",
        "TRBV6-5",
        "CASSLGQAYEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        hla_msa_path="msas/heavy.csv",
        b2m_msa_path="msas/b2m.csv",
        alpha_msa_path="msas/v_genes/TRAV1-2.csv",
        beta_msa_path="msas/v_genes/TRBV6-5.csv",
        template_cif_path="targets/NEO1_MD0.cif",
        template_force=True,
        template_threshold=2.0,
    )
    assert "version: 1" in yml
    assert "id: A" in yml and "id: B" in yml and "id: C" in yml
    assert "id: D" in yml and "id: E" in yml
    assert "sequence: SLLMWNYQC\n      msa: empty" in yml
    assert assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False) in yml
    assert assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False) in yml
    assert "templates:" in yml and "chain_id: [A, B, C]" in yml and "force: true" in yml

    # Groove-only 4-chain Boltz-2 YAML omits B2M chain B and truncates HLA to 180 aa
    yml_g = build_boltz2_tcr_pmhc_yaml(
        "GILGFVFFL",
        "TRAV21",
        "CAVRSSNDYKLSF",
        "TRAJ20",
        "TRBV12-3",
        "CASSPSGWEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        groove_only=True,
    )
    assert "id: B" not in yml_g
    assert manifest.hla_a0201_heavy_seq[:180] in yml_g
    assert manifest.hla_a0201_heavy_seq not in yml_g

    # Protenix JSON builder
    pj = build_protenix_tcr_pmhc_json(
        "job_yls",
        "SLLMWNYQC",
        "TRAV1-2",
        "CAVRDSNYQLIW",
        "TRAJ33",
        "TRBV6-5",
        "CASSLGQAYEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        peptide_msa_path="pep.a3m",
    )
    assert pj["name"] == "job_yls"
    chain_ids = [item["proteinChain"]["id"][0] for item in pj["sequences"]]
    assert chain_ids == ["A", "B", "C", "D", "E"]
    assert pj["sequences"][2]["proteinChain"]["sequence"] == "SLLMWNYQC"
    assert pj["sequences"][2]["proteinChain"]["unpairedMsaPath"] == "pep.a3m"

    # CLI command builders
    cmd_x = build_boltz2_cli_command("in.yaml", "out", "cache", engine="boltz2_xray")
    cmd_m = build_boltz2_cli_command("in.yaml", "out", "cache", engine="boltz2_md")
    assert "x-ray diffraction" in cmd_x and "md" in cmd_m
    cmd_p = build_protenix_cli_command("in.json", "out")
    assert cmd_p[:2] == ["protenix", "pred"]

    # MSA cache plan
    plan = build_v_gene_msa_cache_plan(["TRAV1-2", "TRAV14/DV4"], ["TRBV6-5"], ref=ref)
    assert plan["n_trav_genes"] == 2 and plan["n_trbv_genes"] == 1
    assert any("TRAV14_DV4" in e["unpaired_a3m"] for e in plan["v_genes"])


def test_cofold_ipae_contacts_and_wt_filtering() -> None:
    from tdesi.pipelines.cofold_screen import (
        compute_docking_geometry_from_coords,
        compute_pep_contact_fraction_from_atoms,
        evaluate_cofold_pair,
        extract_cdr3_pep_ipae,
        passes_cofold_gates,
    )

    manifest = load_design_manifest()

    # Synthetic PAE: A=4, B=2, C=3 (pep 6..8), D=5 (cdr3a 1..3->10..12), E=5 (cdr3b 2..4->16..18)
    n = 19
    pae = [[15.0 for _ in range(n)] for _ in range(n)]
    for p in (6, 7, 8):
        for a in (10, 11):
            pae[p][a] = 2.0
            pae[a][p] = 4.0
        for b in (16, 17):
            pae[p][b] = 6.0
            pae[b][p] = 8.0
    ipae = extract_cdr3_pep_ipae(
        pae,
        {"A": 4, "B": 2, "C": 3, "D": 5, "E": 5},
        (1, 3),
        (2, 4),
    )
    assert ipae["cdr3a_pep_ipae"] == pytest.approx(3.0)
    assert ipae["cdr3b_pep_ipae"] == pytest.approx(7.0)
    assert ipae["cdr3_pep_ipae"] == pytest.approx(5.0)

    # Peptide contact fraction
    tcr_atoms = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    pep_atoms = [(2.0, 0.0, 0.0)]  # 1 contact
    mhc_atoms = [(10.0, 2.0, 0.0), (10.0, -2.0, 0.0), (10.0, 0.0, 2.0)]  # 3 contacts
    pc, mc, tc, frac = compute_pep_contact_fraction_from_atoms(tcr_atoms, pep_atoms, mhc_atoms)
    assert (pc, mc, tc) == (1, 3, 4)
    assert frac == pytest.approx(0.25)

    # Geometry from coords (canonical vs swapped)
    a1 = [(0.0, 7.5, 0.0)]
    a2 = [(0.0, -7.5, 0.0)]
    pep = [(-5.0, 0.0, 0.0), (5.0, 0.0, 0.0)]
    rad = math.radians(67.9)
    va_c = [(-8.0 * math.cos(rad), -8.0 * math.sin(rad), 20.0)]
    vb_c = [(8.0 * math.cos(rad), 8.0 * math.sin(rad), 20.0)]
    cross, inc, canon = compute_docking_geometry_from_coords(a1, a2, pep, va_c, vb_c)
    assert (
        canon is True
        and cross == pytest.approx(67.9, abs=0.2)
        and inc == pytest.approx(0.0, abs=0.2)
    )
    _, _, swapped = compute_docking_geometry_from_coords(a1, a2, pep, vb_c, va_c)
    assert swapped is False

    # Pair evaluation and WT negative filtering
    cand = DesignedCandidateRecord(
        candidate_id="c1",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    ev_good = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.85,
            "cdr3_pep_ipae": 3.0,
            "crossing_angle_deg": 67.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.35,
        },
        {"iptm": 0.55, "cdr3_pep_ipae": 8.0},
        decoy_metrics=[{"iptm": 0.30}, {"iptm": 0.42}],
        protenix_target_metrics={"iptm": 0.82, "cdr3_pep_ipae": 3.5},
        protenix_wt_metrics={"iptm": 0.60, "cdr3_pep_ipae": 7.5},
        gates=manifest.geometry_gates,
    )
    assert ev_good.delta_ipae_wt_minus_target == pytest.approx(5.0)
    assert ev_good.delta_iptm_target_minus_wt == pytest.approx(0.30)
    assert ev_good.decoy_max_iptm == pytest.approx(0.42)
    assert ev_good.protenix_delta_ipae == pytest.approx(4.0)
    assert passes_cofold_gates(ev_good, manifest.geometry_gates) == (True, [])

    ev_wt_bad = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.70,
            "cdr3_pep_ipae": 6.0,
            "crossing_angle_deg": 67.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.10,  # below 0.20 gate!
        },
        {"iptm": 0.75, "cdr3_pep_ipae": 4.5},  # WT stronger than target!
        gates=manifest.geometry_gates,
    )
    ok, reasons = passes_cofold_gates(ev_wt_bad, manifest.geometry_gates)
    assert not ok
    assert "wt_ipae_not_worse_than_target" in reasons
    assert "wt_iptm_ge_target" in reasons
    assert "low_pep_contact_fraction" in reasons
    assert ev_good.final_score > ev_wt_bad.final_score


def test_portfolio_200_slot_diversity_basin_weighting_and_validated_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tdesi.cli import main as cli_main
    from tdesi.pipelines.cofold_screen import (
        export_validated_designs,
        select_ranked_portfolio,
    )
    from tdesi.validation import validate_design_csv

    manifest = load_design_manifest()
    ref = load_reference()

    # Build diverse valid TCRAFT V-gene pairs and unique clean CDR3s (no C, N-X-[ST], 4+ runs).
    alpha_aas = "ADEFGHKLMPQRTVWY"
    trav_pool = sorted(ref.trav)[:15]
    trbv_pool = sorted(ref.trbv)[:15]
    v_pairs = [(trav_pool[i], trbv_pool[i]) for i in range(15)] + [
        (trav_pool[i], trbv_pool[(i + 1) % 15]) for i in range(15)
    ]

    def _make_cdr3(idx: int, prefix: str, j_anchor: str) -> str:
        c1 = alpha_aas[idx % len(alpha_aas)]
        c2 = alpha_aas[(idx // len(alpha_aas)) % len(alpha_aas)]
        c3 = alpha_aas[(idx // (len(alpha_aas) ** 2)) % len(alpha_aas)]
        # Keep away from N, C, and S (none in alpha_aas) so no N-X-[ST], internal C, or 4+ runs.
        return f"C{prefix}{c1}{c2}{c3}GQL{j_anchor}"

    records: list[EvaluatedCandidateRecord] = []

    # YLS: 150 NEO1_MD0 + 80 NEO1_S1 (230 clean Tier 0) + 5 Tier 1 WT fallbacks + 1 exact duplicate
    for i in range(230):
        basin = "NEO1_MD0" if i < 150 else "NEO1_S1"
        va, vb = v_pairs[i % len(v_pairs)]
        ja = "TRAJ33" if (i % 5 == 0) else "TRAJ20"
        j_anchor = "W" if ja == "TRAJ33" else "F"
        records.append(
            EvaluatedCandidateRecord(
                candidate_id=f"yls_{i:03d}",
                target_id="NEO1",
                Epitope="SLLMWNYQC",
                V_alpha=va,
                V_beta=vb,
                CDR3_alpha=_make_cdr3(i, "AVR", j_anchor),
                CDR3_beta=_make_cdr3(i + 3, "ASS", "F"),
                J_alpha=ja,
                J_beta="TRBJ2-7",
                design_conformer_id=basin,
                scaffold_id=f"{basin}_S{i % 30:02d}",
                target_iptm=0.88 - 0.0005 * i,
                target_cdr3_pep_ipae=2.5 + 0.01 * i,
                wt_iptm=0.50,
                wt_cdr3_pep_ipae=9.0,
                delta_ipae_wt_minus_target=6.5 - 0.01 * i,
                delta_iptm_target_minus_wt=0.38 - 0.0005 * i,
                decoy_max_iptm=0.30,
                crossing_angle_deg=67.0,
                incident_angle_deg=11.0,
                canonical_polarity=True,
                pep_contact_fraction=0.35,
            )
        )
    # Add 1 exact duplicate TCR with worse score -> must be deduplicated away
    dup = records[0]
    records.append(
        EvaluatedCandidateRecord(
            candidate_id="yls_dup_worse",
            target_id=dup.target_id,
            Epitope=dup.Epitope,
            V_alpha=dup.V_alpha,
            V_beta=dup.V_beta,
            CDR3_alpha=dup.CDR3_alpha,
            CDR3_beta=dup.CDR3_beta,
            J_alpha=dup.J_alpha,
            J_beta=dup.J_beta,
            design_conformer_id=dup.design_conformer_id,
            scaffold_id=dup.scaffold_id,
            target_iptm=0.60,
            target_cdr3_pep_ipae=5.0,
            wt_iptm=0.55,
            wt_cdr3_pep_ipae=6.0,
            delta_ipae_wt_minus_target=1.0,
            delta_iptm_target_minus_wt=0.05,
            crossing_angle_deg=67.0,
            incident_angle_deg=11.0,
            canonical_polarity=True,
            pep_contact_fraction=0.35,
        )
    )
    # Add Tier 1 WT fallback -> must NEVER appear in top 200 when 230 clean Tier 0 exist
    records.append(
        EvaluatedCandidateRecord(
            candidate_id="neo1_wt_fallback",
            target_id="NEO1",
            Epitope="SLLMWNYQC",
            V_alpha="TRAV1-2",
            V_beta="TRBV6-5",
            CDR3_alpha="CAVRDSNYQLIW",
            CDR3_beta="CASSLGQAYEQYF",
            J_alpha="TRAJ33",
            J_beta="TRBJ2-7",
            design_conformer_id="NEO1_S1",
            scaffold_id="NEO1_S1_FALLBACK",
            target_iptm=0.95,
            target_cdr3_pep_ipae=1.5,
            wt_iptm=0.96,  # stronger WT -> Tier 1 fallback
            wt_cdr3_pep_ipae=1.0,
            delta_ipae_wt_minus_target=-0.5,
            delta_iptm_target_minus_wt=-0.01,
            crossing_angle_deg=67.0,
            incident_angle_deg=10.0,
            canonical_polarity=True,
            pep_contact_fraction=0.40,
        )
    )

    # AID: 120 NEO2_M0 + 100 NEO2_M4 (220 clean Tier 0)
    for i in range(220):
        basin = "NEO2_M0" if i < 120 else "NEO2_M4"
        va, vb = v_pairs[i % len(v_pairs)]
        records.append(
            EvaluatedCandidateRecord(
                candidate_id=f"aid_{i:03d}",
                target_id="NEO2",
                Epitope="GILGFVFFL",
                V_alpha=va,
                V_beta=vb,
                CDR3_alpha=_make_cdr3(i, "AVS", "F"),
                CDR3_beta=_make_cdr3(i + 5, "ASR", "F"),
                J_alpha="TRAJ20",
                J_beta="TRBJ2-7",
                design_conformer_id=basin,
                scaffold_id=f"{basin}_S{i % 30:02d}",
                target_iptm=0.87 - 0.0005 * i,
                target_cdr3_pep_ipae=2.6 + 0.01 * i,
                wt_iptm=0.52,
                wt_cdr3_pep_ipae=8.5,
                delta_ipae_wt_minus_target=5.9 - 0.01 * i,
                delta_iptm_target_minus_wt=0.35 - 0.0005 * i,
                decoy_max_iptm=0.32,
                crossing_angle_deg=66.5,
                incident_angle_deg=12.0,
                canonical_polarity=True,
                pep_contact_fraction=0.33,
            )
        )

    ranked = select_ranked_portfolio(
        records,
        manifest,
        max_per_scaffold=8,
        max_per_v_pair=12,
    )
    yls_ranked = [r for r in ranked if r.target_id == "NEO1"]
    aid_ranked = [r for r in ranked if r.target_id == "NEO2"]

    assert len(yls_ranked) == 200
    assert len(aid_ranked) == 200
    assert [r.Rank for r in yls_ranked] == list(range(1, 201))
    assert [r.Rank for r in aid_ranked] == list(range(1, 201))

    # No duplicate or WT fallback leaked in
    assert "yls_dup_worse" not in {r.candidate_id for r in yls_ranked}
    assert "neo1_wt_fallback" not in {r.candidate_id for r in yls_ranked}

    # Guaranteed top-100 basin balance: YLS 65/35, AID 55/45
    yls_top100_md0 = sum(1 for r in yls_ranked[:100] if r.design_conformer_id == "NEO1_MD0")
    yls_top100_s1 = sum(1 for r in yls_ranked[:100] if r.design_conformer_id == "NEO1_S1")
    assert (yls_top100_md0, yls_top100_s1) == (65, 35)

    aid_top100_m0 = sum(1 for r in aid_ranked[:100] if r.design_conformer_id == "NEO2_M0")
    aid_top100_m4 = sum(1 for r in aid_ranked[:100] if r.design_conformer_id == "NEO2_M4")
    assert (aid_top100_m0, aid_top100_m4) == (55, 45)

    # Diversity caps respected
    from collections import Counter

    assert max(Counter(r.scaffold_id for r in yls_ranked).values()) <= 8
    assert max(Counter((r.V_alpha, r.V_beta) for r in yls_ranked).values()) <= 12

    # Full end-to-end validated export for team_slug="demo-tcr"
    sub_csv = tmp_path / "submissions" / "demo-tcr.csv"
    eval_csv = tmp_path / "evaluated_candidates.csv"
    out_path, report = export_validated_designs(
        ranked,
        manifest,
        sub_csv,
        evaluated_csv_path=eval_csv,
        ref=ref,
    )
    assert out_path == sub_csv
    assert out_path.exists() and eval_csv.exists()
    assert report.is_valid is True
    assert report.errors == ()
    assert report.warnings == ()

    # Double-check standalone validate_design_csv
    recheck = validate_design_csv(sub_csv, ref=ref, expected_prefix="demo-tcr")
    assert recheck.is_valid is True
    assert len(recheck.errors) == 0
    assert recheck.summary["total_rows"] == 400
    assert recheck.summary["designs_per_epitope"] == {"SLLMWNYQC": 200, "GILGFVFFL": 200}
    assert recheck.summary["prefixes"] == ["demo-tcr"]

    # Also verify `tdesi validate` CLI exits 0 on the exported CSV
    capsys.readouterr()
    rc = cli_main(["validate", str(sub_csv), "--team", "demo-tcr", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_valid"] is True
    assert payload["errors"] == []


# ---------------------------------------------------------------------------
# Phase 0 regression tests (stdlib-only VM compatible)
# ---------------------------------------------------------------------------


def test_ligandmpnn_backend_preflight_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import sys
    import types

    from tdesi.pipelines.contrastive_design import (
        NUM_AA,
        CDR3ResidueSpan,
        LigandMPNNBackend,
        log_softmax_row,
    )

    backend_default = LigandMPNNBackend()
    assert backend_default.checkpoint_name == "ligandmpnn_v_32_020_25.pt"

    ckpt_path = tmp_path / "ligandmpnn_v_32_020_25.pt"
    ckpt_path.write_bytes(b"fake-ckpt")
    cif_path = tmp_path / "complex.cif"
    cif_path.write_text("data_fake\n", encoding="utf-8")
    repo_dir = tmp_path / "LigandMPNN"
    repo_dir.mkdir()

    captured: dict[str, object] = {}

    class _FakeTensor:
        def __init__(self, data: object) -> None:
            self.data = data

        def clone(self) -> _FakeTensor:
            if isinstance(self.data, list):
                return _FakeTensor([row[:] if isinstance(row, list) else row for row in self.data])
            return _FakeTensor(self.data)

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        @property
        def shape(self) -> tuple[int, ...]:
            if isinstance(self.data, list) and self.data and isinstance(self.data[0], list):
                inner = self.data[0]
                if inner and isinstance(inner[0], list):
                    return (len(self.data), len(inner), len(inner[0]))
                return (len(self.data), len(inner))
            if isinstance(self.data, list):
                return (len(self.data),)
            return ()

        def __getitem__(self, idx: object) -> object:
            if isinstance(idx, tuple):
                cur: object = self.data
                for part in idx:
                    if isinstance(part, slice):
                        return _FakeTensor(cur[part])  # type: ignore[index]
                    cur = cur[part]  # type: ignore[index]
                return cur
            return self.data[idx]  # type: ignore[index]

        def __setitem__(self, idx: object, val: object) -> None:
            if isinstance(idx, tuple) and idx[0] == slice(None):
                col = int(idx[1])
                for row in self.data:  # type: ignore[union-attr]
                    row[col] = val
            else:
                self.data[idx] = val  # type: ignore[index]

        def __sub__(self, other: float) -> _FakeTensor:
            return _FakeTensor(
                [[float(v) - float(other) for v in row] for row in self.data]  # type: ignore[union-attr]
            )

    # Lightweight fake torch module
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.device = lambda s: f"device:{s}"  # type: ignore[attr-defined]

    def _fake_load(path: str, map_location: object = None, weights_only: bool = True) -> dict:
        captured["torch_load"] = {
            "path": path,
            "map_location": map_location,
            "weights_only": weights_only,
        }
        return {
            "num_edges": 48,
            "atom_context_num": 25,
            "model_state_dict": {"w": 1},
        }

    class _FakeGenerator:
        def __init__(self, device: object = None) -> None:
            self.device = device
            self.seed: int | None = None

        def manual_seed(self, seed: int) -> _FakeGenerator:
            self.seed = seed
            return self

    def _fake_randn(
        shape: list[int], generator: object = None, device: object = None
    ) -> _FakeTensor:
        captured["randn_shape"] = tuple(shape)
        return _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])])

    def _fake_logsumexp(tensor: _FakeTensor, dim: int = 0) -> _FakeTensor:
        assert dim == 0
        rows = tensor.data  # type: ignore[assignment]
        n_batch = len(rows)
        n_res = len(rows[0])
        n_aa = len(rows[0][0])
        out: list[list[float]] = []
        for r in range(n_res):
            vec: list[float] = []
            for a in range(n_aa):
                vals = [float(rows[b][r][a]) for b in range(n_batch)]
                m = max(vals)
                vec.append(m + math.log(sum(math.exp(v - m) for v in vals)))
            out.append(vec)
        return _FakeTensor(out)

    fake_torch.load = _fake_load  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(list(data))  # type: ignore[attr-defined]
    fake_torch.Generator = _FakeGenerator  # type: ignore[attr-defined]
    fake_torch.randn = _fake_randn  # type: ignore[attr-defined]
    fake_torch.logsumexp = _fake_logsumexp  # type: ignore[attr-defined]
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]

    # Deterministic [batch=4, L=11, 21] logits to verify exact log-mean-exp averaging.
    encoded_chains = ["A", "B", "C", "D", "D", "D", "D", "E", "E", "E", "E"]
    encoded_ridx = [1, 1, 1, 1, 2, 3, 4, 1, 2, 3, 4]
    batch_logits = []
    for b in range(4):
        res_rows = []
        for r in range(len(encoded_ridx)):
            res_rows.append(
                [float((b * 0.5) + (a == (r % NUM_AA)) * 1.2 - 0.1 * a) for a in range(21)]
            )
        batch_logits.append(res_rows)

    class _FakeProteinMPNN:
        def __init__(self, **kwargs: object) -> None:
            captured["model_kwargs"] = kwargs

        def load_state_dict(self, state: object) -> None:
            captured["loaded_state"] = state

        def to(self, device: object) -> _FakeProteinMPNN:
            return self

        def eval(self) -> _FakeProteinMPNN:
            return self

        def score(self, feature_dict: dict[str, object], use_sequence: bool = True) -> dict:
            captured["score_use_sequence"] = use_sequence
            captured["batch_size"] = feature_dict["batch_size"]
            captured["symmetry_residues"] = feature_dict["symmetry_residues"]
            captured["S_after_mask"] = feature_dict["S"].data  # type: ignore[attr-defined]
            return {"log_probs": _FakeTensor(batch_logits)}

    fake_model_utils = types.ModuleType("model_utils")
    fake_model_utils.ProteinMPNN = _FakeProteinMPNN  # type: ignore[attr-defined]

    fake_data_utils = types.ModuleType("data_utils")

    def _fake_parse_pdb(pdb_path: str, **kwargs: object) -> tuple:
        pdict = {"chain_letters": encoded_chains, "R_idx": encoded_ridx}
        return pdict, None, None, [""] * len(encoded_ridx), None

    def _fake_featurize(protein_dict: dict[str, object], **kwargs: object) -> dict[str, object]:
        captured["chain_mask"] = list(protein_dict["chain_mask"].data)  # type: ignore[attr-defined]
        native_s = [[(i % 19) for i in range(len(encoded_ridx))]]
        return {"S": _FakeTensor(native_s)}

    fake_data_utils.parse_PDB = _fake_parse_pdb  # type: ignore[attr-defined]
    fake_data_utils.featurize = _fake_featurize  # type: ignore[attr-defined]

    # Lightweight fake gemmi module for _convert_cif_to_pdb_and_map
    fake_gemmi = types.ModuleType("gemmi")
    fake_gemmi.EntityType = types.SimpleNamespace(Polymer="polymer")  # type: ignore[attr-defined]

    class _FakeRes:
        def __init__(self, num: int) -> None:
            self.entity_type = "polymer"
            self.seqid = types.SimpleNamespace(num=num, icode=" ")

    class _FakeChain:
        def __init__(self, name: str, length: int) -> None:
            self.name = name
            self._res = [_FakeRes(i + 1) for i in range(length)]

        def __iter__(self):
            return iter(self._res)

    class _FakeModel:
        def __init__(self) -> None:
            self._chains = [
                _FakeChain("A", 1),
                _FakeChain("B", 1),
                _FakeChain("C", 1),
                _FakeChain("D", 4),
                _FakeChain("E", 4),
            ]

        def __iter__(self):
            return iter(self._chains)

        def __len__(self) -> int:
            return len(self._chains)

        def __getitem__(self, idx: int) -> _FakeChain:
            return self._chains[idx]

        def __delitem__(self, idx: int) -> None:
            del self._chains[idx]

        def find_chain(self, name: str) -> _FakeChain:
            for c in self._chains:
                if c.name == name:
                    return c
            raise KeyError(name)

    class _FakeStruct:
        def __init__(self) -> None:
            self._model = _FakeModel()

        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int) -> _FakeModel:
            return self._model

        def clone(self) -> _FakeStruct:
            return _FakeStruct()

        def write_minimal_pdb(self, pdb_path: str) -> None:
            Path(pdb_path).write_text("END\n", encoding="utf-8")

    fake_gemmi.read_structure = lambda p: _FakeStruct()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "model_utils", fake_model_utils)
    monkeypatch.setitem(sys.modules, "data_utils", fake_data_utils)
    monkeypatch.setitem(sys.modules, "gemmi", fake_gemmi)

    backend = LigandMPNNBackend(
        weights_dir=tmp_path,
        ligandmpnn_repo_dir=repo_dir,
        seed=17,
    )
    alpha_lp, beta_lp = backend.score_cdr3_position_log_probs(
        str(cif_path),
        CDR3ResidueSpan(
            chain="D", start_idx=1, end_idx=3, v_anchor="C", j_anchor="F", template_cdr3="CGDF"
        ),  # D2, D3 -> indices 4, 5
        CDR3ResidueSpan(
            chain="E", start_idx=1, end_idx=3, v_anchor="C", j_anchor="F", template_cdr3="CGSF"
        ),  # E2, E3 -> indices 8, 9
    )

    assert captured["torch_load"]["weights_only"] is False  # type: ignore[index]
    model_kwargs = captured["model_kwargs"]
    assert model_kwargs["k_neighbors"] == 48  # type: ignore[index]
    assert model_kwargs["atom_context_num"] == 25  # type: ignore[index]
    assert model_kwargs["ligand_mpnn_use_side_chain_context"] is True  # type: ignore[index]

    # 1.0 on designable CDR3 interior (indices 4,5,8,9), 0.0 on fixed residues
    expected_mask = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    assert captured["chain_mask"] == expected_mask

    # Native CDR3 residue identities masked to 20 ('X'), fixed identities untouched
    s_masked = captured["S_after_mask"][0]  # type: ignore[index]
    for idx, m in enumerate(expected_mask):
        if m == 1.0:
            assert s_masked[idx] == 20
        else:
            assert s_masked[idx] == (idx % 19)

    assert captured["batch_size"] == 4
    assert captured["symmetry_residues"] == [[]]
    assert captured["randn_shape"] == (4, len(encoded_ridx))
    assert captured["score_use_sequence"] is True

    # Verify exact log-mean-exp over dim 0 + log_softmax renormalization over 20 AAs
    def _expected_row(res_idx: int) -> list[float]:
        avg = []
        for a in range(NUM_AA):
            vals = [batch_logits[b][res_idx][a] for b in range(4)]
            mx = max(vals)
            avg.append(mx + math.log(sum(math.exp(v - mx) for v in vals)) - math.log(4))
        return log_softmax_row(avg)

    assert len(alpha_lp) == 2 and len(beta_lp) == 2
    assert alpha_lp[0] == pytest.approx(_expected_row(4))
    assert alpha_lp[1] == pytest.approx(_expected_row(5))
    assert beta_lp[0] == pytest.approx(_expected_row(8))
    assert beta_lp[1] == pytest.approx(_expected_row(9))
    assert math.isclose(sum(math.exp(v) for v in alpha_lp[0]), 1.0, rel_tol=1e-9)


def test_prepare_cofold_jobs_basin_stratification_and_scaffold_diversity(tmp_path: Path) -> None:
    from collections import Counter

    from tdesi.pipelines.cofold_screen import prepare_cofold_jobs

    manifest = load_design_manifest()
    cands: list[DesignedCandidateRecord] = []

    # Skew scores heavily toward NEO1_MD0 and NEO2_M0, and pack multiple candidates per scaffold.
    for target_id, epitope, basins in (
        ("NEO1", "SLLMWNYQC", ("NEO1_MD0", "NEO1_S1")),
        ("NEO2", "GILGFVFFL", ("NEO2_M0", "NEO2_M4")),
    ):
        for b_idx, basin in enumerate(basins):
            for i in range(12):
                scaf_idx = 0 if i < 5 else (i % 4)
                base_score = 10.0 if b_idx == 0 else 4.0
                cands.append(
                    DesignedCandidateRecord(
                        candidate_id=f"{target_id}_{basin}_{i:02d}",
                        target_id=target_id,
                        Epitope=epitope,
                        design_conformer_id=basin,
                        scaffold_id=f"{basin}_S{scaf_idx}",
                        design_engine="ligandmpnn",
                        V_alpha="TRAV12-2",
                        J_alpha="TRAJ20",
                        CDR3_alpha=f"CAVRDAA{i:01d}KLTF".replace("0", "G")
                        .replace("1", "S")
                        .replace("2", "A")
                        .replace("3", "V")
                        .replace("4", "L")
                        .replace("5", "I")
                        .replace("6", "Y")
                        .replace("7", "W")
                        .replace("8", "R")
                        .replace("9", "D"),
                        V_beta="TRBV6-5",
                        J_beta="TRBJ2-7",
                        CDR3_beta="CASSLGQAYEQYF",
                        composite_gen_score=base_score - 0.1 * i,
                    )
                )

    jobs = prepare_cofold_jobs(
        cands,
        manifest,
        tmp_path / "cofold",
        engines=("boltz2_xray",),
        include_decoys=False,
        max_candidates_per_target=10,
    )
    target_jobs = [j for j in jobs if j.condition == "target"]
    cand_by_id = {c.candidate_id: c for c in cands}

    assert len(target_jobs) == 20
    yls_picked = [cand_by_id[j.candidate_id] for j in target_jobs if j.target_id == "NEO1"]
    aid_picked = [cand_by_id[j.candidate_id] for j in target_jobs if j.target_id == "NEO2"]

    assert Counter(c.design_conformer_id for c in yls_picked) == {"NEO1_MD0": 5, "NEO1_S1": 5}
    assert Counter(c.design_conformer_id for c in aid_picked) == {"NEO2_M0": 5, "NEO2_M4": 5}
    # Soft cap of 2 per scaffold_id respected across all basins
    assert max(Counter(c.scaffold_id for c in yls_picked).values()) <= 2
    assert max(Counter(c.scaffold_id for c in aid_picked).values()) <= 2


def test_assign_induced_fit_conformer_nested_paths_and_include_wt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from tdesi.pipelines import cofold_screen

    manifest = load_design_manifest()
    yls = manifest.targets["NEO1"]

    # Create nested layout: targets/YLS/<modal_name>
    targets_nested = tmp_path / "targets_nested"
    yls_dir = targets_nested / "NEO1"
    yls_dir.mkdir(parents=True)
    for conf in yls.conformers:
        (yls_dir / Path(conf.modal_path).name).write_text(conf.conformer_id, encoding="utf-8")

    # Also test flat fallback layout: targets_flat/<modal_name>
    targets_flat = tmp_path / "targets_flat"
    targets_flat.mkdir()
    for conf in yls.positive_eval_conformers:
        (targets_flat / Path(conf.modal_path).name).write_text(conf.conformer_id, encoding="utf-8")

    mob_cif = tmp_path / "mob.cif"
    mob_cif.write_text("MOB", encoding="utf-8")

    # Stub numpy and structure helpers so test runs in stdlib-only local VM.
    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda data, dtype=float: list(data)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    rmsd_by_conf = {
        "NEO1_MD0": 0.85,
        "NEO1_S1": 0.42,  # nearest non-WT!
        "NEO1_S0": 1.15,
        "NEO1_S2": 1.40,
        "NEO1_WT_S1": 0.15,  # intentionally lowest RMSD, must NOT become nearest_id
        "NEO1_WT_MD1": 1.80,
        "NEO1_WT_S0": 2.05,
    }
    monkeypatch.setattr(
        cofold_screen,
        "_read_gemmi_structure",
        lambda p: [
            {
                "A": Path(p).read_text(encoding="utf-8"),
                "C": Path(p).read_text(encoding="utf-8"),
            }
        ],
    )
    monkeypatch.setattr(
        cofold_screen,
        "_chain_ca_by_seqid",
        lambda tag: {i: (tag, float(i)) for i in range(1, 20)},
    )
    monkeypatch.setattr(
        cofold_screen,
        "_kabsch_rmsd_after_groove_fit",
        lambda mg, rg, mp, rp: rmsd_by_conf[rg[0][0]],
    )

    nearest_id, nearest_rmsd, rows = cofold_screen.assign_induced_fit_conformer(
        mob_cif,
        yls,
        targets_nested,
        candidate_id="cand_yls_01",
        include_wt=True,
        cofold_iptm=0.81,
        cofold_cdr3_pep_ipae=3.2,
    )
    assert nearest_id == "NEO1_S1"
    assert nearest_rmsd is not None and math.isclose(nearest_rmsd, 0.42, abs_tol=1e-9)
    assert len(rows) == 7
    assert {r.eval_conformer_id for r in rows} == {c.conformer_id for c in yls.conformers}
    assert sum(1 for r in rows if r.is_wt) == 3

    nearest_flat, rmsd_flat, rows_flat = cofold_screen.assign_induced_fit_conformer(
        mob_cif,
        yls,
        targets_flat,
        candidate_id="cand_yls_01",
        include_wt=False,
    )
    assert nearest_flat == "NEO1_S1"
    assert rmsd_flat is not None and math.isclose(rmsd_flat, 0.42, abs_tol=1e-9)
    assert len(rows_flat) == 4


def test_stage2_zero_proxy_weights_and_basin_stratification(tmp_path: Path) -> None:
    """Verify proxy/fallback weights zero out by default and Stage 2 stratifies across basins."""
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        HermesBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )

    manifest = load_design_manifest()
    scaffolds = [
        ScaffoldRecord(
            scaffold_id="NEO1_NEO1_MD0_TEST1",
            target_id="NEO1",
            positive_conformer_id="NEO1_MD0",
            pdb_id="20XF",
            v_alpha="TRAV17",
            j_alpha="TRAJ27",
            v_beta="TRBV12-4",
            j_beta="TRBJ2-2",
            template_cdr3_alpha="CATDAGNQF",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=11,
            cdr3b_len=13,
            crossing_angle_deg=45.0,
            incident_angle_deg=3.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=20,
            germline_score=6.0,
            docked_target_cif="fake_md0_target.cif",
            docked_wt_cifs_json=json.dumps({"NEO1_WT_S1": "fake_md0_wt.cif"}),
            docked_mhc_only_cif="fake_md0_mhc.cif",
        ),
        ScaffoldRecord(
            scaffold_id="NEO1_NEO1_S1_TEST2",
            target_id="NEO1",
            positive_conformer_id="NEO1_S1",
            pdb_id="4QOK",
            v_alpha="TRAV12-2",
            j_alpha="TRAJ27",
            v_beta="TRBV30",
            j_beta="TRBJ2-2",
            template_cdr3_alpha="CAVDAGNQF",
            template_cdr3_beta="CAWSLGQAYEQYF",
            cdr3a_len=11,
            cdr3b_len=13,
            crossing_angle_deg=50.0,
            incident_angle_deg=5.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=20,
            germline_score=6.0,
            docked_target_cif="fake_s1_target.cif",
            docked_wt_cifs_json=json.dumps({"NEO1_WT_S1": "fake_s1_wt.cif"}),
            docked_mhc_only_cif="fake_s1_mhc.cif",
        ),
    ]
    res = run_contrastive_design_pipeline(
        manifest=manifest,
        scaffolds=scaffolds,
        out_dir=tmp_path / "gen_out",
        config=ContrastiveDesignConfig(
            lambda_wt=1.1,
            n_samples_per_scaffold=10,
            max_candidates_per_target=8,
            zero_proxy_weights=True,
        ),
        targets=["NEO1"],
        if_scorer=MockInverseFoldingBackend(seed=7),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    assert res.stats["effective_weights"] == {"w_mpnn": 1.0, "w_hermes": 0.0, "w_pgen": 0.0}
    assert len(res.candidates) == 8
    by_conf = {
        cid: sum(1 for c in res.candidates if c.design_conformer_id == cid)
        for cid in ("NEO1_MD0", "NEO1_S1")
    }
    assert by_conf == {"NEO1_MD0": 4, "NEO1_S1": 4}
    for cand in res.candidates:
        if cand.dev_warnings_count == 0:
            assert math.isclose(cand.composite_gen_score, cand.mpnn_contrast_score, abs_tol=1e-6)

    # Verify margin_anchored=True keeps +1.0 foldability anchor even when lambda_wt + lambda_mhc > 1
    from tdesi.pipelines.contrastive_design import AA_TO_IDX, compute_contrastive_logits

    bad_idx = AA_TO_IDX["P"]
    good_idx = AA_TO_IDX["Y"]
    t_row = [-4.0] * 20
    w_row = [-4.0] * 20
    m_row = [-4.0] * 20
    t_row[bad_idx] = w_row[bad_idx] = m_row[bad_idx] = -6.0  # bad everywhere
    t_row[good_idx] = -1.5  # folded on target
    w_row[good_idx] = -2.5  # disfavored on WT (+1.0 margin)
    m_row[good_idx] = -2.5  # disfavored on MHC (+1.0 margin)

    anchored = compute_contrastive_logits(
        [t_row],
        [[w_row]],
        [m_row],
        lambda_wt=1.5,
        lambda_mhc=0.5,
        normalize_inputs=False,
        margin_anchored=True,
    )[0]
    assert anchored[good_idx] > anchored[bad_idx]
    assert math.isclose(anchored[bad_idx], -6.0, abs_tol=1e-9)
    assert math.isclose(anchored[good_idx], -1.5 + 1.5 * 1.0 + 0.5 * 1.0, abs_tol=1e-9)


def test_empirical_stage1_binary_angle_gate_footprint_and_mhc_scoring() -> None:
    from tdesi.pipelines.dock_atlas import (
        compute_docking_geometry,
        passes_geometry_gates,
        score_germline_fit,
    )

    manifest = load_design_manifest()
    gates = manifest.geometry_gates
    assert gates.crossing_angle_min_deg == 25.0
    assert gates.crossing_angle_max_deg == 85.0
    assert gates.incident_angle_max_deg == 25.0
    assert gates.min_pep_contact_fraction == 0.25
    assert gates.tcr_com_x_min_A == -2.0
    assert gates.tcr_com_z_min_A == 15.0

    # Empirical binary crossing/tilt/CoM gates
    assert passes_geometry_gates(40.0, 12.0, True, gates, tcr_com_x_A=5.0, tcr_com_z_A=24.0)
    assert not passes_geometry_gates(87.0, 12.0, True, gates, tcr_com_x_A=5.0, tcr_com_z_A=24.0)
    assert not passes_geometry_gates(50.0, 28.0, True, gates, tcr_com_x_A=5.0, tcr_com_z_A=24.0)
    assert not passes_geometry_gates(50.0, 12.0, True, gates, tcr_com_x_A=-4.0, tcr_com_z_A=24.0)
    assert not passes_geometry_gates(50.0, 12.0, True, gates, tcr_com_x_A=5.0, tcr_com_z_A=-14.8)

    # DockingGeometry exposes CoM X and Z above the groove floor
    canon = _build_synthetic_tcr_pmhc(crossing_deg=45.0, swap_polarity=False, tilt_deg=5.0)
    geom = compute_docking_geometry(canon)
    assert geom.tcr_com_z_A > 15.0
    assert passes_geometry_gates(
        geom.crossing_angle_deg,
        geom.incident_angle_deg,
        geom.canonical_polarity,
        gates,
        tcr_com_x_A=geom.tcr_com_x_A,
        tcr_com_z_A=geom.tcr_com_z_A,
    )

    # Zero linear crossing-angle penalty inside [25, 85] deg
    pep = [_make_residue("C", i, "TYR", "Y", (float(i * 3), 0.0, 0.0)) for i in range(1, 10)]
    tcr_a = [_make_residue("D", 1, "SER", "S", (18.0, 3.5, 0.0))]  # contacts P6 (C-term)
    tcr_b = [_make_residue("E", 1, "SER", "S", (21.0, 3.5, 0.0))]  # contacts P7 (C-term)
    fit_40 = score_germline_fit(tcr_a, tcr_b, pep, crossing_angle_deg=40.0, gates=gates)
    fit_68 = score_germline_fit(tcr_a, tcr_b, pep, crossing_angle_deg=67.9, gates=gates)
    assert fit_40.angle_penalty == 0.0
    assert fit_68.angle_penalty == 0.0
    assert fit_40.germline_score == fit_68.germline_score

    # Central/C-terminal footprint (+5 A) outscores N-terminal Self-TAA drift (-1 A)
    fit_cterm = score_germline_fit(tcr_a, tcr_b, pep, tcr_com_x_A=5.0, gates=gates)
    fit_nterm = score_germline_fit(tcr_a, tcr_b, pep, tcr_com_x_A=-1.0, gates=gates)
    assert fit_cterm.germline_score > fit_nterm.germline_score

    # P4-P9 germline contacts outscore N-terminal P1-P3 germline clamping
    tcr_nterm_only = [_make_residue("D", 1, "SER", "S", (3.0, 3.5, 0.0))]  # contacts P1
    tcr_cterm_only = [_make_residue("D", 1, "SER", "S", (21.0, 3.5, 0.0))]  # contacts P7
    fit_p1 = score_germline_fit(tcr_nterm_only, [], pep, gates=gates)
    fit_p7 = score_germline_fit(tcr_cterm_only, [], pep, gates=gates)
    assert fit_p7.germline_score > fit_p1.germline_score

    # Heavy germline alpha1/R65 MHC clamping is penalized when mhc_res is provided
    mhc_a1_heavy = [
        _make_residue("A", 65, "ARG", "R", (0.0, 0.0, 0.0)),
        *[_make_residue("A", 60 + i, "LEU", "L", (0.5 * i, 0.0, 0.0)) for i in range(12)],
    ]
    tcr_clamped = [_make_residue("D", i, "LEU", "L", (0.2 * i, 2.5, 0.0)) for i in range(1, 15)]
    fit_clean_mhc = score_germline_fit(tcr_clamped, [], pep, mhc_res=[], gates=gates)
    fit_self_mhc = score_germline_fit(tcr_clamped, [], pep, mhc_res=mhc_a1_heavy, gates=gates)
    assert fit_self_mhc.germline_score < fit_clean_mhc.germline_score


def test_empirical_stage2_cdr3b_hydrophobicity_and_poly_gly_guards() -> None:
    from tdesi.pipelines.contrastive_design import (
        compute_cdr3_gly_pro_fraction,
        compute_cdr3_hydrophobic_fraction,
        filter_developability_and_tcraft,
    )

    # Clean natural agonist CDR3beta passes cleanly
    clean_b = filter_developability_and_tcraft(
        "CASSQDRTYEQYF", chain="beta", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert clean_b.passes_clean
    assert not clean_b.has_high_hydrophobicity
    assert not clean_b.is_poly_gly_pro_depleted
    assert compute_cdr3_hydrophobic_fraction("CASSQDRTYEQYF") < 0.25

    # Self-TAA-like hydrophobic CDR3beta triggers HIGH_CDR3B_HYDROPHOBICITY
    hydro_b = filter_developability_and_tcraft(
        "CASSVLIWFAVF", chain="beta", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert hydro_b.has_high_hydrophobicity
    assert "HIGH_CDR3B_HYDROPHOBICITY" in hydro_b.warnings
    assert not hydro_b.passes_clean

    # Same hydrophobic loop on alpha chain is not flagged by the beta-specific guard
    hydro_a = filter_developability_and_tcraft(
        "CASSVLIWFAVF", chain="alpha", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert not hydro_a.has_high_hydrophobicity

    # 9ZEP/9ZER/9ZES-style poly-Gly/Pro germline clamp triggers POLY_GLY_PRO_DEPLETED
    polyg_b = filter_developability_and_tcraft(
        "CASGGPGPGPGPF", chain="beta", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert compute_cdr3_gly_pro_fraction("CASGGPGPGPGPF") > 0.55
    assert polyg_b.is_poly_gly_pro_depleted
    assert "POLY_GLY_PRO_DEPLETED" in polyg_b.warnings
    assert not polyg_b.passes_clean


def test_empirical_stage3_4_interface_metrics_gates_ranking_and_csv_roundtrip(
    tmp_path: Path,
) -> None:
    from tdesi.pipelines.cofold_screen import (
        compute_empirical_interface_metrics,
        compute_final_score,
        compute_tcr_com_footprint,
        evaluate_cofold_pair,
        passes_cofold_gates,
    )

    manifest = load_design_manifest()
    gates = manifest.geometry_gates

    # 1. CoM X / Z footprint distinguishes canonical above-groove vs 6UZ1-style below-groove
    a1_ca = [(-10.0 + 2.0 * i, 7.5, 8.0) for i in range(11)]
    a2_ca = [(-10.0 + 2.0 * i, -7.5, 8.0) for i in range(11)]
    floor_ca = [(-8.0 + 2.0 * i, 0.0, 0.0) for i in range(9)]
    pep_ca = [(-12.0 + 3.0 * i, 0.0, 6.0) for i in range(9)]
    va_ok = [(4.0, -5.0, 24.0), (5.0, -4.0, 26.0)]
    vb_ok = [(6.0, 5.0, 24.0), (7.0, 4.0, 26.0)]
    cx_ok, cz_ok = compute_tcr_com_footprint(a1_ca, a2_ca, pep_ca, va_ok, vb_ok, floor_ca=floor_ca)
    assert 4.0 <= cx_ok <= 7.0
    assert cz_ok > 20.0

    va_side = [(-10.0, -5.0, -14.0), (-11.0, -4.0, -15.0)]
    vb_side = [(-9.0, 5.0, -14.0), (-10.0, 4.0, -15.0)]
    cx_side, cz_side = compute_tcr_com_footprint(
        a1_ca, a2_ca, pep_ca, va_side, vb_side, floor_ca=floor_ca
    )
    assert cx_side < -2.0
    assert cz_side < 0.0

    # 2. Pure-Python empirical interface metrics (P4-P8, H-bonds, hydrophobic MHC, R65, alpha1/2)
    tcr_atoms = [
        ((0.0, 0.0, 3.0), "TYR", "O"),  # H-bond + contact with pep P7
        ((0.0, 0.0, 4.0), "VAL", "C"),  # hydrophobic contact with MHC alpha1 Leu62 & Arg65
        ((10.0, 0.0, 4.0), "SER", "O"),  # contact with MHC alpha2 Gln155
    ]
    pep_atoms = [
        ((0.0, 0.0, 0.0), 7, "N"),  # P7 polar atom (3.0 A -> contact + P4-P8 + H-bond)
        ((20.0, 0.0, 0.0), 1, "C"),  # P1 far away
    ]
    mhc_atoms = [
        ((0.0, 0.0, 7.0), 65, "ARG", True),  # HLA R65 + alpha1
        ((0.0, 1.0, 7.0), 62, "LEU", True),  # HLA alpha1 hydrophobic (contacts VAL)
        ((10.0, 0.0, 7.0), 155, "GLN", True),  # HLA alpha2
    ]
    iface = compute_empirical_interface_metrics(tcr_atoms, pep_atoms, mhc_atoms)
    assert iface["pep_contacts"] == 2
    assert iface["pep_contacts_p4_p8"] == 2
    assert iface["pep_hbonds"] == 1
    assert iface["hydrophobic_mhc"] == 1
    assert iface["contacts_hla_r65"] == 2
    assert iface["mhc_alpha1_fraction"] == pytest.approx(4 / 5, abs=1e-4)

    # 3. Hard gates reject 6UZ1 side-binder, crossing > 85, incident > 25, pep_frac < 0.25
    cand = DesignedCandidateRecord(
        candidate_id="emp_1",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="ligandmpnn",
        V_alpha="TRAV27",
        J_alpha="TRAJ20",
        CDR3_alpha="CAVRSSNDYKLSF",
        V_beta="TRBV19",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSQDRTYEQYF",
    )
    bad_pose = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.92,
            "cdr3_pep_ipae": 2.5,
            "crossing_angle_deg": 88.0,
            "incident_angle_deg": 28.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.22,
            "tcr_com_x_A": -5.0,
            "tcr_com_z_A": -14.8,
        },
        {"iptm": 0.80, "cdr3_pep_ipae": 4.5},
        gates=gates,
    )
    ok, reasons = passes_cofold_gates(bad_pose, gates)
    assert not ok
    assert set(reasons) >= {
        "crossing_angle_out_of_range",
        "incident_angle_too_high",
        "low_pep_contact_fraction",
        "tcr_com_x_too_nterm",
        "tcr_com_z_side_binding",
    }

    # 4. Ranking: binary crossing angle (40 deg == 68 deg) & agonist outranks Self-TAA/hydro-MHC
    ev_40 = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.92,
            "cdr3_pep_ipae": 2.5,
            "crossing_angle_deg": 40.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.34,
            "pep_contacts": 125,
            "pep_contacts_p4_p8": 85,
            "pep_hbonds": 7,
            "hydrophobic_mhc": 12,
            "contacts_hla_r65": 14,
            "mhc_alpha1_fraction": 0.50,
            "tcr_com_x_A": 5.5,
            "tcr_com_z_A": 24.0,
        },
        {"iptm": 0.80, "cdr3_pep_ipae": 4.5},
        gates=gates,
    )
    ev_68 = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.92,
            "cdr3_pep_ipae": 2.5,
            "crossing_angle_deg": 68.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.34,
            "pep_contacts": 125,
            "pep_contacts_p4_p8": 85,
            "pep_hbonds": 7,
            "hydrophobic_mhc": 12,
            "contacts_hla_r65": 14,
            "mhc_alpha1_fraction": 0.50,
            "tcr_com_x_A": 5.5,
            "tcr_com_z_A": 24.0,
        },
        {"iptm": 0.80, "cdr3_pep_ipae": 4.5},
        gates=gates,
    )
    assert math.isclose(ev_40.final_score, ev_68.final_score, abs_tol=1e-9)

    ev_self_mhc = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.92,
            "cdr3_pep_ipae": 2.5,
            "crossing_angle_deg": 50.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.26,
            "pep_contacts": 70,
            "pep_contacts_p4_p8": 25,
            "pep_hbonds": 2,
            "hydrophobic_mhc": 55,
            "contacts_hla_r65": 48,
            "mhc_alpha1_fraction": 0.80,
            "tcr_com_x_A": -0.5,
            "tcr_com_z_A": 24.0,
            "cdr3b_hydrophobic_frac": 0.55,
        },
        {"iptm": 0.80, "cdr3_pep_ipae": 4.5},
        gates=gates,
    )
    assert (
        compute_final_score(ev_40, gates=gates)
        > compute_final_score(ev_self_mhc, gates=gates) + 2.0
    )

    # 5. CSV roundtrip preserves all 9 empirical diagnostic columns cleanly
    csv_out = tmp_path / "evaluated_empirical.csv"
    write_records_csv([ev_40, ev_self_mhc], csv_out, EVALUATED_CANDIDATE_COLUMNS)
    reloaded = read_records_csv(csv_out, EvaluatedCandidateRecord, EVALUATED_CANDIDATE_COLUMNS)
    assert len(reloaded) == 2
    for got, exp in zip(reloaded, [ev_40, ev_self_mhc], strict=True):
        assert got.pep_contacts == exp.pep_contacts
        assert got.pep_contacts_p4_p8 == exp.pep_contacts_p4_p8
        assert got.hydrophobic_mhc == exp.hydrophobic_mhc
        assert got.contacts_hla_r65 == exp.contacts_hla_r65
        assert got.mhc_alpha1_fraction == exp.mhc_alpha1_fraction
        assert got.tcr_com_x_A == exp.tcr_com_x_A
        assert got.tcr_com_z_A == exp.tcr_com_z_A
        assert got.pep_hbonds == exp.pep_hbonds
        assert got.cdr3b_hydrophobic_frac == exp.cdr3b_hydrophobic_frac
        assert got.final_score == pytest.approx(exp.final_score, abs=1e-4)


# ---------------------------------------------------------------------------
# RunPod wave orchestration & chunked Boltz-2 run-local / per-engine scoring
# ---------------------------------------------------------------------------


def _load_script_module(script_relpath: str, module_name: str) -> Any:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / script_relpath
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_cofold_screen_chunked_boltz2_resume_portable_paths_and_salvage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import types

    from tdesi.pipelines.cofold_screen import CofoldJobSpec

    mod = _load_script_module("src/tdesi/commands/cofold_screen.py", "run_cofold_screen_testmod")
    out_dir = tmp_path / "run"
    inputs_dir = out_dir / "inputs" / "boltz2_xray"
    inputs_dir.mkdir(parents=True)

    jobs: list[CofoldJobSpec] = []
    for i in range(5):
        jid = f"cand_{i:02d}__target__boltz2_xray"
        yaml_p = inputs_dir / f"{jid}.yaml"
        yaml_p.write_text(f"version: 1\n# {jid}\n", encoding="utf-8")
        # Intentionally store a nonexistent remote/old path on job 0 to verify portable fallback.
        stored_path = f"/nonexistent/old/{jid}.yaml" if i == 0 else str(yaml_p)
        jobs.append(
            CofoldJobSpec(
                job_id=jid,
                candidate_id=f"cand_{i:02d}",
                target_id="NEO1",
                condition="target",
                conformer_id="NEO1_MD0",
                is_wt=False,
                peptide="SLLMWNYQC",
                engine="boltz2_xray",
                method="x-ray diffraction",
                groove_only=False,
                include_b2m=True,
                template_cif_path=None,
                input_path=stored_path,
                cdr3_alpha_range=(90, 102),
                cdr3_beta_range=(92, 105),
                chain_lengths={"A": 275, "B": 99, "C": 9, "D": 115, "E": 116},
            )
        )

    # Pre-seed job 1 with existing results (no checkpoint) to verify backfill & skip.
    j1_res = out_dir / "results" / "boltz2_xray" / jobs[1].job_id
    j1_res.mkdir(parents=True)
    (j1_res / f"{jobs[1].job_id}_model_0.cif").write_text("data_m\n", encoding="utf-8")
    (j1_res / f"confidence_{jobs[1].job_id}_model_0.json").write_text("{}", encoding="utf-8")

    # Pre-seed job 2 with a checkpoint file to verify direct checkpoint skip.
    j2_ckpt = out_dir / "checkpoints" / "boltz2_xray" / f"{jobs[2].job_id}.done.json"
    j2_ckpt.parent.mkdir(parents=True, exist_ok=True)
    j2_ckpt.write_text('{"status": "completed"}\n', encoding="utf-8")

    invoked_chunks: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        yaml_dir = Path(cmd[2])
        out_idx = cmd.index("--out_dir") + 1
        chunk_out = Path(cmd[out_idx])
        stems = sorted(p.stem for p in yaml_dir.glob("*.yaml"))
        invoked_chunks.append(stems)
        for stem in stems:
            pdir = chunk_out / "boltz_results_yamls" / "predictions" / stem
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{stem}_model_0.cif").write_text("data_ok\n", encoding="utf-8")
            (pdir / f"confidence_{stem}_model_0.json").write_text('{"iptm": 0.9}', encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Remaining pending jobs are [0, 3, 4]; with chunk_size=2 -> 2 chunks ([0, 3], [4]).
    summaries, done_count, chunk_plans = mod._run_boltz2_chunked(
        "boltz2_xray",
        jobs,
        out_dir,
        shard_index=0,
        num_shards=1,
        total_shard_jobs=5,
        completed_so_far=0,
        chunk_size=2,
        cache_dir=str(tmp_path / "cache"),
        seed=101,
        diffusion_samples=1,
        recycling_steps=3,
        sampling_steps=200,
        use_msa_server=False,
        dry_run=False,
    )
    assert done_count == 5
    assert len(chunk_plans) == 2
    assert invoked_chunks == [
        [jobs[0].job_id, jobs[3].job_id],
        [jobs[4].job_id],
    ]
    assert (out_dir / "checkpoints" / "boltz2_xray" / f"{jobs[1].job_id}.done.json").is_file()
    for j in (jobs[0], jobs[3], jobs[4]):
        res_cif = out_dir / "results" / "boltz2_xray" / j.job_id / f"{j.job_id}_model_0.cif"
        assert res_cif.is_file()
        assert (out_dir / "checkpoints" / "boltz2_xray" / f"{j.job_id}.done.json").is_file()
    assert sum(1 for s in summaries if s["status"] == "skipped_cached") == 2
    assert sum(1 for s in summaries if s["status"] == "completed") == 3

    # Verify partial chunk failure salvages completed job before raising.
    salvage_dir = tmp_path / "salvage"
    s_in = salvage_dir / "inputs" / "boltz2_xray"
    s_in.mkdir(parents=True)
    for j in jobs[:2]:
        (s_in / f"{j.job_id}.yaml").write_text("version: 1\n", encoding="utf-8")

    def _fake_partial_fail(cmd: list[str], **kwargs: Any) -> Any:
        out_idx = cmd.index("--out_dir") + 1
        chunk_out = Path(cmd[out_idx])
        first_stem = jobs[0].job_id
        pdir = chunk_out / "boltz_results_yamls" / "predictions" / first_stem
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{first_stem}_model_0.cif").write_text("data_salvaged\n", encoding="utf-8")
        return types.SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", _fake_partial_fail)
    with pytest.raises(RuntimeError, match="salvaged 1/2"):
        mod._run_boltz2_chunked(
            "boltz2_xray",
            jobs[:2],
            salvage_dir,
            shard_index=0,
            num_shards=1,
            total_shard_jobs=2,
            completed_so_far=0,
            chunk_size=2,
            cache_dir=str(tmp_path / "cache"),
            seed=101,
            diffusion_samples=1,
            recycling_steps=3,
            sampling_steps=200,
            use_msa_server=False,
            dry_run=False,
        )
    assert (salvage_dir / "checkpoints" / "boltz2_xray" / f"{jobs[0].job_id}.done.json").is_file()
    assert not (
        salvage_dir / "checkpoints" / "boltz2_xray" / f"{jobs[1].job_id}.done.json"
    ).is_file()


def test_run_cofold_screen_score_writes_per_engine_evaluated_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module(
        "src/tdesi/commands/cofold_screen.py", "run_cofold_screen_score_testmod"
    )
    out_dir = tmp_path / "cofold"
    out_dir.mkdir(parents=True)

    cand = DesignedCandidateRecord(
        candidate_id="NEO1_cand_1",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="NEO1_MD0_9WC2",
        design_engine="ligandmpnn",
        V_alpha="TRAV13-1",
        J_alpha="TRAJ33",
        CDR3_alpha="CAASDSNYQLIW",
        V_beta="TRBV19",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSQDRTYEQYF",
    )
    cands_csv = tmp_path / "designed_candidates.csv"
    write_records_csv([cand], cands_csv, DESIGNED_CANDIDATE_COLUMNS)

    jobs_payload = [
        {
            "job_id": f"NEO1_cand_1__target__{eng}",
            "candidate_id": "NEO1_cand_1",
            "target_id": "NEO1",
            "condition": "target",
            "conformer_id": "NEO1_MD0",
            "is_wt": False,
            "peptide": "SLLMWNYQC",
            "engine": eng,
            "method": "x-ray diffraction" if eng == "boltz2_xray" else "md",
            "groove_only": False,
            "include_b2m": True,
            "template_cif_path": None,
            "input_path": f"{eng}.yaml",
            "cdr3_alpha_range": [90, 102],
            "cdr3_beta_range": [92, 105],
            "chain_lengths": {"A": 275, "B": 99, "C": 9, "D": 115, "E": 116},
        }
        for eng in ("boltz2_xray", "boltz2_md")
    ]
    (out_dir / "cofold_jobs.json").write_text(json.dumps(jobs_payload), encoding="utf-8")

    def _fake_score(
        jobs: list[Any],
        candidates: list[DesignedCandidateRecord],
        results_dir: Path,
        manifest: Any,
        *,
        targets_dir: Any = None,
        manifest_dir: Any = None,
        sample_agg: str = "median",
    ) -> tuple[list[EvaluatedCandidateRecord], list[AllConformerScoreRecord]]:
        assert sample_agg == "median"
        engines_seen = sorted({j.engine for j in jobs})
        iptm = 0.91 if engines_seen == ["boltz2_xray"] else 0.87
        rec = EvaluatedCandidateRecord(
            candidate_id=candidates[0].candidate_id,
            target_id="NEO1",
            Epitope="SLLMWNYQC",
            V_alpha=candidates[0].V_alpha,
            V_beta=candidates[0].V_beta,
            CDR3_alpha=candidates[0].CDR3_alpha,
            CDR3_beta=candidates[0].CDR3_beta,
            J_alpha=candidates[0].J_alpha,
            J_beta=candidates[0].J_beta,
            design_conformer_id="NEO1_MD0",
            scaffold_id="NEO1_MD0_9WC2",
            target_iptm=iptm,
            target_cdr3_pep_ipae=2.8,
            wt_iptm=0.72,
            wt_cdr3_pep_ipae=5.4,
            delta_ipae_wt_minus_target=2.6,
            delta_iptm_target_minus_wt=round(iptm - 0.72, 4),
            decoy_max_iptm=0.35,
            crossing_angle_deg=54.0,
            incident_angle_deg=9.5,
            canonical_polarity=True,
            pep_contact_fraction=0.36,
            pep_contacts=128,
            pep_contacts_p4_p8=86,
            hydrophobic_mhc=14,
            contacts_hla_r65=12,
            mhc_alpha1_fraction=0.51,
            tcr_com_x_A=5.2,
            tcr_com_z_A=24.1,
            pep_hbonds=7,
            cdr3b_hydrophobic_frac=0.18,
            induced_fit_nearest_conformer="NEO1_MD0",
            induced_fit_pep_rmsd=0.45,
            final_score=2.45,
            Rank=None,
        )
        conf_row = AllConformerScoreRecord(
            candidate_id="NEO1_cand_1",
            target_id="NEO1",
            eval_conformer_id="NEO1_MD0",
            is_wt=False,
            eval_stage="cofold_induced_fit",
            cofold_iptm=iptm,
            cofold_cdr3_pep_ipae=2.8,
            cofold_pep_rmsd_to_conformer=0.45,
        )
        return [rec], [conf_row]

    monkeypatch.setattr(mod, "score_completed_jobs", _fake_score)

    manifest_path = default_manifest_path()
    rc = mod.main(
        [
            "--mode",
            "score",
            "--manifest",
            str(manifest_path),
            "--candidates-csv",
            str(cands_csv),
            "--out-dir",
            str(out_dir),
            "--engines",
            "boltz2_xray",
            "boltz2_md",
        ]
    )
    assert rc == 0
    assert (out_dir / "evaluated_candidates.csv").is_file()
    assert (out_dir / "all_conformer_scores.csv").is_file()

    per_eng_path = out_dir / "per_engine_evaluated.json"
    assert per_eng_path.is_file()
    per_eng = json.loads(per_eng_path.read_text(encoding="utf-8"))
    assert set(per_eng.keys()) == {"boltz2_xray", "boltz2_md"}
    assert per_eng["boltz2_xray"][0]["target_iptm"] == pytest.approx(0.91)
    assert per_eng["boltz2_md"][0]["target_iptm"] == pytest.approx(0.87)
    for key in (
        "pep_contacts",
        "pep_contacts_p4_p8",
        "hydrophobic_mhc",
        "contacts_hla_r65",
        "mhc_alpha1_fraction",
        "tcr_com_x_A",
        "tcr_com_z_A",
        "pep_hbonds",
        "cdr3b_hydrophobic_frac",
        "decoy_max_iptm",
        "target_pep_tcr_iptm",
        "wt_pep_tcr_iptm",
        "decoy_min_cdr3_pep_ipae",
        "delta_decoy_ipae",
        "decoy_max_pep_tcr_iptm",
        "delta_decoy_pair_iptm",
        "delta_ipae",
        "delta_iptm",
        "n_diffusion_samples",
        "final_score",
    ):
        assert key in per_eng["boltz2_xray"][0]


def test_runpod_ctl_wave_helpers_and_fail_fast_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import tarfile

    ctl = _load_script_module("src/tdesi/commands/runpod.py", "runpod_ctl_testmod")

    # 1. Shard plan covers every job disjointly across pods x GPUs.
    jobs_raw = [
        {"job_id": f"j{i}", "engine": "boltz2_xray" if i % 2 == 0 else "boltz2_md"}
        for i in range(17)
    ]
    plan = ctl._compute_wave_shard_plan(jobs_raw, num_pods=2, gpu_count=2)
    assert len(plan) == 2
    assert plan[0]["shard_indices"] == [0, 1]
    assert plan[1]["shard_indices"] == [2, 3]
    assert sum(p["shard_total_jobs"] for p in plan) == 17
    assert sum(p["shard_jobs_by_engine"].get("boltz2_xray", 0) for p in plan) == 9
    assert sum(p["shard_jobs_by_engine"].get("boltz2_md", 0) for p in plan) == 8

    # 2. Pod selection by index or pod_id.
    wave_pods = [
        {"pod_index": 0, "pod_id": "pod-aaa"},
        {"pod_index": 1, "pod_id": "pod-bbb"},
        {"pod_index": 2, "pod_id": "pod-ccc"},
    ]
    assert len(ctl._select_wave_pods(wave_pods, None)) == 3
    assert [p["pod_id"] for p in ctl._select_wave_pods(wave_pods, "0,pod-ccc")] == [
        "pod-aaa",
        "pod-ccc",
    ]
    with pytest.raises(ValueError, match="matched no pods"):
        ctl._select_wave_pods(wave_pods, "pod-missing")

    # 3. Launcher script passes bash -n and respects msa: empty (omits --use-msa-server).
    script_txt = ctl._build_pod_launcher_script(
        pod_index=0,
        shard_indices=[0, 1],
        total_shards=4,
        engines=["boltz2_xray"],
        boltz_chunk_size=30,
        seed=101,
        diffusion_samples=1,
        recycling_steps=3,
        sampling_steps=200,
        no_decoys=True,
        use_msa_server=False,
        groove_only=False,
        has_msa_dir=False,
        targets=["NEO1", "NEO2"],
    )
    assert "--boltz-chunk-size 30" in script_txt
    assert "--no-decoys" in script_txt
    assert "--use-msa-server" not in script_txt
    launcher_path = tmp_path / "launch_pod.sh"
    launcher_path.write_text(script_txt, encoding="utf-8")
    chk = subprocess.run(["bash", "-n", str(launcher_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    # 4. Run-inputs tarball rewrites local targets/msa paths to remote paths.
    local_targets = tmp_path / "local_targets"
    local_targets.mkdir()
    prep_dir = tmp_path / "prep"
    (prep_dir / "inputs" / "boltz2_xray").mkdir(parents=True)
    (prep_dir / "cofold_jobs.json").write_text("[]", encoding="utf-8")
    (prep_dir / "inputs" / "boltz2_xray" / "j0.yaml").write_text(
        f"templates:\n  - cif: {local_targets.resolve()}/NEO1_MD0.cif\n",
        encoding="utf-8",
    )
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text("{}", encoding="utf-8")
    cands_p = tmp_path / "cands.csv"
    cands_p.write_text("candidate_id\n", encoding="utf-8")
    in_tar = ctl._build_run_inputs_tarball(
        manifest_path=manifest_p,
        candidates_csv=cands_p,
        prepared_dir=prep_dir,
        dest_tar=tmp_path / "inputs.tar.gz",
        local_targets_dir=local_targets,
    )
    with tarfile.open(in_tar, "r:gz") as tf:
        yaml_member = tf.extractfile("inputs/boltz2_xray/j0.yaml")
        assert yaml_member is not None
        rewritten = yaml_member.read().decode("utf-8")
        assert f"{ctl.REMOTE_TARGETS_DIR}/NEO1_MD0.cif" in rewritten
        assert str(local_targets.resolve()) not in rewritten

    # 5. Scoring-results tarball keeps only cif/confidence/pae and honors exclusions.
    res_dir = tmp_path / "results"
    for jname in ("job_keep", "job_skip"):
        jd = res_dir / "boltz2_xray" / jname
        jd.mkdir(parents=True)
        (jd / f"{jname}_model_0.cif").write_text("data_\n", encoding="utf-8")
        (jd / f"confidence_{jname}_model_0.json").write_text("{}", encoding="utf-8")
        (jd / f"pae_{jname}_model_0.npz").write_bytes(b"PK")
        (jd / "plddt_ignored.npz").write_bytes(b"PK")
    score_tar, n_files = ctl._build_scoring_results_tarball(
        res_dir,
        tmp_path / "score.tar.gz",
        exclude_job_relpaths={"boltz2_xray/job_skip"},
    )
    assert n_files == 3
    with tarfile.open(score_tar, "r:gz") as tf:
        names = set(tf.getnames())
    assert names == {
        "boltz2_xray/job_keep/job_keep_model_0.cif",
        "boltz2_xray/job_keep/confidence_job_keep_model_0.json",
        "boltz2_xray/job_keep/pae_job_keep_model_0.npz",
    }

    # 6. Atomic fail-fast cleanup in run_deploy_wave terminates already-deployed pods on error.
    out_dir = tmp_path / "wave_out"
    out_dir.mkdir()
    (out_dir / "cofold_jobs.json").write_text(
        json.dumps(
            [
                {"job_id": "j0", "engine": "boltz2_xray"},
                {"job_id": "j1", "engine": "boltz2_xray"},
            ]
        ),
        encoding="utf-8",
    )
    manifest_real = default_manifest_path()

    deployed_calls = 0
    terminated: list[str] = []

    def _fake_deploy_pod(**kwargs: Any) -> dict[str, Any]:
        nonlocal deployed_calls
        deployed_calls += 1
        if deployed_calls == 1:
            return {
                "id": "pod-first-001",
                "costPerHr": 0.4,
                "_selected_gpu": "NVIDIA A40",
                "_selected_cloud": "COMMUNITY",
            }
        raise RuntimeError("Simulated pod 2 capacity failure")

    monkeypatch.setattr(ctl, "ensure_ssh_key", lambda p: (tmp_path / "id_test", "ssh-ed25519 AAAA"))
    monkeypatch.setattr(ctl, "get_account_status", lambda: {"clientBalance": 49.0, "pods": []})
    monkeypatch.setattr(ctl, "_build_package_tarball", lambda p: p.write_bytes(b"") or p)
    monkeypatch.setattr(ctl, "deploy_pod", _fake_deploy_pod)
    monkeypatch.setattr(ctl, "terminate_pod", lambda pid: terminated.append(pid))

    args = ctl.build_parser().parse_args(
        [
            "deploy-wave",
            "--wave-name",
            "failfast-test",
            "--candidates-csv",
            str(cands_p),
            "--out-dir",
            str(out_dir),
            "--manifest",
            str(manifest_real),
            "--targets-dir",
            str(local_targets),
            "--engines",
            "boltz2_xray",
            "--num-pods",
            "2",
            "--gpu-count",
            "1",
        ]
    )
    with pytest.raises(RuntimeError, match="Simulated pod 2 capacity failure"):
        ctl.run_deploy_wave(args)
    assert terminated == ["pod-first-001"]


def test_extract_pep_tcr_pair_iptm_boltz_protenix_and_edge_cases() -> None:
    from tdesi.pipelines.cofold_screen import extract_pep_tcr_pair_iptm

    # Boltz-2 5-chain (string keys): pep=2, alpha=3, beta=4
    boltz_5 = {
        "pair_chains_iptm": {
            "2": {"3": 0.90, "4": 0.80},
            "3": {"2": 0.86},
            "4": {"2": 0.84},
        }
    }
    assert extract_pep_tcr_pair_iptm(boltz_5, include_b2m=True) == pytest.approx(0.85)

    # Boltz-2 5-chain (int keys)
    boltz_5_int = {
        "pair_chains_iptm": {
            2: {3: 0.70, 4: 0.90},
            3: {2: 0.60},
            4: {2: 0.80},
        }
    }
    assert extract_pep_tcr_pair_iptm(boltz_5_int, include_b2m=True) == pytest.approx(0.75)

    # Boltz-2 4-chain groove-only (include_b2m=False): pep=1, alpha=2, beta=3
    boltz_4 = {
        "pair_chains_iptm": {
            "1": {"2": 0.82, "3": 0.78},
            "2": {"1": 0.74},
            "3": {"1": 0.70},
        }
    }
    assert extract_pep_tcr_pair_iptm(boltz_4, include_b2m=False) == pytest.approx(0.76)

    # Protenix 5-chain 2D list
    prot_5 = {
        "chain_pair_iptm": [
            [0.0, 0.9, 0.9, 0.5, 0.5],
            [0.9, 0.0, 0.9, 0.4, 0.4],
            [0.9, 0.9, 0.0, 0.80, 0.72],
            [0.5, 0.4, 0.84, 0.0, 0.9],
            [0.5, 0.4, 0.76, 0.9, 0.0],
        ]
    }
    assert extract_pep_tcr_pair_iptm(prot_5, include_b2m=True) == pytest.approx(0.78)

    # Protenix 4-chain groove-only 2D list
    prot_4 = {
        "chain_pair_iptm": [
            [0.0, 0.9, 0.5, 0.5],
            [0.9, 0.0, 0.64, 0.76],
            [0.5, 0.68, 0.0, 0.9],
            [0.5, 0.72, 0.9, 0.0],
        ]
    }
    assert extract_pep_tcr_pair_iptm(prot_4, include_b2m=False) == pytest.approx(0.70)

    # Missing keys, out-of-bounds, and invalid entries return None gracefully
    assert extract_pep_tcr_pair_iptm({}) is None
    assert extract_pep_tcr_pair_iptm({"pair_chains_iptm": {"2": {"3": 0.8}}}) is None
    assert (
        extract_pep_tcr_pair_iptm(
            {"pair_chains_iptm": {"2": {"3": 0.8, "4": None}, "3": {"2": 0.8}, "4": {"2": 0.8}}}
        )
        is None
    )
    assert extract_pep_tcr_pair_iptm(prot_4, include_b2m=True) is None
    assert extract_pep_tcr_pair_iptm({"chain_pair_iptm": "not_a_matrix"}) is None


def test_decoy_interface_deltas_rank_clean_over_pan_hla_mimic() -> None:
    from tdesi.pipelines.cofold_screen import (
        DEFAULT_FINAL_SCORE_WEIGHTS,
        compute_final_score,
        evaluate_cofold_pair,
    )

    assert DEFAULT_FINAL_SCORE_WEIGHTS["delta_decoy_ipae"] == pytest.approx(1.2)
    assert DEFAULT_FINAL_SCORE_WEIGHTS["delta_decoy_pair_iptm"] == pytest.approx(6.0)

    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_decoy",
        target_id="NEO2",
        Epitope="GILGFVFFL",
        design_conformer_id="NEO2_M0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV12-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    base_target = {
        "iptm": 0.90,
        "cdr3_pep_ipae": 3.0,
        "pep_tcr_pair_iptm": 0.89,
        "crossing_angle_deg": 60.0,
        "incident_angle_deg": 10.0,
        "canonical_polarity": True,
        "pep_contact_fraction": 0.38,
    }
    base_wt = {
        "iptm": 0.78,
        "cdr3_pep_ipae": 6.0,
        "pep_tcr_pair_iptm": 0.72,
    }

    # Both have identical high global decoy_max_iptm == 0.95 (dominated by HLA/B2M framework).
    ev_clean = evaluate_cofold_pair(
        cand,
        base_target,
        base_wt,
        decoy_metrics=[
            {"iptm": 0.95, "cdr3_pep_ipae": 7.2, "pep_tcr_pair_iptm": 0.74},
            {"iptm": 0.92, "cdr3_pep_ipae": 8.0, "pep_tcr_pair_iptm": 0.70},
        ],
        gates=manifest.geometry_gates,
    )
    ev_mimic = evaluate_cofold_pair(
        cand,
        base_target,
        base_wt,
        decoy_metrics=[
            {"iptm": 0.95, "cdr3_pep_ipae": 2.4, "pep_tcr_pair_iptm": 0.94},
            {"iptm": 0.94, "cdr3_pep_ipae": 2.8, "pep_tcr_pair_iptm": 0.93},
        ],
        gates=manifest.geometry_gates,
    )

    assert ev_clean.decoy_max_iptm == pytest.approx(0.95)
    assert ev_mimic.decoy_max_iptm == pytest.approx(0.95)
    assert ev_clean.target_pep_tcr_iptm == pytest.approx(0.89)
    assert ev_clean.wt_pep_tcr_iptm == pytest.approx(0.72)
    assert ev_clean.decoy_min_cdr3_pep_ipae == pytest.approx(7.2)
    assert ev_clean.delta_decoy_ipae == pytest.approx(4.2)
    assert ev_clean.decoy_max_pep_tcr_iptm == pytest.approx(0.74)
    assert ev_clean.delta_decoy_pair_iptm == pytest.approx(0.15)
    assert ev_mimic.decoy_min_cdr3_pep_ipae == pytest.approx(2.4)
    assert ev_mimic.delta_decoy_ipae == pytest.approx(-0.6)
    assert ev_mimic.decoy_max_pep_tcr_iptm == pytest.approx(0.94)
    assert ev_mimic.delta_decoy_pair_iptm == pytest.approx(-0.05)

    # Decoy-clean candidate strictly outranks pan-HLA mimic.
    assert ev_clean.final_score > ev_mimic.final_score

    # Without interface decoy metrics, legacy decoy_max_iptm penalty still applies.
    ev_legacy_low = evaluate_cofold_pair(
        cand,
        base_target,
        base_wt,
        decoy_metrics=[{"iptm": 0.40}],
        gates=manifest.geometry_gates,
    )
    ev_legacy_high = evaluate_cofold_pair(
        cand,
        base_target,
        base_wt,
        decoy_metrics=[{"iptm": 0.95}],
        gates=manifest.geometry_gates,
    )
    assert ev_legacy_low.delta_decoy_ipae is None
    assert ev_legacy_low.delta_decoy_pair_iptm is None
    assert ev_legacy_low.final_score > ev_legacy_high.final_score
    assert compute_final_score(ev_clean, gates=manifest.geometry_gates) == pytest.approx(
        ev_clean.final_score
    )
    # Legacy decoy_max_iptm penalty is NOT applied when interface decoy deltas are present.
    ev_clean_diff_global = evaluate_cofold_pair(
        cand,
        base_target,
        base_wt,
        decoy_metrics=[
            {"iptm": 0.40, "cdr3_pep_ipae": 7.2, "pep_tcr_pair_iptm": 0.74},
        ],
        gates=manifest.geometry_gates,
    )
    assert ev_clean_diff_global.final_score == pytest.approx(ev_clean.final_score)


def test_score_completed_jobs_populates_engine_and_pair_iptm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from tdesi.pipelines import cofold_screen

    manifest = load_design_manifest()
    yls = manifest.targets["NEO1"]
    targets_dir = tmp_path / "targets"
    yls_dir = targets_dir / "NEO1"
    yls_dir.mkdir(parents=True)
    for conf in yls.conformers:
        (yls_dir / Path(conf.modal_path).name).write_text(conf.conformer_id, encoding="utf-8")

    cand = DesignedCandidateRecord(
        candidate_id="cand_eng",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )

    results_dir = tmp_path / "results"
    jobs: list[cofold_screen.CofoldJobSpec] = []
    for cond, conf_id, is_wt, pep, eng in (
        ("target", "NEO1_MD0", False, "SLLMWNYQC", "boltz2_xray"),
        ("wt", "NEO1_WT_S0", True, "SLLMWNNQC", "boltz2_xray"),
        ("decoy:3REW", "3REW", False, "ILKEPVHGV", "boltz2_xray"),
        ("template:NEO1_S1", "NEO1_S1", False, "SLLMWNYQC", "boltz2_md"),
    ):
        jid = f"cand_eng__{cond.replace(':', '_')}__{eng}"
        jdir = results_dir / eng / jid
        jdir.mkdir(parents=True)
        (jdir / f"{jid}_model_0.cif").write_text("MOB", encoding="utf-8")
        pair_val = {"target": 0.88, "wt": 0.65, "decoy:3REW": 0.60, "template:NEO1_S1": 0.84}[cond]
        iptm_val = {"target": 0.86, "wt": 0.70, "decoy:3REW": 0.91, "template:NEO1_S1": 0.83}[cond]
        (jdir / f"confidence_{jid}_model_0.json").write_text(
            json.dumps(
                {
                    "iptm": iptm_val,
                    "confidence_score": 0.9,
                    "pair_chains_iptm": {
                        "2": {"3": pair_val, "4": pair_val},
                        "3": {"2": pair_val},
                        "4": {"2": pair_val},
                    },
                }
            ),
            encoding="utf-8",
        )
        jobs.append(
            cofold_screen.CofoldJobSpec(
                job_id=jid,
                candidate_id=cand.candidate_id,
                target_id="NEO1",
                condition=cond,
                conformer_id=conf_id,
                is_wt=is_wt,
                peptide=pep,
                engine=eng,
                method="x-ray diffraction" if eng == "boltz2_xray" else "md",
                groove_only=False,
                include_b2m=True,
                template_cif_path=None,
                input_path=f"{jid}.yaml",
                cdr3_alpha_range=(0, 3),
                cdr3_beta_range=(0, 3),
                chain_lengths={"A": 275, "B": 99, "C": 9, "D": 110, "E": 110},
            )
        )

    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda data, dtype=float: list(data)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setattr(
        cofold_screen,
        "compute_cofold_geometry_and_contacts",
        lambda *a, **kw: cofold_screen.CofoldGeometryMetrics(
            crossing_angle_deg=55.0,
            incident_angle_deg=10.0,
            canonical_polarity=True,
            pep_contacts=100,
            mhc_contacts=200,
            total_contacts=300,
            pep_contact_fraction=0.3333,
        ),
    )
    monkeypatch.setattr(
        cofold_screen,
        "_read_gemmi_structure",
        lambda p: [
            {
                "A": Path(p).read_text(encoding="utf-8"),
                "C": Path(p).read_text(encoding="utf-8"),
            }
        ],
    )
    monkeypatch.setattr(
        cofold_screen,
        "_chain_ca_by_seqid",
        lambda tag: {i: (tag, float(i)) for i in range(1, 20)},
    )
    monkeypatch.setattr(
        cofold_screen,
        "_kabsch_rmsd_after_groove_fit",
        lambda mg, rg, mp, rp: 0.45,
    )

    evaluated, all_conf_rows = cofold_screen.score_completed_jobs(
        jobs, [cand], results_dir, manifest, targets_dir=targets_dir
    )
    assert len(evaluated) == 1
    ev = evaluated[0]
    assert ev.target_pep_tcr_iptm is not None and math.isclose(ev.target_pep_tcr_iptm, 0.88)
    assert ev.wt_pep_tcr_iptm is not None and math.isclose(ev.wt_pep_tcr_iptm, 0.65)
    assert ev.decoy_max_pep_tcr_iptm is not None and math.isclose(ev.decoy_max_pep_tcr_iptm, 0.60)
    assert ev.delta_decoy_pair_iptm is not None and math.isclose(ev.delta_decoy_pair_iptm, 0.28)
    assert ev.decoy_max_iptm is not None and math.isclose(ev.decoy_max_iptm, 0.91)

    induced_rows = [r for r in all_conf_rows if r.eval_stage == "cofold_induced_fit"]
    tmpl_rows = [r for r in all_conf_rows if r.eval_stage == "cofold_template"]
    assert len(induced_rows) == 7
    assert all(r.engine == "boltz2_xray" for r in induced_rows)
    assert len(tmpl_rows) == 1
    assert tmpl_rows[0].engine == "boltz2_md"


def test_extract_pep_tcr_pair_iptm_parity_with_stage3b_decoy_artifact() -> None:
    from tdesi.pipelines.cofold_screen import extract_pep_tcr_pair_iptm

    repo_root = Path(__file__).resolve().parents[1]
    metrics_path = (
        repo_root
        / "experiments/tcr_design/20261221-full-scale/analysis/stage3b_decoy_interface_metrics.json"
    )
    conf_path = (
        repo_root
        / "experiments/tcr_design/20261221-full-scale/cofold/stage3b_boltz/results/boltz2_xray"
        / "NEO2_AID_NEO2_M0_1BD2_0010__decoy_3REW__boltz2_xray"
        / "confidence_AID_AID_NEO2_M0_1BD2_0010__decoy_3REW__boltz2_xray_model_0.json"
    )
    if not (metrics_path.is_file() and conf_path.is_file()):
        pytest.skip("Stage 3B decoy parity artifacts not present locally")

    decoy_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected = decoy_metrics["NEO2_AID_NEO2_M0_1BD2_0010"]["decoy_3rew_pair_iptm"]
    conf_data = json.loads(conf_path.read_text(encoding="utf-8"))
    got = extract_pep_tcr_pair_iptm(conf_data, include_b2m=True)
    assert got == pytest.approx(expected, abs=1e-4)
    assert got == 0.9215


# ---------------------------------------------------------------------------
# Step 3: Protenix MSA fail-fast guard, -e 5, token_pair_pae, V-gene A3M cache
# ---------------------------------------------------------------------------


def test_build_protenix_cli_command_defaults_and_fail_fast() -> None:
    from tdesi.pipelines.cofold_screen import build_protenix_cli_command

    cmd_default = build_protenix_cli_command("in.json", "out")
    assert cmd_default[:2] == ["protenix", "pred"]
    assert cmd_default[cmd_default.index("-e") + 1] == "5"
    assert cmd_default[cmd_default.index("--need_atom_confidence") + 1] == "true"
    assert cmd_default[cmd_default.index("--use_msa") + 1] == "true"

    # Fail-fast on non-ESM checkpoint with use_msa=False
    with pytest.raises(ValueError, match="non-ESM Protenix checkpoint"):
        build_protenix_cli_command(
            "in.json", "out", model_name="protenix_base_default_v1.0.0", use_msa=False
        )

    # ESM checkpoint allowed with use_msa=False
    cmd_esm = build_protenix_cli_command(
        "in.json", "out", model_name="protenix_base_esm_v1.0.0", use_msa=False
    )
    assert cmd_esm[cmd_esm.index("--use_msa") + 1] == "false"

    # Explicit unsafe override allowed
    cmd_override = build_protenix_cli_command(
        "in.json",
        "out",
        model_name="protenix_base_default_v1.0.0",
        use_msa=False,
        allow_unsafe_single_seq=True,
    )
    assert cmd_override[cmd_override.index("--use_msa") + 1] == "false"

    # need_atom_confidence=False omits flag
    cmd_no_ac = build_protenix_cli_command("in.json", "out", need_atom_confidence=False)
    assert "--need_atom_confidence" not in cmd_no_ac


def test_msa_cache_parse_pad_and_build_local(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.msa_cache import (
        aligned_col_count,
        build_candidate_msa_cache,
        parse_a3m_text,
        safe_gene_name,
        write_padded_candidate_a3m,
    )

    assert safe_gene_name("TRAV14/DV4*01") == "TRAV14_DV4_01"

    raw_a3m = "#comment line\n\x00>query\nACDEf gH\n\n#another comment\n>hit1\nAC-E xG H\x00\n"
    recs = parse_a3m_text(raw_a3m)
    assert recs == [(">query", "ACDEfgH"), (">hit1", "AC-ExGH")]
    assert aligned_col_count(recs[0][1]) == 5
    assert aligned_col_count(recs[1][1]) == 6

    # Exact-length padding from V-gene hits
    v_seq = "MQRSP"
    hit1 = "MQRaSP"  # 5 aligned cols + 1 lowercase insertion
    hit2 = "MQ-SP"
    assembled = "MQRSPCDR3JEND"
    out_u = tmp_path / "cand_alpha_unpaired.a3m"
    out_p = tmp_path / "cand_alpha_paired.a3m"
    info = write_padded_candidate_a3m(
        [(">query", v_seq), (">hit1", hit1), (">hit2", hit2)],
        len(v_seq),
        assembled,
        out_u,
        out_p,
        max_hits=2,  # query + 1 hit
    )
    assert info == {
        "n_unpaired": 2,
        "n_paired": 1,
        "seq_len": len(assembled),
        "v_len": 5,
        "pad_len": len(assembled) - 5,
    }
    padded_recs = parse_a3m_text(out_u.read_text(encoding="utf-8"))
    assert len(padded_recs) == 2
    assert padded_recs[0][1] == assembled
    assert padded_recs[1][1] == hit1 + "-" * (len(assembled) - 5)
    assert all(aligned_col_count(s) == len(assembled) for _, s in padded_recs)
    assert out_p.read_text(encoding="utf-8") == f">query\n{assembled}\n"

    # Bad V-gene hit length rejected
    with pytest.raises(ValueError, match="column mismatch"):
        write_padded_candidate_a3m(
            [(">query", v_seq), (">bad", "MQR")],
            len(v_seq),
            assembled,
            tmp_path / "bad_u.a3m",
            tmp_path / "bad_p.a3m",
        )

    # Full local build_candidate_msa_cache without network
    ref = load_reference()
    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_msa_1",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV14/DV4",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    msa_dir = tmp_path / "msa_cache"
    v_dir = msa_dir / "v_genes"
    v_dir.mkdir(parents=True)
    (msa_dir / "heavy_unpaired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "heavy_paired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_unpaired.a3m").write_text(
        f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_paired.a3m").write_text(f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8")
    va_seq = ref.trav[cand.V_alpha]
    vb_seq = ref.trbv[cand.V_beta]
    (v_dir / f"{safe_gene_name(cand.V_alpha)}_unpaired.a3m").write_text(
        f">query\n{va_seq}\n>h1\n{va_seq}\n", encoding="utf-8"
    )
    (v_dir / f"{safe_gene_name(cand.V_beta)}_unpaired.a3m").write_text(
        f">query\n{vb_seq}\n>h1\n{vb_seq}\n", encoding="utf-8"
    )
    summary = build_candidate_msa_cache([cand], manifest, msa_dir, ref=ref, fetch_missing=False)
    assert summary["n_candidates"] == 1
    assert summary["n_trav_genes"] == 1
    assert summary["n_trbv_genes"] == 1
    assert (msa_dir / "msa_depth_summary.json").is_file()
    assert (msa_dir / "peptides" / "SLLMWNYQC.a3m").is_file()
    assert (msa_dir / "peptides" / "SLLMWNNQC.a3m").is_file()
    alpha_var = assemble_alpha(
        cand.V_alpha, cand.CDR3_alpha, cand.J_alpha, ref, include_constant=False
    )
    beta_var = assemble_beta(cand.V_beta, cand.CDR3_beta, cand.J_beta, ref, include_constant=False)
    a_recs = parse_a3m_text(
        (msa_dir / "chains" / f"{cand.candidate_id}_alpha_unpaired.a3m").read_text(encoding="utf-8")
    )
    b_recs = parse_a3m_text(
        (msa_dir / "chains" / f"{cand.candidate_id}_beta_unpaired.a3m").read_text(encoding="utf-8")
    )
    assert len(a_recs) == 2 and all(aligned_col_count(s) == len(alpha_var) for _, s in a_recs)
    assert len(b_recs) == 2 and all(aligned_col_count(s) == len(beta_var) for _, s in b_recs)


def test_prepare_cofold_jobs_protenix_msa_guard_and_auto_padding(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.cofold_screen import prepare_cofold_jobs
    from tdesi.pipelines.msa_cache import (
        aligned_col_count,
        parse_a3m_text,
        safe_gene_name,
    )

    ref = load_reference()
    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_px_guard",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )

    # 1. Fail-fast when msa_dir is omitted for non-ESM Protenix
    with pytest.raises(ValueError, match="Missing required Protenix unpaired A3M"):
        prepare_cofold_jobs(
            [cand],
            manifest,
            tmp_path / "fail_no_msa",
            ref=ref,
            engines=("protenix",),
            include_decoys=False,
        )

    # 2. Explicit unsafe override or ESM checkpoint bypasses guard
    jobs_override = prepare_cofold_jobs(
        [cand],
        manifest,
        tmp_path / "override_ok",
        ref=ref,
        engines=("protenix",),
        include_decoys=False,
        allow_unsafe_protenix_single_seq=True,
    )
    assert len(jobs_override) == 2

    jobs_esm = prepare_cofold_jobs(
        [cand],
        manifest,
        tmp_path / "esm_ok",
        ref=ref,
        engines=("protenix",),
        include_decoys=False,
        protenix_model="protenix_base_esm_v1.0.0",
    )
    assert len(jobs_esm) == 2

    # 3. Core MSAs + v_genes/ auto-pads exact candidate-length A3Ms under chains/
    msa_dir = tmp_path / "msa"
    v_dir = msa_dir / "v_genes"
    v_dir.mkdir(parents=True)
    (msa_dir / "heavy_unpaired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "heavy_paired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_unpaired.a3m").write_text(
        f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_paired.a3m").write_text(f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8")

    # Missing v_genes fails fast
    with pytest.raises(ValueError, match="c_px_guard alpha"):
        prepare_cofold_jobs(
            [cand],
            manifest,
            tmp_path / "fail_no_vgene",
            ref=ref,
            engines=("protenix",),
            include_decoys=False,
            msa_dir=msa_dir,
        )

    va_seq = ref.trav[cand.V_alpha]
    vb_seq = ref.trbv[cand.V_beta]
    (v_dir / f"{safe_gene_name(cand.V_alpha)}_unpaired.a3m").write_text(
        f">query\n{va_seq}\n>hit_a\n{va_seq}\n", encoding="utf-8"
    )
    (v_dir / f"{safe_gene_name(cand.V_beta)}_unpaired.a3m").write_text(
        f">query\n{vb_seq}\n>hit_b\n{vb_seq}\n", encoding="utf-8"
    )

    jobs_padded = prepare_cofold_jobs(
        [cand],
        manifest,
        tmp_path / "padded_ok",
        ref=ref,
        engines=("protenix",),
        include_decoys=False,
        msa_dir=msa_dir,
    )
    assert len(jobs_padded) == 2
    au_path = msa_dir / "chains" / f"{cand.candidate_id}_alpha_unpaired.a3m"
    bu_path = msa_dir / "chains" / f"{cand.candidate_id}_beta_unpaired.a3m"
    assert au_path.is_file() and bu_path.is_file()

    alpha_var = assemble_alpha(
        cand.V_alpha, cand.CDR3_alpha, cand.J_alpha, ref, include_constant=False
    )
    beta_var = assemble_beta(cand.V_beta, cand.CDR3_beta, cand.J_beta, ref, include_constant=False)
    a_recs = parse_a3m_text(au_path.read_text(encoding="utf-8"))
    b_recs = parse_a3m_text(bu_path.read_text(encoding="utf-8"))
    assert len(a_recs) == 2 and all(aligned_col_count(s) == len(alpha_var) for _, s in a_recs)
    assert len(b_recs) == 2 and all(aligned_col_count(s) == len(beta_var) for _, s in b_recs)

    job_payload = json.loads(Path(jobs_padded[0].input_path).read_text(encoding="utf-8"))[0]
    chains_by_id = {c["proteinChain"]["id"][0]: c["proteinChain"] for c in job_payload["sequences"]}
    assert chains_by_id["D"]["unpairedMsaPath"] == str(au_path)
    assert chains_by_id["E"]["unpairedMsaPath"] == str(bu_path)


def test_protenix_token_pair_pae_and_evaluate_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from tdesi.pipelines.cofold_screen import (
        _load_pae_matrix,
        evaluate_cofold_pair,
        extract_cdr3_pep_ipae,
        extract_protenix_pae_to_npz,
    )

    n = 19
    mat = [[12.0 for _ in range(n)] for _ in range(n)]
    for p in (6, 7, 8):
        for a in (10, 11):
            mat[p][a] = 2.0
            mat[a][p] = 4.0
        for b in (16, 17):
            mat[p][b] = 5.0
            mat[b][p] = 7.0
    fd_json = tmp_path / "cand_full_data_sample_0.json"
    fd_json.write_text(json.dumps({"token_pair_pae": mat}), encoding="utf-8")

    # Pure-Python _load_pae_matrix + extract_cdr3_pep_ipae
    assert _load_pae_matrix(fd_json) == mat
    ipae = extract_cdr3_pep_ipae(
        fd_json,
        {"A": 4, "B": 2, "C": 3, "D": 5, "E": 5},
        (1, 3),
        (2, 4),
    )
    assert ipae["cdr3a_pep_ipae"] == pytest.approx(3.0)
    assert ipae["cdr3b_pep_ipae"] == pytest.approx(6.0)
    assert ipae["cdr3_pep_ipae"] == pytest.approx(4.5)

    # extract_protenix_pae_to_npz with lightweight numpy stub (no numpy installed in local VM)
    saved: dict[str, Any] = {}
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"  # type: ignore[attr-defined]
    fake_np.asarray = lambda data, dtype=None: {"data": data, "dtype": dtype}  # type: ignore[attr-defined]

    def _fake_savez(dest: Path, **kwargs: Any) -> None:
        saved["dest"] = Path(dest)
        saved["kwargs"] = kwargs
        Path(dest).write_bytes(b"NPZ")

    fake_np.savez_compressed = _fake_savez  # type: ignore[attr-defined]
    dest_npz = tmp_path / "out" / "pae_cand.npz"
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", fake_np)
        out = extract_protenix_pae_to_npz(fd_json, dest_npz)
    assert out == dest_npz
    assert dest_npz.is_file()
    assert saved["kwargs"]["pae"] == {"data": mat, "dtype": "float32"}

    # Missing key returns None
    bad_json = tmp_path / "bad_full_data.json"
    bad_json.write_text(json.dumps({"other": 1}), encoding="utf-8")
    assert extract_protenix_pae_to_npz(bad_json, tmp_path / "none.npz") is None

    # evaluate_cofold_pair populates protenix_wt_iptm, protenix_delta_iptm, geom_pass, tier0
    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_ptx_eval",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    ev_t0 = evaluate_cofold_pair(
        cand,
        {"iptm": 0.85, "cdr3_pep_ipae": 3.0},
        protenix_target_metrics={
            "iptm": 0.84,
            "cdr3_pep_ipae": 3.2,
            "crossing_angle_deg": 60.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.35,
            "tcr_com_x_A": 5.0,
            "tcr_com_z_A": 22.0,
        },
        protenix_wt_metrics={"iptm": 0.54, "cdr3_pep_ipae": 7.2},
        gates=manifest.geometry_gates,
    )
    assert ev_t0.protenix_wt_iptm == pytest.approx(0.54)
    assert ev_t0.protenix_delta_iptm == pytest.approx(0.30)
    assert ev_t0.protenix_delta_ipae == pytest.approx(4.0)
    assert ev_t0.protenix_geom_pass is True
    assert ev_t0.protenix_tier0 is True

    ev_fail_geom = evaluate_cofold_pair(
        cand,
        {"iptm": 0.85, "cdr3_pep_ipae": 3.0},
        protenix_target_metrics={
            "iptm": 0.84,
            "cdr3_pep_ipae": 3.2,
            "canonical_polarity": False,
        },
        protenix_wt_metrics={"iptm": 0.54, "cdr3_pep_ipae": 7.2},
        gates=manifest.geometry_gates,
    )
    assert ev_fail_geom.protenix_geom_pass is False
    assert ev_fail_geom.protenix_tier0 is False

    ev_no_geom = evaluate_cofold_pair(
        cand,
        {"iptm": 0.85, "cdr3_pep_ipae": 3.0},
        protenix_target_metrics={"iptm": 0.84, "cdr3_pep_ipae": 3.2},
        protenix_wt_metrics={"iptm": 0.54, "cdr3_pep_ipae": 7.2},
        gates=manifest.geometry_gates,
    )
    assert ev_no_geom.protenix_geom_pass is None
    assert ev_no_geom.protenix_tier0 is None


def test_run_cofold_screen_protenix_chunked_dry_run_and_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess
    import types

    mod = _load_script_module(
        "src/tdesi/commands/cofold_screen.py", "run_cofold_screen_protenix_mod"
    )
    out_dir = tmp_path / "run_px"
    inputs_dir = out_dir / "inputs" / "protenix"
    inputs_dir.mkdir(parents=True)

    jobs_payload = []
    for i in range(3):
        jid = f"px_{i:02d}__target__protenix"
        inp = inputs_dir / f"{jid}.json"
        inp.write_text(json.dumps([{"name": jid, "sequences": []}]), encoding="utf-8")
        jobs_payload.append(
            {
                "job_id": jid,
                "candidate_id": f"px_{i:02d}",
                "target_id": "NEO1",
                "condition": "target",
                "conformer_id": "NEO1_MD0",
                "is_wt": False,
                "peptide": "SLLMWNYQC",
                "engine": "protenix",
                "method": None,
                "groove_only": False,
                "include_b2m": True,
                "template_cif_path": None,
                "input_path": str(inp),
                "cdr3_alpha_range": [90, 102],
                "cdr3_beta_range": [92, 105],
                "chain_lengths": {"A": 275, "B": 99, "C": 9, "D": 115, "E": 116},
            }
        )
    (out_dir / "cofold_jobs.json").write_text(json.dumps(jobs_payload), encoding="utf-8")

    # 1. Dry-run CLI returns planned_protenix_chunks with -e 5 and --need_atom_confidence true
    rc = mod.main(
        [
            "--mode",
            "run-local",
            "--out-dir",
            str(out_dir),
            "--engines",
            "protenix",
            "--protenix-chunk-size",
            "2",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_protenix_chunks"] == 2
    assert payload["protenix_n_samples"] == 5
    planned = payload["planned_protenix_chunks"]
    assert len(planned) == 2
    assert planned[0]["n_jobs"] == 2
    assert planned[1]["n_jobs"] == 1
    cmd0 = planned[0]["cmd"]
    assert cmd0[cmd0.index("-e") + 1] == "5"
    assert cmd0[cmd0.index("--need_atom_confidence") + 1] == "true"

    # 2. Execution copies sample_0 CIF + summary JSON, extracts PAE .npz, writes checkpoints
    extracted_calls: list[tuple[Path, Path]] = []

    def _fake_extract(src: Path, dst: Path) -> Path:
        extracted_calls.append((Path(src), Path(dst)))
        Path(dst).write_bytes(b"NPZ")
        return Path(dst)

    def _fake_subproc_run(cmd: list[str], **kwargs: Any) -> Any:
        in_json = Path(cmd[cmd.index("-i") + 1])
        chunk_out = Path(cmd[cmd.index("-o") + 1])
        seed = cmd[cmd.index("-s") + 1]
        batch = json.loads(in_json.read_text(encoding="utf-8"))
        for obj in batch:
            jid = obj["name"]
            pdir = chunk_out / jid / f"seed_{seed}" / "predictions"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{jid}_sample_0.cif").write_text("data_px\n", encoding="utf-8")
            (pdir / f"{jid}_summary_confidence_sample_0.json").write_text(
                '{"iptm": 0.85}', encoding="utf-8"
            )
            (pdir / f"{jid}_full_data_sample_0.json").write_text(
                '{"token_pair_pae": [[1.0]]}', encoding="utf-8"
            )
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod, "extract_protenix_pae_to_npz", _fake_extract)
    monkeypatch.setattr(subprocess, "run", _fake_subproc_run)

    rc_exec = mod.main(
        [
            "--mode",
            "run-local",
            "--out-dir",
            str(out_dir),
            "--engines",
            "protenix",
            "--protenix-chunk-size",
            "2",
        ]
    )
    assert rc_exec == 0
    exec_out = json.loads(capsys.readouterr().out)
    assert exec_out["completed"] == 3
    assert len(extracted_calls) == 3
    for i in range(3):
        jid = f"px_{i:02d}__target__protenix"
        res_dir = out_dir / "results" / "protenix" / jid
        assert (res_dir / f"{jid}_sample_0.cif").is_file()
        assert (res_dir / f"{jid}_summary_confidence_sample_0.json").is_file()
        assert (res_dir / f"pae_{jid}.npz").is_file()
        assert (out_dir / "checkpoints" / "protenix" / f"{jid}.done.json").is_file()


def _make_step4_eval_record(
    candidate_id: str,
    target_id: str,
    basin: str,
    scaffold_id: str,
    *,
    v_alpha: str = "TRAV1-2",
    v_beta: str = "TRBV6-5",
    j_alpha: str = "TRAJ20",
    j_beta: str = "TRBJ2-7",
    cdr3_alpha: str = "CAVRDGQLTF",
    cdr3_beta: str = "CASSRGQLTF",
    target_iptm: float = 0.94,
    target_ipae: float = 2.2,
    wt_iptm: float = 0.85,
    wt_ipae: float = 3.5,
    crossing_angle_deg: float = 60.0,
    incident_angle_deg: float = 14.0,
    canonical_polarity: bool = True,
    pep_contact_fraction: float = 0.38,
    tcr_com_x_A: float = 4.0,
    tcr_com_z_A: float = 32.0,
    pep_contacts: int = 110,
    pep_contacts_p4_p8: int = 85,
    pep_hbonds: int = 5,
    hydrophobic_mhc: int = 8,
    contacts_hla_r65: int = 12,
    mhc_alpha1_fraction: float = 0.50,
    cdr3b_hydrophobic_frac: float = 0.22,
    protenix_iptm: float | None = None,
    protenix_delta_ipae: float | None = None,
) -> EvaluatedCandidateRecord:
    epitope = "SLLMWNYQC" if target_id == "NEO1" else "GILGFVFFL"
    return EvaluatedCandidateRecord(
        candidate_id=candidate_id,
        target_id=target_id,
        Epitope=epitope,
        V_alpha=v_alpha,
        V_beta=v_beta,
        CDR3_alpha=cdr3_alpha,
        CDR3_beta=cdr3_beta,
        J_alpha=j_alpha,
        J_beta=j_beta,
        design_conformer_id=basin,
        scaffold_id=scaffold_id,
        target_iptm=target_iptm,
        target_cdr3_pep_ipae=target_ipae,
        wt_iptm=wt_iptm,
        wt_cdr3_pep_ipae=wt_ipae,
        delta_ipae_wt_minus_target=round(wt_ipae - target_ipae, 4),
        delta_iptm_target_minus_wt=round(target_iptm - wt_iptm, 4),
        crossing_angle_deg=crossing_angle_deg,
        incident_angle_deg=incident_angle_deg,
        canonical_polarity=canonical_polarity,
        pep_contact_fraction=pep_contact_fraction,
        pep_contacts=pep_contacts,
        pep_contacts_p4_p8=pep_contacts_p4_p8,
        hydrophobic_mhc=hydrophobic_mhc,
        contacts_hla_r65=contacts_hla_r65,
        mhc_alpha1_fraction=mhc_alpha1_fraction,
        tcr_com_x_A=tcr_com_x_A,
        tcr_com_z_A=tcr_com_z_A,
        pep_hbonds=pep_hbonds,
        cdr3b_hydrophobic_frac=cdr3b_hydrophobic_frac,
        protenix_iptm=protenix_iptm,
        protenix_delta_ipae=protenix_delta_ipae,
    )


def test_summarize_template_matrix_and_multi_engine_tier_ordering() -> None:
    from tdesi.pipelines.cofold_screen import (
        MultiEngineScoringConfig,
        merge_multi_engine_records,
        select_multi_engine_portfolio,
        summarize_template_matrix,
    )

    manifest = load_design_manifest()
    tmpl_rows = [
        # Non-template row must be ignored.
        AllConformerScoreRecord(
            candidate_id="c_dual",
            target_id="NEO1",
            eval_conformer_id="NEO1_MD0",
            is_wt=False,
            eval_stage="cofold_induced_fit",
            cofold_iptm=0.99,
            cofold_cdr3_pep_ipae=0.5,
        ),
        AllConformerScoreRecord(
            candidate_id="c_dual",
            target_id="NEO1",
            eval_conformer_id="NEO1_S0",
            is_wt=False,
            eval_stage="cofold_template",
            cofold_iptm=0.955,
            cofold_cdr3_pep_ipae=1.9,
        ),
        AllConformerScoreRecord(
            candidate_id="c_dual",
            target_id="NEO1",
            eval_conformer_id="NEO1_MD0",
            is_wt=False,
            eval_stage="cofold_template",
            cofold_iptm=0.94,
            cofold_cdr3_pep_ipae=2.4,
        ),
        AllConformerScoreRecord(
            candidate_id="c_dual",
            target_id="NEO1",
            eval_conformer_id="NEO1_WT_S0",
            is_wt=True,
            eval_stage="cofold_template",
            cofold_iptm=0.92,
            cofold_cdr3_pep_ipae=3.1,
        ),
        AllConformerScoreRecord(
            candidate_id="c_dual",
            target_id="NEO1",
            eval_conformer_id="NEO1_WT_MD1",
            is_wt=True,
            eval_stage="cofold_template",
            cofold_iptm=0.935,
            cofold_cdr3_pep_ipae=2.8,
        ),
    ]
    tmpl_summary = summarize_template_matrix(tmpl_rows)
    assert list(tmpl_summary) == ["c_dual"]
    assert tmpl_summary["c_dual"]["tmpl_min_mut_ipae"] == pytest.approx(1.9)
    assert tmpl_summary["c_dual"]["tmpl_min_wt_ipae"] == pytest.approx(2.8)
    assert tmpl_summary["c_dual"]["template_delta_ipae"] == pytest.approx(0.9)
    assert tmpl_summary["c_dual"]["template_delta_iptm"] == pytest.approx(0.02)

    # Create one candidate in each portfolio tier (0..4) with distinct CDR3s.
    xray = [
        _make_step4_eval_record("c_dual", "NEO1", "NEO1_MD0", "S0", cdr3_alpha="CAVRAGQLTF"),
        _make_step4_eval_record("c_t1_dec", "NEO1", "NEO1_MD0", "S1", cdr3_alpha="CAVRBGQLTF"),
        _make_step4_eval_record("c_t1_nodec", "NEO1", "NEO1_MD0", "S2", cdr3_alpha="CAVRCGQLTF"),
        _make_step4_eval_record(
            "c_both_t1",
            "NEO1",
            "NEO1_MD0",
            "S3",
            cdr3_alpha="CAVRDGQLTF",
            wt_iptm=0.96,
            wt_ipae=1.8,
        ),
        _make_step4_eval_record(
            "c_geom_fail",
            "NEO1",
            "NEO1_MD0",
            "S4",
            cdr3_alpha="CAVREGQLTF",
            tcr_com_x_A=-4.5,
        ),
        _make_step4_eval_record("c_xray_only", "NEO1", "NEO1_MD0", "S5", cdr3_alpha="CAVRFGQLTF"),
    ]
    md = [
        _make_step4_eval_record("c_dual", "NEO1", "NEO1_MD0", "S0", cdr3_alpha="CAVRAGQLTF"),
        _make_step4_eval_record(
            "c_t1_dec",
            "NEO1",
            "NEO1_MD0",
            "S1",
            cdr3_alpha="CAVRBGQLTF",
            wt_iptm=0.95,
            wt_ipae=1.9,
        ),
        _make_step4_eval_record(
            "c_t1_nodec",
            "NEO1",
            "NEO1_MD0",
            "S2",
            cdr3_alpha="CAVRCGQLTF",
            wt_iptm=0.95,
            wt_ipae=1.9,
        ),
        _make_step4_eval_record(
            "c_both_t1",
            "NEO1",
            "NEO1_MD0",
            "S3",
            cdr3_alpha="CAVRDGQLTF",
            wt_iptm=0.96,
            wt_ipae=1.8,
        ),
        _make_step4_eval_record(
            "c_geom_fail",
            "NEO1",
            "NEO1_MD0",
            "S4",
            cdr3_alpha="CAVREGQLTF",
            wt_iptm=0.95,
            wt_ipae=1.9,
        ),
    ]
    decoy_metrics = {
        "c_t1_dec": {
            "decoy_min_ipae": 3.4,
            "delta_decoy_ipae": 1.2,
            "decoy_max_pair_iptm": 0.88,
            "delta_decoy_pair_iptm": 0.06,
            "decoy_3rew_iptm": 0.89,
            "decoy_7zuc_iptm": 0.91,
        }
    }
    merged, meta = merge_multi_engine_records(
        xray,
        md,
        decoy_metrics_by_id=decoy_metrics,
        template_rows=tmpl_rows,
        gates=manifest.geometry_gates,
        config=MultiEngineScoringConfig(protenix_rerank_scope="none"),
    )
    assert meta["c_dual"]["portfolio_tier"] == 0
    assert meta["c_t1_dec"]["portfolio_tier"] == 1
    assert meta["c_t1_nodec"]["portfolio_tier"] == 2
    assert meta["c_both_t1"]["portfolio_tier"] == 3
    assert meta["c_geom_fail"]["portfolio_tier"] == 4
    assert meta["c_xray_only"]["portfolio_tier"] == 4

    by_id = {r.candidate_id: r for r in merged}
    assert by_id["c_dual"].template_delta_ipae == pytest.approx(0.9)
    assert by_id["c_t1_dec"].decoy_min_cdr3_pep_ipae == pytest.approx(3.4)
    assert by_id["c_t1_dec"].delta_decoy_ipae == pytest.approx(1.2)
    assert by_id["c_t1_dec"].decoy_max_pep_tcr_iptm == pytest.approx(0.88)
    assert by_id["c_t1_dec"].delta_decoy_pair_iptm == pytest.approx(0.06)
    assert by_id["c_t1_dec"].decoy_max_iptm == pytest.approx(0.91)

    ranked = select_multi_engine_portfolio(
        merged,
        manifest,
        meta_by_id=meta,
        config=MultiEngineScoringConfig(protenix_rerank_scope="none"),
        max_per_target=6,
        guaranteed_per_target=6,
    )
    order = [r.candidate_id for r in ranked]
    assert order[:4] == ["c_dual", "c_t1_dec", "c_t1_nodec", "c_both_t1"]
    assert set(order[4:]) == {"c_geom_fail", "c_xray_only"}

    # Single-engine (md_records empty) normalizes cleanly and promotes X-ray Tier-0 to Tier 0.
    single_merged, single_meta = merge_multi_engine_records(
        [xray[0]], (), gates=manifest.geometry_gates
    )
    assert single_meta["c_dual"]["portfolio_tier"] == 0
    assert single_merged[0].final_score > 0.0


def test_cross_engine_geom_fail_demotion_and_within_scope_protenix_rerank() -> None:
    from tdesi.pipelines.cofold_screen import (
        MultiEngineScoringConfig,
        merge_multi_engine_records,
        select_multi_engine_portfolio,
    )

    manifest = load_design_manifest()
    ref = load_reference()
    alpha_aas = "ADEFGHKLMPQRTVWY"
    trav_pool = sorted(ref.trav)[:15]
    trbv_pool = sorted(ref.trbv)[:15]
    v_pairs = [(trav_pool[i], trbv_pool[i]) for i in range(15)] + [
        (trav_pool[i], trbv_pool[(i + 1) % 15]) for i in range(15)
    ]

    def _cdr3(idx: int, prefix: str) -> str:
        c1 = alpha_aas[idx % len(alpha_aas)]
        c2 = alpha_aas[(idx // len(alpha_aas)) % len(alpha_aas)]
        c3 = alpha_aas[(idx // (len(alpha_aas) ** 2)) % len(alpha_aas)]
        return f"C{prefix}{c1}{c2}{c3}GQLF"

    # Build 220 YLS (140 MD0, 80 S1) and 220 AID (120 M0, 100 M4) Dual-T0 records.
    xray: list[EvaluatedCandidateRecord] = []
    md: list[EvaluatedCandidateRecord] = []
    px: list[EvaluatedCandidateRecord] = []

    for i in range(220):
        basin = "NEO1_MD0" if i < 140 else "NEO1_S1"
        va, vb = v_pairs[i % len(v_pairs)]
        cid = f"yls_s4_{i:03d}"
        # Make index 0 a 6Q3S_0038-style monster Boltz-2 outlier that fails Protenix CoM_X.
        d_ipae = 7.5 if i == 0 else max(0.2, 2.0 - 0.005 * i)
        xr = _make_step4_eval_record(
            cid,
            "NEO1",
            basin,
            f"{basin}_S{i % 30:02d}",
            v_alpha=va,
            v_beta=vb,
            cdr3_alpha=_cdr3(i, "AVR"),
            cdr3_beta=_cdr3(i + 1, "ASS"),
            target_ipae=2.0,
            wt_ipae=2.0 + d_ipae,
            target_iptm=0.95 - 0.0001 * i,
            wt_iptm=0.80,
        )
        mr = _make_step4_eval_record(
            cid,
            "NEO1",
            basin,
            f"{basin}_S{i % 30:02d}",
            v_alpha=va,
            v_beta=vb,
            cdr3_alpha=_cdr3(i, "AVR"),
            cdr3_beta=_cdr3(i + 1, "ASS"),
            target_ipae=3.0,
            wt_ipae=3.5,
            target_iptm=0.86 - 0.0001 * i,
            wt_iptm=0.80,
        )
        xray.append(xr)
        md.append(mr)
        if i == 0:
            px.append(
                _make_step4_eval_record(
                    cid,
                    "NEO1",
                    basin,
                    f"{basin}_S{i % 30:02d}",
                    v_alpha=va,
                    v_beta=vb,
                    cdr3_alpha=_cdr3(i, "AVR"),
                    cdr3_beta=_cdr3(i + 1, "ASS"),
                    target_iptm=0.73,
                    wt_iptm=0.78,
                    target_ipae=12.9,
                    wt_ipae=9.0,
                    tcr_com_x_A=-3.19,
                    protenix_iptm=0.73,
                    protenix_delta_ipae=-3.9,
                )
            )
        elif i < 50:
            px.append(
                _make_step4_eval_record(
                    cid,
                    "NEO1",
                    basin,
                    f"{basin}_S{i % 30:02d}",
                    v_alpha=va,
                    v_beta=vb,
                    cdr3_alpha=_cdr3(i, "AVR"),
                    cdr3_beta=_cdr3(i + 1, "ASS"),
                    target_iptm=0.80,
                    wt_iptm=0.82,
                    target_ipae=6.5,
                    wt_ipae=6.0,
                    tcr_com_x_A=3.0,
                    protenix_iptm=0.80,
                    protenix_delta_ipae=-0.5,
                )
            )

    for i in range(220):
        basin = "NEO2_M0" if i < 120 else "NEO2_M4"
        va, vb = v_pairs[i % len(v_pairs)]
        cid = f"aid_s4_{i:03d}"
        xr = _make_step4_eval_record(
            cid,
            "NEO2",
            basin,
            f"{basin}_S{i % 30:02d}",
            v_alpha=va,
            v_beta=vb,
            cdr3_alpha=_cdr3(i, "AVS"),
            cdr3_beta=_cdr3(i + 2, "ASR"),
            target_iptm=0.95 - 0.0001 * i,
            wt_iptm=0.80,
        )
        mr = _make_step4_eval_record(
            cid,
            "NEO2",
            basin,
            f"{basin}_S{i % 30:02d}",
            v_alpha=va,
            v_beta=vb,
            cdr3_alpha=_cdr3(i, "AVS"),
            cdr3_beta=_cdr3(i + 2, "ASR"),
            target_iptm=0.86 - 0.0001 * i,
            wt_iptm=0.80,
        )
        xray.append(xr)
        md.append(mr)

    # 1. With demote_cross_engine_geom_fail=True and scope="top50":
    cfg_demote = MultiEngineScoringConfig(
        demote_cross_engine_geom_fail=True, protenix_rerank_scope="top50"
    )
    m_demote, meta_demote = merge_multi_engine_records(
        xray, md, protenix_records=px, gates=manifest.geometry_gates, config=cfg_demote
    )
    assert meta_demote["yls_s4_000"]["protenix_geom_pass"] is False
    ranked_demote = select_multi_engine_portfolio(
        m_demote, manifest, meta_by_id=meta_demote, config=cfg_demote
    )
    yls_d = [r for r in ranked_demote if r.target_id == "NEO1"]
    aid_d = [r for r in ranked_demote if r.target_id == "NEO2"]

    # Exact basin splits in BOTH R1-100 and R1-200.
    assert sum(1 for r in yls_d[:100] if r.design_conformer_id == "NEO1_MD0") == 65
    assert sum(1 for r in yls_d[:100] if r.design_conformer_id == "NEO1_S1") == 35
    assert sum(1 for r in yls_d[:200] if r.design_conformer_id == "NEO1_MD0") == 130
    assert sum(1 for r in yls_d[:200] if r.design_conformer_id == "NEO1_S1") == 70
    assert sum(1 for r in aid_d[:100] if r.design_conformer_id == "NEO2_M0") == 55
    assert sum(1 for r in aid_d[:100] if r.design_conformer_id == "NEO2_M4") == 45
    assert sum(1 for r in aid_d[:200] if r.design_conformer_id == "NEO2_M0") == 110
    assert sum(1 for r in aid_d[:200] if r.design_conformer_id == "NEO2_M4") == 90

    # Cross-engine failure is strictly behind ALL geometry-passing peers in Top-50.
    fail_rank = next(r.Rank for r in yls_d if r.candidate_id == "yls_s4_000")
    assert fail_rank == 50

    # 2. Ranks beyond scope (51..200) are bit-for-bit identical to scope="none" (zero bias!).
    cfg_none = MultiEngineScoringConfig(
        demote_cross_engine_geom_fail=True, protenix_rerank_scope="none"
    )
    ranked_none = select_multi_engine_portfolio(
        m_demote, manifest, meta_by_id=meta_demote, config=cfg_none
    )
    yls_none = [r for r in ranked_none if r.target_id == "NEO1"]
    assert [r.candidate_id for r in yls_d[50:]] == [r.candidate_id for r in yls_none[50:]]
    assert [r.final_score for r in yls_d[50:]] == [r.final_score for r in yls_none[50:]]

    # 3. With demote_cross_engine_geom_fail=False, failure is NOT hard-demoted behind all
    #    passing peers: under pure raw score (zeroed Protenix bonus) it remains Rank #1,
    #    and with default continuous Protenix weights + penalty=0 it stays ahead of Rank 50.
    assert yls_none[0].candidate_id == "yls_s4_000"
    cfg_nodemote = MultiEngineScoringConfig(
        demote_cross_engine_geom_fail=False,
        protenix_geom_fail_penalty=0.0,
        protenix_rerank_scope="top50",
    )
    m_raw, meta_raw = merge_multi_engine_records(
        xray, md, protenix_records=px, gates=manifest.geometry_gates, config=cfg_nodemote
    )
    ranked_raw = select_multi_engine_portfolio(
        m_raw, manifest, meta_by_id=meta_raw, config=cfg_nodemote
    )
    yls_raw = [r for r in ranked_raw if r.target_id == "NEO1"]
    raw_fail_rank = next(r.Rank for r in yls_raw if r.candidate_id == "yls_s4_000")
    assert raw_fail_rank is not None and raw_fail_rank < 50

    cfg_raw_only = MultiEngineScoringConfig(
        demote_cross_engine_geom_fail=False,
        protenix_geom_fail_penalty=0.0,
        protenix_iptm_weight=0.0,
        protenix_delta_ipae_weight=0.0,
        protenix_delta_iptm_weight=0.0,
        triple_t0_bonus=0.0,
        protenix_t0_bonus=0.0,
        protenix_rerank_scope="top50",
    )
    m_raw_only, meta_raw_only = merge_multi_engine_records(
        xray, md, protenix_records=px, gates=manifest.geometry_gates, config=cfg_raw_only
    )
    ranked_raw_only = select_multi_engine_portfolio(
        m_raw_only, manifest, meta_by_id=meta_raw_only, config=cfg_raw_only
    )
    assert [r for r in ranked_raw_only if r.target_id == "NEO1"][0].candidate_id == "yls_s4_000"


def test_adaptive_generation_multiplier_in_design_and_cofold_prepare(tmp_path: Path) -> None:
    from tdesi.pipelines.cofold_screen import prepare_cofold_jobs
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        HermesBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )

    manifest = load_design_manifest()
    assert manifest.targets["NEO1"].generation_multiplier == 2.0
    assert manifest.targets["NEO2"].generation_multiplier == 1.0

    scaffolds = [
        ScaffoldRecord(
            scaffold_id="NEO1_MD0_M",
            target_id="NEO1",
            positive_conformer_id="NEO1_MD0",
            pdb_id="1AO7",
            v_alpha="TRAV1-2",
            j_alpha="TRAJ33",
            v_beta="TRBV6-5",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRDSNYQLIW",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=12,
            cdr3b_len=13,
            crossing_angle_deg=66.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=10,
            germline_score=3.0,
            docked_target_cif="nonexistent_yls.cif",
            docked_wt_cifs_json="{}",
            docked_mhc_only_cif="nonexistent_yls_mhc.cif",
        ),
        ScaffoldRecord(
            scaffold_id="NEO2_M0_M",
            target_id="NEO2",
            positive_conformer_id="NEO2_M0",
            pdb_id="3QEQ",
            v_alpha="TRAV21",
            j_alpha="TRAJ20",
            v_beta="TRBV12-3",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRSSNDYKLSF",
            template_cdr3_beta="CASSPSGWEQYF",
            cdr3a_len=13,
            cdr3b_len=12,
            crossing_angle_deg=64.0,
            incident_angle_deg=14.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=9,
            germline_score=2.8,
            docked_target_cif="nonexistent_aid.cif",
            docked_wt_cifs_json="{}",
            docked_mhc_only_cif="nonexistent_aid_mhc.cif",
        ),
    ]

    # 1. Manifest generation_multiplier scales YLS 2x vs AID 1x in contrastive design.
    res = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "design_mult",
        config=ContrastiveDesignConfig(
            n_samples_per_scaffold=6,
            temperature=0.6,
            seed=7,
            max_candidates_per_target=2,
            use_target_pool_multipliers=True,
        ),
        if_scorer=MockInverseFoldingBackend(seed=7),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    yls_cands = [c for c in res.candidates if c.target_id == "NEO1"]
    aid_cands = [c for c in res.candidates if c.target_id == "NEO2"]
    assert len(yls_cands) == 4
    assert len(aid_cands) == 2

    # 2. Explicit target_pool_multipliers overrides manifest values.
    res_override = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "design_override",
        config=ContrastiveDesignConfig(
            n_samples_per_scaffold=6,
            temperature=0.6,
            seed=7,
            max_candidates_per_target=2,
            target_pool_multipliers={"NEO1": 1.5, "NEO2": 1.0},
        ),
        if_scorer=MockInverseFoldingBackend(seed=7),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    assert sum(1 for c in res_override.candidates if c.target_id == "NEO1") == 3
    assert sum(1 for c in res_override.candidates if c.target_id == "NEO2") == 2

    # 3. prepare_cofold_jobs honors both use_target_pool_multipliers & max_candidates_by_target.
    jobs_mult = prepare_cofold_jobs(
        res.candidates,
        manifest,
        tmp_path / "cofold_mult",
        engines=("boltz2_xray",),
        include_decoys=False,
        max_candidates_per_target=1,
        use_target_pool_multipliers=True,
    )
    assert len({j.candidate_id for j in jobs_mult if j.target_id == "NEO1"}) == 2
    assert len({j.candidate_id for j in jobs_mult if j.target_id == "NEO2"}) == 1

    jobs_by_t = prepare_cofold_jobs(
        res.candidates,
        manifest,
        tmp_path / "cofold_by_t",
        engines=("boltz2_xray",),
        include_decoys=False,
        max_candidates_by_target={"NEO1": 3, "NEO2": 1},
    )
    assert len({j.candidate_id for j in jobs_by_t if j.target_id == "NEO1"}) == 3
    assert len({j.candidate_id for j in jobs_by_t if j.target_id == "NEO2"}) == 1


def test_a3m_records_to_boltz_csv_and_cache_emission(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.msa_cache import (
        a3m_records_to_boltz_csv,
        build_candidate_msa_cache,
        safe_gene_name,
    )

    ref = load_reference()
    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_csv_1",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV14/DV4",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    alpha_var = assemble_alpha(
        cand.V_alpha, cand.CDR3_alpha, cand.J_alpha, ref, include_constant=False
    )
    beta_var = assemble_beta(cand.V_beta, cand.CDR3_beta, cand.J_beta, ref, include_constant=False)

    # 1. Lowercase insertion stripping, key,sequence format, max_hits cap, LF endings.
    pad_a = "-" * (len(alpha_var) - len(ref.trav[cand.V_alpha]))
    hit1_ins = ref.trav[cand.V_alpha][:3] + "xyz" + ref.trav[cand.V_alpha][3:] + pad_a
    hit2 = ref.trav[cand.V_alpha].replace("A", "-", 1) + pad_a
    out_csv = tmp_path / "direct.csv"
    n_rows = a3m_records_to_boltz_csv(
        [(">query", alpha_var), (">h1", hit1_ins), (">h2", hit2)],
        out_csv,
        max_hits=2,
    )
    assert n_rows == 2
    raw_bytes = out_csv.read_bytes()
    assert b"\r" not in raw_bytes
    lines = raw_bytes.decode("utf-8").splitlines()
    assert lines[0] == "key,sequence"
    assert lines[1] == f"0,{alpha_var}"
    assert lines[2].startswith("-1,")
    assert len(lines[2].split(",", 1)[1]) == len(alpha_var)
    assert lines[2].split(",", 1)[1].isupper() or "-" in lines[2].split(",", 1)[1]
    assert not any(ch.islower() for ch in lines[2].split(",", 1)[1])

    # Column mismatch rejected
    with pytest.raises(ValueError, match="column mismatch"):
        a3m_records_to_boltz_csv(
            [(">query", alpha_var), (">bad", "MQR")],
            tmp_path / "bad.csv",
        )

    # 2. build_candidate_msa_cache(..., emit_boltz_csv=True) emits heavy/b2m/candidate CSVs.
    msa_dir = tmp_path / "msa_csv_cache"
    v_dir = msa_dir / "v_genes"
    v_dir.mkdir(parents=True)
    (msa_dir / "heavy_unpaired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n>h1\n{manifest.hla_a0201_heavy_seq}\n",
        encoding="utf-8",
    )
    (msa_dir / "heavy_paired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_unpaired.a3m").write_text(
        f">query\n{manifest.human_b2m_seq}\n>b1\n{manifest.human_b2m_seq}\n",
        encoding="utf-8",
    )
    (msa_dir / "b2m_paired.a3m").write_text(f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8")
    va_seq = ref.trav[cand.V_alpha]
    vb_seq = ref.trbv[cand.V_beta]
    (v_dir / f"{safe_gene_name(cand.V_alpha)}_unpaired.a3m").write_text(
        f">query\n{va_seq}\n>ha\n{va_seq[:2]}ins{va_seq[2:]}\n", encoding="utf-8"
    )
    (v_dir / f"{safe_gene_name(cand.V_beta)}_unpaired.a3m").write_text(
        f">query\n{vb_seq}\n>hb\n{vb_seq}\n", encoding="utf-8"
    )

    summary = build_candidate_msa_cache(
        [cand], manifest, msa_dir, ref=ref, fetch_missing=False, emit_boltz_csv=True
    )
    assert summary["emit_boltz_csv"] is True

    for csv_path, expected_seq in (
        (msa_dir / "heavy.csv", manifest.hla_a0201_heavy_seq),
        (msa_dir / "b2m.csv", manifest.human_b2m_seq),
        (msa_dir / "chains" / f"{cand.candidate_id}_alpha.csv", alpha_var),
        (msa_dir / "chains" / f"{cand.candidate_id}_beta.csv", beta_var),
    ):
        assert csv_path.is_file()
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0] == "key,sequence"
        assert rows[1] == f"0,{expected_seq}"
        assert len(rows) == 3
        hit_seq = rows[2].split(",", 1)[1]
        assert len(hit_seq) == len(expected_seq)
        assert not any(ch.islower() for ch in hit_seq)

    # emit_boltz_csv=False omits CSVs
    msa_no_csv = tmp_path / "msa_no_csv"
    v_no_csv = msa_no_csv / "v_genes"
    v_no_csv.mkdir(parents=True)
    for fn in ("heavy_unpaired.a3m", "heavy_paired.a3m", "b2m_unpaired.a3m", "b2m_paired.a3m"):
        (msa_no_csv / fn).write_text((msa_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
    for g in (cand.V_alpha, cand.V_beta):
        fn = f"{safe_gene_name(g)}_unpaired.a3m"
        (v_no_csv / fn).write_text((v_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
    build_candidate_msa_cache(
        [cand], manifest, msa_no_csv, ref=ref, fetch_missing=False, emit_boltz_csv=False
    )
    assert not (msa_no_csv / "heavy.csv").exists()
    assert not (msa_no_csv / "chains" / f"{cand.candidate_id}_alpha.csv").exists()


def test_prepare_cofold_jobs_boltz_auto_builds_exact_candidate_csv(tmp_path: Path) -> None:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.cofold_screen import prepare_cofold_jobs
    from tdesi.pipelines.msa_cache import safe_gene_name

    ref = load_reference()
    manifest = load_design_manifest()
    cand = DesignedCandidateRecord(
        candidate_id="c_boltz_pad",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    alpha_var = assemble_alpha(
        cand.V_alpha, cand.CDR3_alpha, cand.J_alpha, ref, include_constant=False
    )
    beta_var = assemble_beta(cand.V_beta, cand.CDR3_beta, cand.J_beta, ref, include_constant=False)

    # 1. With cached A3Ms (even when legacy short v_genes/*.csv also exists), auto-build
    #    heavy.csv, b2m.csv, and exact candidate-length chains/<cid>_{alpha,beta}.csv.
    msa_dir = tmp_path / "msa_a3m"
    v_dir = msa_dir / "v_genes"
    v_dir.mkdir(parents=True)
    (msa_dir / "heavy_unpaired.a3m").write_text(
        f">query\n{manifest.hla_a0201_heavy_seq}\n", encoding="utf-8"
    )
    (msa_dir / "b2m_unpaired.a3m").write_text(
        f">query\n{manifest.human_b2m_seq}\n", encoding="utf-8"
    )
    va_seq = ref.trav[cand.V_alpha]
    vb_seq = ref.trbv[cand.V_beta]
    (v_dir / f"{safe_gene_name(cand.V_alpha)}_unpaired.a3m").write_text(
        f">query\n{va_seq}\n>ha\n{va_seq}\n", encoding="utf-8"
    )
    (v_dir / f"{safe_gene_name(cand.V_beta)}_unpaired.a3m").write_text(
        f">query\n{vb_seq}\n>hb\n{vb_seq}\n", encoding="utf-8"
    )
    # Stub legacy shorter unpadded V-gene CSVs to verify they are NOT preferred over A3M padding.
    (v_dir / f"{safe_gene_name(cand.V_alpha)}.csv").write_text(
        f"key,sequence\n0,{va_seq}\n", encoding="utf-8"
    )
    (v_dir / f"{safe_gene_name(cand.V_beta)}.csv").write_text(
        f"key,sequence\n0,{vb_seq}\n", encoding="utf-8"
    )

    jobs = prepare_cofold_jobs(
        [cand],
        manifest,
        tmp_path / "out_a3m",
        ref=ref,
        engines=("boltz2_xray",),
        include_decoys=False,
        msa_dir=msa_dir,
    )
    assert len(jobs) == 2
    cand_a_csv = msa_dir / "chains" / f"{cand.candidate_id}_alpha.csv"
    cand_b_csv = msa_dir / "chains" / f"{cand.candidate_id}_beta.csv"
    assert (msa_dir / "heavy.csv").is_file()
    assert (msa_dir / "b2m.csv").is_file()
    assert cand_a_csv.is_file() and cand_b_csv.is_file()

    a_lines = cand_a_csv.read_text(encoding="utf-8").splitlines()
    b_lines = cand_b_csv.read_text(encoding="utf-8").splitlines()
    assert a_lines[1] == f"0,{alpha_var}"
    assert len(a_lines[2].split(",", 1)[1]) == len(alpha_var)
    assert b_lines[1] == f"0,{beta_var}"
    assert len(b_lines[2].split(",", 1)[1]) == len(beta_var)

    yaml_text = Path(jobs[0].input_path).read_text(encoding="utf-8")
    assert str(msa_dir / "heavy.csv") in yaml_text
    assert str(msa_dir / "b2m.csv") in yaml_text
    assert str(cand_a_csv) in yaml_text
    assert str(cand_b_csv) in yaml_text
    assert str(v_dir / f"{safe_gene_name(cand.V_alpha)}.csv") not in yaml_text

    # 2. Legacy fallback: if NO .a3m exists at all, v_genes/<safe_gene>.csv is still accepted.
    legacy_dir = tmp_path / "msa_legacy"
    legacy_v = legacy_dir / "v_genes"
    legacy_v.mkdir(parents=True)
    (legacy_dir / "heavy.csv").write_text("key,sequence\n0,AAA\n", encoding="utf-8")
    (legacy_dir / "b2m.csv").write_text("key,sequence\n0,BBB\n", encoding="utf-8")
    legacy_va = legacy_v / f"{safe_gene_name(cand.V_alpha)}.csv"
    legacy_vb = legacy_v / f"{safe_gene_name(cand.V_beta)}.csv"
    legacy_va.write_text(f"key,sequence\n0,{alpha_var}\n", encoding="utf-8")
    legacy_vb.write_text(f"key,sequence\n0,{beta_var}\n", encoding="utf-8")
    jobs_legacy = prepare_cofold_jobs(
        [cand],
        manifest,
        tmp_path / "out_legacy",
        ref=ref,
        engines=("boltz2_xray",),
        include_decoys=False,
        msa_dir=legacy_dir,
    )
    yaml_legacy = Path(jobs_legacy[0].input_path).read_text(encoding="utf-8")
    assert str(legacy_va) in yaml_legacy
    assert str(legacy_vb) in yaml_legacy


def test_score_completed_jobs_multisample_aggregation_and_geom_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tdesi.pipelines import cofold_screen

    manifest = load_design_manifest()
    yls = manifest.targets["NEO1"]
    targets_dir = tmp_path / "targets"
    yls_dir = targets_dir / "NEO1"
    yls_dir.mkdir(parents=True)
    for conf in yls.conformers:
        (yls_dir / Path(conf.modal_path).name).write_text(conf.conformer_id, encoding="utf-8")

    cand = DesignedCandidateRecord(
        candidate_id="cand_ms",
        target_id="NEO1",
        Epitope="SLLMWNYQC",
        design_conformer_id="NEO1_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )

    # Small synthetic chain dimensions so PAE JSONs are tiny and fast.
    chain_lengths = {"A": 2, "B": 1, "C": 2, "D": 3, "E": 3}  # total=11: pep=3..5, D=5..8, E=8..11
    cdr3a_rng = (0, 2)
    cdr3b_rng = (0, 2)

    def _make_pae_matrix(cdr3a_val: float, cdr3b_val: float) -> list[list[float]]:
        mat = [[10.0 for _ in range(11)] for _ in range(11)]
        for p in (3, 4):
            for a in (5, 6):
                mat[p][a] = cdr3a_val
                mat[a][p] = cdr3a_val
            for b in (8, 9):
                mat[p][b] = cdr3b_val
                mat[b][p] = cdr3b_val
        return mat

    results_dir = tmp_path / "results"
    jid = "cand_ms__target__boltz2_xray"
    jdir = results_dir / "boltz2_xray" / jid
    jdir.mkdir(parents=True)

    # model_0: iptm=0.80, ipae=2.0, geom PASS (cross=50.0)
    # model_1: iptm=0.92, ipae=2.2, geom PASS (cross=60.0) -> highest-iptm passing sample
    # model_2: iptm=0.99, ipae=14.0 (outlier!), geom FAIL (cross=10.0)
    sample_specs = [
        (0, 0.80, 0.72, 2.0, 2.0),
        (1, 0.92, 0.84, 2.2, 2.2),
        (2, 0.99, 0.90, 14.0, 14.0),
    ]
    for idx, iptm_val, pair_val, a_ipae, b_ipae in sample_specs:
        (jdir / f"{jid}_model_{idx}.cif").write_text(f"M{idx}", encoding="utf-8")
        (jdir / f"confidence_{jid}_model_{idx}.json").write_text(
            json.dumps(
                {
                    "iptm": iptm_val,
                    "confidence_score": iptm_val,
                    "pair_chains_iptm": {
                        "2": {"3": pair_val, "4": pair_val},
                        "3": {"2": pair_val},
                        "4": {"2": pair_val},
                    },
                }
            ),
            encoding="utf-8",
        )
        (jdir / f"pae_{jid}_model_{idx}.json").write_text(
            json.dumps({"pae": _make_pae_matrix(a_ipae, b_ipae)}),
            encoding="utf-8",
        )

    job = cofold_screen.CofoldJobSpec(
        job_id=jid,
        candidate_id=cand.candidate_id,
        target_id="NEO1",
        condition="target",
        conformer_id="NEO1_MD0",
        is_wt=False,
        peptide="SLLMWNYQC",
        engine="boltz2_xray",
        method="x-ray diffraction",
        groove_only=False,
        include_b2m=True,
        template_cif_path=None,
        input_path=f"{jid}.yaml",
        cdr3_alpha_range=cdr3a_rng,
        cdr3_beta_range=cdr3b_rng,
        chain_lengths=chain_lengths,
    )

    geom_by_tag = {
        "M0": cofold_screen.CofoldGeometryMetrics(
            crossing_angle_deg=50.0,
            incident_angle_deg=10.0,
            canonical_polarity=True,
            pep_contacts=100,
            mhc_contacts=200,
            total_contacts=300,
            pep_contact_fraction=0.3333,
        ),
        "M1": cofold_screen.CofoldGeometryMetrics(
            crossing_angle_deg=60.0,
            incident_angle_deg=8.0,
            canonical_polarity=True,
            pep_contacts=110,
            mhc_contacts=190,
            total_contacts=300,
            pep_contact_fraction=0.3667,
        ),
        "M2": cofold_screen.CofoldGeometryMetrics(
            crossing_angle_deg=10.0,  # out of [25, 85] gate!
            incident_angle_deg=10.0,
            canonical_polarity=True,
            pep_contacts=100,
            mhc_contacts=200,
            total_contacts=300,
            pep_contact_fraction=0.3333,
        ),
    }
    monkeypatch.setattr(
        cofold_screen,
        "compute_cofold_geometry_and_contacts",
        lambda path, **kw: geom_by_tag[Path(path).read_text(encoding="utf-8")],
    )
    induced_fit_cifs: list[str] = []

    def _fake_induced_fit(cif_path: Any, tspec: Any, t_root: Any, **kw: Any) -> Any:
        induced_fit_cifs.append(Path(cif_path).name)
        return "NEO1_MD0", 0.42, []

    monkeypatch.setattr(cofold_screen, "assign_induced_fit_conformer", _fake_induced_fit)

    # 1. sample_agg="median": outlier suppressed, model_1 chosen for geometry & induced fit.
    ev_med, _ = cofold_screen.score_completed_jobs(
        [job], [cand], results_dir, manifest, targets_dir=targets_dir, sample_agg="median"
    )
    assert len(ev_med) == 1
    assert ev_med[0].n_diffusion_samples == 3
    assert ev_med[0].target_iptm == pytest.approx(0.92)
    assert ev_med[0].target_pep_tcr_iptm == pytest.approx(0.84)
    assert ev_med[0].target_cdr3_pep_ipae == pytest.approx(2.2)
    assert ev_med[0].crossing_angle_deg == pytest.approx(60.0)
    assert induced_fit_cifs[-1] == f"{jid}_model_1.cif"

    # 2. sample_agg="mean": exact mean across all 3 samples.
    ev_mean, _ = cofold_screen.score_completed_jobs(
        [job], [cand], results_dir, manifest, targets_dir=targets_dir, sample_agg="mean"
    )
    assert ev_mean[0].n_diffusion_samples == 3
    assert ev_mean[0].target_iptm == pytest.approx((0.80 + 0.92 + 0.99) / 3.0)
    assert ev_mean[0].target_pep_tcr_iptm == pytest.approx((0.72 + 0.84 + 0.90) / 3.0)
    assert ev_mean[0].target_cdr3_pep_ipae == pytest.approx((2.0 + 2.2 + 14.0) / 3.0)
    assert ev_mean[0].crossing_angle_deg == pytest.approx(60.0)

    # 3. sample_agg="model_0": reproduces model_0 directly, still records K=3.
    ev_m0, _ = cofold_screen.score_completed_jobs(
        [job], [cand], results_dir, manifest, targets_dir=targets_dir, sample_agg="model_0"
    )
    assert ev_m0[0].n_diffusion_samples == 3
    assert ev_m0[0].target_iptm == pytest.approx(0.80)
    assert ev_m0[0].target_pep_tcr_iptm == pytest.approx(0.72)
    assert ev_m0[0].target_cdr3_pep_ipae == pytest.approx(2.0)
    assert ev_m0[0].crossing_angle_deg == pytest.approx(50.0)
    assert induced_fit_cifs[-1] == f"{jid}_model_0.cif"

    # 4. Fallback to model_0 when NO sample passes geometry gates.
    fail_geom = cofold_screen.CofoldGeometryMetrics(
        crossing_angle_deg=5.0,
        incident_angle_deg=10.0,
        canonical_polarity=True,
        pep_contacts=100,
        mhc_contacts=200,
        total_contacts=300,
        pep_contact_fraction=0.3333,
    )
    monkeypatch.setattr(
        cofold_screen,
        "compute_cofold_geometry_and_contacts",
        lambda path, **kw: fail_geom,
    )
    ev_fallback, _ = cofold_screen.score_completed_jobs(
        [job], [cand], results_dir, manifest, targets_dir=targets_dir, sample_agg="median"
    )
    assert ev_fallback[0].crossing_angle_deg == pytest.approx(5.0)
    assert induced_fit_cifs[-1] == f"{jid}_model_0.cif"

    # 5. Protenix multi-sample discovery (`*sample_<idx>.*`).
    p_jid = "cand_ms__target__protenix"
    p_dir = results_dir / "protenix" / p_jid
    p_dir.mkdir(parents=True)
    for idx, iptm_val, ipae_val in ((0, 0.78, 3.0), (1, 0.86, 3.4), (2, 0.91, 9.0)):
        (p_dir / f"{p_jid}_sample_{idx}.cif").write_text(f"P{idx}", encoding="utf-8")
        (p_dir / f"{p_jid}_summary_confidence_sample_{idx}.json").write_text(
            json.dumps({"iptm": iptm_val, "ranking_score": iptm_val}),
            encoding="utf-8",
        )
        (p_dir / f"{p_jid}_full_data_sample_{idx}.json").write_text(
            json.dumps({"token_pair_pae": _make_pae_matrix(ipae_val, ipae_val)}),
            encoding="utf-8",
        )
    p_job = cofold_screen.CofoldJobSpec(
        job_id=p_jid,
        candidate_id=cand.candidate_id,
        target_id="NEO1",
        condition="target",
        conformer_id="NEO1_MD0",
        is_wt=False,
        peptide="SLLMWNYQC",
        engine="protenix",
        method=None,
        groove_only=False,
        include_b2m=True,
        template_cif_path=None,
        input_path=f"{p_jid}.json",
        cdr3_alpha_range=cdr3a_rng,
        cdr3_beta_range=cdr3b_rng,
        chain_lengths=chain_lengths,
    )
    ev_px, _ = cofold_screen.score_completed_jobs(
        [p_job], [cand], results_dir, manifest, targets_dir=targets_dir, sample_agg="median"
    )
    assert len(ev_px) == 1
    assert ev_px[0].n_diffusion_samples == 3
    assert ev_px[0].protenix_iptm == pytest.approx(0.86)
    assert ev_px[0].target_cdr3_pep_ipae == pytest.approx(3.4)


# ---------------------------------------------------------------------------
# Step 7: OLGA 1.3.0 repair, SolubleMPNN, joint autoregressive, soft liabilities
# ---------------------------------------------------------------------------


def test_vdj_nativeness_prior_olga_130_api_and_unmasked_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from tdesi.pipelines.contrastive_design import VDJNativenessPrior

    models_root = tmp_path / "default_models"
    for chain_dir_name in ("human_T_alpha", "human_T_beta"):
        cdir = models_root / chain_dir_name
        cdir.mkdir(parents=True)
        for fname in (
            "model_params.txt",
            "model_marginals.txt",
            "V_gene_CDR3_anchors.csv",
            "J_gene_CDR3_anchors.csv",
        ):
            (cdir / fname).write_text("stub\n", encoding="utf-8")

    loaded_calls: list[tuple[str, tuple[str, ...]]] = []

    class _FakeGenomicDataVJ:
        def load_igor_genomic_data(self, params: str, v_anc: str, j_anc: str) -> None:
            loaded_calls.append(("GenomicDataVJ", (params, v_anc, j_anc)))

    class _FakeGenomicDataVDJ:
        def load_igor_genomic_data(self, params: str, v_anc: str, j_anc: str) -> None:
            loaded_calls.append(("GenomicDataVDJ", (params, v_anc, j_anc)))

    class _FakeGenerativeModelVJ:
        def load_and_process_igor_model(self, marginals: str) -> None:
            loaded_calls.append(("GenerativeModelVJ", (marginals,)))

    class _FakeGenerativeModelVDJ:
        def load_and_process_igor_model(self, marginals: str) -> None:
            loaded_calls.append(("GenerativeModelVDJ", (marginals,)))

    pgen_calls: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeProbModel:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def compute_aa_CDR3_pgen(
            self, cdr3: str, v_gene: str | None = None, j_gene: str | None = None
        ) -> float:
            pgen_calls.append((self._tag, (cdr3, v_gene, j_gene)))
            if self._tag == "VJ" and v_gene == "UNKNOWN_TRAV":
                return 0.0  # simulate missing alias -> should trigger unmasked fallback
            if self._tag == "VDJ" and v_gene == "ERR_TRBV":
                raise KeyError("allele alias missing")
            if v_gene is None and j_gene is None:
                return 1e-7
            return 1e-5

    fake_olga = types.ModuleType("olga")
    fake_olga.__file__ = str(tmp_path / "__init__.py")
    fake_load = types.ModuleType("olga.load_model")
    fake_load.GenomicDataVJ = _FakeGenomicDataVJ  # type: ignore[attr-defined]
    fake_load.GenomicDataVDJ = _FakeGenomicDataVDJ  # type: ignore[attr-defined]
    fake_load.GenerativeModelVJ = _FakeGenerativeModelVJ  # type: ignore[attr-defined]
    fake_load.GenerativeModelVDJ = _FakeGenerativeModelVDJ  # type: ignore[attr-defined]
    fake_pgen = types.ModuleType("olga.generation_probability")
    fake_pgen.GenerationProbabilityVJ = lambda gen, genomic: _FakeProbModel("VJ")  # type: ignore[attr-defined]
    fake_pgen.GenerationProbabilityVDJ = lambda gen, genomic: _FakeProbModel("VDJ")  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "olga", fake_olga)
    monkeypatch.setitem(sys.modules, "olga.load_model", fake_load)
    monkeypatch.setitem(sys.modules, "olga.generation_probability", fake_pgen)

    # 1. Explicit olga_models_dir loads all 4 IGoR files per chain.
    prior = VDJNativenessPrior(use_olga=True, olga_models_dir=models_root)
    assert prior.is_fallback is False
    assert prior.name == "olga"

    alpha_dir = models_root / "human_T_alpha"
    beta_dir = models_root / "human_T_beta"
    assert loaded_calls == [
        (
            "GenomicDataVJ",
            (
                str(alpha_dir / "model_params.txt"),
                str(alpha_dir / "V_gene_CDR3_anchors.csv"),
                str(alpha_dir / "J_gene_CDR3_anchors.csv"),
            ),
        ),
        ("GenerativeModelVJ", (str(alpha_dir / "model_marginals.txt"),)),
        (
            "GenomicDataVDJ",
            (
                str(beta_dir / "model_params.txt"),
                str(beta_dir / "V_gene_CDR3_anchors.csv"),
                str(beta_dir / "J_gene_CDR3_anchors.csv"),
            ),
        ),
        ("GenerativeModelVDJ", (str(beta_dir / "model_marginals.txt"),)),
    ]

    # 2. Gene-conditioned success path.
    lp_cond = prior.score_pair_log_pgen(
        "CAVRDSNYQLIW", "CASSLGQAYEQYF", "TRAV1-2", "TRAJ33", "TRBV6-5", "TRBJ2-7"
    )
    assert math.isfinite(lp_cond)
    assert lp_cond == pytest.approx(2.0 * math.log(1e-5))

    # 3. Zero-prob & exception fallback cleanly to unmasked compute_aa_CDR3_pgen(cdr3).
    pgen_calls.clear()
    lp_fb = prior.score_pair_log_pgen(
        "CAVRDSNYQLIW", "CASSLGQAYEQYF", "UNKNOWN_TRAV", "TRAJ33", "ERR_TRBV", "TRBJ2-7"
    )
    assert math.isfinite(lp_fb)
    assert lp_fb == pytest.approx(2.0 * math.log(1e-7))
    assert pgen_calls == [
        ("VJ", ("CAVRDSNYQLIW", "UNKNOWN_TRAV", "TRAJ33")),
        ("VJ", ("CAVRDSNYQLIW", None, None)),
        ("VDJ", ("CASSLGQAYEQYF", "ERR_TRBV", "TRBJ2-7")),
        ("VDJ", ("CASSLGQAYEQYF", None, None)),
    ]

    # 4. Default models_root resolves from Path(olga.__file__).parent / "default_models".
    loaded_calls.clear()
    prior_default = VDJNativenessPrior(use_olga=True)
    assert prior_default.is_fallback is False
    assert len(loaded_calls) == 4


def test_joint_autoregressive_sampling_coupled_anchors_and_determinism(tmp_path: Path) -> None:
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        HermesBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )

    manifest = load_design_manifest()
    scaffolds = [
        ScaffoldRecord(
            scaffold_id="NEO1_MD0_JOINT",
            target_id="NEO1",
            positive_conformer_id="NEO1_MD0",
            pdb_id="1AO7",
            v_alpha="TRAV1-2",
            j_alpha="TRAJ33",  # W-anchor!
            v_beta="TRBV6-5",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRDSNYQLIW",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=12,
            cdr3b_len=13,
            crossing_angle_deg=66.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=10,
            germline_score=3.0,
            docked_target_cif="nonexistent_yls_joint_target.cif",
            docked_wt_cifs_json=json.dumps(
                {
                    c.conformer_id: f"{c.conformer_id}.cif"
                    for c in manifest.targets["NEO1"].negative_eval_conformers
                }
            ),
            docked_mhc_only_cif="nonexistent_yls_joint_mhc.cif",
        )
    ]

    cfg_joint = ContrastiveDesignConfig(
        sampling_mode="joint_autoregressive",
        n_samples_per_scaffold=6,
        temperature=0.6,
        seed=123,
    )
    cfg_indep = ContrastiveDesignConfig(
        sampling_mode="independent",
        n_samples_per_scaffold=6,
        temperature=0.6,
        seed=123,
    )

    r1 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "joint_1",
        config=cfg_joint,
        targets=["NEO1"],
        if_scorer=MockInverseFoldingBackend(seed=123),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    r2 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "joint_2",
        config=cfg_joint,
        targets=["NEO1"],
        if_scorer=MockInverseFoldingBackend(seed=123),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    r_indep = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "indep",
        config=cfg_indep,
        targets=["NEO1"],
        if_scorer=MockInverseFoldingBackend(seed=123),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )

    pairs_1 = [(c.CDR3_alpha, c.CDR3_beta) for c in r1.candidates]
    pairs_2 = [(c.CDR3_alpha, c.CDR3_beta) for c in r2.candidates]
    pairs_indep = [(c.CDR3_alpha, c.CDR3_beta) for c in r_indep.candidates]

    assert len(pairs_1) == 6
    assert pairs_1 == pairs_2
    assert pairs_1 != pairs_indep
    for c in r1.candidates:
        assert c.CDR3_alpha.startswith("C") and c.CDR3_alpha.endswith("W")
        assert c.CDR3_beta.startswith("C") and c.CDR3_beta.endswith("F")
        assert c.dev_warnings_count == 0
        assert "C" not in c.CDR3_alpha[1:-1]
        assert "C" not in c.CDR3_beta[1:-1]

    # Custom scorer without sample_joint_contrastive_pairs falls back cleanly to independent mode.
    from tdesi.pipelines import contrastive_design as cd_mod
    from tdesi.pipelines.contrastive_design import CDR3ResidueSpan

    stub_target = tmp_path / "stub_target.cif"
    stub_mhc = tmp_path / "stub_mhc.cif"
    stub_wt = tmp_path / "stub_wt.cif"
    stub_target.write_text("data_stub\n", encoding="utf-8")
    stub_mhc.write_text("data_stub\n", encoding="utf-8")
    stub_wt.write_text("data_stub\n", encoding="utf-8")
    scaffolds_real = [
        ScaffoldRecord(
            scaffold_id="NEO1_MD0_JOINT",
            target_id="NEO1",
            positive_conformer_id="NEO1_MD0",
            pdb_id="1AO7",
            v_alpha="TRAV1-2",
            j_alpha="TRAJ33",
            v_beta="TRBV6-5",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRDSNYQLIW",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=12,
            cdr3b_len=13,
            crossing_angle_deg=66.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=10,
            germline_score=3.0,
            docked_target_cif=str(stub_target),
            docked_wt_cifs_json=json.dumps({"NEO1_WT_S0": str(stub_wt)}),
            docked_mhc_only_cif=str(stub_mhc),
        )
    ]
    orig_get_spans = cd_mod.get_cdr3_spans_for_scaffold
    cd_mod.get_cdr3_spans_for_scaffold = lambda *a, **kw: (  # type: ignore[assignment]
        CDR3ResidueSpan("D", 1, 11, "C", "W", "CAVRDSNYQLIW"),
        CDR3ResidueSpan("E", 1, 12, "C", "F", "CASSLGQAYEQYF"),
    )
    try:

        class _MinimalScorer:
            def __init__(self) -> None:
                self._inner = MockInverseFoldingBackend(seed=123)

            @property
            def engine_name(self) -> str:
                return "minimal_custom"

            def score_cdr3_position_log_probs(
                self, cif_path: str, a_span: Any, b_span: Any
            ) -> tuple[list[list[float]], list[list[float]]]:
                return self._inner.score_cdr3_position_log_probs(cif_path, a_span, b_span)

            def score_sequence_log_likelihood(
                self, cif_path: str, ca: str, cb: str, a_span: Any, b_span: Any
            ) -> float:
                return self._inner.score_sequence_log_likelihood(cif_path, ca, cb, a_span, b_span)

        r_indep_real = run_contrastive_design_pipeline(
            manifest,
            scaffolds_real,
            tmp_path / "indep_real",
            config=cfg_indep,
            targets=["NEO1"],
            if_scorer=MockInverseFoldingBackend(seed=123),
            physics_scorer=HermesBackend(use_hermes=False),
            repertoire_prior=VDJNativenessPrior(use_olga=False),
        )
        r_fallback = run_contrastive_design_pipeline(
            manifest,
            scaffolds_real,
            tmp_path / "fallback",
            config=cfg_joint,
            targets=["NEO1"],
            if_scorer=_MinimalScorer(),
            physics_scorer=HermesBackend(use_hermes=False),
            repertoire_prior=VDJNativenessPrior(use_olga=False),
        )
        assert [(c.CDR3_alpha, c.CDR3_beta) for c in r_fallback.candidates] == [
            (c.CDR3_alpha, c.CDR3_beta) for c in r_indep_real.candidates
        ]
    finally:
        cd_mod.get_cdr3_spans_for_scaffold = orig_get_spans


def test_mpnn_model_type_checkpoint_resolution_and_engine_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from tdesi.pipelines.contrastive_design import (
        DEFAULT_MPNN_CHECKPOINTS,
        BackboneRemodeler,
        LigandMPNNBackend,
    )

    assert DEFAULT_MPNN_CHECKPOINTS == {
        "ligand_mpnn": "ligandmpnn_v_32_020_25.pt",
        "soluble_mpnn": "solublempnn_v_48_020.pt",
        "protein_mpnn": "proteinmpnn_v_48_020.pt",
    }

    expected = {
        "ligand_mpnn": ("ligandmpnn_v_32_020_25.pt", "ligandmpnn", 25, True),
        "soluble_mpnn": ("solublempnn_v_48_020.pt", "solublempnn", 1, False),
        "protein_mpnn": ("proteinmpnn_v_48_020.pt", "proteinmpnn", 1, False),
    }

    class _DummyModel:
        def load_state_dict(self, state: Any) -> None:
            pass

        def to(self, device: Any) -> _DummyModel:
            return self

        def eval(self) -> _DummyModel:
            return self

    for model_type, (ckpt_name, eng_name, exp_ctx, exp_sc) in expected.items():
        backend = LigandMPNNBackend(weights_dir=tmp_path, model_type=model_type)
        assert backend.checkpoint_name == ckpt_name
        assert backend.engine_name == eng_name

        (tmp_path / ckpt_name).write_bytes(b"stub")
        captured_kwargs: dict[str, Any] = {}

        def _make_model(_captured: dict[str, Any] = captured_kwargs, **kwargs: Any) -> _DummyModel:
            _captured.update(kwargs)
            return _DummyModel()

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        fake_torch.device = lambda s: s  # type: ignore[attr-defined]
        fake_torch.load = lambda *a, _mt=model_type, **kw: {  # type: ignore[attr-defined]
            "num_edges": 32 if _mt == "ligand_mpnn" else 48,
            "atom_context_num": 25,
            "model_state_dict": {},
        }
        fake_mu = types.ModuleType("model_utils")
        fake_mu.ProteinMPNN = _make_model  # type: ignore[attr-defined]
        fake_du = types.ModuleType("data_utils")

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "model_utils", fake_mu)
        monkeypatch.setitem(sys.modules, "data_utils", fake_du)

        backend._ensure_loaded()
        assert captured_kwargs["model_type"] == model_type
        assert captured_kwargs["atom_context_num"] == exp_ctx
        assert captured_kwargs["ligand_mpnn_use_side_chain_context"] is exp_sc

    with pytest.raises(ValueError, match="Unsupported model_type"):
        LigandMPNNBackend(model_type="unknown_mpnn")

    # BackboneRemodeler runtime-checkable protocol check
    class _StubRemodeler:
        def remodel_cdr3_backbones(
            self, scaffold: ScaffoldRecord, target_lengths: Any
        ) -> list[ScaffoldRecord]:
            return [scaffold]

    assert isinstance(_StubRemodeler(), BackboneRemodeler)


def test_soft_chemical_degradation_tracking_and_optional_penalty() -> None:
    from tdesi.pipelines.contrastive_design import (
        DEAMIDATION_PATTERN,
        ISOMERIZATION_PATTERN,
        compute_composite_gen_score,
        filter_developability_and_tcraft,
    )

    assert DEAMIDATION_PATTERN.pattern == r"N[GS]"
    assert ISOMERIZATION_PATTERN.pattern == r"DG"

    # NG, NS, and DG are tracked as soft liabilities with zero hard warnings.
    chk = filter_developability_and_tcraft(
        "CAVRNGNSDGKLF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert chk.is_valid_tcraft is True
    assert chk.warnings_count == 0
    assert chk.passes_clean is True
    assert chk.soft_liability_motifs == (
        "DEAMIDATION_NG",
        "DEAMIDATION_NS",
        "ISOMERIZATION_DG",
    )
    assert chk.soft_liability_count == 3

    clean = filter_developability_and_tcraft(
        "CAVRDSNYQLIW", expected_v_anchor="C", expected_j_anchor="W"
    )
    assert clean.warnings_count == 0
    assert clean.soft_liability_count == 0
    assert clean.soft_liability_motifs == ()

    # Default soft_liability_penalty=0.0 leaves TCRAFT cell-surface score unchanged.
    s_default = compute_composite_gen_score(mpnn_contrast_score=2.0, soft_liability_count=3)
    s_zero = compute_composite_gen_score(
        mpnn_contrast_score=2.0, soft_liability_count=3, soft_liability_penalty=0.0
    )
    s_penalized = compute_composite_gen_score(
        mpnn_contrast_score=2.0, soft_liability_count=3, soft_liability_penalty=0.25
    )
    assert s_default == pytest.approx(2.0)
    assert s_zero == pytest.approx(2.0)
    assert s_penalized == pytest.approx(1.25)


def test_run_contrastive_design_cli_step7_flags() -> None:
    from tdesi.commands import contrastive_design as mod

    parser = mod.build_parser()
    defaults = parser.parse_args(["--scaffolds-csv", "s.csv", "--out-dir", "o"])
    assert defaults.checkpoint_name is None
    assert defaults.model_type == "ligand_mpnn"
    assert defaults.sampling_mode == "joint_autoregressive"
    assert defaults.soft_liability_penalty == 0.0
    assert defaults.max_per_scaffold == 5

    custom = parser.parse_args(
        [
            "--scaffolds-csv",
            "s.csv",
            "--out-dir",
            "o",
            "--model-type",
            "soluble_mpnn",
            "--sampling-mode",
            "independent",
            "--soft-liability-penalty",
            "0.4",
            "--max-per-scaffold",
            "3",
        ]
    )
    assert custom.model_type == "soluble_mpnn"
    assert custom.sampling_mode == "independent"
    assert custom.soft_liability_penalty == pytest.approx(0.4)
    assert custom.max_per_scaffold == 3


# ---------------------------------------------------------------------------
# Step 9A: Plug-and-play custom-target generalizability
# ---------------------------------------------------------------------------


def _make_synthetic_template_cif(
    path: Path,
    *,
    v_alpha: str,
    j_alpha: str,
    cdr3_alpha: str,
    v_beta: str,
    j_beta: str,
    cdr3_beta: str,
    peptide_seq: str,
    crossing_deg: float = 60.0,
) -> Path:
    from tdesi.assembly import assemble_alpha, assemble_beta
    from tdesi.pipelines.dock_atlas import (
        AA1_TO_3,
        DEFAULT_HLA_A0201_HEAVY_SEQ,
        StructureData,
        write_mmcif,
    )

    ref = load_reference()
    base_st = _build_synthetic_tcr_pmhc(crossing_deg=crossing_deg, peptide_seq=peptide_seq)
    mhc_res = [
        _make_residue(
            "A",
            res.seqid,
            AA1_TO_3[DEFAULT_HLA_A0201_HEAVY_SEQ[res.seqid - 1]],
            DEFAULT_HLA_A0201_HEAVY_SEQ[res.seqid - 1],
            res.ca_coords(),
        )
        for res in base_st.chains["A"]
    ]
    alpha_seq = assemble_alpha(v_alpha, cdr3_alpha, j_alpha, ref, include_constant=False)
    beta_seq = assemble_beta(v_beta, cdr3_beta, j_beta, ref, include_constant=False)
    rad = math.radians(crossing_deg)
    dx, dy = 8.0 * math.cos(rad), 8.0 * math.sin(rad)
    va_res = [
        _make_residue("D", idx + 1, AA1_TO_3[aa], aa, (-dx, -dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(alpha_seq)
    ]
    vb_res = [
        _make_residue("E", idx + 1, AA1_TO_3[aa], aa, (dx, dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(beta_seq)
    ]
    st = StructureData(
        name=path.stem,
        chains={
            "A": mhc_res,
            "B": base_st.chains["B"],
            "C": base_st.chains["C"],
            "D": va_res,
            "E": vb_res,
        },
    )
    return write_mmcif(st, path)


def test_custom_target_end_to_end_200_designs(tmp_path: Path) -> None:
    """Turnkey custom target (NYESO SLLMWITQV vs SLLMWITQA) -> 200 validated ranked designs."""
    import csv
    from dataclasses import replace

    from tdesi import cli
    from tdesi.pipelines.cofold_screen import (
        MultiEngineScoringConfig,
        export_validated_designs,
        merge_multi_engine_records,
        prepare_cofold_jobs,
        select_multi_engine_portfolio,
    )
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        MockInverseFoldingBackend,
        run_contrastive_design_pipeline,
    )
    from tdesi.pipelines.dock_atlas import (
        build_dock_atlas,
        stage_target_conformers_from_modal,
        write_mmcif,
    )

    init_mod = _load_script_module(
        "src/tdesi/commands/init_manifest.py", "init_target_manifest_cli"
    )
    target_pep = "SLLMWITQV"
    neg_pep = "SLLMWITQA"

    raw_dir = tmp_path / "inputs"
    raw_dir.mkdir()
    pos0_cif = write_mmcif(
        _build_synthetic_tcr_pmhc(crossing_deg=55.0, peptide_seq=target_pep),
        raw_dir / "nyeso_state0.cif",
    )
    pos1_cif = write_mmcif(
        _build_synthetic_tcr_pmhc(crossing_deg=62.0, peptide_seq=target_pep),
        raw_dir / "nyeso_state1.cif",
    )
    neg0_cif = write_mmcif(
        _build_synthetic_tcr_pmhc(crossing_deg=58.0, peptide_seq=neg_pep),
        raw_dir / "nyeso_wt0.cif",
    )

    manifest_path = tmp_path / "custom_manifest.json"
    rc = init_mod.main(
        [
            "--target-id",
            "NYESO",
            "--target-cifs",
            str(pos0_cif),
            str(pos1_cif),
            "--negative-cifs",
            str(neg0_cif),
            "--weights",
            "0.5",
            "0.5",
            "--hla-allele",
            "HLA-A*02:01",
            "--team-slug",
            "custom-team",
            "--team-display-name",
            "Custom Team",
            "--epitope-number",
            "1",
            "--target-count",
            "200",
            "--guaranteed-count",
            "100",
            "--local-cache-dir",
            str(tmp_path / "cache"),
            "--out",
            str(manifest_path),
        ]
    )
    assert rc == 0
    manifest = load_design_manifest(manifest_path)
    tspec = manifest.targets["NYESO"]
    assert tspec.peptide == target_pep
    assert tspec.wt_peptide == neg_pep
    assert tspec.portfolio_weights == {"NYESO_P0": 0.5, "NYESO_P1": 0.5}
    assert {d.decoy_id for d in manifest.unrelated_decoys} == {"3REW", "7ZUC"}

    # Staging skips local conformers without invoking modal CLI.
    staged = stage_target_conformers_from_modal(
        manifest,
        cache_dir=tmp_path / "stage_cache",
        manifest_dir=manifest_path.parent,
        include_eval_conformers=True,
    )
    assert set(staged) == {"NYESO_P0", "NYESO_P1", "NYESO_NEG0"}

    # Missing explicit local_path raises FileNotFoundError instead of falling back to modal.
    missing_conf = replace(tspec.conformers[0], local_path=str(tmp_path / "missing.cif"))
    broken_manifest = replace(
        manifest,
        targets={"NYESO": replace(tspec, conformers=(missing_conf,))},
    )
    with pytest.raises(FileNotFoundError, match="local_path"):
        stage_target_conformers_from_modal(
            broken_manifest,
            cache_dir=tmp_path / "stage_cache",
            include_eval_conformers=True,
        )

    # Stage 1: build dock atlas locally with 2 distinct TCRAFT template PDBs.
    tpl_dir = tmp_path / "templates"
    _make_synthetic_template_cif(
        tpl_dir / "1AO7.cif",
        v_alpha="TRAV1-2",
        j_alpha="TRAJ33",
        cdr3_alpha="CAVRDSNYQLIW",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        cdr3_beta="CASSLGQAYEQYF",
        peptide_seq=target_pep,
        crossing_deg=55.0,
    )
    _make_synthetic_template_cif(
        tpl_dir / "2BNR.cif",
        v_alpha="TRAV21",
        j_alpha="TRAJ20",
        cdr3_alpha="CAVRPTSGGSYF",
        v_beta="TRBV28",
        j_beta="TRBJ2-3",
        cdr3_beta="CASSYVGNTGELF",
        peptide_seq=target_pep,
        crossing_deg=62.0,
    )
    atlas_dir = tmp_path / "atlas"
    scaffolds = build_dock_atlas(
        manifest,
        out_dir=atlas_dir,
        manifest_dir=manifest_path.parent,
        top_k_per_conformer=2,
        offline_pdb_dir=tpl_dir,
        allow_network=False,
    )
    assert len(scaffolds) == 4
    assert {s.positive_conformer_id for s in scaffolds} == {"NYESO_P0", "NYESO_P1"}
    assert all(Path(s.docked_target_cif).is_file() for s in scaffolds)
    assert all(Path(s.docked_mhc_only_cif).is_file() for s in scaffolds)
    assert all(set(json.loads(s.docked_wt_cifs_json)) == {"NYESO_NEG0"} for s in scaffolds)

    # Stage 2: joint autoregressive contrastive design -> >= 240 unique TCRAFT candidates.
    design_dir = tmp_path / "design"
    gen_res = run_contrastive_design_pipeline(
        manifest=manifest,
        scaffolds=scaffolds,
        out_dir=design_dir,
        config=ContrastiveDesignConfig(
            sampling_mode="joint_autoregressive",
            n_samples_per_scaffold=120,
            temperature=0.5,
            max_per_scaffold=None,
            seed=123,
            score_all_conformers=False,
        ),
        if_scorer=MockInverseFoldingBackend(seed=123),
    )
    candidates = read_records_csv(gen_res.designed_candidates_csv, DesignedCandidateRecord)
    assert len(candidates) >= 240
    by_basin_cand = {
        b: sum(1 for c in candidates if c.design_conformer_id == b)
        for b in ("NYESO_P0", "NYESO_P1")
    }
    assert by_basin_cand["NYESO_P0"] >= 110
    assert by_basin_cand["NYESO_P1"] >= 110

    # Stage 3: prepare paired Boltz-2 co-fold jobs (target + wt + decoys).
    cofold_dir = tmp_path / "cofold"
    jobs = prepare_cofold_jobs(
        candidates[:10],
        manifest,
        cofold_dir,
        engines=("boltz2_xray", "boltz2_md"),
        include_decoys=True,
        manifest_dir=manifest_path.parent,
    )
    conds = {j.condition for j in jobs}
    assert "target" in conds
    assert "wt" in conds
    assert "decoy:3REW" in conds
    assert "decoy:7ZUC" in conds
    assert all(j.peptide == target_pep for j in jobs if j.condition == "target")
    assert all(j.peptide == neg_pep for j in jobs if j.condition == "wt")

    # Build synthetic multi-engine records with selective Triple-T0 vs non-selective hits.
    xray_recs: list[EvaluatedCandidateRecord] = []
    md_recs: list[EvaluatedCandidateRecord] = []
    decoy_recs: list[EvaluatedCandidateRecord] = []
    protenix_recs: list[EvaluatedCandidateRecord] = []
    selective_ids: set[str] = set()
    non_selective_ids: set[str] = set()

    for basin in ("NYESO_P0", "NYESO_P1"):
        basin_cands = [c for c in candidates if c.design_conformer_id == basin]
        for idx, cand in enumerate(basin_cands):
            is_selective = idx < 30
            if is_selective:
                selective_ids.add(cand.candidate_id)
                t_iptm, t_ipae = 0.93 - 0.0005 * idx, 2.1 + 0.01 * idx
                w_iptm, w_ipae = 0.72, 4.8
                d_iptm, d_ipae = 0.48, 8.2
                px_iptm, px_w_iptm, px_d_ipae = 0.90, 0.70, 2.4
            else:
                non_selective_ids.add(cand.candidate_id)
                t_iptm, t_ipae = 0.88 - 0.0002 * idx, 2.9 + 0.005 * idx
                w_iptm, w_ipae = 0.89, 2.7  # non-selective (WT >= target!)
                d_iptm, d_ipae = 0.75, 4.0
                px_iptm, px_w_iptm, px_d_ipae = 0.82, 0.85, -0.5

            common = dict(
                candidate_id=cand.candidate_id,
                target_id="NYESO",
                Epitope=target_pep,
                V_alpha=cand.V_alpha,
                V_beta=cand.V_beta,
                CDR3_alpha=cand.CDR3_alpha,
                CDR3_beta=cand.CDR3_beta,
                J_alpha=cand.J_alpha,
                J_beta=cand.J_beta,
                design_conformer_id=cand.design_conformer_id,
                scaffold_id=cand.scaffold_id,
                target_iptm=t_iptm,
                target_cdr3_pep_ipae=t_ipae,
                target_pep_tcr_iptm=t_iptm - 0.03,
                wt_iptm=w_iptm,
                wt_cdr3_pep_ipae=w_ipae,
                wt_pep_tcr_iptm=w_iptm - 0.03,
                delta_ipae_wt_minus_target=round(w_ipae - t_ipae, 4),
                delta_iptm_target_minus_wt=round(t_iptm - w_iptm, 4),
                crossing_angle_deg=56.0,
                incident_angle_deg=14.0,
                canonical_polarity=True,
                pep_contact_fraction=0.38,
                pep_contacts=108,
                pep_contacts_p4_p8=82,
                hydrophobic_mhc=8,
                contacts_hla_r65=10,
                mhc_alpha1_fraction=0.50,
                tcr_com_x_A=4.0,
                tcr_com_z_A=30.0,
                pep_hbonds=5,
                cdr3b_hydrophobic_frac=0.22,
            )
            xray_recs.append(EvaluatedCandidateRecord(**common))
            md_recs.append(EvaluatedCandidateRecord(**common))
            decoy_recs.append(
                EvaluatedCandidateRecord(
                    **{
                        **common,
                        "decoy_max_iptm": d_iptm,
                        "decoy_min_cdr3_pep_ipae": d_ipae,
                        "delta_decoy_ipae": round(d_ipae - t_ipae, 4),
                        "decoy_max_pep_tcr_iptm": d_iptm - 0.05,
                        "delta_decoy_pair_iptm": round((t_iptm - 0.03) - (d_iptm - 0.05), 4),
                    }
                )
            )
            protenix_recs.append(
                EvaluatedCandidateRecord(
                    **{
                        **common,
                        "protenix_iptm": px_iptm,
                        "protenix_wt_iptm": px_w_iptm,
                        "protenix_delta_iptm": round(px_iptm - px_w_iptm, 4),
                        "protenix_delta_ipae": px_d_ipae,
                        "protenix_geom_pass": True,
                        "protenix_tier0": is_selective,
                    }
                )
            )

    # Stage 4: merge, rank 200 with 50/50 basin balance, export & validate via CLI.
    me_cfg = MultiEngineScoringConfig()
    merged, meta_by_id = merge_multi_engine_records(
        xray_recs,
        md_recs,
        decoy_records=decoy_recs,
        protenix_records=protenix_recs,
        gates=manifest.geometry_gates,
        config=me_cfg,
    )
    ranked = select_multi_engine_portfolio(
        merged,
        manifest,
        meta_by_id=meta_by_id,
        config=me_cfg,
        max_per_scaffold=100,
        max_per_v_pair=100,
    )
    assert len(ranked) == 200
    assert [r.Rank for r in ranked] == list(range(1, 201))

    # Exact 50/50 basin balance in Ranks 1-100 and 1-200.
    top100 = ranked[:100]
    assert sum(1 for r in top100 if r.design_conformer_id == "NYESO_P0") == 50
    assert sum(1 for r in top100 if r.design_conformer_id == "NYESO_P1") == 50
    assert sum(1 for r in ranked if r.design_conformer_id == "NYESO_P0") == 100
    assert sum(1 for r in ranked if r.design_conformer_id == "NYESO_P1") == 100

    # Selective Triple-T0 designs rank strictly ahead of non-selective designs.
    max_sel_rank = max(r.Rank for r in ranked if r.candidate_id in selective_ids and r.Rank)
    min_nonsel_rank = min(r.Rank for r in ranked if r.candidate_id in non_selective_ids and r.Rank)
    assert max_sel_rank == 60
    assert min_nonsel_rank == 61

    sub_csv = tmp_path / "submissions" / "custom-team.csv"
    out_path, report = export_validated_designs(ranked, manifest, sub_csv)
    assert report.is_valid is True
    assert report.errors == ()
    assert report.warnings == ()

    # Validate output CSV via `cli.main` with `--manifest` (passes strictly).
    assert (
        cli.main(
            [
                "validate",
                str(out_path),
                "--team",
                "custom-team",
                "--manifest",
                str(manifest_path),
                "--strict-warnings",
            ]
        )
        == 0
    )
    # Without `--manifest`, standalone `tdesi validate` accepts any valid canonical peptide.
    assert cli.main(["validate", str(out_path), "--team", "custom-team"]) == 0
    # Against a different manifest with different epitopes, validation strictly rejects.
    assert (
        cli.main(
            [
                "validate",
                str(out_path),
                "--team",
                "custom-team",
                "--manifest",
                str(default_manifest_path()),
            ]
        )
        == 1
    )

    # Confirm CSV content has 200 unique designs for SLLMWITQV.
    with out_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 200
    assert {r["Epitope"] for r in rows} == {target_pep}
    assert len({(r["Alpha Sequence"], r["Beta Sequence"]) for r in rows}) == 200


def test_custom_target_zero_negative_controls_mhc_only(tmp_path: Path) -> None:
    """0-negative-control custom target runs MHC-only contrastive mode end-to-end."""
    from tdesi import cli
    from tdesi.pipelines.cofold_screen import (
        export_validated_designs,
        prepare_cofold_jobs,
        select_ranked_portfolio,
    )
    from tdesi.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        MockInverseFoldingBackend,
        run_contrastive_design_pipeline,
    )
    from tdesi.pipelines.dock_atlas import build_dock_atlas, write_mmcif

    init_mod = _load_script_module(
        "src/tdesi/commands/init_manifest.py", "init_target_manifest_mhc_only"
    )
    target_pep = "KVAELVHFL"
    pos_cif = write_mmcif(
        _build_synthetic_tcr_pmhc(crossing_deg=58.0, peptide_seq=target_pep),
        tmp_path / "magea3_p0.cif",
    )
    manifest_path = tmp_path / "magea3_manifest.json"
    assert (
        init_mod.main(
            [
                "--target-id",
                "MAGEA3",
                "--target-cifs",
                str(pos_cif),
                "--team-slug",
                "mhc-only-team",
                "--target-count",
                "10",
                "--guaranteed-count",
                "5",
                "--out",
                str(manifest_path),
            ]
        )
        == 0
    )
    manifest = load_design_manifest(manifest_path)
    tspec = manifest.targets["MAGEA3"]
    assert tspec.wt_peptide == ""
    assert tspec.wt_id == ""
    assert tspec.portfolio_weights == {"MAGEA3_P0": 1.0}
    assert len(tspec.negative_eval_conformers) == 0

    tpl_dir = tmp_path / "templates"
    _make_synthetic_template_cif(
        tpl_dir / "1AO7.cif",
        v_alpha="TRAV1-2",
        j_alpha="TRAJ33",
        cdr3_alpha="CAVRDSNYQLIW",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        cdr3_beta="CASSLGQAYEQYF",
        peptide_seq=target_pep,
        crossing_deg=58.0,
    )
    scaffolds = build_dock_atlas(
        manifest,
        out_dir=tmp_path / "atlas",
        manifest_dir=manifest_path.parent,
        top_k_per_conformer=1,
        offline_pdb_dir=tpl_dir,
        allow_network=False,
    )
    assert len(scaffolds) == 1
    assert scaffolds[0].docked_wt_cifs_json == "{}"
    assert Path(scaffolds[0].docked_mhc_only_cif).is_file()

    gen_res = run_contrastive_design_pipeline(
        manifest=manifest,
        scaffolds=scaffolds,
        out_dir=tmp_path / "design",
        config=ContrastiveDesignConfig(
            sampling_mode="joint_autoregressive",
            n_samples_per_scaffold=15,
            max_per_scaffold=None,
            score_all_conformers=False,
            seed=7,
        ),
        if_scorer=MockInverseFoldingBackend(seed=7),
    )
    candidates = read_records_csv(gen_res.designed_candidates_csv, DesignedCandidateRecord)
    assert len(candidates) >= 10
    assert all(c.mpnn_wt_ll is None for c in candidates)

    jobs = prepare_cofold_jobs(
        candidates[:5],
        manifest,
        tmp_path / "cofold",
        engines=("boltz2_xray",),
        include_decoys=True,
        manifest_dir=manifest_path.parent,
    )
    conds = {j.condition for j in jobs}
    assert "wt" not in conds
    assert "target" in conds
    assert "decoy:3REW" in conds

    eval_recs = [
        EvaluatedCandidateRecord(
            candidate_id=c.candidate_id,
            target_id=c.target_id,
            Epitope=c.Epitope,
            V_alpha=c.V_alpha,
            V_beta=c.V_beta,
            CDR3_alpha=c.CDR3_alpha,
            CDR3_beta=c.CDR3_beta,
            J_alpha=c.J_alpha,
            J_beta=c.J_beta,
            design_conformer_id=c.design_conformer_id,
            scaffold_id=c.scaffold_id,
            target_iptm=0.90,
            target_cdr3_pep_ipae=2.4,
            crossing_angle_deg=58.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            pep_contact_fraction=0.35,
            tcr_com_x_A=3.5,
            tcr_com_z_A=29.0,
            final_score=5.0 - 0.1 * i,
        )
        for i, c in enumerate(candidates[:10])
    ]
    ranked = select_ranked_portfolio(eval_recs, manifest)
    out_csv, report = export_validated_designs(ranked, manifest, tmp_path / "sub.csv")
    assert report.is_valid is True
    assert report.warnings == ()
    assert (
        cli.main(
            [
                "validate",
                str(out_csv),
                "--team",
                "mhc-only-team",
                "--manifest",
                str(manifest_path),
                "--strict-warnings",
            ]
        )
        == 0
    )


def test_init_target_manifest_validation_and_cli_defaults(tmp_path: Path) -> None:
    """Validate error checks in init_target_manifest and removal of hardcoded CLI defaults."""
    from tdesi.pipelines.dock_atlas import write_mmcif

    init_mod = _load_script_module(
        "src/tdesi/commands/init_manifest.py", "init_target_manifest_val"
    )
    dock_cli = _load_script_module("src/tdesi/commands/dock_atlas.py", "build_dock_atlas_cli_s9")
    cofold_cli = _load_script_module(
        "src/tdesi/commands/cofold_screen.py", "run_cofold_screen_cli_s9"
    )

    assert dock_cli.build_parser().parse_args([]).targets is None
    assert cofold_cli.build_parser().parse_args(["--mode", "prepare"]).designs_out is None

    c1 = write_mmcif(_build_synthetic_tcr_pmhc(peptide_seq="SLLMWITQV"), tmp_path / "p1.cif")
    c2 = write_mmcif(_build_synthetic_tcr_pmhc(peptide_seq="YLQPRTFLL"), tmp_path / "p2.cif")
    with pytest.raises(ValueError, match="Inconsistent target peptide"):
        init_mod.main(
            [
                "--target-id",
                "BAD1",
                "--target-cifs",
                str(c1),
                str(c2),
                "--out",
                str(tmp_path / "bad1.json"),
            ]
        )
    with pytest.raises(ValueError, match="same peptide sequence"):
        init_mod.main(
            [
                "--target-id",
                "BAD2",
                "--target-cifs",
                str(c1),
                "--negative-cifs",
                str(c1),
                "--out",
                str(tmp_path / "bad2.json"),
            ]
        )

    default_manifest = tmp_path / "default_5.json"
    rc_def = init_mod.main(
        [
            "--target-id",
            "MY_TARGET",
            "--target-cifs",
            str(c1),
            "--out",
            str(default_manifest),
        ]
    )
    assert rc_def == 0
    loaded_def = load_design_manifest(default_manifest)
    assert loaded_def.team_slug == "my-target"
    assert loaded_def.budget_guardrails.target_submission_count_per_epitope == 5
    assert loaded_def.budget_guardrails.guaranteed_tested_per_epitope == 5
