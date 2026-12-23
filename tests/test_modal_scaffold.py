"""Tests for packaged Modal workflows, custom peptide parsing, and remote environment config."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tdesi.commands.modal_cli import MODAL_APPS, resolve_modal_app_path
from tdesi.modal_apps.pmhc_defaults import parse_peptide_targets

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_environment_json_is_valid() -> None:
    env_path = REPO_ROOT / ".agents" / "environment.json"
    assert env_path.is_file()
    payload = json.loads(env_path.read_text(encoding="utf-8"))
    assert isinstance(payload.get("install"), str)
    assert "modal" in payload["install"]
    lower = env_path.read_text(encoding="utf-8").lower()
    assert "modal_token_secret" not in lower
    assert "as-" not in lower


def test_parse_peptide_targets_inline_and_json(tmp_path: Path) -> None:
    parsed = parse_peptide_targets("NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA")
    assert parsed == [
        {"id": "NYESO", "peptide": "SLLMWITQC"},
        {"id": "NYESO_WT", "peptide": "SLLMWITQA"},
    ]

    bare = parse_peptide_targets("GILGFVFTL")
    assert bare == [{"id": "GILGFVFTL", "peptide": "GILGFVFTL"}]

    json_file = tmp_path / "targets.json"
    json_file.write_text(
        json.dumps([{"id": "T1", "peptide": "clgglltmv"}]),
        encoding="utf-8",
    )
    from_json = parse_peptide_targets(targets_json=str(json_file))
    assert from_json == [{"id": "T1", "peptide": "CLGGLLTMV"}]

    with pytest.raises(ValueError, match="at least one target"):
        parse_peptide_targets("")
    with pytest.raises(ValueError, match="canonical 20 amino acids"):
        parse_peptide_targets("BAD:SLLMW1234")
    with pytest.raises(ValueError, match="Duplicate target id"):
        parse_peptide_targets("DUP:SLLMWITQC,DUP:GILGFVFTL")


def test_modal_cli_resolves_all_packaged_apps() -> None:
    for key in MODAL_APPS:
        path = resolve_modal_app_path(key)
        assert path.is_file(), f"Missing packaged Modal app for {key}: {path}"


def test_modal_scaffold_imports_cleanly() -> None:
    if importlib.util.find_spec("modal") is None:
        pytest.skip("modal optional extra not installed in this Python interpreter")

    from tdesi.modal_apps import (
        common,
        ensemble_boltz2,
        ensemble_esmfold2,
        ensemble_protenix,
        relax_openmm,
        smoke_test,
        tcr_cofold_screen,
        tcr_design_gen,
        tcr_scaffold_relax,
    )

    assert common.LOCAL_REFERENCE_DIR.is_dir()
    assert common.WEIGHTS_VOLUME_NAME == "tdesi-weights"
    assert common.RUNS_VOLUME_NAME == "tdesi-runs"
    assert smoke_test.app.name == "tdesi-smoke-test"
    assert ensemble_boltz2.app.name == "tdesi-pmhc-boltz2"
    assert ensemble_protenix.app.name == "tdesi-pmhc-protenix"
    assert ensemble_esmfold2.app.name == "tdesi-pmhc-esmfold2"
    assert relax_openmm.app.name == "tdesi-openmm-relax"
    assert tcr_scaffold_relax.app.name == "tdesi-tcr-scaffold-relax"
    assert tcr_design_gen.app.name == "tdesi-tcr-design-gen"
    assert tcr_cofold_screen.app.name == "tdesi-tcr-cofold-screen"
