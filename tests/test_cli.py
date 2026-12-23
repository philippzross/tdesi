"""End-to-end tests for the unified `tdesi` CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from tdesi.cli import main


def test_cli_info(capsys) -> None:
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tdesi v" in out
    assert "TRAV: 45" in out
    assert "TRAJ33, TRAJ38, TRAJ55" in out
    assert "3REW (CLGGLLTMV)" in out


def test_cli_assemble_and_validate_roundtrip(tmp_path: Path, capsys) -> None:
    cand_csv = tmp_path / "candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["V_alpha", "V_beta", "CDR3_alpha", "CDR3_beta", "J_alpha", "J_beta", "Epitope"]
        )
        writer.writerow(
            [
                "TRAV21",
                "TRBV12-3",
                "CAVRSSNDYKLSF",
                "CASSPSGWEQYF",
                "TRAJ20",
                "TRBJ2-7",
                "SLLMWITQC",
            ]
        )
        writer.writerow(
            [
                "TRAV1-2",
                "TRBV6-5",
                "CAVRDSNYQLIW",
                "CASSLGQAYEQYF",
                "TRAJ33",
                "TRBJ2-7",
                "GILGFVFTL",
            ]
        )

    out_csv = tmp_path / "designs.csv"
    rc = main(
        ["assemble", str(cand_csv), "-o", str(out_csv), "--prefix", "demo-run", "--auto-rank"]
    )
    assert rc == 0
    assert out_csv.exists()
    capsys.readouterr()

    rc_val = main(["validate", str(out_csv), "--prefix", "demo-run", "--json"])
    assert rc_val == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_valid"] is True
    assert payload["summary"]["total_rows"] == 2
    assert payload["summary"]["designs_per_epitope"] == {"SLLMWITQC": 1, "GILGFVFTL": 1}


def test_cli_modal_list_and_print_cmd(capsys) -> None:
    rc = main(["modal", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "pmhc-boltz2" in out
    assert "relax-scaffolds" in out
    assert "design" in out
    assert "cofold" in out

    rc_cmd = main(["modal", "--print-cmd", "smoke"])
    assert rc_cmd == 0
    cmd_out = capsys.readouterr().out.strip()
    assert "smoke_test.py" in cmd_out
