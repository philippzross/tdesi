"""CLI help, version, and lazy-startup contract tests.

Modeled on openvax/mhcflurry's CLI help and startup hygiene tests.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from tdesi.cli.main import _DELEGATED_COMMANDS
from tdesi.version import __version__

ALL_SUBCOMMANDS = ["info", "assemble", "validate", *sorted(_DELEGATED_COMMANDS.keys())]


def test_top_level_version_and_help() -> None:
    ver = subprocess.run(
        [sys.executable, "-m", "tdesi", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert __version__ in ver.stdout

    hlp = subprocess.run(
        [sys.executable, "-m", "tdesi", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for cmd in ALL_SUBCOMMANDS:
        assert cmd in hlp.stdout, f"Subcommand {cmd!r} missing from `tdesi --help`"


def test_cli_help_does_not_import_optional_dependencies() -> None:
    code = """
import sys
from tdesi.cli import build_parser

text = build_parser().format_help()
assert "tdesi" in text
heavy = [m for m in ("modal", "gemmi", "numpy", "torch") if m in sys.modules]
assert not heavy, f"CLI help eagerly imported optional packages: {heavy}"
print("CLI_LAZY_OK")
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "CLI_LAZY_OK" in out


@pytest.mark.parametrize("subcommand", ALL_SUBCOMMANDS)
def test_every_subcommand_help_succeeds(subcommand: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tdesi", subcommand, "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"`tdesi {subcommand} --help` failed: {proc.stderr}"
    assert "usage:" in proc.stdout.lower()
