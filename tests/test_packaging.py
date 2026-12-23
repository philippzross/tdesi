"""Packaging metadata, lazy-import, and documentation link contract tests.

Modeled on openvax/mhcflurry's packaging hygiene tests.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import tdesi
from tdesi.version import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_dynamic_version_single_source_of_truth() -> None:
    pyproject = _load_pyproject()
    assert "version" not in pyproject["project"]
    assert "version" in pyproject["project"].get("dynamic", [])
    assert pyproject["tool"]["hatch"]["version"]["path"] == "src/tdesi/version.py"
    assert tdesi.__version__ == __version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__), f"Unexpected version: {__version__!r}"
    release_note = REPO_ROOT / "release-notes" / f"{__version__}.md"
    assert release_note.is_file(), f"Missing release notes file: {release_note}"


def test_pyproject_metadata_license_and_pixi_alignment() -> None:
    pyproject = _load_pyproject()
    project = pyproject["project"]

    assert project["name"] == "tdesi"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert (REPO_ROOT / "LICENSE").is_file()
    assert project["dependencies"] == []
    assert project["scripts"]["tdesi"] == "tdesi.cli:main"

    urls = project.get("urls", {})
    for key in ("Homepage", "Repository", "Documentation", "Issues", "Changelog"):
        assert key in urls and urls[key].startswith("https://")

    wheel_pkgs = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert wheel_pkgs == ["src/tdesi"]

    pixi_tasks = pyproject["tool"]["pixi"]["tasks"]
    assert {"info", "test", "lint", "check"}.issubset(pixi_tasks.keys())


def test_lazy_package_init_stays_lightweight() -> None:
    code = """
import sys
import tdesi

heavy = [m for m in ("modal", "gemmi", "numpy", "torch") if m in sys.modules]
assert not heavy, f"Unexpected heavy imports at startup: {heavy}"
assert "tdesi.assembly" not in sys.modules
assert "tdesi.validation" not in sys.modules

# Accessing a public export resolves lazily and populates __dir__.
assert callable(tdesi.assemble_tcr)
assert "assemble_tcr" in dir(tdesi)
for symbol in tdesi.__all__:
    assert hasattr(tdesi, symbol), f"Missing __all__ symbol: {symbol}"
print("LAZY_INIT_OK")
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "LAZY_INIT_OK" in out


def test_readme_and_docs_index_local_links_exist() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for doc_path in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "index.md"):
        text = doc_path.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            resolved = (doc_path.parent / rel).resolve()
            assert resolved.exists(), f"Broken link in {doc_path.name}: {target!r} -> {resolved}"


def test_readme_python_quickstart_executes() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)\n```", readme, flags=re.DOTALL)
    assert match is not None, "Expected a ```python quickstart block in README.md"
    namespace: dict[str, object] = {}
    exec(match.group(1), namespace)
    report = namespace.get("report")
    assert report is not None and getattr(report, "is_valid", False)

