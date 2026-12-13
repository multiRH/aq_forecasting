"""Keep the project metadata files consistent with each other."""

import json
import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_citation_matches_pyproject():
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["cff-version"] == "1.2.0"
    assert citation["version"] == PYPROJECT["project"]["version"]
    assert citation["license"] == PYPROJECT["project"]["license"]
    assert citation["authors"], "CITATION.cff needs at least one author"


def test_license_is_mit():
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_changelog_has_unreleased_section_with_metrics():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog
    unreleased = changelog.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    assert "Development metrics" in unreleased


def test_changelog_lists_current_version_or_unreleased():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = re.findall(r"^## \[([^\]]+)\]", changelog, flags=re.MULTILINE)
    assert versions[0] == "Unreleased"


def test_claude_is_listed_as_contributor():
    assert "Claude" in (ROOT / "CONTRIBUTORS.md").read_text(encoding="utf-8")


def test_required_project_files_exist():
    for name in [
        "README.md",
        "CLAUDE.md",
        "CONTRIBUTING.md",
        "DISCLAIMER.md",
        ".pre-commit-config.yaml",
        "mkdocs.yml",
    ]:
        assert (ROOT / name).is_file(), name


def test_devcontainer_runs_existing_scripts_and_requests_the_data_secret():
    devcontainer = json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text("utf-8"))
    for key in ("postCreateCommand", "postStartCommand"):
        script = devcontainer[key].split()[-1]
        assert (ROOT / script).is_file(), script
    assert "repositories" not in devcontainer["customizations"]["codespaces"]
    assert set(devcontainer["secrets"]) == {"AQ_TEST_DATA"}
    restore = (ROOT / ".devcontainer" / "restore-test-data.sh").read_text("utf-8")
    assert "scripts/codespace_data.py unpack" in restore
    assert "data/air/consolidated" in restore and "data/" in (ROOT / ".gitignore").read_text()
