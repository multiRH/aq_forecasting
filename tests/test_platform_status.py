"""Tests for scripts/platform_status.py and the standalone contract file (local git only)."""

import ast
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "platform_status.py"
spec = importlib.util.spec_from_file_location("platform_status", SCRIPT)
platform_status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(platform_status)


def run(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def commit(repo, path, content, message):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")
    run(repo, "add", path)
    run(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", message)


@pytest.fixture
def clone(tmp_path):
    """An 'upstream' mrh_services with main, and a clone of it on another branch."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    run(upstream, "init", "-q", "-b", "main")
    commit(upstream, "README.md", "x", "init")
    local = tmp_path / "mrh_services"
    run(tmp_path, "clone", "-q", str(upstream), str(local))
    run(local, "switch", "-q", "-c", "feature/work")
    return upstream, local


def test_reports_shared_changes_after_fetch_without_touching_the_branch(clone):
    upstream, local = clone
    commit(upstream, "projects/aq/project.yaml", "id: aq", "feat: aq manifest")
    commit(upstream, "scripts/other.py", "", "chore: unrelated")
    pin = {"commit": "553be4a00e92", "package_version": "0.1.0"}
    commit(upstream, platform_status.PIN_FILE, json.dumps(pin), "feat: pin the contract")

    text = platform_status.report(local)

    assert "feat: aq manifest" in text and "feat: pin the contract" in text
    assert "unrelated" not in text
    assert "pinned to aq_forecasting 553be4a (version 0.1.0)" in text
    branch = subprocess.run(
        ["git", "-C", str(local), "branch", "--show-current"], capture_output=True, text=True
    ).stdout.strip()
    assert branch == "feature/work"
    assert not (local / "projects").exists()  # working tree untouched


def test_reports_no_changes_and_no_pin(clone):
    _, local = clone
    text = platform_status.report(local, fetch=False)
    assert "no changes to shared files" in text
    assert "no pinned contract" in text


def test_missing_clone_and_main_never_fail(tmp_path, capsys):
    assert "no clone at" in platform_status.report(tmp_path / "absent")
    assert platform_status.main(["--clone", str(tmp_path / "absent")]) == 0
    assert "no clone at" in capsys.readouterr().out


def test_schemas_module_stays_standalone():
    """mrh_services downloads registry/schemas.py alone and imports it with pydantic and
    pandas only (scripts/sync_aq_contract.py there): no package or torch imports."""
    allowed = {"datetime", "typing", "pandas", "pydantic", "math", "re", "enum", "collections"}
    tree = ast.parse((ROOT / "src/aq_forecasting/registry/schemas.py").read_text("utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            imported.add(node.module.split(".")[0])
    assert imported <= allowed, imported - allowed  # no __future__ either: see CLAUDE.md
