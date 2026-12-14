"""Tests for the forecaster image inputs (Dockerfile, serve group, smoke script); no Docker."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from aq_forecasting.registry.versions import SERVING_PACKAGES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "forecaster_image_smoke.py"
spec = importlib.util.spec_from_file_location("forecaster_image_smoke", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

# Provided by the platform's forecaster base image (mrh_services, extra "forecaster").
BASE_IMAGE_PACKAGES = {"mlflow", "pandas", "pydantic"}


def serve_group():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {re.split(r"[<>=\[ ;]", req)[0] for req in pyproject["dependency-groups"]["serve"]}


def test_serve_group_adds_what_models_need_beyond_the_base_image():
    assert set(SERVING_PACKAGES) - BASE_IMAGE_PACKAGES == serve_group()
    assert "--only-group serve" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_serve_requirements_export_from_the_lock_with_cpu_torch():
    exported = subprocess.run(
        ["uv", "export", "--frozen", "--only-group", "serve", "--no-emit-project"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert re.search(r"^torch==[\d.]+\+cpu ; sys_platform != 'darwin'", exported, re.M)
    assert re.search(r"^scikit-learn==", exported, re.M)
    assert "--hash=sha256:" in exported


def test_smoke_model_carries_its_code_and_predicts_in_a_fresh_interpreter(tmp_path):
    smoke.save(tmp_path)
    assert (tmp_path / "model" / "code" / "aq_forecasting" / "registry" / "schemas.py").exists()
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "predict", str(tmp_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true"},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "forecast ok: 12 horizons" in result.stdout
    assert "via local frame" in result.stdout  # mrh_services is not installed here
    request = json.loads((tmp_path / "request.json").read_text(encoding="utf-8"))
    assert set(request) == {"station", "target", "horizon", "times", "inputs"}  # platform shape
    with pytest.raises(SystemExit, match="not the platform's base image"):
        smoke.predict(tmp_path, platform=True)
