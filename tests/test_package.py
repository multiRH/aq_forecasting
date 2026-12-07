import tomllib
from pathlib import Path

import aq_forecasting

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert aq_forecasting.__version__ == pyproject["project"]["version"]


def test_console_script_points_to_main():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["aq-forecasting"] == "aq_forecasting.main:main"
