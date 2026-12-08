import tomllib
from pathlib import Path

import aq_forecasting

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert aq_forecasting.__version__ == pyproject["project"]["version"]


def test_pipeline_entry_point_lives_outside_the_package():
    assert (ROOT / "main.py").is_file()
    assert not (ROOT / "src" / "aq_forecasting" / "main.py").exists()
