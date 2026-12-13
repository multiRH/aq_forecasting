"""Tests for scripts/export_schemas.py."""

import json

from scripts import export_schemas


def test_export_writes_one_schema_per_model(tmp_path):
    assert export_schemas.main([str(tmp_path)]) == 0
    files = sorted(path.name for path in tmp_path.iterdir())
    assert files == sorted(f"{name}.schema.json" for name in export_schemas.MODELS)
    measurement = json.loads((tmp_path / "measurement.schema.json").read_text("utf-8"))
    assert measurement["required"] == ["timestamp"]
    assert set(measurement["properties"]) == {"timestamp", "TEM", "HUM", "VOC", "CO2", "ICA"}
    assert "Generated from aq_forecasting" in measurement["$comment"]
