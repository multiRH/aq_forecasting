"""Write the JSON Schema of the forecasting contract (pydantic models) to a folder.

The platform (another repository, any language) validates station payloads and model
requests/responses against these files. Regenerate them whenever
``src/aq_forecasting/registry/schemas.py`` changes:

    uv run python scripts/export_schemas.py <folder>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import BaseModel

import aq_forecasting
from aq_forecasting.registry.schemas import (
    ForecasterSpec,
    ForecastRequest,
    ForecastResponse,
    Measurement,
)

MODELS: dict[str, type[BaseModel]] = {
    "measurement": Measurement,
    "forecast-request": ForecastRequest,
    "forecast-response": ForecastResponse,
    "forecaster-spec": ForecasterSpec,
}


def schema(model: type[BaseModel]) -> dict:
    """Return the JSON Schema of ``model``, tagged with the package version."""
    document = model.model_json_schema()
    document["$comment"] = (
        f"Generated from aq_forecasting {aq_forecasting.__version__} "
        f"(aq_forecasting.registry.schemas.{model.__name__}); do not edit by hand."
    )
    return document


def main(argv: list[str] | None = None) -> int:
    """Write one ``<name>.schema.json`` per model; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, model in MODELS.items():
        path = args.folder / f"{name}.schema.json"
        path.write_text(json.dumps(schema(model), indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
