r"""Smoke test of the forecaster image: a registered-style model loads and predicts in it.

Two steps, so the image is checked without a tracking server or network:

1. ``save FOLDER`` (development environment): saves a small untrained forecaster with
   ``registry.versions.save_forecaster``, packaged exactly as training registers it
   (package code, pinned requirements, ``forecaster_spec`` metadata), and a matching
   ``ForecastRequest`` as ``request.json``.
2. ``predict FOLDER`` (inside the image): loads the model with ``mlflow.pyfunc`` and
   checks that the response has one finite ppm value per horizon. This step imports only
   the standard library and mlflow: aq_forecasting is not installed in the image and
   arrives with the model (``code_paths``).

In CI (``.github/workflows/forecaster-image.yml``)::

    uv run python scripts/forecaster_image_smoke.py save "$RUNNER_TEMP/smoke"
    docker run --rm --network none -v "$RUNNER_TEMP/smoke:/smoke:ro" --entrypoint python \\
        IMAGE /smoke/forecaster_image_smoke.py predict /smoke
"""

import argparse
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

MODEL_DIR = "model"
REQUEST_FILE = "request.json"


def save(folder: Path) -> Path:
    """Write a small forecaster and a request for it into ``folder``."""
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.preprocessing import StandardScaler

    from aq_forecasting.registry.forecaster import build_network
    from aq_forecasting.registry.schemas import ForecasterSpec, measurements_from_frame
    from aq_forecasting.registry.versions import save_forecaster

    spec = ForecasterSpec(
        model_type="BaseLSTM",
        model_kwargs={"hidden_size": 8, "num_layers": 1, "dropout": 0.0},
        features=["TEM", "HUM", "VOC"],
        target="CO2",
        input_sequence_length=36,
        output_sequence_length=12,
        freq="15min",
    )
    rng = np.random.default_rng(0)
    index = pd.date_range("2025-07-01", periods=200, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {
            "TEM": 22 + rng.normal(0, 1, len(index)),
            "HUM": 45 + rng.normal(0, 3, len(index)),
            "VOC": 100 + rng.normal(0, 10, len(index)),
            "CO2": 600 + rng.normal(0, 50, len(index)),
        },
        index=index,
    )
    torch.manual_seed(0)
    scaler = StandardScaler().fit(frame[[*spec.features, spec.target]])
    folder.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(folder / MODEL_DIR, ignore_errors=True)
    save_forecaster(folder / MODEL_DIR, spec, build_network(spec).eval(), scaler)

    window = frame.iloc[-spec.input_sequence_length :]
    measurements = [m.model_dump(mode="json") for m in measurements_from_frame(window)]
    request = {"station": "SMOKE", "measurements": measurements}
    (folder / REQUEST_FILE).write_text(json.dumps(request), encoding="utf-8")
    return folder


def predict(folder: Path) -> dict:
    """Load the model in ``folder``, forecast ``request.json`` and check the response."""
    import mlflow.pyfunc

    model = mlflow.pyfunc.load_model(str(folder / MODEL_DIR))
    horizons = model.metadata.metadata["forecaster_spec"]["output_sequence_length"]
    request = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
    # MLflow validates the type hint strictly: timestamps must be datetime objects, not
    # ISO strings (the mrh_services forecaster sends datetimes, as here).
    for measurement in request["measurements"]:
        measurement["timestamp"] = datetime.fromisoformat(measurement["timestamp"])
    [response] = model.predict([request])
    result = response if isinstance(response, dict) else response.model_dump(mode="json")
    values = result["co2_ppm"]
    if len(values) != horizons or not all(math.isfinite(v) for v in values):
        raise SystemExit(f"bad forecast: {values}")
    return result


def main(argv: list[str] | None = None) -> int:
    """Run one step; exit code 0 when it succeeded."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["save", "predict"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.step == "save":
        print(f"saved {save(args.folder)}")
    else:
        result = predict(args.folder)
        print(json.dumps({"station": result["station"], "co2_ppm": result["co2_ppm"][:3]}))
        print(f"forecast ok: {len(result['co2_ppm'])} horizons, python {sys.version.split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
