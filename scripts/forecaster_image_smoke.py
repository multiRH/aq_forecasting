r"""Smoke test of the forecaster image: the platform's server forecasts with our model.

Two steps, so the image is checked without a tracking server or network:

1. ``save FOLDER`` (development environment): saves a small untrained forecaster with
   ``registry.versions.save_forecaster``, packaged exactly as training registers it
   (package code, pinned requirements, signature, ``forecaster_spec`` metadata), and a
   request in the platform's ``ForecastRequest`` shape (``station``, ``target``,
   ``horizon``, ``times``, ``inputs``) as ``request.json``.
2. ``predict FOLDER [--platform]`` (inside the image): runs the request through the
   platform's generic forecaster (``mrh_services.forecasting.server.Forecaster`` with
   ``model_input="frame"``, from the base image), with a registry that loads the saved
   folder instead of asking MLflow, and checks one finite ppm value per horizon. Without
   mrh_services installed (local runs) it builds the same DataFrame itself;
   ``--platform`` makes its absence an error (CI). aq_forecasting is not installed in
   the image: it arrives with the model (``code_paths``).

In CI (``.github/workflows/forecaster-image.yml``)::

    uv run python scripts/forecaster_image_smoke.py save "$RUNNER_TEMP/smoke"
    docker run --rm --network none -v "$RUNNER_TEMP/smoke:/smoke:ro" --entrypoint python \\
        IMAGE /smoke/forecaster_image_smoke.py predict /smoke --platform
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

MODEL_DIR = "model"
REQUEST_FILE = "request.json"
PROJECT = "aq"
MODEL_TEMPLATE = "aq-{target}-{station}"  # projects/aq/project.yaml in mrh_services


def save(folder: Path) -> Path:
    """Write a small forecaster and a request for it into ``folder``."""
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.preprocessing import StandardScaler

    from aq_forecasting.registry.forecaster import build_network
    from aq_forecasting.registry.schemas import ForecasterSpec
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
    request = {
        "station": "SMOKE",
        "target": spec.target.lower(),
        "horizon": spec.output_sequence_length,
        "times": [time.isoformat() for time in window.index],
        "inputs": {name: window[name].tolist() for name in spec.features},
    }
    (folder / REQUEST_FILE).write_text(json.dumps(request), encoding="utf-8")
    return folder


class FolderRegistry:
    """The platform's ``Registry`` protocol over the saved folder (no MLflow server)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def version_for_alias(self, name: str, alias: str) -> tuple[str, dict[str, str]]:
        """Every alias points to version 1, without tags."""
        return "1", {}

    def load(self, name: str, version: str):
        """Load the saved model, as the platform loads ``models:/name/version``."""
        import mlflow.pyfunc

        return mlflow.pyfunc.load_model(str(self.folder / MODEL_DIR))


def platform_forecast(folder: Path, request: dict) -> tuple[list[float], str]:
    """Forecast with mrh_services' generic server code, as the platform runs it."""
    from mrh_services.forecasting.contract import ForecastRequest
    from mrh_services.forecasting.server import Forecaster, ModelCache

    forecaster = Forecaster(
        project=PROJECT,
        model_template=MODEL_TEMPLATE,
        alias="champion",
        cache=ModelCache(FolderRegistry(folder)),
        model_input="frame",
    )
    info = forecaster.info(request["target"], request["station"])
    if info.spec is None or info.spec.horizon != request["horizon"]:
        raise SystemExit(f"model-info does not read the forecaster_spec: {info}")
    response = forecaster.forecast(ForecastRequest.model_validate(request))
    return response.values, f"mrh_services server, model {response.model}"


def local_forecast(folder: Path, request: dict) -> tuple[list[float], str]:
    """Forecast with the DataFrame the platform builds for ``model_input="frame"``."""
    from datetime import datetime

    import pandas as pd

    times = [datetime.fromisoformat(time) for time in request["times"]]
    frame = pd.DataFrame(request["inputs"], index=pd.DatetimeIndex(times, name="time"))
    model = FolderRegistry(folder).load("", "1")
    return model.predict(frame).to_numpy().ravel().tolist(), "local frame (no mrh_services)"


def predict(folder: Path, platform: bool = False) -> tuple[list[float], str]:
    """Forecast ``request.json`` with the model in ``folder``; check the values."""
    request = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
    try:
        import mrh_services  # noqa: F401 - only to see whether the platform code is here
    except ImportError:
        if platform:
            message = "mrh_services is not installed: not the platform's base image"
            raise SystemExit(message) from None
        values, how = local_forecast(folder, request)
    else:
        values, how = platform_forecast(folder, request)
    if len(values) != request["horizon"] or not all(math.isfinite(v) for v in values):
        raise SystemExit(f"bad forecast: {values}")
    return values, how


def main(argv: list[str] | None = None) -> int:
    """Run one step; exit code 0 when it succeeded."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["save", "predict"])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--platform", action="store_true", help="fail unless mrh_services' server code is installed"
    )
    args = parser.parse_args(argv)
    if args.step == "save":
        print(f"saved {save(args.folder)}")
    else:
        values, how = predict(args.folder, platform=args.platform)
        print(json.dumps({"first_values": values[:3]}))
        print(f"forecast ok: {len(values)} horizons via {how}, python {sys.version.split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
