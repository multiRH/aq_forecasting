"""A trained station model packed with everything needed to forecast, as an MLflow pyfunc.

The registered model holds the network (state dict plus how to rebuild it), the scaler
fitted on the training split and the settings (:class:`ForecasterSpec`). A consumer such
as the platform's forecaster sends :class:`ForecastRequest` objects (the last readings of
a station, :class:`~aq_forecasting.registry.schemas.Measurement`, physical units) and
gets :class:`ForecastResponse` objects (CO2 in ppm); it never re-implements the
preprocessing.

Only ``torch``, ``numpy``, ``pandas``, ``pydantic``, ``scikit-learn`` and
:mod:`aq_forecasting.modelzoo` are imported here, so the model loads in a lean serving
environment. No ``from __future__ import annotations``: MLflow reads the type hints of
``predict`` to build the signature.
"""

import pickle
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch

from aq_forecasting.modelzoo.lstm import AttentionLSTM, BaseLSTM
from aq_forecasting.registry.schemas import (
    ForecasterSpec,
    ForecastRequest,
    ForecastResponse,
)

NETWORKS = {"BaseLSTM": BaseLSTM, "AttentionLSTM": AttentionLSTM}
SPEC_FILE = "spec.json"
WEIGHTS_FILE = "weights.pt"
SCALER_FILE = "scaler.pkl"


def build_network(spec: ForecasterSpec) -> torch.nn.Module:
    """Return an untrained network with the architecture of ``spec``."""
    return NETWORKS[spec.model_type](
        input_size=len(spec.features),
        output_size=spec.output_sequence_length,
        **spec.model_kwargs,
    )


def save_parts(folder: Path, spec: ForecasterSpec, network: torch.nn.Module, scaler: Any) -> dict:
    """Write the spec, weights and scaler to ``folder``; return them as pyfunc artifacts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SPEC_FILE).write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    torch.save(network.state_dict(), folder / WEIGHTS_FILE)
    with open(folder / SCALER_FILE, "wb") as file:
        pickle.dump(scaler, file)
    return {name: str(folder / name) for name in (SPEC_FILE, WEIGHTS_FILE, SCALER_FILE)}


class CO2Forecaster(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc: windows of measurements in, CO2 forecasts in ppm out."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Rebuild the network and the scaler from the model's artifacts."""
        text = Path(context.artifacts[SPEC_FILE]).read_text("utf-8")
        self.spec = ForecasterSpec.model_validate_json(text)
        self.network = build_network(self.spec)
        state = torch.load(context.artifacts[WEIGHTS_FILE], map_location="cpu", weights_only=True)
        self.network.load_state_dict(state)
        self.network.eval()
        with open(context.artifacts[SCALER_FILE], "rb") as file:
            self.scaler = pickle.load(file)  # noqa: S301 - written by save_parts in training

    def window(self, request: ForecastRequest) -> np.ndarray:
        """Return the request's measurements as a (rows, features) array in training order.

        Raises:
            ValueError: A wrong number of measurements, a gap in time or a missing feature.
        """
        spec = self.spec
        measurements = request.measurements
        if len(measurements) != spec.input_sequence_length:
            raise ValueError(
                f"Expected {spec.input_sequence_length} measurements, got {len(measurements)}"
            )
        step = spec.step()
        if step is not None:
            times = [measurement.timestamp for measurement in measurements]
            gaps = [later - earlier for earlier, later in zip(times, times[1:], strict=False)]
            if any(gap != step for gap in gaps):
                raise ValueError(f"Measurements must be {spec.freq} apart, without gaps")
        values = np.array(
            [[getattr(m, name) for name in spec.features] for m in measurements], dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(f"Every measurement needs a value for each of {spec.features}")
        return values

    def predict(
        self, context, model_input: list[ForecastRequest], params=None
    ) -> list[ForecastResponse]:
        """Forecast the next ``output_sequence_length`` steps for each request.

        Args:
            context: MLflow context (unused; the parts are loaded in ``load_context``).
            model_input: Requests; MLflow has validated them against
                :class:`ForecastRequest` (dicts are accepted too).
            params: Unused.

        Returns:
            One :class:`ForecastResponse` per request, CO2 in ppm.

        Raises:
            ValueError: A request with missing features, a wrong length or missing values.
        """
        spec = self.spec
        windows = np.stack([self.window(request) for request in model_input])
        rows, length, _ = windows.shape

        # The scaler was fitted on features + [target] and scales column by column, so the
        # target column can hold any placeholder while the features are transformed.
        columns = [*spec.features, spec.target]
        padded = pd.DataFrame(0.0, index=range(rows * length), columns=columns)
        padded[spec.features] = windows.reshape(rows * length, -1)
        scaled = self.scaler.transform(padded)[:, :-1].reshape(rows, length, -1)

        with torch.no_grad():
            forecast = self.network(torch.tensor(scaled, dtype=torch.float32)).numpy()

        restored = pd.DataFrame(0.0, index=range(forecast.size), columns=columns)
        restored[spec.target] = forecast.reshape(-1)
        ppm = self.scaler.inverse_transform(restored)[:, -1].reshape(forecast.shape)

        horizons = list(range(1, spec.output_sequence_length + 1))
        step = spec.step()
        responses = []
        for request, values in zip(model_input, ppm, strict=True):
            last = request.measurements[-1].timestamp
            timestamps = None if step is None else [last + h * step for h in horizons]
            responses.append(
                ForecastResponse(
                    station=request.station,
                    horizons=horizons,
                    timestamps=timestamps,
                    co2_ppm=[float(v) for v in values],
                )
            )
        return responses
