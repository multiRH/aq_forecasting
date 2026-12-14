"""A trained station model packed with everything needed to forecast, as an MLflow pyfunc.

The registered model holds the network (state dict plus how to rebuild it), the scaler
fitted on the training split and the settings (:class:`ForecasterSpec`). It speaks the
platform's project-neutral ``frame`` input (``MODEL_INPUT=frame`` in mrh_services): a
pandas DataFrame with the step times as index (oldest first, ``freq`` apart) and one
column per measurement key (``TEM``, ``HUM``, ...); the output is a one-column DataFrame
(the target, e.g. ``CO2`` in ppm) indexed by the forecast times. Rows are validated as
:class:`~aq_forecasting.registry.schemas.Measurement` (units and ranges), so a consumer
never re-implements the preprocessing or the checks.

Only ``torch``, ``numpy``, ``pandas``, ``pydantic``, ``scikit-learn``, ``mlflow`` and
:mod:`aq_forecasting.modelzoo` are imported here, so the model loads in a lean serving
environment.
"""

import pickle
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from aq_forecasting.modelzoo.lstm import AttentionLSTM, BaseLSTM
from aq_forecasting.registry.schemas import ForecasterSpec, measurements_from_frame

NETWORKS = {"BaseLSTM": BaseLSTM, "AttentionLSTM": AttentionLSTM}
SPEC_FILE = "spec.json"
WEIGHTS_FILE = "weights.pt"
SCALER_FILE = "scaler.pkl"
# The input convention, also stored as model metadata ``model_input``: the platform's
# generic forecaster passes a DataFrame (``frame``); older versions took a list of
# ForecastRequest records and are refused by the promote step.
MODEL_INPUT = "frame"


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


def model_signature(spec: ForecasterSpec) -> ModelSignature:
    """The pyfunc signature: one double column per feature in, the target out.

    MLflow checks requests against it before ``predict`` runs: a missing feature is
    refused, columns are put in training order and the time index is kept.
    """
    return ModelSignature(
        inputs=Schema([ColSpec("double", name) for name in spec.features]),
        outputs=Schema([ColSpec("double", spec.target)]),
    )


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

    def window(self, frame: pd.DataFrame) -> np.ndarray:
        """Return one input window as a (rows, features) array in training order.

        Args:
            frame: The last ``input_sequence_length`` steps of a station: step times as a
                ``DatetimeIndex`` (oldest first, ``freq`` apart), one column per feature.

        Raises:
            ValueError: No time index, a wrong number of rows, a gap in time, a missing
                feature or value, or a value outside the ``Measurement`` ranges.
        """
        spec = self.spec
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError("The index must hold the step times (a DatetimeIndex)")
        if len(frame) != spec.input_sequence_length:
            raise ValueError(f"Expected {spec.input_sequence_length} steps, got {len(frame)}")
        missing = [name for name in spec.features if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing features {missing}")
        gaps = frame.index[1:] - frame.index[:-1]
        if (gaps <= pd.Timedelta(0)).any():
            raise ValueError("Steps must be in increasing time order")
        step = spec.step()
        if step is not None and (gaps != step).any():
            raise ValueError(f"Steps must be {spec.freq} apart, without gaps")
        values = frame[spec.features].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Every step needs a value for each of {spec.features}")
        measurements_from_frame(frame[spec.features])  # units and ranges (pydantic)
        return values

    def forecast(self, windows: np.ndarray) -> np.ndarray:
        """Forecast (windows × horizons) target values in physical units.

        Args:
            windows: (windows, input_sequence_length, features) in physical units.
        """
        spec = self.spec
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
        return self.scaler.inverse_transform(restored)[:, -1].reshape(forecast.shape)

    def predict(self, context, model_input, params=None) -> pd.DataFrame:
        """Forecast the ``output_sequence_length`` steps after one window.

        Args:
            context: MLflow context (unused; the parts are loaded in ``load_context``).
            model_input: One window as a DataFrame (see :meth:`window`); MLflow has
                checked its columns against the signature.
            params: Unused.

        Returns:
            One column named after the target (e.g. ``CO2``, ppm), one row per step ahead,
            indexed by the forecast times (``time``) or, without ``freq``, by the horizon.

        Raises:
            ValueError: An invalid window (see :meth:`window`).
        """
        spec = self.spec
        values = self.forecast(self.window(model_input)[np.newaxis])[0]
        horizons = range(1, spec.output_sequence_length + 1)
        step = spec.step()
        if step is None:
            index = pd.Index(horizons, name="horizon")
        else:
            last = model_input.index[-1]
            index = pd.DatetimeIndex([last + h * step for h in horizons], name="time")
        return pd.DataFrame({spec.target: values.astype(float)}, index=index)
