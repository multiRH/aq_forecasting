"""A trained station model packed with everything needed to forecast, as an MLflow pyfunc.

The registered model holds the network (state dict plus how to rebuild it), the scaler
fitted on the training split and the feature settings. A consumer such as the platform's
forecaster only calls ``model.predict(window)`` with the last measurements in physical
units and gets the CO2 forecast in ppm; it never re-implements the preprocessing.

Only ``torch``, ``numpy``, ``pandas``, ``scikit-learn`` and :mod:`aq_forecasting.modelzoo`
are imported here, so the model loads in a lean serving environment.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch

from aq_forecasting.modelzoo.lstm import AttentionLSTM, BaseLSTM

NETWORKS = {"BaseLSTM": BaseLSTM, "AttentionLSTM": AttentionLSTM}
SPEC_FILE = "spec.json"
WEIGHTS_FILE = "weights.pt"
SCALER_FILE = "scaler.pkl"


@dataclass(frozen=True)
class ForecasterSpec:
    """How the network was built and which data it expects.

    Attributes:
        model_type: Key of :data:`NETWORKS`.
        model_kwargs: Constructor arguments of the network, e.g. ``hidden_size``.
        features: Input columns, in training order.
        target: Forecast column; the scaler was fitted on ``features + [target]``.
        input_sequence_length: Rows in one input window.
        output_sequence_length: Steps forecast, one output column each.
    """

    model_type: str
    features: list[str]
    target: str
    input_sequence_length: int
    output_sequence_length: int
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    def build(self) -> torch.nn.Module:
        """Return an untrained network with this spec's architecture."""
        if self.model_type not in NETWORKS:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        return NETWORKS[self.model_type](
            input_size=len(self.features),
            output_size=self.output_sequence_length,
            **self.model_kwargs,
        )

    @property
    def output_columns(self) -> list[str]:
        """Names of the forecast columns: ``h1`` … ``hN``."""
        return [f"h{step}" for step in range(1, self.output_sequence_length + 1)]


def save_parts(folder: Path, spec: ForecasterSpec, network: torch.nn.Module, scaler: Any) -> dict:
    """Write the spec, weights and scaler to ``folder``; return them as pyfunc artifacts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SPEC_FILE).write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")
    torch.save(network.state_dict(), folder / WEIGHTS_FILE)
    with open(folder / SCALER_FILE, "wb") as file:
        pickle.dump(scaler, file)
    return {name: str(folder / name) for name in (SPEC_FILE, WEIGHTS_FILE, SCALER_FILE)}


class CO2Forecaster(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc: one window of measurements in, the CO2 forecast in ppm out."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Rebuild the network and the scaler from the model's artifacts."""
        spec = json.loads(Path(context.artifacts[SPEC_FILE]).read_text("utf-8"))
        self.spec = ForecasterSpec(**spec)
        self.network = self.spec.build()
        state = torch.load(context.artifacts[WEIGHTS_FILE], map_location="cpu", weights_only=True)
        self.network.load_state_dict(state)
        self.network.eval()
        with open(context.artifacts[SCALER_FILE], "rb") as file:
            self.scaler = pickle.load(file)  # noqa: S301 - written by save_parts in training

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        """Forecast the next ``output_sequence_length`` steps.

        Args:
            context: MLflow context (unused; the parts are loaded in ``load_context``).
            model_input: The last ``input_sequence_length`` rows, oldest first, with the
                feature columns in physical units (other columns are ignored).
            params: Unused.

        Returns:
            One row with the columns ``h1`` … ``hN``: CO2 in the target's units (ppm).

        Raises:
            ValueError: Wrong number of rows, missing features or missing values.
        """
        spec = self.spec
        missing = [name for name in spec.features if name not in model_input.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        if len(model_input) != spec.input_sequence_length:
            raise ValueError(f"Expected {spec.input_sequence_length} rows, got {len(model_input)}")
        values = model_input[spec.features].to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("The input window has missing values")

        # The scaler was fitted on features + [target] and scales column by column, so the
        # target column can hold any placeholder while the features are transformed.
        columns = [*spec.features, spec.target]
        padded = pd.DataFrame(0.0, index=range(len(values)), columns=columns)
        padded[spec.features] = values
        scaled = self.scaler.transform(padded)[:, :-1]

        with torch.no_grad():
            batch = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)
            forecast = self.network(batch).numpy()[0]

        restored = pd.DataFrame(0.0, index=range(len(forecast)), columns=columns)
        restored[spec.target] = forecast
        ppm = self.scaler.inverse_transform(restored)[:, -1]
        return pd.DataFrame([ppm], columns=spec.output_columns)
