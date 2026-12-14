"""Pydantic models: the station data schema and the forecaster's settings.

This project's part of the contract with the platform (``multiRH/mrh_services``):

- :class:`Measurement`: one reading of a station. Same names and units as the columns of
  ``data/air/consolidated/{station}.csv`` and the features in ``configs/config.yaml``; the
  platform's manifest (``projects/aq/project.yaml``) declares the same fields, units and
  ranges for ingestion. The registered model validates every input row against it.
- :class:`ForecasterSpec`: the settings stored with each registered model (``spec.json``
  and model metadata ``forecaster_spec``, read by the platform as its ``ModelSpec``).

The forecast request and response belong to the platform (its ``forecasting.contract``,
the same for every project); the model speaks its project-neutral ``frame`` input (see
:mod:`aq_forecasting.registry.forecaster`).

This module stays standalone (pydantic and pandas only, no package imports and no
``from __future__``): the platform's contract sync imports this one file on its own.
"""

from datetime import datetime, timedelta
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

ModelType = Literal["BaseLSTM", "AttentionLSTM"]


class Measurement(BaseModel):
    """One reading of a station: a row of the station data.

    Values are in physical units. A value the sensor did not deliver is ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(description="Time of the reading (timezone-aware, UTC)")
    TEM: float | None = Field(default=None, description="Air temperature, °C")
    HUM: float | None = Field(
        default=None, ge=0, le=100, description="Relative humidity, % (0-100)"
    )
    VOC: float | None = Field(
        default=None, ge=0, description="Volatile organic compounds, sensor index"
    )
    CO2: float | None = Field(default=None, ge=0, description="CO2 concentration, ppm")
    ICA: int | None = Field(default=None, description="Air-quality class reported by the sensor")


MEASURED = tuple(name for name in Measurement.model_fields if name != "timestamp")


def measurements_from_frame(frame: pd.DataFrame) -> list[Measurement]:
    """Turn station data into measurements.

    The frame has a timestamp index and columns named as in :class:`Measurement`; other
    columns are ignored and NaN becomes ``None``.
    """
    columns = [name for name in MEASURED if name in frame.columns]
    rows = frame[columns].astype(object).where(frame[columns].notna(), None)
    return [
        Measurement(timestamp=timestamp, **values)
        for timestamp, values in zip(frame.index, rows.to_dict("records"), strict=True)
    ]


class ForecasterSpec(BaseModel):
    """How the network was built and which data it expects (stored as ``spec.json``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_type: ModelType = Field(description="Network class in aq_forecasting.modelzoo.lstm")
    features: list[str] = Field(min_length=1, description="Input fields, in training order")
    target: str = Field(description="Forecast field; the scaler was fitted on features + target")
    input_sequence_length: int = Field(gt=0, description="Measurements in one input window")
    output_sequence_length: int = Field(gt=0, description="Steps forecast")
    freq: str | None = Field(
        default=None, description="Time between two measurements, e.g. '15min' (pandas offset)"
    )
    model_kwargs: dict[str, Any] = Field(
        default_factory=dict, description="Network constructor arguments, e.g. hidden_size"
    )

    @field_validator("features")
    @classmethod
    def _features_are_measured(cls, value: list[str]) -> list[str]:
        unknown = [name for name in value if name not in MEASURED]
        if unknown:
            raise ValueError(f"Features must be Measurement fields {MEASURED}, got {unknown}")
        return value

    @field_validator("target")
    @classmethod
    def _target_is_measured(cls, value: str) -> str:
        if value not in MEASURED:
            raise ValueError(f"The target must be a Measurement field {MEASURED}, got {value!r}")
        return value

    @field_validator("freq")
    @classmethod
    def _valid_freq(cls, value: str | None) -> str | None:
        if value is not None:
            pd.Timedelta(pd.tseries.frequencies.to_offset(value))  # raises on a bad value
        return value

    def step(self) -> timedelta | None:
        """Time between two forecast steps, or ``None`` when ``freq`` is unknown."""
        return None if self.freq is None else pd.Timedelta(self.freq).to_pytimedelta()
