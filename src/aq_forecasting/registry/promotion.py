"""Promote a station model: compare the challenger with the champion, then move the alias.

Both versions forecast the same windows of held-out data (after the later of their
``val_end_timestamp`` tags, so neither has seen it); the windows are built from the
processed station data, gap-free at the models' frequency. Errors are measured in ppm
per horizon, through the registered models themselves (``predict``), and compared with
the persistence baseline ("CO2 stays at its last value").

The challenger becomes ``champion`` when it beats the baseline (``beat_persistence``),
improves the champion's mean MAE by at least ``min_improvement`` and stays under
``max_mae_ppm`` (if set). Without ``apply`` nothing moves: the evaluation is only
recorded as tags on the candidate version, so a person can review it first.
"""

import json
from datetime import UTC, datetime

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from aq_forecasting.registry.forecaster import MODEL_INPUT
from aq_forecasting.registry.schemas import ForecasterSpec

CHAMPION = "champion"


class PromotionRules(BaseModel):
    """Settings of the ``promotion`` config section."""

    candidate: int | None = Field(default=None, description="Version; None = alias challenger")
    eval_start: str | None = Field(
        default=None, description="Start of the evaluation data; None = the later val_end"
    )
    eval_end: str | None = Field(default=None, description="End; None = end of the data")
    stride: int = Field(default=4, gt=0, description="Use every stride-th forecast origin")
    min_improvement: float = Field(
        default=0.02, ge=0, lt=1, description="Required relative MAE gain over the champion"
    )
    beat_persistence: bool = Field(default=True, description="Must beat 'last value' baseline")
    max_mae_ppm: float | None = Field(default=None, gt=0, description="Upper limit of mean MAE")
    apply: bool = Field(default=False, description="False: evaluate and tag only")


class Scores(BaseModel):
    """Errors of one forecaster on the evaluation windows, in ppm."""

    mae_per_horizon: list[float]
    rmse_per_horizon: list[float]

    @property
    def mae(self) -> float:
        """Mean MAE over the horizons."""
        return float(np.mean(self.mae_per_horizon))


class Decision(BaseModel):
    """Outcome of one promotion check."""

    model_name: str
    candidate: str
    champion: str | None
    eval_start: str
    eval_end: str
    windows: int
    candidate_scores: Scores
    champion_scores: Scores | None
    persistence_scores: Scores
    promote: bool
    reasons: list[str]
    applied: bool = False


def scores(forecasts: np.ndarray, truths: np.ndarray) -> Scores:
    """MAE and RMSE per horizon of ``forecasts`` against ``truths`` (windows × horizons)."""
    errors = forecasts - truths
    return Scores(
        mae_per_horizon=np.abs(errors).mean(axis=0).round(3).tolist(),
        rmse_per_horizon=np.sqrt((errors**2).mean(axis=0)).round(3).tolist(),
    )


def _timestamp(value: str, tz) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None and tz is not None:
        return stamp.tz_localize(tz)
    return stamp


def forecast_origins(
    frame: pd.DataFrame, spec: ForecasterSpec, input_length: int, start, end
) -> list[pd.Timestamp]:
    """Times of the last input row of every gap-free window inside [start, end].

    A window needs ``input_length`` input rows and ``output_sequence_length`` target rows,
    consecutive at ``freq`` and with all features and the target present. The input may
    begin before ``start`` (it is history), the targets must lie in [start, end].
    """
    columns = [*spec.features, spec.target]
    grid = frame[columns].sort_index().asfreq(spec.freq)
    valid = grid.notna().all(axis=1).astype(int)
    span = input_length + spec.output_sequence_length
    complete = valid.rolling(span).sum() == span  # True at the last target row
    last_target = complete[complete].index
    step = pd.Timedelta(spec.freq)
    origins = last_target - spec.output_sequence_length * step
    first_target = origins + step
    keep = (first_target >= start) & (last_target <= end)
    return list(origins[keep])


def build_windows(
    frame: pd.DataFrame, spec: ForecasterSpec, origins: list[pd.Timestamp]
) -> tuple[list[pd.DataFrame], np.ndarray, np.ndarray]:
    """Model inputs for ``origins``, the measured targets and the persistence forecasts.

    Each input is what the platform sends (``frame``): the window's step times as index
    and only the model's features; other columns of the processed data are aggregates
    (e.g. ``ICA`` averaged per bucket) and not valid ``Measurement`` values.
    """
    grid = frame[[*spec.features, spec.target]].sort_index().asfreq(spec.freq)
    step = pd.Timedelta(spec.freq)
    windows, truths, persistence = [], [], []
    for origin in origins:
        window = grid.loc[origin - (spec.input_sequence_length - 1) * step : origin]
        future = grid.loc[origin + step : origin + spec.output_sequence_length * step]
        windows.append(window[spec.features].rename_axis("time"))
        truths.append(future[spec.target].to_numpy(dtype=float))
        persistence.append(np.repeat(float(window[spec.target].iloc[-1]), len(future)))
    return windows, np.array(truths), np.array(persistence)


def model_forecasts(model, windows: list[pd.DataFrame]) -> np.ndarray:
    """Forecasts (windows × horizons, ppm) of a registered model, one call per window."""
    return np.array([model.predict(window).iloc[:, 0].to_numpy(dtype=float) for window in windows])


def check_input(name: str, version: str, model) -> None:
    """Refuse a version that does not take the ``frame`` input (registered before it)."""
    found = (model.metadata.metadata or {}).get("model_input")
    if found != MODEL_INPUT:
        raise ValueError(
            f"{name} version {version} takes {found or 'ForecastRequest records'} input, not "
            f"'{MODEL_INPUT}': retrain it (registered before the platform's frame input)"
        )


def resolve_versions(client: MlflowClient, name: str, rules: PromotionRules):
    """Return the candidate version and the champion version (or ``None``)."""
    if rules.candidate is not None:
        candidate = client.get_model_version(name, str(rules.candidate))
    else:
        candidate = client.get_model_version_by_alias(name, "challenger")
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        champion = None
    return candidate, champion


def decide(
    candidate: Scores, champion: Scores | None, persistence: Scores, rules: PromotionRules
) -> tuple[bool, list[str]]:
    """Apply the promotion rules; return the decision and the reasons."""
    reasons, promote = [], True
    if rules.beat_persistence and candidate.mae >= persistence.mae:
        promote = False
        reasons.append(
            f"MAE {candidate.mae:.1f} ppm does not beat persistence {persistence.mae:.1f} ppm"
        )
    if rules.max_mae_ppm is not None and candidate.mae > rules.max_mae_ppm:
        promote = False
        reasons.append(f"MAE {candidate.mae:.1f} ppm above the limit {rules.max_mae_ppm} ppm")
    if champion is not None:
        needed = champion.mae * (1 - rules.min_improvement)
        if candidate.mae > needed:
            promote = False
            reasons.append(
                f"MAE {candidate.mae:.1f} ppm not {rules.min_improvement:.0%} better than "
                f"the champion's {champion.mae:.1f} ppm"
            )
        else:
            reasons.append(f"MAE {candidate.mae:.1f} ppm vs champion {champion.mae:.1f} ppm")
    else:
        reasons.append("no champion yet")
    return promote, reasons


def evaluate_and_promote(name: str, frame: pd.DataFrame, rules: PromotionRules) -> Decision:
    """Compare the candidate with the champion on ``frame`` and move the alias if allowed.

    Args:
        name: Registered model name, e.g. ``aq-co2-UTEC``.
        frame: Processed station data (timestamp index, ``Measurement`` columns).
        rules: Promotion settings.

    Returns:
        The decision; also written as tags on the candidate version.

    Raises:
        ValueError: A version registered before the ``frame`` input, the models disagree
            on horizons or frequency, the evaluation period
            overlaps a model's training or validation data, or it has no complete window.
    """
    client = MlflowClient()
    candidate, champion = resolve_versions(client, name, rules)
    if champion is not None and champion.version == candidate.version:
        champion = None  # re-evaluating the champion: compare with the baseline only
    versions = [v for v in (candidate, champion) if v is not None]
    models = {v.version: mlflow.pyfunc.load_model(f"models:/{name}/{v.version}") for v in versions}
    for version, model in models.items():
        check_input(name, version, model)
    specs = {
        version: ForecasterSpec(**model.metadata.metadata["forecaster_spec"])
        for version, model in models.items()
    }
    spec = specs[candidate.version]
    for other in specs.values():
        if (other.output_sequence_length, other.freq, other.target) != (
            spec.output_sequence_length,
            spec.freq,
            spec.target,
        ):
            raise ValueError("Candidate and champion forecast different horizons or frequencies")

    tz = frame.index.tz
    trained_until = max(_timestamp(v.tags["val_end_timestamp"], tz) for v in versions)
    start = _timestamp(rules.eval_start, tz) if rules.eval_start else trained_until
    if start < trained_until:
        raise ValueError(
            f"eval_start {start} is before {trained_until}, data a model was trained or "
            "validated on"
        )
    end = _timestamp(rules.eval_end, tz) if rules.eval_end else frame.index.max()

    input_length = max(s.input_sequence_length for s in specs.values())
    origins = forecast_origins(frame, spec, input_length, start, end)[:: rules.stride]
    if not origins:
        raise ValueError(f"No complete window between {start} and {end}")

    results: dict[str, Scores] = {}
    truths = persistence = None
    for version, model in models.items():
        windows, truths, persistence = build_windows(frame, specs[version], origins)
        results[version] = scores(model_forecasts(model, windows), truths)
    persistence_scores = scores(persistence, truths)

    champion_scores = results.get(champion.version) if champion else None
    candidate_scores = results[candidate.version]
    promote, reasons = decide(candidate_scores, champion_scores, persistence_scores, rules)
    decision = Decision(
        model_name=name,
        candidate=str(candidate.version),
        champion=str(champion.version) if champion else None,
        eval_start=str(start),
        eval_end=str(end),
        windows=len(origins),
        candidate_scores=candidate_scores,
        champion_scores=champion_scores,
        persistence_scores=persistence_scores,
        promote=promote,
        reasons=reasons,
    )

    now = datetime.now(UTC).isoformat(timespec="seconds")
    tags = {
        "promotion_evaluated_at": now,
        "promotion_eval_window": f"{start} .. {end}, {len(origins)} windows",
        "promotion_mae_ppm": f"{decision.candidate_scores.mae:.3f}",
        "promotion_mae_per_horizon": json.dumps(decision.candidate_scores.mae_per_horizon),
        "promotion_persistence_mae_ppm": f"{persistence_scores.mae:.3f}",
        "promotion_compared_to": decision.champion or "none",
        "promotion_decision": ("promote" if promote else "keep") + ": " + "; ".join(reasons),
    }
    if promote and rules.apply:
        client.set_registered_model_alias(name, CHAMPION, candidate.version)
        tags.update({"promoted_at": now, "promoted_from": decision.champion or "none"})
        decision.applied = True
    for key, value in tags.items():
        client.set_model_version_tag(name, candidate.version, key, value)
    return decision
