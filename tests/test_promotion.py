"""Tests for aq_forecasting.registry.promotion and the promote step (synthetic data)."""

from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from mlflow import MlflowClient
from sklearn.preprocessing import StandardScaler

import main as cli
from aq_forecasting.registry import promotion
from aq_forecasting.registry.forecaster import build_network
from aq_forecasting.registry.promotion import PromotionRules, Scores
from aq_forecasting.registry.schemas import ForecasterSpec
from aq_forecasting.registry.versions import register_forecaster

FEATURES = ["TEM", "HUM", "VOC"]
VAL_END = "2025-07-05 00:00:00"


@pytest.fixture
def spec():
    return ForecasterSpec(
        model_type="BaseLSTM",
        model_kwargs={"hidden_size": 4, "num_layers": 1, "dropout": 0.0},
        features=FEATURES,
        target="CO2",
        input_sequence_length=8,
        output_sequence_length=4,
        freq="15min",
    )


def register(name, spec, frame, seed, val_end=VAL_END):
    """Register an (untrained) forecaster as a new version with the alias challenger."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(frame[[*FEATURES, "CO2"]])
    with mlflow.start_run():
        return register_forecaster(
            name, spec, build_network(spec).eval(), scaler, tags={"val_end_timestamp": val_end}
        )


def scores(mean):
    return Scores(mae_per_horizon=[mean] * 4, rmse_per_horizon=[mean] * 4)


@pytest.mark.parametrize(
    ("candidate", "champion", "rules", "promote"),
    [
        (10, None, {}, True),  # first model, beats persistence (20)
        (25, None, {}, False),  # worse than persistence
        (25, None, {"beat_persistence": False}, True),
        (10, 10.1, {}, False),  # less than 2 % better than the champion
        (9.5, 10, {}, True),
        (9.5, 10, {"max_mae_ppm": 9}, False),
    ],
)
def test_decide_applies_the_rules(candidate, champion, rules, promote):
    champion_scores = None if champion is None else scores(champion)
    decision, reasons = promotion.decide(
        scores(candidate), champion_scores, scores(20), PromotionRules(**rules)
    )
    assert decision is promote
    assert reasons


def test_forecast_origins_skip_gaps_and_stay_in_the_period(spec, station_frame):
    frame = station_frame.drop(station_frame.index[100:103])  # a 45-minute gap
    start = pd.Timestamp("2025-07-02", tz=None)
    end = pd.Timestamp("2025-07-03", tz=None)
    origins = promotion.forecast_origins(frame, spec, 8, start, end)
    step = pd.Timedelta("15min")
    gap_start, gap_end = station_frame.index[100], station_frame.index[102]
    for origin in origins:
        first_input, last_target = origin - 7 * step, origin + 4 * step
        assert origin + step >= start and last_target <= end
        assert not (first_input <= gap_end and last_target >= gap_start)
    # targets in [Jul 2, Jul 3]: origins Jul 1 23:45 .. Jul 2 23:00 (94), minus the 14 whose
    # window touches the gap (Jul 2 01:00-01:30)
    assert len(origins) == 94 - 14


def test_build_windows_returns_platform_frames_targets_and_persistence(spec, station_frame):
    origin = station_frame.index[50]
    processed = station_frame.assign(ICA=1.5)  # averaged per bucket by the prepare step
    [window], truths, persistence = promotion.build_windows(processed, spec, [origin])
    assert list(window.columns) == spec.features  # ICA and the target are not inputs
    assert len(window) == 8 and window.index[-1] == origin and window.index.name == "time"
    np.testing.assert_allclose(truths[0], station_frame["CO2"].iloc[51:55])
    np.testing.assert_allclose(persistence[0], [station_frame["CO2"].iloc[50]] * 4)


def test_versions_registered_before_the_frame_input_are_refused():
    old = SimpleNamespace(metadata=SimpleNamespace(metadata={"forecaster_spec": {}}))
    with pytest.raises(ValueError, match="retrain"):
        promotion.check_input("aq-co2-OLD", "3", old)
    new = SimpleNamespace(metadata=SimpleNamespace(metadata={"model_input": "frame"}))
    promotion.check_input("aq-co2-NEW", "4", new)


def test_evaluate_tags_without_moving_the_alias_unless_applied(tracking, spec, station_frame):
    name = "aq-co2-PROMO"
    register(name, spec, station_frame, seed=0)
    rules = PromotionRules(beat_persistence=False, stride=8)
    client = MlflowClient()

    dry = promotion.evaluate_and_promote(name, station_frame, rules)
    assert dry.promote and not dry.applied and dry.champion is None
    assert dry.windows > 0
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, "champion")
    assert client.get_model_version(name, "1").tags["promotion_decision"].startswith("promote")

    first = promotion.evaluate_and_promote(
        name, station_frame, rules.model_copy(update={"apply": True})
    )
    assert first.applied
    assert str(client.get_model_version_by_alias(name, "champion").version) == "1"

    register(name, spec, station_frame, seed=1)  # version 2, the new challenger
    second = promotion.evaluate_and_promote(
        name, station_frame, rules.model_copy(update={"apply": True, "min_improvement": 0})
    )
    assert second.candidate == "2" and second.champion == "1"
    assert second.champion_scores is not None
    expected = second.candidate_scores.mae <= second.champion_scores.mae
    assert second.applied is expected
    champion = client.get_model_version_by_alias(name, "champion").version
    assert str(champion) == ("2" if expected else "1")
    tags = client.get_model_version(name, "2").tags
    assert tags["promotion_compared_to"] == "1"
    assert ("promoted_from" in tags) is expected


def test_evaluation_refuses_data_a_model_was_validated_on(tracking, spec, station_frame):
    name = "aq-co2-LEAK"
    register(name, spec, station_frame, seed=0)
    rules = PromotionRules(eval_start="2025-07-03 00:00:00")
    with pytest.raises(ValueError, match="trained or validated on"):
        promotion.evaluate_and_promote(name, station_frame, rules)


def test_promote_step_runs_from_main(tracking, spec, station_frame, monkeypatch):
    name = "aq-co2-STEP"
    register(name, spec, station_frame, seed=0)
    data_path = tracking / "STEP.parquet"
    station_frame.to_parquet(data_path)
    config_path = tracking / "promote.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {"station": "STEP", "data_path": str(data_path)},
                "logging": {"level": "INFO", "name": "test", "progress": False},
                "mlflow": {
                    "enabled": True,
                    "tracking_uri": mlflow.get_tracking_uri(),  # no server is started
                    "registry": {"model_name": "aq-co2-{station}"},
                },
                "promotion": {"beat_persistence": False, "stride": 8, "apply": True},
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["--config", str(config_path), "--steps", "promote"]) == 0
    assert str(MlflowClient().get_model_version_by_alias(name, "champion").version) == "1"
