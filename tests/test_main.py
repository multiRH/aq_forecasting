import pandas as pd
import pytest
import yaml

import main as cli
from aq_forecasting.utils.config import ConfigHandler


class FakeLogger:
    def __init__(self, name="main", level=None):
        self.name, self.level, self.records = name, level, []

    def _log(self, level, msg, *args):
        self.records.append((level, msg % args if args else msg))

    def info(self, msg, *args):
        self._log("info", msg, *args)

    def error(self, msg, *args):
        self._log("error", msg, *args)

    def exception(self, msg, *args):
        self._log("exception", msg, *args)


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "pipeline": {"steps": ["prepare"]},
                "prepare": {
                    "stations": ["AAA"],
                    "consolidated_dir": str(tmp_path / "consolidated"),
                    "processed_dir": str(tmp_path / "processed"),
                },
                "data": {"station": "AAA"},
                "logging": {"level": "INFO", "name": "test", "progress": True},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def fake_logger(monkeypatch):
    monkeypatch.setattr(cli, "LoggerHandler", FakeLogger)


def write_consolidated(frame, directory, station):
    directory.mkdir(parents=True, exist_ok=True)
    frame.reset_index().to_csv(directory / f"{station}.csv", sep=";", index=False)


def test_parse_args_splits_pipeline_options_from_config_overrides():
    args, rest = cli.parse_args(["--steps", "prepare", "optuna", "--station", "PGB"])
    assert args.steps == ["prepare", "optuna"]
    assert args.config == cli.DEFAULT_CONFIG
    assert rest == ["--station", "PGB"]


def test_parse_args_rejects_unknown_step():
    with pytest.raises(SystemExit):
        cli.parse_args(["--steps", "deploy"])


def test_resolve_steps_prefers_cli_then_config_then_default(config_file):
    config = ConfigHandler(str(config_file), argv=[])
    assert cli.resolve_steps(["train"], config) == ["train"]
    assert cli.resolve_steps(None, config) == ["prepare"]
    config.update("pipeline.steps", None)
    assert cli.resolve_steps(None, config) == cli.DEFAULT_STEPS
    config.update("pipeline.steps", ["nope"])
    with pytest.raises(ValueError, match="Unknown pipeline steps"):
        cli.resolve_steps(None, config)


def test_setup_logging_uses_config_level(config_file, fake_logger):
    config = ConfigHandler(str(config_file), argv=["--logging.level", "debug"])
    logger = cli.setup_logging(config)
    assert (logger.name, logger.level) == ("test", 10)
    config.update("logging.level", "LOUD")
    with pytest.raises(ValueError, match="Unknown logging.level"):
        cli.setup_logging(config)


def test_prepare_station_writes_processed_and_feature_files(tmp_path, station_frame):
    frame = station_frame.copy()
    frame.iloc[10:12, 0] = float("nan")  # short gap
    frame.iloc[40:44, 3] = float("nan")  # medium gap
    write_consolidated(frame, tmp_path / "in", "AAA")

    nan_counts, features = cli.prepare_station("AAA", str(tmp_path / "in"), str(tmp_path / "out"))

    for name in ["AAA_processed", "AAA_processed_features"]:
        assert (tmp_path / "out" / f"{name}.csv").is_file()
        assert (tmp_path / "out" / f"{name}.parquet").is_file()
    assert list(nan_counts.columns) == ["raw", "outliers", "short_gaps", "medium_gaps"]
    assert nan_counts.loc["TEM", "short_gaps"] <= nan_counts.loc["TEM", "outliers"]
    assert {"CO2_lag1", "hour_sin1", "is_weekend"} <= set(features.columns)
    assert not features.isna().any().any()
    saved = pd.read_parquet(tmp_path / "out" / "AAA_processed_features.parquet")
    assert saved.shape == features.shape


def test_run_prepare_skips_failing_stations(tmp_path, station_frame, config_file):
    config = ConfigHandler(str(config_file), argv=[])
    config.update("prepare.stations", ["AAA", "MISSING"])
    write_consolidated(station_frame, tmp_path / "consolidated", "AAA")
    logger = FakeLogger()
    assert cli.run_prepare(config, logger) == ["AAA"]
    assert any(level == "error" and "MISSING" in msg for level, msg in logger.records)


def test_run_prepare_fails_when_no_station_prepared(tmp_path, config_file):
    (tmp_path / "consolidated").mkdir()
    config = ConfigHandler(str(config_file), argv=[])
    with pytest.raises(RuntimeError, match="No station could be prepared"):
        cli.run_prepare(config, FakeLogger())


def test_run_prepare_explains_a_missing_input_folder(tmp_path, config_file):
    config = ConfigHandler(str(config_file), argv=[])
    with pytest.raises(FileNotFoundError, match="--prepare.consolidated_dir"):
        cli.run_prepare(config, FakeLogger())
    assert not (tmp_path / "processed").exists()  # nothing created on failure


def test_run_consolidate_reports_failure(monkeypatch, config_file):
    import aq_forecasting.datautils.consolidate_air_station_files as consolidate

    monkeypatch.setattr(consolidate, "consolidate_station_data", lambda s, i, o: s == "AAA")
    config = ConfigHandler(str(config_file), argv=[])
    assert cli.run_consolidate(config, FakeLogger()) == ["AAA"]
    config.update("prepare.stations", ["BBB"])
    with pytest.raises(RuntimeError):
        cli.run_consolidate(config, FakeLogger())


def test_run_optuna_and_train_pass_the_config(monkeypatch, config_file):
    from aq_forecasting.training import hyperparameter_optuna, train

    seen = []
    monkeypatch.setattr(
        hyperparameter_optuna, "main", lambda config: seen.append(("optuna", config))
    )
    monkeypatch.setattr(train, "main", lambda config: seen.append(("train", config)))
    config = ConfigHandler(str(config_file), argv=[])
    cli.run_optuna(config, FakeLogger())
    cli.run_train(config, FakeLogger())
    assert seen == [("optuna", config), ("train", config)]


def test_main_runs_steps_in_order_with_overrides(monkeypatch, config_file, fake_logger):
    calls = []
    monkeypatch.setitem(cli.RUNNERS, "prepare", lambda c, log: calls.append(("prepare", c)))
    monkeypatch.setitem(cli.RUNNERS, "optuna", lambda c, log: calls.append(("optuna", c)))
    code = cli.main(
        ["--config", str(config_file), "--steps", "optuna", "prepare", "--station", "PGB"]
    )
    assert code == 0
    assert [name for name, _ in calls] == ["optuna", "prepare"]
    assert calls[0][1].get("data.station") == "PGB"


def test_main_returns_1_when_a_step_fails(monkeypatch, config_file, fake_logger):
    def boom(config, logger):
        raise RuntimeError("boom")

    monkeypatch.setitem(cli.RUNNERS, "prepare", boom)
    assert cli.main(["--config", str(config_file)]) == 1


def test_progress_bar_can_be_disabled(config_file):
    config = ConfigHandler(str(config_file), argv=["--logging.progress", "false"])
    assert cli.progress_enabled(config) is False
    assert cli.progress_enabled(ConfigHandler(str(config_file), argv=[])) is True
    assert cli.progress([1, 2], "x", "item", enabled=False).disable


def test_main_shows_pipeline_progress(monkeypatch, config_file, fake_logger, capsys):
    monkeypatch.setitem(cli.RUNNERS, "prepare", lambda c, log: None)
    assert cli.main(["--config", str(config_file)]) == 0
    assert "Pipeline" in capsys.readouterr().err
    assert cli.main(["--config", str(config_file), "--logging.progress", "false"]) == 0
    assert "Pipeline" not in capsys.readouterr().err


def test_run_prepare_shows_station_progress(tmp_path, station_frame, config_file, capsys):
    write_consolidated(station_frame, tmp_path / "consolidated", "AAA")
    cli.run_prepare(ConfigHandler(str(config_file), argv=[]), FakeLogger())
    assert "prepare" in capsys.readouterr().err


def test_progress_logging_routes_console_handlers_through_tqdm():
    import logging

    logger = logging.getLogger("aq_test_progress")
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    try:
        with cli.progress_logging(True):
            assert handler not in logger.handlers  # replaced by tqdm's handler
        assert handler in logger.handlers  # restored afterwards
        with cli.progress_logging(False):
            assert handler in logger.handlers
    finally:
        logger.removeHandler(handler)


def test_prepare_step_loggers_imports_step_modules(monkeypatch):
    created, imported = [], []
    monkeypatch.setattr(cli.importlib, "import_module", imported.append)
    monkeypatch.setattr(cli, "LoggerHandler", lambda name, level: created.append((name, level)))
    cli.prepare_step_loggers(["prepare", "optuna"], 20)
    assert "aq_forecasting.datautils.cleaning" in imported
    assert created == [
        ("aq_forecasting.training.hyperparameter_optuna", 20),
        ("aq_forecasting.utils.mlflow_handler", 20),
    ]
