"""Command-line entry point of the aq_forecasting pipeline (application, not part of the package).

Runs the pipeline steps with the settings of a YAML file (default
``configs/config.yaml``); any setting can be overridden on the command line::

    uv run python main.py                                  # steps from pipeline.steps
    uv run python main.py --steps prepare                  # data preparation only
    uv run python main.py --steps optuna --station PGB --optuna.n_trials 20
    uv run python main.py --steps train --best-params optuna_results/PGB/best.json

Steps, in pipeline order:

- ``consolidate``: merge the raw station exports into ``{station}.csv`` per station.
- ``prepare``: resample, clean outliers, fill short and medium gaps, generate features
  and save ``{station}_processed[_features].{csv,parquet}``.
- ``optuna``: hyperparameter search for ``data.station``.
- ``train``: train and evaluate one model for ``data.station``.

Progress bars: one for the steps, one per station in ``consolidate`` and ``prepare``,
and Optuna's own bar over the trials. ``--logging.progress false`` turns them off.

MLflow: ``optuna`` and ``train`` log to the local MLflow server on ``http://127.0.0.1:5000``,
reused if one is running, otherwise started for the run: run and model metadata in
``mlruns/mlflow.db`` (SQLite), artifacts in ``mlartifacts/`` (settings ``mlflow.server.*``).
``MLFLOW_TRACKING_URI`` is set to it for the run; a value already in the environment is
ignored. Only ``--mlflow.tracking_uri URL`` selects another server (e.g. the cloud server).
``--mlflow.enabled false`` turns tracking off.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values, find_dotenv, load_dotenv
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from aq_forecasting.utils.config import ConfigHandler
from aq_forecasting.utils.logging import LoggerHandler

DEFAULT_CONFIG = "configs/config.yaml"
STEPS = ("consolidate", "prepare", "optuna", "train", "promote", "publish")
DEFAULT_STEPS = ["prepare", "optuna"]

# Package modules each step needs. They are imported before the progress bars start so
# that their console loggers exist and can be routed through tqdm (see progress_logging).
STEP_MODULES = {
    "consolidate": ["aq_forecasting.datautils.consolidate_air_station_files"],
    "prepare": ["aq_forecasting.datautils.cleaning", "aq_forecasting.datautils.features"],
    "optuna": ["aq_forecasting.training.hyperparameter_optuna"],
    "train": ["aq_forecasting.training.train"],
    "promote": ["aq_forecasting.registry.promotion"],
    "publish": ["aq_forecasting.registry.publish"],
}
# Loggers that the steps' code creates with LoggerHandler(__name__) only when it runs.
STEP_RUNTIME_LOGGERS = {
    "optuna": [
        "aq_forecasting.training.hyperparameter_optuna",
        "aq_forecasting.utils.mlflow_handler",
    ],
    "train": ["aq_forecasting.training.train", "aq_forecasting.utils.mlflow_handler"],
}
# Steps that log to MLflow, and the defaults of the local tracking server (mlflow.server.*).
MLFLOW_STEPS = {"optuna", "train", "promote", "publish"}
MLFLOW_SERVER_DEFAULTS = {
    "host": "127.0.0.1",
    "port": 5000,
    "backend_store_uri": "sqlite:///mlruns/mlflow.db",
    "artifacts_destination": "mlartifacts",
    "log_file": "mlruns/server.log",
    "start_timeout": 120,
    "keep_running": False,
}


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse the pipeline options; return them and the remaining config overrides."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Run the aq_forecasting pipeline steps with a YAML configuration.",
        epilog=(
            "Any configuration value can be overridden with --<section>.<key> VALUE, "
            "e.g. --data.station PGB (or --station PGB), --optuna.n_trials 20, "
            "--logging.level DEBUG. --best-params FILE applies Optuna results."
        ),
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG, help=f"YAML file (default: {DEFAULT_CONFIG})"
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEPS,
        default=None,
        help="steps to run, in the order given (default: pipeline.steps of the config)",
    )
    return parser.parse_known_args(argv)


def log_level(config: ConfigHandler) -> int:
    """Return the numeric level of ``logging.level`` (default INFO)."""
    level_name = str(config.get("logging.level", "INFO")).upper()
    level = logging.getLevelName(level_name)
    if not isinstance(level, int):
        raise ValueError(f"Unknown logging.level {level_name!r}")
    return level


def setup_logging(config: ConfigHandler) -> LoggerHandler:
    """Create the pipeline logger with the level and name of the ``logging`` section."""
    return LoggerHandler(config.get("logging.name", "main"), level=log_level(config))


def progress_enabled(config: ConfigHandler) -> bool:
    """Return whether progress bars are shown (``logging.progress``, default true)."""
    return bool(config.get("logging.progress", True))


def configure_plots(config: ConfigHandler) -> None:
    """Draw plots off-screen unless ``visualization.show_plots`` is true.

    The moved training code calls ``plt.show()`` after each plot; with an interactive
    backend that opens a window and waits until it is closed. Plots are still saved
    (``visualization.save_plots``) and logged to MLflow.
    """
    if not config.get("visualization.show_plots", False):
        import matplotlib

        matplotlib.use("Agg")


def progress(
    items: Iterable, desc: str, unit: str, enabled: bool = True, position: int = 0
) -> tqdm:
    """Return a tqdm progress bar over ``items`` (a no-op wrapper when disabled)."""
    return tqdm(
        items,
        desc=desc,
        unit=unit,
        disable=not enabled,
        position=position,
        leave=position == 0,
        dynamic_ncols=True,
    )


def console_loggers() -> list[logging.Logger]:
    """Return every existing logger that has a console handler (root included)."""
    loggers = [logging.getLogger()] + [
        logging.getLogger(name) for name in list(logging.root.manager.loggerDict)
    ]
    return [lg for lg in loggers if any(isinstance(h, logging.StreamHandler) for h in lg.handlers)]


def prepare_step_loggers(steps: list[str], level: int) -> None:
    """Import the steps' modules and create their loggers before the progress bars start."""
    for step in steps:
        for module in STEP_MODULES[step]:
            importlib.import_module(module)
        for name in STEP_RUNTIME_LOGGERS.get(step, []):
            LoggerHandler(name, level=level)


@contextmanager
def progress_logging(enabled: bool) -> Iterator[None]:
    """Route console log lines through tqdm so they do not break the progress bars."""
    if not enabled:
        yield
        return
    with logging_redirect_tqdm(loggers=console_loggers()):
        yield


def resolve_steps(requested: list[str] | None, config: ConfigHandler) -> list[str]:
    """Return the steps to run: the CLI list, else ``pipeline.steps``, else the default."""
    steps = list(requested or config.get("pipeline.steps") or DEFAULT_STEPS)
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"Unknown pipeline steps {unknown}; choose from {list(STEPS)}")
    return steps


def run_consolidate(config: ConfigHandler, logger: LoggerHandler) -> list[str]:
    """Merge the raw exports of each station in ``prepare.stations``."""
    from aq_forecasting.datautils.consolidate_air_station_files import consolidate_station_data

    stations = config.get("prepare.stations", [])
    raw_dir = config.get("prepare.raw_dir")
    output_dir = config.get("prepare.consolidated_dir")
    done = []
    bar = progress(stations, "consolidate", "station", progress_enabled(config), position=1)
    for station in bar:
        bar.set_postfix_str(station)
        if consolidate_station_data(station, raw_dir, output_dir):
            done.append(station)
    logger.info("Consolidated %d/%d stations: %s", len(done), len(stations), done)
    if not done:
        raise RuntimeError(f"No station could be consolidated from {raw_dir!r}")
    return done


def prepare_station(
    station: str,
    consolidated_dir: str,
    processed_dir: str,
    freq: str = "15min",
    max_short: int = 2,
    max_medium: int = 4,
    window: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean one station and generate its features (steps of ``data_processing.ipynb``).

    Writes ``{station}_processed.{csv,parquet}`` and
    ``{station}_processed_features.{csv,parquet}`` to ``processed_dir``.

    Returns:
        The NaN counts per processing stage and the feature table.
    """
    from aq_forecasting.datautils.cleaning import (
        fill_short_gaps,
        impute_medium_gaps,
        mask_gaps,
        process_outliers,
    )
    from aq_forecasting.datautils.features import generate_features

    os.makedirs(processed_dir, exist_ok=True)
    filepath = os.path.join(consolidated_dir, f"{station}.csv")
    df = pd.read_csv(filepath, delimiter=";", parse_dates=["Timestamp"], index_col="Timestamp")
    raw = df.resample(pd.Timedelta(freq)).mean()

    no_outlier = process_outliers(raw)
    short_gap_mask = mask_gaps(no_outlier, min_len=0, max_len=max_short)
    no_gap_short = no_outlier.where(~short_gap_mask, fill_short_gaps(no_outlier, max_len=max_short))
    medium_gap_mask = mask_gaps(no_outlier, min_len=max_short, max_len=max_medium)
    no_gap_medium = impute_medium_gaps(no_gap_short, medium_gap_mask, window=window)

    base = os.path.join(processed_dir, f"{station}_processed")
    no_gap_medium.to_csv(f"{base}.csv")
    no_gap_medium.to_parquet(f"{base}.parquet")

    features = generate_features(no_gap_medium)
    features.to_csv(f"{base}_features.csv")
    features.to_parquet(f"{base}_features.parquet")

    nan_counts = pd.DataFrame(
        {
            "raw": raw.isna().sum(),
            "outliers": no_outlier.isna().sum(),
            "short_gaps": no_gap_short.isna().sum(),
            "medium_gaps": no_gap_medium.isna().sum(),
        }
    )
    return nan_counts, features


def run_prepare(config: ConfigHandler, logger: LoggerHandler) -> list[str]:
    """Prepare every station in ``prepare.stations``; skip (and log) stations that fail."""
    section = config.get_section("prepare")
    consolidated_dir = section.get("consolidated_dir", "")
    if not os.path.isdir(consolidated_dir):
        raise FileNotFoundError(
            f"Input folder {os.path.abspath(consolidated_dir)!r} does not exist. Put the "
            "{station}.csv files there, run the 'consolidate' step first, or point to another "
            "folder with --prepare.consolidated_dir PATH."
        )
    done = []
    stations = section.get("stations", [])
    bar = progress(stations, "prepare", "station", progress_enabled(config), position=1)
    for station in bar:
        bar.set_postfix_str(station)
        try:
            nan_counts, features = prepare_station(
                station,
                consolidated_dir=section["consolidated_dir"],
                processed_dir=section["processed_dir"],
                freq=section.get("freq", "15min"),
                max_short=section.get("max_short", 2),
                max_medium=section.get("max_medium", 4),
                window=section.get("window", 16),
            )
        except (OSError, KeyError, ValueError) as error:
            logger.error("Station %s: preparation failed: %s", station, error)
            continue
        logger.info("Station %s: NaN values per stage:\n%s", station, nan_counts.to_string())
        logger.info("Station %s: features %s saved", station, features.shape)
        done.append(station)
    if not done:
        raise RuntimeError("No station could be prepared; check prepare.consolidated_dir")
    return done


def run_optuna(config: ConfigHandler, logger: LoggerHandler) -> None:
    """Run the Optuna hyperparameter search for ``data.station``."""
    from aq_forecasting.training import hyperparameter_optuna

    logger.info("Optuna search for station %s", config.get("data.station"))
    hyperparameter_optuna.main(config)


def run_train(config: ConfigHandler, logger: LoggerHandler) -> None:
    """Train and evaluate the model for ``data.station``."""
    from aq_forecasting.training import train

    logger.info("Training for station %s", config.get("data.station"))
    train.main(config)


def run_promote(config: ConfigHandler, logger: LoggerHandler) -> bool:
    """Compare the challenger of ``data.station`` with its champion; move the alias if allowed.

    Settings: the ``promotion`` section (:class:`PromotionRules`). Without
    ``promotion.apply`` the evaluation is only logged and tagged on the candidate version.
    Returns whether the alias ``champion`` was moved.
    """
    from aq_forecasting.registry.promotion import PromotionRules, evaluate_and_promote

    station = config.get("data.station")
    name = config.get("mlflow.registry.model_name", "aq-co2-{station}").format(station=station)
    data_path = config.get("data.data_path").format(station=station)
    rules = PromotionRules(**config.get_section("promotion"))
    logger.info("Promotion check for %s on %s (apply=%s)", name, data_path, rules.apply)

    decision = evaluate_and_promote(name, pd.read_parquet(data_path), rules, station)
    horizons = range(1, len(decision.candidate_scores.mae_per_horizon) + 1)
    logger.info(
        "Evaluation %s .. %s, %d windows", decision.eval_start, decision.eval_end, decision.windows
    )
    rows = [("candidate v" + decision.candidate, decision.candidate_scores)]
    if decision.champion_scores is not None:
        rows.append(("champion v" + str(decision.champion), decision.champion_scores))
    rows.append(("persistence", decision.persistence_scores))
    logger.info("MAE ppm per horizon %s", " ".join(f"h{h:<5}" for h in horizons))
    for label, result in rows:
        values = " ".join(f"{value:<6.1f}" for value in result.mae_per_horizon)
        logger.info("%-14s mean %6.1f | %s", label, result.mae, values)
    verdict = "promote" if decision.promote else "keep the current champion"
    logger.info("Decision: %s (%s)", verdict, "; ".join(decision.reasons))
    if decision.applied:
        logger.info("Alias champion moved to %s version %s", name, decision.candidate)
    elif decision.promote:
        logger.info("Not applied: rerun with --promotion.apply true to move the alias")
    return decision.applied


def run_publish(config: ConfigHandler, logger: LoggerHandler) -> str:
    """Copy one version of ``data.station``'s model to the platform's MLflow server.

    The source is the tracking server of this run (the local one unless
    ``mlflow.tracking_uri`` is set); the target is ``publish.target_uri``. Credentials
    for the target come from ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``
    (environment or ``.env``). Returns the version number on the target.
    """
    import mlflow

    from aq_forecasting.registry.publish import PublishSettings, publish_version

    settings = PublishSettings(**config.get_section("publish"))
    if not settings.target_uri:
        raise ValueError(
            "Set publish.target_uri, e.g. --publish.target_uri https://mlflow.<domain>"
        )
    load_dotenv(find_dotenv(usecwd=True), override=False)  # credentials; keeps the local URI
    station = config.get("data.station")
    name = config.get("mlflow.registry.model_name", "aq-co2-{station}").format(station=station)
    source = mlflow.get_tracking_uri()
    which = f"version {settings.version}" if settings.version else "the challenger"
    logger.info("Publishing %s of %s from %s to %s", which, name, source, settings.target_uri)
    result = publish_version(name, source, settings.target_uri, settings)
    logger.info(
        "Published %s version %s as version %s on %s (alias %s); promote it there with "
        "--steps promote --mlflow.tracking_uri %s",
        name,
        result.source_version,
        result.target_version,
        result.target_uri,
        result.alias,
        result.target_uri,
    )
    return result.target_version


def mlflow_server_healthy(url: str, timeout: float = 2.0) -> bool:
    """Return whether an MLflow server answers ``GET {url}/health`` with status 200."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def start_mlflow_server(settings: dict, keep_running: bool) -> subprocess.Popen:
    """Start ``mlflow server`` in the background with ``settings`` (see MLFLOW_SERVER_DEFAULTS).

    Creates the folders of the SQLite store and the log file. A server that keeps running
    after the pipeline gets its own process group, so Ctrl+C in the terminal does not stop it.
    """
    store = str(settings["backend_store_uri"])
    if store.startswith("sqlite:///"):
        Path(store.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(settings["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "mlflow", "server",
        "--host", str(settings["host"]),
        "--port", str(settings["port"]),
        "--workers", "1",
        "--backend-store-uri", store,
        "--artifacts-destination", str(settings["artifacts_destination"]),
        "--serve-artifacts",
    ]  # fmt: skip
    options: dict = {"start_new_session": True}
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        options = {"creationflags": flags | (subprocess.DETACHED_PROCESS if keep_running else 0)}
    with log_path.open("ab") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **options)


def stop_process_tree(process: subprocess.Popen, timeout: float = 15) -> None:
    """Stop ``process`` and its children (``mlflow server`` runs its web server as a child)."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False
        )
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()


@contextmanager
def tracking_uri(url: str, previous: str | None) -> Iterator[None]:
    """Set ``MLFLOW_TRACKING_URI`` to ``url`` (read by MLflowHandler), then restore it."""
    os.environ["MLFLOW_TRACKING_URI"] = url
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = previous


@contextmanager
def mlflow_tracking(
    config: ConfigHandler, steps: list[str], logger: LoggerHandler
) -> Iterator[None]:
    """Provide an MLflow tracking server for the steps that log to MLflow.

    The server is ``mlflow.tracking_uri`` when set (a remote server, e.g. the cloud one),
    otherwise the local one at ``mlflow.server.host:port``: reused when it is running, else
    started here and stopped at the end unless ``mlflow.server.keep_running`` is true.
    ``MLFLOW_TRACKING_URI`` is set to that server for the run (an earlier value in the
    environment is ignored and restored afterwards).
    """
    if not MLFLOW_STEPS.intersection(steps) or not config.get("mlflow.enabled", True):
        yield
        return
    previous = os.environ.get("MLFLOW_TRACKING_URI")
    if previous:
        logger.info("Ignoring MLFLOW_TRACKING_URI=%s from the environment", previous)
    dotenv_file = find_dotenv(usecwd=True)
    if dotenv_file and dotenv_values(dotenv_file).get("MLFLOW_TRACKING_URI"):
        # MLflowHandler reloads .env with override=True (known issue M11) and would use it.
        logger.warning(
            "%s sets MLFLOW_TRACKING_URI, which overrides the server chosen here; remove it "
            "and use --mlflow.tracking_uri for a remote server",
            dotenv_file,
        )

    remote = config.get("mlflow.tracking_uri")
    if remote:
        logger.info("MLflow tracking server %s (mlflow.tracking_uri)", remote)
        with tracking_uri(str(remote), previous):
            yield
        return

    settings = {**MLFLOW_SERVER_DEFAULTS, **(config.get("mlflow.server") or {})}
    url = f"http://{settings['host']}:{settings['port']}"
    keep_running = bool(settings["keep_running"])
    process = None
    if mlflow_server_healthy(url):
        logger.info("MLflow tracking server %s (already running)", url)
    else:
        logger.info(
            "Starting the local MLflow server %s: metadata %s, artifacts %s, log %s",
            url, settings["backend_store_uri"], settings["artifacts_destination"],
            settings["log_file"],
        )  # fmt: skip
        process = start_mlflow_server(settings, keep_running)
        deadline = time.monotonic() + float(settings["start_timeout"])
        while not mlflow_server_healthy(url):
            if process.poll() is not None or time.monotonic() > deadline:
                stop_process_tree(process)
                raise RuntimeError(
                    f"The MLflow server did not start at {url}; see {settings['log_file']}"
                )
            time.sleep(1)
        logger.info("MLflow tracking server %s started (pid %d)", url, process.pid)

    try:
        with tracking_uri(url, previous):
            yield
    finally:
        if process is not None and not keep_running:
            stop_process_tree(process)
            logger.info(
                "MLflow server stopped; runs and models stay in %s and %s",
                settings["backend_store_uri"], settings["artifacts_destination"],
            )  # fmt: skip
        elif process is not None:
            logger.info("MLflow server keeps running at %s (pid %d)", url, process.pid)


RUNNERS: dict[str, Callable[[ConfigHandler, LoggerHandler], object]] = {
    "consolidate": run_consolidate,
    "prepare": run_prepare,
    "optuna": run_optuna,
    "train": run_train,
    "promote": run_promote,
    "publish": run_publish,
}


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline; return the process exit code."""
    args, overrides = parse_args(sys.argv[1:] if argv is None else argv)
    config = ConfigHandler(args.config, argv=overrides)
    logger = setup_logging(config)
    steps = resolve_steps(args.steps, config)
    logger.info("Config %s, steps %s", args.config, steps)
    show = progress_enabled(config)
    configure_plots(config)
    prepare_step_loggers(steps, log_level(config))
    try:
        with mlflow_tracking(config, steps, logger), progress_logging(show):
            bar = progress(steps, "Pipeline", "step", show)
            for step in bar:
                bar.set_postfix_str(step)
                logger.info("Step %s: start", step)
                try:
                    RUNNERS[step](config, logger)
                except Exception:
                    logger.exception("Step %s failed", step)
                    return 1
                logger.info("Step %s: done", step)
    except RuntimeError as error:  # the MLflow server could not be started
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
