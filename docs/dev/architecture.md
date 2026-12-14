# Architecture

`aq_forecasting` turns raw indoor air-quality station exports into multi-step CO2
forecasts. The [design](design.md) page has the diagrams, the module origins and
the known issues; this page is the short map.

## Layers

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Entry point (application) | `main.py` in the repository root | CLI, config loading, logging, step order; not part of the package |
| Configuration | `utils.config.ConfigHandler`, `configs/config.yaml` | YAML settings, `--best-params`, `--section.key` overrides |
| Data | `datautils.consolidate_air_station_files`, `cleaning`, `features`, `station_processing` | Merge exports, clean, impute gaps, generate features |
| Model input | `datautils.preprocessing` | Temporal split, train-only scaling, sequences, DataLoaders |
| Models | `modelzoo.lstm`, `modelzoo.model_factory` | `BaseLSTM`, `AttentionLSTM`, `EarlyStopping` |
| Training | `training.hyperparameter_optuna`, `training.train` | Optuna search; training, test evaluation, artifacts |
| Evaluation and output | `evaluation.metrics`, `utils.visualization`, `utils.mlflow_handler`, `utils.logging` | Metrics per horizon, plots, MLflow tracking, log files |
| Exploration | `datautils.exploration`, `air_quality_analysis`, `reporting`, `notebooks/` | EDA plots and PDF reports |

```mermaid
flowchart LR
    CLI[python main.py] --> consolidate --> prepare --> optuna --> train --> promote --> publish
    consolidate -. "{station}.csv" .-> prepare
    prepare -. "_processed_features.parquet" .-> optuna
    optuna -. "best params" .-> train
```

## Steps

| Step | Calls | Reads | Writes |
| --- | --- | --- | --- |
| `consolidate` | `consolidate_station_data` | `prepare.raw_dir` | `prepare.consolidated_dir/{station}.csv` |
| `prepare` | `main.py::prepare_station` → `cleaning.*`, `features.generate_features` | `prepare.consolidated_dir` | `prepare.processed_dir/{station}_processed[_features].{csv,parquet}` |
| `optuna` | `hyperparameter_optuna.main(config)` | `data.data_path` | `optuna.output_dir/{station}/`, study database |
| `train` | `train.main(config)` | `data.data_path` | `visualization.plot_dir/`, MLflow run, new version (alias `challenger`) |
| `promote` | `main.py::run_promote` → `registry.promotion.evaluate_and_promote` | `data.data_path`, the registered versions | `promotion_*` tags; alias `champion` if `promotion.apply` |
| `publish` | `main.py::run_publish` → `registry.publish.publish_version` | one version on this run's server | a new version on `publish.target_uri`, alias `publish.alias` |

`prepare` runs for every station in `prepare.stations`; `optuna` and `train` run for
`data.station` (`--station` on the command line).

## Data rules

- Split by fixed timestamps: train ≤ `train_end_timestamp` < validation ≤
  `val_end_timestamp` < test. Scalers are fitted on the training split only.
- Features use past values only (lags, `shift(1)` rolling statistics).
- Station data and run outputs stay outside version control (`data/`, `plots/`,
  `optuna_results/`, `artifacts/`, `mlruns/`, `mlartifacts/` are git-ignored).

## Tracking

`main.py` gives `optuna` and `train` an MLflow tracking server: a local one on
`127.0.0.1:5000` that it reuses or starts, or the one in `mlflow.tracking_uri` (e.g. the
cloud server) (metadata in `mlruns/mlflow.db`, artifacts in `mlartifacts/`); see
[usage](usage.md#mlflow-tracking-server).

**Model registry** (`aq_forecasting.registry`). `train` registers each trained model as
a new version of **one registered model per station**, `mlflow.registry.model_name`
(default `aq-co2-{station}`), and gives it the alias `mlflow.registry.alias` (default
`challenger`). A version is self-contained: an MLflow *pyfunc* (`CO2Forecaster`) that
holds the network (weights and how to rebuild it), the scaler fitted on the training
split and the settings (`ForecasterSpec`, also stored as model metadata
`forecaster_spec`), plus the package code (`code_paths`) and pinned requirements.

**Contract with the platform.** The platform (`multiRH/mrh_services`) serves several
projects, so the split is by ownership:

- **The platform** owns what is the same for every project: the forecaster's HTTP
  endpoints and its `ForecastRequest` / `ForecastResponse`, the model metadata
  `forecaster_spec` it reads as `ModelSpec` (features, window, horizon, `freq`), model
  names (`aq-{target}-{station}`), the aliases `challenger` / `champion`, the tags it
  passes on, and the base image. This project follows it and checks it in CI.
- **This project** owns its data and model (`aq_forecasting.registry.schemas`, pydantic):

| Model | What it is |
| --- | --- |
| `Measurement` | One reading of a station: `timestamp`, `TEM` (°C), `HUM` (%, 0–100), `VOC` (index), `CO2` (ppm), `ICA`; missing values are `None`. The platform's `projects/aq/project.yaml` declares the same fields, units and ranges |
| `ForecasterSpec` | Network type and arguments, features, target, window lengths, `freq` |

The model takes the platform's project-neutral **`frame` input** (`MODEL_INPUT=frame`):
a DataFrame with the step times as index (oldest first, `freq` apart, no gaps) and one
column per feature. The signature (one double column per feature) lets MLflow refuse a
missing feature and put the columns in training order; the model then checks the window
length, the gaps and every row against `Measurement`. The output is one column named
after the target, indexed by the forecast times. The model metadata `model_input:
frame` marks the convention; the `promote` step refuses older versions (they took a list
of request records).

```python
model = mlflow.pyfunc.load_model("models:/aq-co2-UTEC@champion")
window = frame[["TEM", "HUM", "VOC"]].iloc[-36:]   # DatetimeIndex, 15 min apart
model.predict(window)["CO2"]                      # 12 values in ppm, indexed by time
```

Lineage tags on each version: `model_key` (the legacy name with the hyperparameters,
used by `training.force_retrain: false` to reuse a version), `station`, `model_type`,
`git_commit`, `package_version`, `data_path`, `data_start`, `data_end`, `data_rows`,
`train_end_timestamp`, `val_end_timestamp`. MLflow stages ("Production") are no longer
used: promotion moves the alias `champion` to the version that is served, so the
platform loads `@champion` and needs no redeploy.

**Promotion** (`promote` step, `aq_forecasting.registry.promotion`). The candidate
(alias `challenger`, or `promotion.candidate`) and the champion forecast the same
windows of held-out data: from the later `val_end_timestamp` tag of the two (an earlier
`promotion.eval_start` is refused) to the end of `data.data_path`. Windows are gap-free
at the models' `freq` (unlike the training sequences, H2), every `promotion.stride`-th
origin, built as the platform's `frame` inputs and run through the registered models, so the
errors are in ppm (unlike the training metrics, H1). Rules (`PromotionRules`): beat the
persistence baseline ("CO2 stays at its last value"), improve the champion's mean MAE by
`min_improvement`, stay under `max_mae_ppm`. The result (`Decision`) is logged and
written as `promotion_*` tags on the candidate; only with `promotion.apply: true` is the
alias moved (tags `promoted_at`, `promoted_from`).

**Two servers** (`publish` step, `aq_forecasting.registry.publish`). The local server
(started by `main.py`, `mlruns/` + `mlartifacts/` relative to the working directory) keeps
all experiments, about 26 MB per training run (plots, data copies, the model). The
platform's server keeps only published versions: `publish_version` downloads one version
(`publish.version`, or the local `challenger`), logs the folder to a run in the
experiment `publish_<model>` on `publish.target_uri` through an explicit `MlflowClient`
(the caller's tracking URI and active experiment stay untouched) and registers it there
with the alias `publish.alias`. Lineage tags are copied, `promotion_*` tags are not (they
describe a decision on the source server), and `source_tracking_uri`,
`source_model_version`, `source_run_id`, `published_at` are added. Promotion then runs
against the platform (`--mlflow.tracking_uri`), where the forecaster resolves `@champion`.

```mermaid
flowchart LR
    subgraph local[Local MLflow]
        runs[runs, plots, data copies] --- versions[aq-co2-UTEC v1..vN]
    end
    subgraph platform[Platform MLflow]
        published[aq-co2-UTEC v1..vM] --> champion["@champion"]
    end
    versions -- "publish (~1 MB)" --> published
    champion --> forecaster[platform forecaster]
```

**Serving image** (`Dockerfile`, workflow `forecaster-image.yml`). The platform
(`mrh_services`) runs one generic forecaster server per project; a project with its own
libraries builds its image `FROM` the platform's `mrh-services-forecaster` (MLflow,
pandas, pydantic) and adds them. `ghcr.io/multirh/aq-forecasting-forecaster` adds the
`serve` dependency group (PyTorch CPU, scikit-learn, numpy) exported from `uv.lock` with
hashes, so models run with the versions they were trained with (the scaler is pickled).
It holds no model and no aq_forecasting code: `registry.versions.forecaster_model` is the
single definition of what a registered model contains, including the package code
(`code_paths`). CI builds the base image from `mrh_services` at a pinned commit, builds
this image and, inside it without network, sends a platform `ForecastRequest` through the
platform's own generic server code (`Forecaster`, `model_input="frame"`) to a model saved
by `save_forecaster` (`scripts/forecaster_image_smoke.py --platform`); it pushes
`:<commit>` from `main` only. A change on either side of the contract fails there.
- Known violations of these rules in the moved code (H2, H3, M5) are listed in
  [design](design.md#known-issues-and-improvements).
