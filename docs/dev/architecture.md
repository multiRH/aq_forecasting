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
    CLI[python main.py] --> consolidate --> prepare --> optuna --> train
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
| `train` | `train.main(config)` | `data.data_path` | `visualization.plot_dir/`, MLflow run |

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
- Known violations of these rules in the moved code (H2, H3, M5) are listed in
  [design](design.md#known-issues-and-improvements).
