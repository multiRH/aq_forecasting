# Architecture

## Pipeline

```mermaid
flowchart LR
    raw[Station exports<br/>xlsx / csv] --> cons[Consolidate<br/>per station]
    cons --> clean[Clean and<br/>build features]
    clean --> split[Temporal split<br/>train / val / test]
    split --> win[Scale on train,<br/>gap-free windows]
    win --> train[Train LSTM<br/>early stopping]
    train --> eval[Evaluate per horizon<br/>vs persistence]
    train --> ckpt[(Checkpoint<br/>+ hashes)]
    ckpt --> fc[Forecast latest window<br/>or refuse]
```

The configuration (one YAML file) selects the station, the features
(`TEM`, `HUM`, `VOC`), the target (`CO2`), the window lengths (36 input steps →
12 output steps in the legacy set-up), the split timestamps, the scaler
(`standard`, `minmax`, `robust`), the model (`BaseLSTM` or `AttentionLSTM`) and
the training settings (early stopping, ReduceLROnPlateau, gradient clipping).
Hyperparameters are tuned with Optuna on the validation R².

## Legacy modules (`aq_edge`, to be ported)

| Module | Role |
| --- | --- |
| `datautils/consolidate_air_station_files.py` | Merge raw station exports into one series per station |
| `datautils/preprocessing.py` | `prepare_data`: load, split by timestamp, scale, `create_sequences`, data loaders |
| `modelzoo/lstm.py`, `modelzoo/model_factory.py` | `BaseLSTM`, `AttentionLSTM`, `ModelFactory`, `EarlyStopping` |
| `evaluation/metrics.py` | `calculate_horizon_metrics`: metrics per forecast horizon |
| `utils/config.py`, `utils/logging.py` | Configuration and logging handlers |
| `utils/mlflow_handler.py` | Optional MLflow tracking |
| `utils/visualization.py`, `datautils/reporting.py` | Plots and reports |
| `main.py`, `hyperparameter_optuna.py` | Training/evaluation and tuning entry points |

## Target design

| Part | Responsibility |
| --- | --- |
| `aq_forecasting.data` | `prepare_data`, `make_windows`: split, train-only scaling, gap-free windows |
| `aq_forecasting.forecast` | `latest_window`, `features_from_raw`: validated input for a forecast |
| `helpers.Tracker` | Optional MLflow tracking (config, metrics, report files only) |
| `scripts/prepare_data.py`, `scripts/train.py` | Data preparation and per-station training (`--station`) |
| `main.py` | Forecast, or a refusal code in `outputs/forecasts/*_refused.json` |

### Invariants

These are guarded by release-blocking tests (marker `safety`):

- **No leakage (INV-1).** Fixed UTC cut-offs `train_end` < `val_end`, test after;
  scalers fitted on the training split only; windows never cross a split boundary or
  a time gap; features use only past values (lags, `shift(1)` rolling statistics).
  Tuning uses the validation split only, never the test split.
- **Valid forecast input (INV-4).** A forecast uses only a complete, contiguous,
  latest window with the same feature configuration as the checkpoint; cleaning
  bounds are stored in the checkpoint.

### Data and outputs

- Station data stays **outside the repository**; paths come from the configuration.
- Run outputs: `outputs/runs/{STATION}_{time}/` (git-ignored). Committed summaries:
  `reports/eval/{STATION}/latest/` and one row per run in `reports/eval/history.csv`.
- Checkpoints carry `config_hash`, `representation_hash`, `data_hash`,
  `weights_hash` and `git_commit`.
- Evaluation is reported per horizon and per station, always against the
  persistence baseline (skill score > 0 required).
