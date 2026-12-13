# Design

This page describes how the pipeline is put together after moving the legacy
`aq_edge` code and notebooks into the `aq_forecasting` package. The moved code is
**unchanged** apart from import paths; known problems are listed at the end and
will be fixed in separate changes.

## Goals and constraints

- `src/aq_forecasting` is a self-contained library that can be packaged and
  published; the application entry point `main.py` lives in the repository root.
- One command runs the pipeline end to end; one YAML file holds every setting, and
  any setting can be overridden on the command line.
- The notebooks keep their role (exploration, plots) but contain no function
  definitions: they import from the package, so code exists once.
- Station data and run outputs stay outside version control.
- Behaviour of the moved code is preserved until each known issue is fixed and tested.

## Package structure

```mermaid
flowchart TB
    main["main.py (repository root)<br/>CLI, steps, logging"]
    subgraph utils
        config["config.py<br/>ConfigHandler"]
        log["logging.py<br/>LoggerHandler"]
        mlf["mlflow_handler.py<br/>MLflowHandler"]
        viz["visualization.py<br/>forecast and data plots"]
    end
    subgraph datautils
        cons["consolidate_air_station_files.py"]
        clean["cleaning.py<br/>outliers, gaps"]
        feat["features.py<br/>generate_features"]
        prep["preprocessing.py<br/>split, scale, sequences"]
        sp["station_processing.py<br/>resample, impute, merge"]
        expl["exploration.py · air_quality_analysis.py · reporting.py"]
    end
    subgraph training
        hpo["hyperparameter_optuna.py"]
        train["train.py"]
    end
    subgraph modelzoo
        lstm["lstm.py<br/>BaseLSTM, AttentionLSTM"]
        mf["model_factory.py<br/>EarlyStopping"]
    end
    metrics["evaluation/metrics.py"]

    main --> config & log
    main --> cons & clean & feat
    main --> hpo & train
    hpo --> prep & lstm & mf & mlf
    train --> prep & lstm & mf & metrics & viz & mlf
    nb[["notebooks/*.ipynb"]] -.-> clean & feat & expl & sp & viz & cons
```

| Module | Origin |
| --- | --- |
| `main.py` (repository root) | new: the only new code; an application outside the package |
| `datautils/cleaning.py`, `features.py`, `exploration.py` | `data_processing.ipynb` |
| `datautils/station_processing.py`, `utils/visualization.py::plot_dataframes` | `notebooks/create_datasets.ipynb` |
| `training/hyperparameter_optuna.py` | root `hyperparameter_optuna.py` (`main(config=None)`) |
| `training/train.py` | root `main.py` (body wrapped in `main(config=None)`) |
| `datautils/*`, `modelzoo/*`, `evaluation/*`, `utils/*` (others) | `aq_edge` package |

Two functions keep their original name in different modules: `plot_dataframes`
(matplotlib, `exploration.py`; plotly + HTML, `visualization.py`) and
`plot_distributions` (one frame in `exploration.py`; all stations in
`air_quality_analysis.py`).

## Command-line flow

```mermaid
sequenceDiagram
    actor U as User
    participant M as main.py
    participant C as ConfigHandler
    participant L as LoggerHandler
    participant S as Step runner
    U->>M: python main.py --steps prepare optuna --station PGB
    M->>M: parse_args: --config, --steps (rest = overrides)
    M->>C: ConfigHandler(config, argv=overrides)
    C->>C: load YAML, apply --best-params, then CLI overrides
    M->>L: setup_logging(logging.level, logging.name)
    loop each step
        M->>S: RUNNERS[step](config, logger)
        S-->>M: done / exception
    end
    M-->>U: exit code 0 (all steps done) or 1 (a step failed)
```

Settings precedence, lowest to highest: YAML file → Optuna results
(`--best-params`) → command-line `--section.key VALUE` (values parsed as YAML).

## Pipeline steps

```mermaid
flowchart LR
    raw[(raw exports<br/>csv, xlsx)] -->|consolidate| cons[("{station}.csv")]
    cons -->|prepare| proc[("{station}_processed")]
    proc --> feat[("{station}_processed_features")]
    feat -->|optuna| best[(best_params, trials,<br/>study .db)]
    feat -->|train| model[(weights, scaler,<br/>metrics, plots)]
    best -. "--best-params<br/>(see known issue H6)" .-> model
```

### `prepare` (per station)

```mermaid
flowchart TB
    a["read {station}.csv"] --> b["resample to prepare.freq (mean)"]
    b --> c["process_outliers<br/>negative and 1.5×IQR → NaN"]
    c --> d["gaps ≤ max_short<br/>time interpolation"]
    d --> e["gaps ≤ max_medium<br/>linear regression on window samples each side"]
    e --> f["save _processed.csv/.parquet"]
    f --> g["generate_features<br/>hour/weekday harmonics, lags, shift(1) rolling, dropna"]
    g --> h["save _processed_features.csv/.parquet"]
```

### `optuna` and `train`

```mermaid
flowchart TB
    d["features parquet<br/>data.features + data.target"] --> s["split_data<br/>train ≤ train_end < val ≤ val_end < test"]
    s --> sc["scale_data<br/>fit on train only"]
    sc --> q["create_sequences<br/>input_sequence_length → output_sequence_length"]
    q --> dl["DataLoaders"]
    dl --> o{"step"}
    o -->|optuna| t["per trial: suggest params → train with pruning,<br/>early stopping, best weights → val R²"]
    t --> r["best_params_{station}.json, trials csv,<br/>config_best_params yaml"]
    o -->|train| tr["train with early stopping and ReduceLROnPlateau"]
    tr --> ev["test loss, metrics per horizon, plots"]
    ev --> ar["artifacts + optional MLflow run / registry"]
```

## Configuration

`configs/config.yaml` sections: `pipeline` (default steps), `prepare` (stations,
directories, resampling and gap settings), `data` (station, features, target,
feature file), `preprocessing` (window lengths, split timestamps, scaler), `model`,
`training`, `device`, `visualization`, `mlflow`, `optuna` (trials, storage,
search space) and `logging`. Paths are relative to the working directory.

## Logging and outputs

- `LoggerHandler` writes to the console and to `artifacts/<module>_<time>.log` in the
  repository root; the level comes from `logging.level`.
- Run outputs (`plots/`, `optuna_results/`, `artifacts/`, `mlruns/`) and data are
  git-ignored.

## Known issues and improvements

Found in a review of the moved code; **not fixed** in this change. IDs are used in
tests (`xfail`) and future PRs.

| ID | Severity | Issue | Effect |
| --- | --- | --- | --- |
| H1 | high | Test loss, RMSE/MAE/MAPE computed on scaled CO2 | Metrics not in ppm; MAPE meaningless |
| H2 | high | `create_sequences` slices by row; rows dropped at gaps | Windows span missing hours; horizons distorted |
| H3 | high | IQR bounds over the whole series, applied to CO2 | Test data leaks into cleaning; real peaks removed |
| H4 | high | `train.py` early stopping does not restore best weights | Last-epoch model evaluated and saved |
| H5 | high | `preprocessing.scaler_type` not passed to `prepare_data` | Scaler setting ignored in training |
| H6 | high | Optuna writes flat JSON; `--best-params` expects `best_parameters` | Tuned parameters cannot be applied |
| H7 | high | CO2 history not among the input features | Forecasts without the strongest predictor |
| M1 | medium | Forecast plots use split index, not output timestamps | Plots shifted by the input length |
| M2 | medium | R² pooled over horizons (curves and Optuna objective) | Long horizons under-weighted |
| M3 | medium | Optuna ignores `device.use_cuda` | Tuning and training on different devices |
| M4 | medium | `BatchNorm1d` with a last batch of 1 (AttentionLSTM) | A trial can crash the study |
| M5 | medium | Gaps imputed from both sides before the split | Test targets partly synthetic |
| M6 | medium | `ConfigHandler(argv=None)` parses `sys.argv` | Fails in notebooks and pytest; pass `argv=[]` |
| M7 | medium | Timestamp fallback parser never runs (`errors='coerce'`) | Rows silently dropped |
| M8 | medium | EDA/report code reads `df['Timestamp']`, `'Temp.'`, `'Hum.'` | `KeyError`; variables missing |
| M9 | medium | `fillna(method=...)` in `station_processing` | `TypeError` on pandas 3 |
| M10 | medium | Registry name ignores most hyperparameters; deprecated stages | Stale model reused. *Partly fixed (PR #9): one registered model per station with aliases, no stages; the reuse key (tag `model_key`) still ignores most hyperparameters* |
| M11 | medium | `load_dotenv(override=True)` | Overrides MLflow URI set by Colab |
| M12 | medium | Logger per module at import, deletes other logs, duplicated console lines | Lost logs, side effects |
| M13 | medium | `warnings.filterwarnings('ignore')` at import | Deprecations hidden process-wide |
| M14 | medium | `consolidate_station_data` logs unreadable files but still returns success | A station can be written with most rows missing (seen: MHH with 1 row when `openpyxl` was absent) |
| L1–L9 | low | Fixed attention heads, dropout with 1 layer, Optuna storage/direction/pruner settings ignored, wrong `last_epoch`, bare `except`, temp-file plot logging, parquet without index, notebook plots wrong frame, no shuffling/seeding | See the PR description |

Recommended next steps: one shared training loop for `train` and `optuna`; gap-
and split-aware windowing with tests; metrics per horizon in ppm against a
persistence baseline; logging configured once in `main.py`; then remove the lint
exemption of the moved modules.
