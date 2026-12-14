# Use

Everything runs with one command, `uv run python main.py`, typed in the terminal inside
the `aq_forecasting` folder (see [Install](setup.md)). Its settings live in one
file, `configs/config.yaml`; you can change them there or on the command line.

!!! warning "Early version"
    The forecasting steps work, but the review listed in the
    [design page](../dev/design.md#known-issues-and-improvements) found
    problems that affect the quality numbers (for example, scores are not yet in
    ppm). Treat results as experimental.

## 1. Put your data in place

Create a folder `data/air/consolidated` inside the `aq_forecasting` folder and put
one file per station in it, named after the station (for example `UTEC.csv`),
with a `Timestamp` column and the columns `TEM`, `HUM`, `VOC`, `CO2`, separated by
`;`. The `data` folder is never uploaded to GitHub.

If you only have the raw exports of the stations, put them in
`data/air/raw` and run step 0 first:

```bash
uv run python main.py --steps consolidate
```

## 2. Prepare the data

```bash
uv run python main.py --steps prepare
```

This cleans the readings (removes impossible values, fills short gaps) and adds
calendar and history information. Results go to `data/air/processed`.

## 3. Find good model settings

```bash
uv run python main.py --steps optuna --station UTEC --optuna.n_trials 20
```

The tool tries 20 combinations of model settings for station `UTEC` and keeps the
best ones in `optuna_results/UTEC/`. More trials take longer but usually find
better settings.

## 4. Train and test the model

```bash
uv run python main.py --steps train --station UTEC
```

The tool trains the model on the older data, tests it on the most recent data,
and saves plots of forecast against measurement in `plots/`.

## Where runs and models are kept

The `optuna` and `train` steps record every run (settings, scores, plots) and the
trained models with **MLflow**. You do not need to set anything up: the tool starts
a small MLflow server on your computer for the run (the first start takes up to a
minute) and stops it at the end. Everything stays in two folders:

- `mlruns/`: the list of runs and models (`mlflow.db`) and the server log;
- `mlartifacts/`: the model files and plots.

Two things to keep in mind:

- **Always run the tool from the project folder.** The two folders are created where
  you start it; started from another folder, it keeps a second, separate history there.
- **Include both folders in your computer's backup.** They hold the only copy of your
  experiments (they are not saved in git, and not sent to the platform).

To browse them in your web browser, keep the server running after the run and open
<http://127.0.0.1:5000>:

```bash
uv run python main.py --steps train --station UTEC --mlflow.server.keep_running true
```

If your team gave you the address of a shared MLflow server, add
`--mlflow.tracking_uri https://...` to the command (and put `MLFLOW_TRACKING_USERNAME`
and `MLFLOW_TRACKING_PASSWORD` in a file named `.env` in the project folder); runs then
go there instead. Add `--mlflow.enabled false` to run without MLflow.

Each trained model is saved as a new **version** of the station's model, named
`aq-co2-<station>` (e.g. `aq-co2-UTEC`), and marked `challenger`: a candidate. The
model that is used for forecasts is marked `champion`. Moving that mark is a deliberate
step after comparing the two: see the next section.

## 5. Choose the model used for forecasts

```bash
uv run python main.py --steps promote --station UTEC                         # compare only
uv run python main.py --steps promote --station UTEC --promotion.apply true  # and switch
```

The tool lets the new model (`challenger`) and the current one (`champion`) forecast
the same recent data that neither has learned from, and compares their errors in ppm
for each step ahead, also with the simplest guess "CO2 stays as it is". It prints a
table and a decision. The new model becomes `champion` only if it beats that simple
guess and is clearly better than the current one (by 2 % by default), and only when
you add `--promotion.apply true`. The comparison is also saved with the model (in the
MLflow web page: *Models* → the model → the version → *Tags*).

## 6. Send the model to the platform

Your experiments stay on your computer; the platform only receives the model you
choose, about 1 MB: its trained weights, the scaler and its settings, with a note of
where it came from (not the plots or the data). Ask your team for the platform's
MLflow address and put the user name and password in `.env` (`MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD`). Then:

```bash
# send the local challenger (add --publish.version 7 for another version)
uv run python main.py --steps publish --station UTEC --publish.target_uri https://mlflow.example.org
# choose it as the platform's champion
uv run python main.py --steps promote --station UTEC --mlflow.tracking_uri https://mlflow.example.org --promotion.apply true
```

On the platform the model gets its own version number (e.g. your version 7 may become
version 3 there); the tags `source_model_version` and `source_run_id` point back to your
version. The platform uses the new `champion` from its next forecast on, without a restart.

## Everything at once

```bash
uv run python main.py --steps prepare optuna train promote --station UTEC
```

While it runs, progress bars show which step is running and how many stations or
trials are done (add `--logging.progress false` to hide them). Run
`uv run python main.py --help` to see all options. Each run writes a log file
to `artifacts/`; if something fails, the last lines of that file say why.

## Reading the results

- The forecast is a best estimate, not a guarantee; it is less certain the
  further ahead it looks.
- Compare it with what you see on the station. If they differ a lot, check the
  sensor and the [disclaimer](disclaimer.md).
