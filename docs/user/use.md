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

## Everything at once

```bash
uv run python main.py --steps prepare optuna train --station UTEC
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
