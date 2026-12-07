---
name: eval-check
description: Checklist when a model, its training/evaluation data, features, prompts, configs or thresholds change - pinned versions, leakage-free splits, per-subgroup metrics against thresholds, committed report. Use for any model change, retraining, threshold tuning or model comparison.
---

# Evaluation check

Report each step as PASS, FAIL (with numbers) or SKIPPED (with reason).

## 1. What is being evaluated is pinned
- Model by tag **and** digest or weights hash; code by commit.
- Datasets by version **and** hash; each dataset has a datasheet (source, licence, generation, known biases).
- Configs, prompts, feature pipelines and thresholds by version (and SHA-256 where they are files).
- If the representation changed (embedding model, feature extractor, normalisation, preprocessing): old and new vectors/features are never mixed; the index or feature store is recomputed.

## 2. The split cannot leak
This project (forecasting, INV-1): fixed UTC cut-offs `preprocessing.train_end` < `val_end` (test = after); scalers fitted on train only; windows never cross a split or a time gap (`aq_forecasting.data.prepare_data`, `make_windows`); features use only past values (lags, `shift(1)` rolling). Tuning uses validation R² only, never the test split. Known caveat: the IQR cleaning bounds are computed over the whole station period (see the datasheet).
- Forecasting: temporal split or rolling origin; no feature uses data after the cut-off.
- Computer vision: grouped by subject, scene or camera; near-duplicates in one split only.
- Satellite imagery: spatially blocked tiles (no neighbouring tiles across splits); season and sensor coverage stated.
- Evaluation data is synthetic or licensed; no real personal data.

## 3. Metrics against thresholds
- Metrics and thresholds come from a measured baseline, not from expectations. Each threshold is a setting with a documented default.
- **Report per subgroup, not only overall**, with a minimum per group:
  This project: **per forecast horizon** (1–12 steps; `test_metrics_per_horizon.csv`) and **per station** (train each station with `--station`); always against the **persistence baseline** (skill score > 0 required). Useful extra regimes: occupied vs unoccupied hours, weekday vs weekend. Abstention: count the refusal codes of `main.py` (`outputs/forecasts/*_refused.json`). Output checks: the share of forecasts with `within_bounds = false`. Latency: seconds per epoch and per forecast on a laptop CPU and on a Colab GPU.
- Abstention is measured: how often the system says "insufficient"/"out of distribution", and whether it is right to.
- Output verification in code is measured (share of outputs that fail the code checks).
- Latency and cost on the **target hardware** are recorded.
- If an LLM or model judge is used: it differs from the model under test, and its agreement with human labels is reported.

## 4. Report and records
- This project: the run report is written to `outputs/runs/{STATION}_{time}/` (git-ignored). Copy `summary.json`, `test_metrics_per_horizon.csv` and `config.yaml` to `reports/eval/{STATION}/latest/`, append one row to `reports/eval/history.csv`, and fill the evaluation table of `docs/model-card.md`. The checkpoint's hashes (`config_hash`, `representation_hash`, `data_hash`, `weights_hash`, `git_commit`) identify the run.
- A committed `latest` report with: run id, date, commit, model/data/config versions and hashes, settings, per-suite and per-subgroup results, pass/fail, deltas against the previous run, failure examples (synthetic only), the exact reproduction command, and a sign-off section.
- One row appended to the history file.
- Model card updated (evaluation, limitations, resources); risk register updated if a risk changed.
- Report the result plainly, including regressions and groups below their minimum.
