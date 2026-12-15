# Current Artifact Index

This folder contains the active, presentation-facing outputs for the industrial boiler temperature forecasting project. Older active artifacts from the previous flat tree were moved to `../legacy/pre_current_refactor/`; archived forecasting runs remain under `../history/`. Stage 0 and Stage 1 currently preserve evidence promoted from the latest reliable pre-refactor artifacts, because those stages were not rerun after the staged output-tree refactor.

## Stage 0 - Preprocessing

Path: `stage_0_preprocessing/`

- `reports/`: data preparation, target profiling, scaling, smoothing, differencing, stationarity, and correlation reports.
- `tables/pre_forecasting_summary/`: compact CSV tables used to support the preprocessing discussion.
- `plots/`: exploratory, reduced-subset, and pre-forecasting target diagnostic plots.
- Current source: promoted from `../legacy/pre_current_refactor/`.

## Stage 1 - MLP Screening At One Step

Path: `stage_1_screening/`

- Purpose: run the assignment-style MLP over all 72 preprocessing candidates at a `1step` horizon.
- `forecasting/`: full forecast CSVs and MLP training history when enabled.
- `reports/forecasting/`: experiment plan, candidate selection, model comparison, and MLP notes.
- `tables/forecasting_summary/`: screening metrics and selected-candidate tables.
- `plots/forecasting/`: ranking plots plus useful training loss and learning-curve diagnostics.
- Current source: promoted from archived run `../history/20260430T014551_standard-real-mlp-1step-review_dc82a37d/`.

## Stage 2 - Horizon Impact Baseline

Path: `stage_2_horizon_impact/`

- `stage_2_baseline_1step_top3/`: baseline MLP on the best candidate per granularity at `1step`.
- `stage_2_baseline_3min_top3/`: the same baseline MLP candidates at the project `3min` horizon.
- `comparison/`: offline comparison plots and CSVs for the same candidates across horizons.

## Stage 3 - Advanced 3-Minute Models

Path: `stage_3_advanced_models/`

- `univariate_mlp/`: first runnable Stage 3 model family. It compares two-hidden-layer NeuralForecast MLP variants at the 3-minute horizon. Because the parent folder already names the model family, its reports, forecast CSVs, and plots are written directly under `univariate_mlp/reports/`, `univariate_mlp/forecasting/`, and `univariate_mlp/plots/`.
- `univariate_arima/`: official Stage 3 ARIMA family. It uses rolling 3-minute-ahead ARIMA forecasts on the selected preprocessing candidates, including a rolling persistence baseline. The stage preserves and resumes existing ARIMA CSV outputs because these runs are long and should not discard partial evidence.
- `univariate_exponential_smoothing/`: official Stage 3 exponential-smoothing family. It uses rolling 3-minute-ahead SES/Holt alpha-beta grids plus optimized StatsForecast reference models and a rolling persistence baseline.
- `univariate_lstm/`: final Stage 3 univariate family. It compares one-layer and two-layer NeuralForecast LSTM variants at the 3-minute horizon with encoder and decoder widths matched to each candidate lookback.
- `model_comparison/`: final offline review folder created after all Stage 3 univariate model families have run; it compares best metrics per model family and granularity, then records the candidate selected for multivariate analysis.

## Stage 4 - Multivariate 3-Minute Models

Path: `stage_4_multivariate_models/`

- `multivariate_lstm/`: first runnable Stage 4 model family. It carries forward only `1min_d1_smooth_none` and tests whether historical exogenous variables improve the final 3-minute forecast.
- `arimax/`: second runnable Stage 4 model family. It carries forward only `1min_d1_smooth_none` and uses shifted historical exogenous regressors to avoid future-data leakage.

## Stage 5 - Persistence Replay

Path: `stage_5_replay/`

- `forecasts.csv`: issue time, target time and the forecast in ?C.
- `replay.csv`: one row per minute, with the matched forecast, reading, residual and availability status.
- `report.md` and `manifest.json`: coverage, errors and reproducibility details.
- `synthetic_demo/` and `model_comparison/`: optional runs using fictional sensor data.

## Legacy Follow-Up

Review `../legacy/pre_current_refactor/` after this migration. Files that still help the project story should be promoted into one of the staged folders above; files that do not help should be excluded from Git commits or removed intentionally.
