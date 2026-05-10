# Experiment Plan

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Raw input cadence: `5s`.
- Modeled aggregation levels: `raw`, `30s`, `1min`.

## Chronological Splits
- Train: `80%` of rows.
- Test: `20%` of rows.
- Test remains strictly after train in time order.

## Preparation Candidates
- Scaling method: `standard` fitted on train only.
- Differentiation orders tested: `0, 1, 2`.
- Default train-only smoothing windows tested: `none`.
- Per-granularity smoothing windows: `{"raw": ["none", "30s"], "30s": ["none", "1min"], "1min": ["none", "2min"]}`.
- Preprocessing candidate count: `18` before MLP learning-rate expansion.
- MLP training run count: `72` because each preprocessing candidate is tested with four learning rates.
- Learning rate is a model hyperparameter, not part of the preprocessing candidate identity.
- Test forecasts are written for every run so reports can be rebuilt without retraining.

## MLP Rules
- Lookback window: `3min`.
- Forecast horizon: `3min`.
- This run uses a common real-time horizon: `3min`.
- At that horizon, forecast steps are: raw=36, 30s=6, 1min=3.
- Input features: target lags only.
- Hidden architecture: single hidden layer.
- Engine: `neuralforecast`.
- Activation: `relu`.
- Optimizer: `adam`.
- Learning-rate grid: `[0.0001, 0.001, 0.005, 0.01]`.
- Minimum training steps: `5000`.
- Maximum training steps: `7500`.
- Accelerator: `gpu`.
- Windows batch size: `4096`.
- DataLoader workers: `0`.
- DataLoader pin memory: `True`.
- Comparison mode: `stage_3_univariate_exponential_smoothing_3min`.