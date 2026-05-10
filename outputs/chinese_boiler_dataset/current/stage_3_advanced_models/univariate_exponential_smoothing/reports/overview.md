# Forecasting Evaluation

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Modeled granularities: `raw, 30s, 1min`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- This run uses a common real-time horizon: `3min`.
- At that horizon, forecast steps are: raw=36, 30s=6, 1min=3.

## Implemented Models
| Model Label | Status | Granularity Count | Report Path |
|---|---|---|---|
| Univariate Exponential Smoothing | evaluated | 3 | models/univariate_exponential_smoothing.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | Univariate Exponential Smoothing | 0.302 | 0.377 | 0.823 | rolling_horizon / persistence / alpha=nan beta=nan |
| test | 30s | Univariate Exponential Smoothing | 0.322 | 0.393 | 0.799 | rolling_horizon / persistence / alpha=nan beta=nan |
| test | raw | Univariate Exponential Smoothing | 0.328 | 0.418 | 0.778 | rolling_horizon / persistence / alpha=nan beta=nan |