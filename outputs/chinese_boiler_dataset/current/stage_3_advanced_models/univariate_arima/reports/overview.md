# Forecasting Evaluation

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Modeled granularities: `raw, 30s, 1min`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- A `1step` horizon is evaluated across the whole test split; it is one row ahead per timestamp, not a single forecast point.
- Because row duration differs by granularity, raw, 30s, and 1min one-step metrics should not be treated as the same real-time horizon.

## Implemented Models
| Model Label | Status | Granularity Count | Report Path |
|---|---|---|---|
| Univariate ARIMA | evaluated | 3 | models/univariate_arima.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | Univariate ARIMA | 0.283 | 0.351 | 0.846 | rolling_horizon / ARIMA(4,0,4) |
| test | 30s | Univariate ARIMA | 0.318 | 0.384 | 0.808 | rolling_horizon / ARIMA(1,0,1) |
| test | raw | Univariate ARIMA | 0.320 | 0.404 | 0.793 | rolling_horizon / ARIMA(2,0,2) |