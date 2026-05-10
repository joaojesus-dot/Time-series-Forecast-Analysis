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
| Univariate ARIMA | evaluated | 3 | models/univariate_arima.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | Univariate ARIMA | 0.283 | 0.351 | 0.846 | rolling_horizon / ARIMA(4,0,4) |
| test | 30s | Univariate ARIMA | 0.321 | 0.383 | 0.809 | rolling_horizon / ARIMA(3,0,2) |
| test | raw | Univariate ARIMA | 0.321 | 0.404 | 0.793 | rolling_horizon / ARIMA(1,0,2) |