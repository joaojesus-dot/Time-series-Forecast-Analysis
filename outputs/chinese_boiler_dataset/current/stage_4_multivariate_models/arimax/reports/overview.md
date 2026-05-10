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
| ARIMAX | evaluated | 1 | models/arimax.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | ARIMAX | 0.116 | 0.147 | 0.965 | subset_C / rolling_horizon / ARIMAX(1,0,0) |