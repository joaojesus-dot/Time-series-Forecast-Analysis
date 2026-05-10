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
| Multivariate LSTM | evaluated | 1 | models/multivariate_lstm.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | Multivariate LSTM | 0.279 | 0.353 | 0.839 | subset_C / hist_exog=15 / encoder_layers=1 / dropout=0.1 / lr=0.001 |