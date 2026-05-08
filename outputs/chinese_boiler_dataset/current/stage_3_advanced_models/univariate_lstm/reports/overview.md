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
| Univariate LSTM | evaluated | 3 | models/univariate_lstm.md |

## Reported Results By Split And Granularity
| Split | Granularity | Model Label | Mae | Rmse | R2 | Configuration |
|---|---|---|---|---|---|---|
| test | 1min | Univariate LSTM | 0.304 | 0.389 | 0.805 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=3 / lr=0.01 |
| test | 30s | Univariate LSTM | 0.306 | 0.390 | 0.805 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=6 / lr=0.01 |
| test | raw | Univariate LSTM | 0.316 | 0.403 | 0.792 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=36 / lr=0.0001 |