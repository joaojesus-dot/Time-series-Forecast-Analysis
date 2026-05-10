# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate LSTM | 0.304 | 0.389 | 0.005 | 0.805 | 115.086 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=3 / lr=0.01 |
| test | 1min | 2.000 | Univariate LSTM | 0.305 | 0.390 | 0.005 | 0.804 | 102.091 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=3 / lr=0.01 |
| test | 30s | 1.000 | Univariate LSTM | 0.306 | 0.390 | -0.037 | 0.805 | 324.858 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=6 / lr=0.01 |
| test | 30s | 2.000 | Univariate LSTM | 0.311 | 0.397 | -0.047 | 0.798 | 302.550 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=6 / lr=0.01 |
| test | raw | 1.000 | Univariate LSTM | 0.316 | 0.403 | -0.002 | 0.792 | 4135.474 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=36 / lr=0.0001 |
| test | raw | 2.000 | Univariate LSTM | 0.316 | 0.403 | 0.002 | 0.792 | 4918.891 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=36 / lr=0.0001 |