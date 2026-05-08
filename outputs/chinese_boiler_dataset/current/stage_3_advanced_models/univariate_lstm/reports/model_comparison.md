# Model Comparison

## Comparable Metrics
| Split | Granularity | Mae Rank | Model Label | Mae | Rmse | Mape | Smape | Bias | R2 | Configuration |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate LSTM | 0.304 | 0.389 | 249.914 | 63.716 | 0.005 | 0.805 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=3 / lr=0.01 |
| test | 1min | 2.000 | Univariate LSTM | 0.305 | 0.390 | 253.784 | 63.298 | 0.005 | 0.804 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=3 / lr=0.01 |
| test | 30s | 1.000 | Univariate LSTM | 0.306 | 0.390 | 154.260 | 65.732 | -0.037 | 0.805 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=6 / lr=0.01 |
| test | 30s | 2.000 | Univariate LSTM | 0.311 | 0.397 | 164.365 | 66.255 | -0.047 | 0.798 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=6 / lr=0.01 |
| test | raw | 1.000 | Univariate LSTM | 0.316 | 0.403 | 226.596 | 65.247 | 0.002 | 0.792 | neuralforecast_lstm_2_layers_match_lookback / encoder_layers=2 / hidden=36 / lr=0.0001 |
| test | raw | 2.000 | Univariate LSTM | 0.316 | 0.403 | 226.865 | 65.278 | -0.002 | 0.792 | neuralforecast_lstm_1_layer_match_lookback / encoder_layers=1 / hidden=36 / lr=0.0001 |