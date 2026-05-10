# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Multivariate LSTM | 0.279 | 0.353 | -0.076 | 0.839 | 139.735 | subset_C / hist_exog=15 / encoder_layers=1 / dropout=0.1 / lr=0.001 |
| test | 1min | 1.000 | Multivariate LSTM | 0.279 | 0.353 | -0.076 | 0.839 | 125.712 | subset_C / hist_exog=15 / encoder_layers=1 / dropout=0.2 / lr=0.001 |
| test | 1min | 2.000 | Multivariate LSTM | 0.280 | 0.354 | -0.075 | 0.839 | 141.496 | subset_C / hist_exog=15 / encoder_layers=1 / dropout=0.0 / lr=0.001 |
| test | 1min | 3.000 | Multivariate LSTM | 0.294 | 0.370 | -0.120 | 0.824 | 120.962 | subset_B / hist_exog=13 / encoder_layers=1 / dropout=0.0 / lr=0.001 |
| test | 1min | 4.000 | Multivariate LSTM | 0.294 | 0.370 | -0.122 | 0.823 | 122.569 | subset_B / hist_exog=13 / encoder_layers=1 / dropout=0.1 / lr=0.001 |