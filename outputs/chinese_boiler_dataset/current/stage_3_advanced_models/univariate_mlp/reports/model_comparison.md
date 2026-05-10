# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate MLP Target Lags | 0.303 | 0.384 | 0.003 | 0.810 | 82.992 | first_difference / smooth=none / lr=0.01 |
| test | 1min | 2.000 | Univariate MLP Target Lags | 0.306 | 0.388 | 0.004 | 0.806 | 83.832 | first_difference / smooth=none / lr=0.01 |
| test | 30s | 1.000 | Univariate MLP Target Lags | 0.304 | 0.383 | -0.033 | 0.811 | 233.517 | level / smooth=none / lr=0.01 |
| test | 30s | 2.000 | Univariate MLP Target Lags | 0.309 | 0.391 | -0.055 | 0.804 | 235.673 | level / smooth=none / lr=0.01 |
| test | raw | 1.000 | Univariate MLP Target Lags | 0.310 | 0.393 | -0.005 | 0.802 | 4771.502 | first_difference / smooth=none / lr=0.0001 |
| test | raw | 2.000 | Univariate MLP Target Lags | 0.310 | 0.394 | -0.005 | 0.801 | 3377.593 | first_difference / smooth=none / lr=0.0001 |