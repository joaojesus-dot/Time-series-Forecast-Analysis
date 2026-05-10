# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate MLP Target Lags | 0.141 | 0.177 | 0.0004628 | 0.960 | 62.090 | first_difference / smooth=none / lr=0.0001 |
| test | 30s | 1.000 | Univariate MLP Target Lags | 0.100 | 0.126 | -0.0006596 | 0.980 | 61.758 | level / smooth=none / lr=0.0001 |
| test | raw | 1.000 | Univariate MLP Target Lags | 0.010 | 0.012 | -0.0001106 | 1.000 | 80.909 | first_difference / smooth=none / lr=0.0001 |