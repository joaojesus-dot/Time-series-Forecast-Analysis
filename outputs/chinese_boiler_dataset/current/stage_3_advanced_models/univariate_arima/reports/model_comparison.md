# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate ARIMA | 0.283 | 0.351 | 0.008 | 0.846 | 224.064 | rolling_horizon / ARIMA(4,0,4) |
| test | 1min | 2.000 | Univariate ARIMA | 0.284 | 0.353 | 0.010 | 0.845 | 86.799 | rolling_horizon / ARIMA(3,0,3) |
| test | 1min | 3.000 | Univariate ARIMA | 0.286 | 0.355 | 0.011 | 0.843 | 83.520 | rolling_horizon / ARIMA(2,0,3) |
| test | 1min | 4.000 | Univariate ARIMA | 0.297 | 0.374 | 0.010 | 0.825 | 56.922 | rolling_horizon / ARIMA(1,0,3) |
| test | 1min | 5.000 | Univariate ARIMA | 0.297 | 0.374 | 0.009 | 0.825 | 57.704 | rolling_horizon / ARIMA(3,0,2) |
| test | 30s | 1.000 | Univariate ARIMA | 0.321 | 0.383 | -0.060 | 0.809 | 471.249 | rolling_horizon / ARIMA(3,0,2) |
| test | 30s | 2.000 | Univariate ARIMA | 0.318 | 0.384 | -0.050 | 0.808 | 127.576 | rolling_horizon / ARIMA(1,0,1) |
| test | 30s | 3.000 | Univariate ARIMA | 0.319 | 0.384 | -0.055 | 0.808 | 182.831 | rolling_horizon / ARIMA(1,0,2) |
| test | 30s | 4.000 | Univariate ARIMA | 0.320 | 0.385 | -0.056 | 0.808 | 145.744 | rolling_horizon / ARIMA(2,0,1) |
| test | 30s | 5.000 | Univariate ARIMA | 0.320 | 0.385 | -0.056 | 0.807 | 269.410 | rolling_horizon / ARIMA(1,0,3) |
| test | raw | 1.000 | Univariate ARIMA | 0.321 | 0.404 | 0.005 | 0.793 | 1585.724 | rolling_horizon / ARIMA(1,0,2) |
| test | raw | 2.000 | Univariate ARIMA | 0.320 | 0.404 | 0.004 | 0.793 | 1659.937 | rolling_horizon / ARIMA(2,0,2) |
| test | raw | 3.000 | Univariate ARIMA | 0.320 | 0.405 | 0.004 | 0.792 | 1790.505 | rolling_horizon / ARIMA(3,0,1) |
| test | raw | 4.000 | Univariate ARIMA | 0.320 | 0.405 | 0.004 | 0.792 | 1097.344 | rolling_horizon / ARIMA(2,0,1) |
| test | raw | 5.000 | Univariate ARIMA | 0.323 | 0.406 | 0.006 | 0.791 | 2011.002 | rolling_horizon / ARIMA(1,0,1) |