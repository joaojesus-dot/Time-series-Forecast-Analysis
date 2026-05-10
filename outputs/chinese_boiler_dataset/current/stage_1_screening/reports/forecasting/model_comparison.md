# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate MLP Target Lags | 1.510 | 1.896 | 0.053 | 0.960 | 65.838 | first_difference / smooth=none / lr=0.01 |
| test | 1min | 2.000 | Univariate MLP Target Lags | 1.515 | 1.898 | 0.022 | 0.960 | 66.074 | first_difference / smooth=none / lr=0.001 |
| test | 1min | 3.000 | Univariate MLP Target Lags | 1.512 | 1.898 | 0.026 | 0.960 | 67.922 | first_difference / smooth=none / lr=0.0001 |
| test | 1min | 4.000 | Univariate MLP Target Lags | 1.516 | 1.907 | -0.113 | 0.959 | 72.622 | level / smooth=none / lr=0.01 |
| test | 1min | 5.000 | Univariate MLP Target Lags | 1.517 | 1.908 | -0.047 | 0.959 | 84.032 | level / smooth=none / lr=0.005 |
| test | 30s | 1.000 | Univariate MLP Target Lags | 0.879 | 1.109 | -0.011 | 0.986 | 86.460 | first_difference / smooth=none / lr=0.0001 |
| test | 30s | 2.000 | Univariate MLP Target Lags | 0.884 | 1.111 | -0.010 | 0.986 | 86.206 | level / smooth=none / lr=0.01 |
| test | 30s | 3.000 | Univariate MLP Target Lags | 0.885 | 1.114 | -0.087 | 0.986 | 79.948 | level / smooth=none / lr=0.001 |
| test | 30s | 4.000 | Univariate MLP Target Lags | 0.884 | 1.120 | 0.020 | 0.986 | 75.104 | level / smooth=none / lr=0.005 |
| test | 30s | 5.000 | Univariate MLP Target Lags | 0.899 | 1.134 | -0.006 | 0.986 | 85.392 | first_difference / smooth=none / lr=0.01 |
| test | raw | 1.000 | Univariate MLP Target Lags | 0.104 | 0.132 | -0.007 | 1.000 | 234.739 | first_difference / smooth=none / lr=0.0001 |
| test | raw | 2.000 | Univariate MLP Target Lags | 0.106 | 0.133 | -0.001 | 1.000 | 93.252 | second_difference / smooth=none / lr=0.0001 |
| test | raw | 3.000 | Univariate MLP Target Lags | 0.110 | 0.138 | -0.004 | 1.000 | 218.520 | first_difference / smooth=none / lr=0.001 |
| test | raw | 4.000 | Univariate MLP Target Lags | 0.110 | 0.139 | -0.004 | 1.000 | 129.499 | second_difference / smooth=none / lr=0.001 |
| test | raw | 5.000 | Univariate MLP Target Lags | 0.112 | 0.142 | -0.012 | 1.000 | 86.202 | second_difference / smooth=none / lr=0.01 |