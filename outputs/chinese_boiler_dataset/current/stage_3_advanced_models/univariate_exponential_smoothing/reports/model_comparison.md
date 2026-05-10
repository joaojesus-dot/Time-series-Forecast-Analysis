# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate Exponential Smoothing | 0.302 | 0.377 | 0.003 | 0.823 | 0.000 | rolling_horizon / persistence / alpha=nan beta=nan |
| test | 1min | 2.000 | Univariate Exponential Smoothing | 0.313 | 0.392 | -0.001 | 0.808 | 162.584 | rolling_horizon / AutoETS / alpha=0.0232790877914025 beta=0.0001000053221872 |
| test | 1min | 3.000 | Univariate Exponential Smoothing | 0.313 | 0.392 | -0.000589 | 0.808 | 147.200 | rolling_horizon / Holt / alpha=0.022657825755985 beta=0.0001015154454962 |
| test | 1min | 4.000 | Univariate Exponential Smoothing | 0.328 | 0.416 | 0.012 | 0.784 | 30.953 | rolling_horizon / SES / alpha=0.0609031417272298 beta=nan |
| test | 1min | 5.000 | Univariate Exponential Smoothing | 0.342 | 0.431 | 0.001 | 0.768 | 4.379 | rolling_horizon / SES / alpha=0.1 beta=nan |
| test | 30s | 1.000 | Univariate Exponential Smoothing | 0.322 | 0.393 | -0.023 | 0.799 | 0.000 | rolling_horizon / persistence / alpha=nan beta=nan |
| test | 30s | 2.000 | Univariate Exponential Smoothing | 0.322 | 0.393 | -0.023 | 0.799 | 87.872 | rolling_horizon / SES / alpha=0.9899948936115232 beta=nan |
| test | 30s | 3.000 | Univariate Exponential Smoothing | 0.323 | 0.394 | -0.022 | 0.797 | 10.055 | rolling_horizon / SES / alpha=0.9000000000000002 beta=nan |
| test | 30s | 4.000 | Univariate Exponential Smoothing | 0.324 | 0.397 | -0.021 | 0.795 | 9.965 | rolling_horizon / SES / alpha=0.8000000000000002 beta=nan |
| test | 30s | 5.000 | Univariate Exponential Smoothing | 0.325 | 0.401 | -0.020 | 0.791 | 14.618 | rolling_horizon / SES / alpha=0.6999999999999998 beta=nan |
| test | raw | 1.000 | Univariate Exponential Smoothing | 0.328 | 0.418 | 0.003 | 0.778 | 0.000 | rolling_horizon / persistence / alpha=nan beta=nan |
| test | raw | 2.000 | Univariate Exponential Smoothing | 0.497 | 0.613 | 0.007 | 0.522 | 112.894 | rolling_horizon / SES / alpha=0.1 beta=nan |
| test | raw | 3.000 | Univariate Exponential Smoothing | 0.559 | 0.692 | 0.014 | 0.393 | 112.838 | rolling_horizon / SES / alpha=0.2 beta=nan |
| test | raw | 4.000 | Univariate Exponential Smoothing | 0.596 | 0.739 | 0.018 | 0.308 | 113.058 | rolling_horizon / SES / alpha=0.2999999999999999 beta=nan |
| test | raw | 5.000 | Univariate Exponential Smoothing | 0.626 | 0.771 | 0.020 | 0.246 | 113.580 | rolling_horizon / SES / alpha=0.4000000000000001 beta=nan |