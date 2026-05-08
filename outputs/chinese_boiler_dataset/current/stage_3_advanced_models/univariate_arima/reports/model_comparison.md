# Model Comparison

## Comparable Metrics
| Split | Granularity | Mae Rank | Model Label | Mae | Rmse | Mape | Smape | Bias | R2 | Configuration |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | Univariate ARIMA | 0.283 | 0.351 | 93.676 | 59.728 | 0.008 | 0.846 | rolling_horizon / ARIMA(4,0,4) |
| test | 1min | 2.000 | Univariate ARIMA | 0.284 | 0.353 | 93.375 | 59.514 | 0.010 | 0.845 | rolling_horizon / ARIMA(3,0,3) |
| test | 1min | 3.000 | Univariate ARIMA | 0.286 | 0.355 | 94.488 | 61.017 | 0.011 | 0.843 | rolling_horizon / ARIMA(2,0,3) |
| test | 1min | 4.000 | Univariate ARIMA | 0.297 | 0.374 | 97.210 | 63.858 | 0.009 | 0.825 | rolling_horizon / ARIMA(3,0,2) |
| test | 1min | 5.000 | Univariate ARIMA | 0.297 | 0.375 | 97.291 | 63.861 | 0.010 | 0.825 | rolling_horizon / ARIMA(3,1,3) |
| test | 1min | 6.000 | Univariate ARIMA | 0.297 | 0.374 | 97.382 | 64.059 | 0.010 | 0.825 | rolling_horizon / ARIMA(1,0,3) |
| test | 1min | 7.000 | Univariate ARIMA | 0.297 | 0.375 | 97.491 | 64.186 | 0.011 | 0.825 | rolling_horizon / ARIMA(3,1,2) |
| test | 1min | 8.000 | Univariate ARIMA | 0.297 | 0.375 | 97.464 | 64.009 | 0.009 | 0.825 | rolling_horizon / ARIMA(3,0,1) |
| test | 1min | 9.000 | Univariate ARIMA | 0.298 | 0.375 | 97.480 | 64.126 | 0.010 | 0.825 | rolling_horizon / ARIMA(2,0,2) |
| test | 1min | 10.000 | Univariate ARIMA | 0.298 | 0.375 | 97.432 | 64.246 | 0.010 | 0.825 | rolling_horizon / ARIMA(2,0,1) |
| test | 1min | 11.000 | Univariate ARIMA | 0.298 | 0.375 | 96.645 | 63.469 | 0.013 | 0.824 | rolling_horizon / ARIMA(2,1,2) |
| test | 1min | 12.000 | Univariate ARIMA | 0.298 | 0.375 | 97.433 | 64.018 | 0.010 | 0.824 | rolling_horizon / ARIMA(1,0,2) |
| test | 1min | 13.000 | Univariate ARIMA | 0.298 | 0.376 | 96.635 | 63.702 | 0.013 | 0.824 | rolling_horizon / ARIMA(1,1,1) |
| test | 1min | 14.000 | Univariate ARIMA | 0.298 | 0.376 | 97.723 | 64.205 | 0.009 | 0.824 | rolling_horizon / ARIMA(3,1,1) |
| test | 1min | 15.000 | Univariate ARIMA | 0.299 | 0.376 | 97.677 | 64.069 | 0.010 | 0.824 | rolling_horizon / ARIMA(2,1,3) |
| test | 1min | 16.000 | Univariate ARIMA | 0.299 | 0.376 | 97.397 | 63.799 | 0.011 | 0.824 | rolling_horizon / ARIMA(1,1,2) |
| test | 1min | 17.000 | Univariate ARIMA | 0.299 | 0.375 | 97.469 | 63.914 | 0.010 | 0.824 | rolling_horizon / ARIMA(1,0,1) |
| test | 1min | 18.000 | Univariate ARIMA | 0.299 | 0.376 | 95.802 | 63.665 | 0.014 | 0.823 | rolling_horizon / ARIMA(2,1,1) |
| test | 1min | 19.000 | Univariate ARIMA | 0.299 | 0.376 | 98.044 | 64.062 | 0.010 | 0.823 | rolling_horizon / ARIMA(1,1,3) |
| test | 1min | 20.000 | Univariate ARIMA | 0.302 | 0.377 | 97.853 | 63.560 | 0.003 | 0.823 | rolling_horizon / ARIMA(0,0,0) |
| test | 1min |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(4,1,4) |
| test | 30s | 1.000 | Univariate ARIMA | 0.318 | 0.384 | 241.513 | 69.762 | -0.050 | 0.808 | rolling_horizon / ARIMA(1,0,1) |
| test | 30s | 2.000 | Univariate ARIMA | 0.319 | 0.384 | 239.722 | 69.399 | -0.055 | 0.808 | rolling_horizon / ARIMA(1,0,2) |
| test | 30s | 3.000 | Univariate ARIMA | 0.320 | 0.385 | 239.974 | 69.226 | -0.056 | 0.808 | rolling_horizon / ARIMA(2,0,1) |
| test | 30s | 4.000 | Univariate ARIMA | 0.320 | 0.385 | 240.186 | 69.266 | -0.056 | 0.807 | rolling_horizon / ARIMA(1,0,3) |
| test | 30s | 5.000 | Univariate ARIMA | 0.320 | 0.385 | 240.717 | 69.439 | -0.057 | 0.807 | rolling_horizon / ARIMA(3,0,1) |
| test | 30s | 6.000 | Univariate ARIMA | 0.321 | 0.392 | 257.459 | 68.293 | -0.024 | 0.800 | rolling_horizon / ARIMA(1,1,1) |
| test | 30s | 7.000 | Univariate ARIMA | 0.321 | 0.392 | 261.797 | 68.166 | -0.025 | 0.800 | rolling_horizon / ARIMA(3,1,2) |
| test | 30s | 8.000 | Univariate ARIMA | 0.321 | 0.392 | 258.284 | 68.288 | -0.024 | 0.800 | rolling_horizon / ARIMA(3,1,1) |
| test | 30s | 9.000 | Univariate ARIMA | 0.321 | 0.392 | 257.875 | 68.229 | -0.024 | 0.800 | rolling_horizon / ARIMA(2,1,1) |
| test | 30s | 10.000 | Univariate ARIMA | 0.321 | 0.392 | 258.261 | 68.284 | -0.024 | 0.800 | rolling_horizon / ARIMA(1,1,2) |
| test | 30s | 11.000 | Univariate ARIMA | 0.321 | 0.383 | 246.755 | 69.738 | -0.060 | 0.809 | rolling_horizon / ARIMA(3,0,2) |
| test | 30s | 12.000 | Univariate ARIMA | 0.321 | 0.392 | 261.134 | 68.308 | -0.025 | 0.800 | rolling_horizon / ARIMA(1,1,3) |
| test | 30s | 13.000 | Univariate ARIMA | 0.321 | 0.392 | 261.170 | 68.356 | -0.025 | 0.800 | rolling_horizon / ARIMA(2,1,2) |
| test | 30s | 14.000 | Univariate ARIMA | 0.322 | 0.393 | 247.733 | 69.213 | -0.023 | 0.799 | rolling_horizon / ARIMA(0,0,0) |
| test | 30s | 15.000 | Univariate ARIMA | 0.322 | 0.393 | 247.818 | 69.210 | -0.023 | 0.799 | rolling_horizon / ARIMA(3,1,3) |
| test | 30s | 16.000 | Univariate ARIMA | 0.322 | 0.385 | 245.490 | 69.781 | -0.063 | 0.807 | rolling_horizon / ARIMA(3,0,3) |
| test | 30s | 17.000 | Univariate ARIMA | 0.322 | 0.385 | 245.348 | 69.786 | -0.063 | 0.807 | rolling_horizon / ARIMA(2,0,3) |
| test | 30s | 18.000 | Univariate ARIMA | 0.322 | 0.385 | 246.204 | 69.942 | -0.063 | 0.807 | rolling_horizon / ARIMA(2,0,2) |
| test | 30s |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(5,0,5) |
| test | 30s |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(2,1,3) |
| test | 30s |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(5,1,5) |
| test | raw | 1.000 | Univariate ARIMA | 0.320 | 0.404 | 189.274 | 65.462 | 0.004 | 0.793 | rolling_horizon / ARIMA(2,0,2) |
| test | raw | 2.000 | Univariate ARIMA | 0.320 | 0.405 | 189.650 | 65.465 | 0.004 | 0.792 | rolling_horizon / ARIMA(3,0,1) |
| test | raw | 3.000 | Univariate ARIMA | 0.320 | 0.405 | 189.763 | 65.496 | 0.004 | 0.792 | rolling_horizon / ARIMA(2,0,1) |
| test | raw | 4.000 | Univariate ARIMA | 0.321 | 0.404 | 188.861 | 65.507 | 0.005 | 0.793 | rolling_horizon / ARIMA(1,0,2) |
| test | raw | 5.000 | Univariate ARIMA | 0.323 | 0.406 | 186.482 | 65.682 | 0.006 | 0.791 | rolling_horizon / ARIMA(1,0,1) |
| test | raw | 6.000 | Univariate ARIMA | 0.328 | 0.418 | 175.111 | 66.015 | 0.003 | 0.778 | rolling_horizon / ARIMA(0,0,0) |
| test | raw | 7.000 | Univariate ARIMA | 0.740 | 0.911 | 602.124 | 101.283 | 0.022 | -0.054 | rolling_horizon / ARIMA(1,1,1) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(1,0,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(2,0,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(3,0,2) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(3,0,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(11,0,11) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(1,1,2) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(1,1,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(2,1,1) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(2,1,2) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(2,1,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(3,1,1) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(3,1,2) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(3,1,3) |
| test | raw |  | Univariate ARIMA |  |  |  |  |  |  | rolling_horizon / ARIMA(11,1,11) |