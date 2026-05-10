# Model Comparison

## Purpose
- This report summarizes the scored forecasting runs for the active stage.
- Model selection is based on R2, with RMSE and MAE used as secondary checks.
- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.
- Metrics are ranked within each granularity and should be interpreted with the active run horizon.

## Top Five Runs Per Granularity
| Split | Granularity | R2 Rank | Model Label | Mae | Rmse | Bias | R2 | Runtime Seconds | Configuration |
|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 1.000 | ARIMAX | 0.116 | 0.147 | 0.004 | 0.965 | 335.237 | subset_C / rolling_horizon / ARIMAX(1,0,0) |
| test | 1min | 2.000 | ARIMAX | 0.116 | 0.148 | 0.003 | 0.964 | 370.982 | subset_C / rolling_horizon / ARIMAX(1,0,1) |
| test | 1min | 3.000 | ARIMAX | 0.117 | 0.148 | 0.003 | 0.964 | 444.719 | subset_C / rolling_horizon / ARIMAX(3,0,1) |
| test | 1min | 4.000 | ARIMAX | 0.117 | 0.148 | 0.003 | 0.964 | 505.066 | subset_C / rolling_horizon / ARIMAX(3,0,2) |
| test | 1min | 5.000 | ARIMAX | 0.117 | 0.148 | 0.004 | 0.964 | 387.731 | subset_C / rolling_horizon / ARIMAX(2,0,1) |