# Univariate MLP Target Lags

## Purpose
- This Stage 3 MLP report compares advanced target-lag MLP architecture variants at the project 3-minute horizon.
- `1min_d1_smooth_none` is the primary candidate after Stage 2; raw and 30s are supporting exploratory evidence.
- The full MLP run table remains in `tables/forecasting_summary/univariate_mlp_test_comparison.csv`.

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Input features: target lags only.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.

## Best Scored Result Per Candidate
| Granularity | Candidate Label | Model | Model Variant | Learning Rate Init | Mae | Rmse | Bias | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.010 | 0.303 | 0.384 | 0.003 | 0.810 | 82.992 |
| 30s | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.010 | 0.304 | 0.383 | -0.033 | 0.811 | 233.517 |
| raw | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.0001 | 0.310 | 0.393 | -0.005 | 0.802 | 4771.502 |