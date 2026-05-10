# Univariate MLP Target Lags

## Purpose
- This is the selected-candidate baseline MLP, not a broad screening run.
- It uses the Stage 1 candidate set to measure how difficult the active horizon is for a simple neural baseline.

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Input features: target lags only.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.

## Best Scored Result Per Candidate
| Granularity | Candidate Label | Model | Model Variant | Learning Rate Init | Mae | Rmse | Bias | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | NeuralForecast_MLP_neuralforecast_single_hidden_match_lookback | neuralforecast_single_hidden_match_lookback | 0.0001 | 0.303 | 0.384 | 0.003 | 0.810 | 92.594 |
| 30s | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_single_hidden_match_lookback | neuralforecast_single_hidden_match_lookback | 0.0001 | 0.311 | 0.393 | -0.040 | 0.802 | 168.677 |
| raw | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_single_hidden_match_lookback | neuralforecast_single_hidden_match_lookback | 0.0001 | 0.310 | 0.392 | -0.005 | 0.803 | 32022.668 |