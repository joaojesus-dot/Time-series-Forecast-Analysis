# Multivariate LSTM

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Stage 4 carries forward only `1min_d1_smooth_none`, selected after the Stage 3 univariate review.
- `subset_B` contains the selected physical/process variables.
- `subset_C` adds desuperheating control-loop variables to test whether control context improves the 3-minute forecast.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.

## Best Result Per Feature Set
| Feature Set | Base Candidate Label | Candidate Label | Model | Model Variant | Hist Exog Count | Learning Rate Init | Encoder Dropout | Mae | Rmse | Bias | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none | 1min_d1_smooth_none_subset_B | NeuralForecast_LSTM_neuralforecast_multivariate_lstm_1_layer_dropout_0p0 | neuralforecast_multivariate_lstm_1_layer_dropout_0p0 | 13 | 0.001 | 0.000 | 0.294 | 0.370 | -0.120 | 0.824 | 120.962 |
| subset_C | 1min_d1_smooth_none | 1min_d1_smooth_none_subset_C | NeuralForecast_LSTM_neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | 15 | 0.001 | 0.100 | 0.279 | 0.353 | -0.076 | 0.839 | 139.735 |

## Stage 4 Design
- Stage 4 carries forward only `1min_d1_smooth_none` because Stage 3 showed it had the strongest cross-family univariate evidence.
- `subset_B` contains the selected physical/process variables used earlier in the project.
- `subset_C` adds desuperheating control-loop variables to test whether control context improves the 3-minute forecast.
- Exogenous variables are historical-only through NeuralForecast `hist_exog_list`; no future-known exogenous values are assumed.
- Exogenous variables stay in train-standardized level form, while the target keeps the selected `1min_d1_smooth_none` preparation.
- The LSTM architecture keeps the Stage 3 single-layer design and runs a small grid over two learning rates, the original Stage 4 value and the Stage 1 second-best value for `1min_d1_smooth_none`, plus encoder dropout.
- The recurrent gate weights that act like time-varying memory coefficients are learned internally; encoder dropout is a regularization hyperparameter, not the gate coefficient itself.
- The comparison baseline is the best univariate 1-minute model: `ARIMA_p4_d0_q4` with R2 `0.846`.

## Feature Sets
| Feature Set | Target Candidate | Granularity | Exogenous Timing | Exogenous Count | Train Windows | Test Windows |
|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none | 1min | historical | 13 | 5754 | 1434 |
| subset_C | 1min_d1_smooth_none | 1min | historical | 15 | 5754 | 1434 |

## Run Findings
### Feature-Set Metrics

| Feature Set | Base Candidate Label | Hist Exog Count | Model Variant | Learning Rate Init | Encoder Dropout | Mae | Rmse | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none | 13 | neuralforecast_multivariate_lstm_1_layer_dropout_0p0 | 0.001 | 0.000 | 0.294 | 0.370 | 0.824 | 120.962 |
| subset_C | 1min_d1_smooth_none | 15 | neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | 0.001 | 0.100 | 0.279 | 0.353 | 0.839 | 139.735 |

### Subset B Versus Subset C

`subset_C` adds desuperheating control-loop variables to `subset_B`. For multivariate LSTM, the best `subset_C` R2 is `0.839` versus `0.824` for `subset_B`, a delta of `0.015`. This supports keeping the control variables in the final multivariate evidence, while still treating the result as predictive evidence rather than causal proof.

### Best Stage 4 LSTM

| Feature Set | Base Candidate Label | Hist Exog Count | Model Variant | Learning Rate Init | Encoder Dropout | Mae | Rmse | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|
| subset_C | 1min_d1_smooth_none | 15 | neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | 0.001 | 0.100 | 0.279 | 0.353 | 0.839 | 139.735 |


Best Stage 4 R2 minus best univariate baseline R2: `-0.007`. A positive value means the historical exogenous variables improved the selected univariate baseline.