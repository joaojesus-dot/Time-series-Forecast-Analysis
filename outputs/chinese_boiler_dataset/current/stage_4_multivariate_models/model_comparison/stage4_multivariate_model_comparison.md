# Stage 4 Multivariate Model Comparison

## Scope
- Stage 4 tests whether historical exogenous boiler variables improve the final 3-minute temperature forecast.
- Only `1min_d1_smooth_none` is used, following the Stage 3 univariate model comparison.
- `subset_B` contains the selected physical/process variables.
- `subset_C` adds desuperheating control-loop variables to `subset_B`.
- R2 is the primary selection metric; RMSE and MAE are secondary checks. Percentage errors are omitted because the target is scaled/differenced.

## Final Decision

The final Stage 4 evidence selects `subset_C` with `ARIMAX` because it has the strongest R2 and lowest error profile. `subset_C` is the preferred feature set because adding desuperheating control-loop variables is consistently neutral-to-positive across the tested multivariate families.

## Baseline Comparison

- Best univariate baseline: `ARIMA(4,0,4) on 1min_d1_smooth_none` with R2 `0.846`.
- Best Stage 4 result: `ARIMAX` on `subset_C` with R2 `0.965`.
- Stage 4 improvement over the univariate baseline: `0.119` R2.

## Subset B Versus Subset C

- For `ARIMAX`, `subset_C` improves R2 versus `subset_B` by `0.000`.
- For `Multivariate LSTM`, `subset_C` improves R2 versus `subset_B` by `0.015`.
- Since `subset_C` differs from `subset_B` by adding desuperheating control-loop variables, the consistent neutral-to-positive result supports their predictive importance for the project. This is predictive evidence, not causal proof.

| Model Family | Subset B R2 | Subset C R2 | Subset C Minus Subset B R2 | Subset B Rmse | Subset C Rmse | Selected Feature Set |
|---|---|---|---|---|---|---|
| ARIMAX | 0.964 | 0.965 | 0.0003129 | 0.148 | 0.147 | subset_C |
| Multivariate LSTM | 0.824 | 0.839 | 0.015 | 0.370 | 0.353 | subset_C |

## Best Model Per Family And Feature Set

| Model Family | Feature Set | Model | Configuration | Hist Exog Count | Mae | Rmse | Bias | R2 | Runtime Seconds |
|---|---|---|---|---|---|---|---|---|---|
| ARIMAX | subset_B | ARIMAX_p2_d0_q4 | ARIMAX(2,0,4) | 13 | 0.118 | 0.148 | 0.0001042 | 0.964 | 720.961 |
| Multivariate LSTM | subset_B | NeuralForecast_LSTM_neuralforecast_multivariate_lstm_1_layer_dropout_0p0 | neuralforecast_multivariate_lstm_1_layer_dropout_0p0 | 13 | 0.294 | 0.370 | -0.120 | 0.824 | 120.962 |
| ARIMAX | subset_C | ARIMAX_p1_d0_q0 | ARIMAX(1,0,0) | 15 | 0.116 | 0.147 | 0.004 | 0.965 | 335.237 |
| Multivariate LSTM | subset_C | NeuralForecast_LSTM_neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | neuralforecast_multivariate_lstm_1_layer_dropout_0p1 | 15 | 0.279 | 0.353 | -0.076 | 0.839 | 139.735 |

## Leakage And Evaluation Notes
- The target and timestamp are excluded from ARIMAX exogenous regressors.
- Exogenous variables are standardized with train-only statistics.
- ARIMAX uses exogenous variables shifted by the 3-minute horizon, so each target forecast receives values that would already be known at forecast time.
- LSTM uses historical exogenous variables through `hist_exog_list`; no future-known exogenous values are assumed.
- ARIMAX uses capped rolling forecast origins for runtime feasibility, while LSTM evaluates neural test windows. This should be mentioned when comparing exact metric values.