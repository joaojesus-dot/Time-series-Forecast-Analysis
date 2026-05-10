# Stage 3 Univariate Model Comparison

## Scope

Stage 3 compares advanced univariate model families at the project 3-minute horizon. Stage 2 already narrowed the main project path to `1min_d1_smooth_none`; raw and 30s Stage 3 results are retained as supporting exploratory evidence.

## Conclusion

The best univariate model was ARIMA on `1min_d1_smooth_none` with R2=0.846. For multivariate analysis, the selected candidate is `1min_d1_smooth_none` because it has the best mean R2 across the evaluated univariate model families (mean R2=0.817) and includes the strongest single univariate result, in particular the ARIMA result on the 1min candidate.

Final model selection is ranked by R2. RMSE and MAE are used as secondary checks, and percentage-error metrics are intentionally excluded from the narrative because the target is evaluated on the scaled/differenced project output.

## Best Model Family Per Granularity

| Granularity | Model Family | Candidate Label | Model | Configuration | Mae | Rmse | R2 | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1min | ARIMA | 1min_d1_smooth_none | ARIMA_p4_d0_q4 | ARIMA(4,0,4) | 0.283 | 0.351 | 0.846 | 224.064 |
| 30s | MLP | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.304 | 0.383 | 0.811 | 233.517 |
| raw | MLP | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.310 | 0.393 | 0.802 | 4771.502 |

## Candidate Summary

| Granularity | Candidate Label | Mean R2 | Best R2 | Model Family Count |
| --- | --- | --- | --- | --- |
| 1min | 1min_d1_smooth_none | 0.817 | 0.846 | 4 |
| 30s | 30s_d0_smooth_none | 0.806 | 0.811 | 4 |
| raw | raw_d1_smooth_none | 0.727 | 0.802 | 4 |

## Family Comparison

| Granularity | Model Family | Candidate Label | Model | Configuration | Mae | Rmse | R2 | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1min | ARIMA | 1min_d1_smooth_none | ARIMA_p4_d0_q4 | ARIMA(4,0,4) | 0.283 | 0.351 | 0.846 | 224.064 |
| 1min | MLP | 1min_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.303 | 0.384 | 0.810 | 82.992 |
| 1min | ETS | 1min_d1_smooth_none | auto_ets_nonseasonal_reference | AutoETS alpha=0.0232790877914025 beta=0.0001000053221872 | 0.313 | 0.392 | 0.808 | 162.584 |
| 1min | LSTM | 1min_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 0.304 | 0.389 | 0.805 | 115.086 |
| 30s | MLP | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.304 | 0.383 | 0.811 | 233.517 |
| 30s | ARIMA | 30s_d0_smooth_none | ARIMA_p3_d0_q2 | ARIMA(3,0,2) | 0.321 | 0.383 | 0.809 | 471.249 |
| 30s | LSTM | 30s_d0_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.306 | 0.390 | 0.805 | 324.858 |
| 30s | ETS | 30s_d0_smooth_none | ses_optimized_reference | SES alpha=0.9899948936115232 | 0.322 | 0.393 | 0.799 | 87.872 |
| raw | MLP | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.310 | 0.393 | 0.802 | 4771.502 |
| raw | ARIMA | raw_d1_smooth_none | ARIMA_p1_d0_q2 | ARIMA(1,0,2) | 0.321 | 0.404 | 0.793 | 1585.724 |
| raw | LSTM | raw_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.316 | 0.403 | 0.792 | 4135.474 |
| raw | ETS | raw_d1_smooth_none | ses_alpha_0p1 | SES alpha=0.1 | 0.497 | 0.613 | 0.522 | 112.894 |