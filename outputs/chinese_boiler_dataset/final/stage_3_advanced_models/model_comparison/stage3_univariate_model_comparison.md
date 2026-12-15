# Stage 3 Univariate Model Comparison

## Scope
These are exploratory rankings on historical evaluation windows. Choosing a configuration here requires a separate, unseen test period to estimate its final performance.

Stage 3 compares advanced univariate model families at the project 3-minute horizon. Stage 2 already narrowed the main project path to `1min_d1_smooth_none`; raw and 30s Stage 3 results are retained as supporting exploratory evidence.

## Conclusion

The best univariate model was ARIMA on `1min_d1_smooth_none` with R2=0.838. For multivariate analysis, the selected candidate is `1min_d1_smooth_none` because it has the best mean R2 across the evaluated univariate model families (mean R2=0.810) and includes the strongest single univariate result, in particular the ARIMA result on the 1min candidate.

Exploratory configurations are ranked by R2. RMSE and MAE are used as secondary checks, and percentage-error metrics are intentionally excluded from the narrative because the target is evaluated on the scaled/differenced project output.

## Best Model Family Per Granularity

| Granularity | Model Family | Candidate Label | Model | Configuration | Mae | Rmse | R2 | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1min | ARIMA | 1min_d1_smooth_none | ARIMA_p2_d0_q1 | ARIMA(2,0,1) | 0.293 | 0.361 | 0.838 | 25.467 |
| 30s | MLP | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.304 | 0.384 | 0.810 | 150.612 |
| raw | MLP | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.310 | 0.393 | 0.802 | 210.039 |

## Candidate Summary

| Granularity | Candidate Label | Mean R2 | Best R2 | Model Family Count |
| --- | --- | --- | --- | --- |
| 1min | 1min_d1_smooth_none | 0.810 | 0.838 | 4 |
| 30s | 30s_d0_smooth_none | 0.806 | 0.810 | 4 |
| raw | raw_d1_smooth_none | 0.727 | 0.802 | 4 |

## Family Comparison

| Granularity | Model Family | Candidate Label | Model | Configuration | Mae | Rmse | R2 | Runtime Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1min | ARIMA | 1min_d1_smooth_none | ARIMA_p2_d0_q1 | ARIMA(2,0,1) | 0.293 | 0.361 | 0.838 | 25.467 |
| 1min | MLP | 1min_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.303 | 0.384 | 0.810 | 63.406 |
| 1min | LSTM | 1min_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 0.304 | 0.389 | 0.805 | 94.971 |
| 1min | ETS | 1min_d1_smooth_none | ses_alpha_0p1 | SES alpha=0.0999999999999999 | 0.334 | 0.415 | 0.786 | 0.326 |
| 30s | MLP | 30s_d0_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.304 | 0.384 | 0.810 | 150.612 |
| 30s | ARIMA | 30s_d0_smooth_none | ARIMA_p3_d0_q2 | ARIMA(3,0,2) | 0.321 | 0.383 | 0.809 | 346.165 |
| 30s | LSTM | 30s_d0_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 0.306 | 0.391 | 0.804 | 403.736 |
| 30s | ETS | 30s_d0_smooth_none | ses_optimized_reference | SES alpha=0.9899948936115232 | 0.322 | 0.393 | 0.799 | 104.975 |
| raw | MLP | raw_d1_smooth_none | NeuralForecast_MLP_neuralforecast_2_hidden_match_lookback | neuralforecast_2_hidden_match_lookback | 0.310 | 0.393 | 0.802 | 210.039 |
| raw | LSTM | raw_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.316 | 0.403 | 0.792 | 1275.013 |
| raw | ARIMA | raw_d1_smooth_none | ARIMA_p3_d0_q3 | ARIMA(3,0,3) | 0.323 | 0.408 | 0.789 | 467.922 |
| raw | ETS | raw_d1_smooth_none | ses_alpha_0p1 | SES alpha=0.1 | 0.496 | 0.613 | 0.524 | 3.697 |
