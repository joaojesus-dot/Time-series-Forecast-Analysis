# Univariate LSTM

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Stage 3 is the advanced univariate model review at the project 3-minute horizon.
- `1min_d1_smooth_none` is the primary candidate after Stage 2 because it had the strongest 3-minute baseline evidence.
- Raw and 30s runs remain supporting exploratory evidence; they do not override the Stage 2 narrowing decision.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are kept out of the report because the target is scaled/differenced.

## Best Scored Result Per Candidate
| Granularity | Candidate Label | Model | Model Variant | Encoder N Layers | Decoder Layers | Learning Rate Init | Mae | Rmse | Bias | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 2 | 2 | 0.010 | 0.304 | 0.389 | 0.005 | 0.805 | 115.086 |
| 30s | 30s_d0_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 1 | 1 | 0.010 | 0.306 | 0.390 | -0.037 | 0.805 | 324.858 |
| raw | raw_d1_smooth_none | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 1 | 1 | 0.0001 | 0.316 | 0.403 | -0.002 | 0.792 | 4135.474 |

## LSTM Parameter Meaning
- `h` is the forecast horizon in rows after converting the project 3-minute horizon to each granularity.
- `input_size` is the 3-minute lookback window in rows. The LSTM sees target history only, matching the univariate scope.
- `encoder_n_layers` is the recurrent depth under test. This stage compares one LSTM layer against two LSTM layers.
- `encoder_hidden_size` and `decoder_hidden_size` are matched to the candidate lookback length, keeping model width tied to available history.
- `decoder_layers` mirrors `encoder_n_layers` so encoder and decoder depth change together.
- `recurrent=false` makes the model produce the configured horizon directly, matching the operational 3-minute-ahead question.
- Learning rates and training-step caps reuse the Stage 3 MLP candidate-specific runtime policy to avoid adding a second hyperparameter search.

## Run Findings
### Final Candidate Result

| Candidate Label | Model Variant | Encoder N Layers | Encoder Hidden Size | Decoder Layers | Learning Rate Init | Mae | Rmse | Bias | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | neuralforecast_lstm_2_layers_match_lookback | 2 | 3 | 2 | 0.010 | 0.304 | 0.389 | 0.005 | 0.805 | 115.086 |

### Best LSTM Per Granularity

| Granularity | Candidate Label | Model Variant | Encoder N Layers | Encoder Hidden Size | Decoder Layers | Decoder Hidden Size | Learning Rate Init | Training Seconds | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | neuralforecast_lstm_2_layers_match_lookback | 2 | 3 | 2 | 3 | 0.010 | 115.086 | 0.304 | 0.389 | 0.805 |
| 30s | 30s_d0_smooth_none | neuralforecast_lstm_1_layer_match_lookback | 1 | 6 | 1 | 6 | 0.010 | 324.858 | 0.306 | 0.390 | 0.805 |
| raw | raw_d1_smooth_none | neuralforecast_lstm_1_layer_match_lookback | 1 | 36 | 1 | 36 | 0.0001 | 4135.474 | 0.316 | 0.403 | 0.792 |

### One-Layer Versus Two-Layer Summary

| Encoder N Layers | Decoder Layers | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1 | 1 | 0.309 | 0.394 | 0.800 |
| 2 | 2 | 0.310 | 0.396 | 0.798 |

### Interpretation

- The LSTM depth test is useful evidence, but the best LSTM does not beat the best ARIMA result on `1min_d1_smooth_none`.
- Two recurrent layers do not provide enough improvement to justify making the LSTM the final univariate model.

### Best Univariate R2 Comparison

| Granularity | Model Family | Model | Configuration | R2 | Runtime Seconds |
|---|---|---|---|---|---|
| 1min | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 0.805 | 115.086 |
| 30s | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.805 | 324.858 |
| raw | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.792 | 4135.474 |