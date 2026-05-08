# Univariate LSTM

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.

## Active Configuration
| Key | Value |
|---|---|
| enabled | True |
| engine | neuralforecast |
| hidden_size_strategy | match_lookback |
| decoder_hidden_size_strategy | match_encoder |
| recurrent | False |
| encoder_dropout | 0.0 |
| exclude_insample_y | False |
| learning_rate_grid | [0.0001] |
| min_steps | 5000 |
| max_steps | 7500 |
| batch_size | 1 |
| windows_batch_size | 4096 |
| inference_windows_batch_size | -1 |
| dataloader_num_workers | 0 |
| dataloader_pin_memory | True |
| accelerator | gpu |
| devices | 1 |
| random_state | 42 |
| model_variants | [{"name": "neuralforecast_lstm_1_layer_match_lookback", "engine": "neuralforecast", "encoder_n_layers": 1, "decoder_layers": 1}, {"name": "neuralforecast_lstm_2_layers_match_lookback", "engine": "neuralforecast", "encoder_n_layers": 2, "decoder_layers": 2}] |
| selection_mode | stage_3_univariate_lstm_3min |
| candidate_selection | candidate_per_granularity |
| selected_candidate_combinations | [{"granularity": "raw", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_raw_candidate"}, {"granularity": "30s", "difference_order": 0, "transform_name": "level", "training_smoothing_window": "none", "role": "best_project_horizon_30s_candidate"}, {"granularity": "1min", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_1min_candidate"}] |
| use_selected_candidate_combinations | True |
| use_selected_learning_rates | False |
| scaler_type | identity |
| candidate_settings.raw_d1_smooth_none.learning_rate_init | 0.0001 |
| candidate_settings.raw_d1_smooth_none.min_steps | 5000 |
| candidate_settings.raw_d1_smooth_none.max_steps | 5000 |
| candidate_settings.30s_d0_smooth_none.learning_rate_init | 0.01 |
| candidate_settings.30s_d0_smooth_none.min_steps | 5000 |
| candidate_settings.30s_d0_smooth_none.max_steps | 12000 |
| candidate_settings.1min_d1_smooth_none.learning_rate_init | 0.01 |
| candidate_settings.1min_d1_smooth_none.min_steps | 5000 |
| candidate_settings.1min_d1_smooth_none.max_steps | 5000 |
| forecast_output_scale | scaled |

## Metrics
| Split | Granularity | Mae | Rmse | Mape | Smape | Bias | R2 | Transform Name | Training Smoothing Window | Learning Rate Init | Min Steps | Max Steps | Training Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1min | 0.305 | 0.390 | 253.784 | 63.298 | 0.005 | 0.804 | first_difference | none | 0.010 | 5000 | 5000 | 102.091 |
| test | 1min | 0.304 | 0.389 | 249.914 | 63.716 | 0.005 | 0.805 | first_difference | none | 0.010 | 5000 | 5000 | 115.086 |
| test | 30s | 0.306 | 0.390 | 154.260 | 65.732 | -0.037 | 0.805 | level | none | 0.010 | 5000 | 12000 | 324.858 |
| test | 30s | 0.311 | 0.397 | 164.365 | 66.255 | -0.047 | 0.798 | level | none | 0.010 | 5000 | 12000 | 302.550 |
| test | raw | 0.316 | 0.403 | 226.865 | 65.278 | -0.002 | 0.792 | first_difference | none | 0.0001 | 5000 | 5000 | 4135.474 |
| test | raw | 0.316 | 0.403 | 226.596 | 65.247 | 0.002 | 0.792 | first_difference | none | 0.0001 | 5000 | 5000 | 4918.891 |

## LSTM Parameter Meaning
- `h` is the forecast horizon in rows after converting the project 3-minute horizon to each granularity.
- `input_size` is the 3-minute lookback window in rows. The LSTM sees target history only, matching the univariate scope.
- `encoder_n_layers` is the recurrent depth under test. This stage compares one LSTM layer against two LSTM layers.
- `encoder_hidden_size` and `decoder_hidden_size` are matched to the candidate lookback length, keeping model width tied to available history.
- `decoder_layers` mirrors `encoder_n_layers` so encoder and decoder depth change together.
- `recurrent=false` makes the model produce the configured horizon directly, matching the operational 3-minute-ahead question.
- Learning rates and training-step caps reuse the Stage 3 MLP candidate-specific runtime policy to avoid adding a second hyperparameter search.

## Run Findings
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

### Best Univariate R2 Comparison

| Granularity | Model Family | Model | Configuration | R2 |
|---|---|---|---|---|
| 1min | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_2_layers_match_lookback | neuralforecast_lstm_2_layers_match_lookback | 0.805 |
| 30s | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.805 |
| raw | LSTM | NeuralForecast_LSTM_neuralforecast_lstm_1_layer_match_lookback | neuralforecast_lstm_1_layer_match_lookback | 0.792 |