# Forecasting Config Notes

This project forecasts an industrial boiler temperature sensor. The current project story is a 3-minute forecast; older exploratory outputs are kept under `outputs/chinese_boiler_dataset/legacy/pre_current_refactor/` until they are reviewed.

## Output Tree

Run the orchestrator from the repository root with `python -m python_scripts.orchestrator --help`. The same flags are available when launching the script directly.

The stage directories are declared in `artifact_layout.json` and resolved under `current/`. The human-readable index lives in `artifact_index.md` and is copied into each active output tree. Local run archives and legacy results can contain evidence ignored by Git.

- `outputs/chinese_boiler_dataset/current/`: active, presentation-facing artifacts.
- `outputs/chinese_boiler_dataset/current/stage_0_preprocessing/`: preprocessing reports, tables, and plots.
- `outputs/chinese_boiler_dataset/current/stage_1_screening/`: all-candidate one-step MLP screening outputs.
- `outputs/chinese_boiler_dataset/current/stage_2_horizon_impact/`: top-three baseline MLP runs at `1step` and `3min`, plus comparison plots.
- `outputs/chinese_boiler_dataset/current/stage_3_advanced_models/`: model-dependent Stage 3 outputs at the 3-minute horizon.
- `outputs/chinese_boiler_dataset/current/stage_4_multivariate_models/`: model-dependent Stage 4 outputs testing whether historical exogenous variables improve the selected univariate candidate.
- `outputs/chinese_boiler_dataset/history/`: archived forecasting runs, kept untouched by the current-tree refactor.
- `outputs/chinese_boiler_dataset/legacy/pre_current_refactor/`: previous flat active folders moved aside for later review.

The `current/` tree is the stable location used by plot refresh and cross-stage comparisons. `history/` stores one snapshot per completed forecast run. Its manifest records the configuration fingerprint and, where Git is available, the current revision and whether `python_scripts/` has local edits.

| Run mode | Inputs | What it updates |
| --- | --- | --- |
| `--skip-forecasting` | Raw boiler data | Derived CSVs and Stage 0 reports, tables and plots |
| `--forecasting-from-derived` | Existing derived CSVs | Selected forecasting stage and its run archive |
| `--plots-only` | Existing output CSVs for the selected stage | Rebuildable plots and review reports |
| `--replay` | Derived input selected in `boiler_replay.json` | Stage 5 persistence forecasts, replay trace, report and manifest |
| Default | Raw boiler data | Stage 0, selected forecasting stage and its run archive |

The `--forecasting-smoke-test` flag applies the settings in `boiler_smoke_test.json` after stage selection. This profile runs the small MLP check on one CPU device. Explicit candidate and learning-rate limits override the profile.

## Project Stages

- `stage_0_preprocessing`: prepares repaired data, derived granularity datasets, target profiling, scaling, smoothing, differencing, stationarity, and correlation summaries.
- `stage_1_mlp_screening_1step`: runs the assignment-style NeuralForecast MLP over all 72 preprocessing and learning-rate candidates at a `1step` horizon.
- `stage_2_baseline_1step_top3`: reruns the baseline MLP on the best preprocessing candidate per granularity at `1step`.
- `stage_2_baseline_3min_top3`: reruns the same top-three baseline MLP candidates at the project `3min` horizon.
- `stage_2_compare_horizon_impact`: offline plotting workflow comparing the archived `1step` and `3min` Stage 2 runs.
- `stage_3_univariate_mlp_3min`: runnable advanced univariate MLP stage at `3min`.
- `stage_3_univariate_arima_3min`: runnable ARIMA comparison at `3min` on the same selected top-three preprocessing candidates, using rolling 3-minute-ahead forecasting after direct full-test diagnostics showed severe long-path drift. This stage preserves and resumes existing ARIMA CSV outputs because it is too expensive to treat as disposable.
- `stage_3_univariate_exponential_smoothing_3min`: runnable exponential-smoothing comparison at `3min` on the selected top-three preprocessing candidates, using rolling 3-minute-ahead SES/Holt parameter grids plus optimized StatsForecast references.
- `stage_3_univariate_lstm_3min`: runnable final univariate neural stage at `3min`, comparing one-layer and two-layer NeuralForecast LSTM variants with encoder and decoder widths matched to each candidate lookback.
- `stage_4_multivariate_lstm_3min`: runnable first multivariate stage at `3min`, carrying forward only `1min_d1_smooth_none` and comparing `subset_B` against `subset_C` with historical exogenous inputs.
- `stage_4_arimax_3min`: runnable ARIMAX stage at `3min`, carrying forward only `1min_d1_smooth_none` and comparing `subset_B` against `subset_C` with shifted historical exogenous regressors.

Stage 3 is model-dependent. Univariate MLP, ARIMA, and exponential smoothing are runnable families.
Stage 4 is model-dependent. Multivariate LSTM and ARIMAX are runnable families.

## `boiler_replay.json`

Stage 5 uses the derived path relative to the boiler dataset directory, a
60-second sampling interval and a 180-second forecast horizon. Select the data
root with `--data-dir`. The target and timestamp columns come from the existing
boiler configuration.

## `boiler_preprocessing.json`

- `granularity_options`: maps each dataset label to its resampling cadence.
- `resampling_policy.timestamp_column`: timestamp column used during resampling.
- `resampling_policy.input_frequency`: raw sampling cadence of the source data.
- `resampling_policy.label`: timestamp label assigned to each resampled window.
- `resampling_policy.closed`: boundary convention used by `pandas.resample`.
- `resampling_policy.origin`: anchor used to align resampling windows.
- `resampling_policy.drop_partial_windows`: removes incomplete windows at the dataset edges.
- `resampling_policy.default_aggregation`: default reducer applied to numeric columns.
- `resampling_policy.column_aggregations`: per-column aggregation overrides.

## `boiler_forecasting.json`

- `active_stage`: default named stage used by `orchestrator.py`.
- `stages`: named runtime presets. A stage can set horizon, candidate list, model-family switches, and MLP/ARIMA/ETS parameters.
- `candidate_selections.candidate_per_granularity`: the top preprocessing candidate per granularity used for fair Stage 2 horizon comparison.
- `candidate_selections.stage_4_multivariate_candidate`: final Stage 4 candidate list. It contains only `1min_d1_smooth_none`, selected after the Stage 3 univariate model-family comparison.
- `candidate_selections.stage_3_candidate_pool_pending_review`: wider top-tier candidate pool carried from exploratory work. It is intentionally marked pending review; before broader Stage 3 work starts, this list should be re-analysed against the final 3-minute objective and either reduced, confirmed, or replaced.
- `candidate_selection_notes`: plain-language notes explaining why each candidate list exists and whether it is reviewed or pending review.
- `experimental_protocol.dataset_prefix`: dataset name prefix used to resolve derived input frames.
- `experimental_protocol.target_granularities`: raw, 30s, and 1min aggregated datasets used by forecasting models.
- `experimental_protocol.forecast_horizon`: future distance predicted by the active stage.
- `experimental_protocol.lookback_window`: history length used to build MLP lag windows. It is set to `3min`; with `match_lookback`, hidden width equals the resulting lag count per granularity.
- `experimental_protocol.differentiation_orders`: target difference orders evaluated during MLP preparation.
- `experimental_protocol.train_only_smoothing_windows_by_granularity`: smoothing windows applied only inside the chronological train split.
- `experimental_protocol.splits`: chronological train and test fractions.
- `experimental_protocol.scaling.method`: target scaling method used by forecasting models.
- `experimental_protocol.metrics`: metrics written to comparison tables.
- `experimental_protocol.supervised_window.input`: lag-window feature source for the MLP.
- `experimental_protocol.supervised_window.target`: target position used when building each supervised window.
- `experimental_protocol.supervised_window.allow_split_boundary_crossing`: keeps each supervised window inside one chronological split.
- `write_full_forecasts`: writes full per-timestamp forecast CSVs so plots can be regenerated without refitting.
- `write_forecast_plots`: enables forecast comparison plots.
- `run_tracking.enabled`: archives completed forecasting runs into `history/`.
- `run_tracking.tag`: short label appended to the archived run id.
- `run_tracking.history_root`: archive folder name under the dataset output folder.
- `run_tracking.copy_plots`: copies forecasting plots into archived run snapshots.

MLP preparation fits the target scaler on the raw chronological train split, applies it to raw train/test, and then aggregates each split before differencing and train-only smoothing. `univariate.forecast_output_scale` is `scaled`, so MLP, ARIMA, and exponential-smoothing metrics and plots are reported on the same scaled target level.

## Nixtla And StatsForecast Parameters Used

### `NeuralForecast`

Used as the container that fits and predicts the MLP model.

- `models`: contains the configured MLP instance.
- `freq`: timestamp frequency inferred from the active granularity. It tells NeuralForecast how far apart rows are.

### `MLP`

Used for the univariate neural baseline. The project feeds only lagged target values.

- `h`: forecast horizon in rows after converting `1step` or `3min` to the active granularity.
- `input_size`: number of lagged target values in the input window. With the current policy, this covers 3 minutes of history.
- `hidden_size`: hidden-layer width. `match_lookback` uses the same number as `input_size`; `fixed` uses `hidden_units`.
- `num_layers`: number of hidden layers.
- `learning_rate`: current learning rate from the active stage grid.
- `max_steps`: training-step cap.
- `batch_size`: number of series per batch. This project uses one univariate series.
- `windows_batch_size`: number of supervised windows sampled per training batch.
- `random_seed`: reproducibility seed.
- `accelerator`, `devices`: PyTorch Lightning hardware settings, usually GPU with one device when available.
- `dataloader_kwargs`: Windows-friendly loader settings, currently zero workers and optional pinned memory.
- `candidate_settings`: Stage-specific per-candidate MLP settings. Stage 3 MLP uses this to keep one learning rate per selected candidate and to give 30s a larger training-step cap.

### `LSTM`

Used as the final univariate neural model family and the first multivariate Stage 4 model family.

- `h`: forecast horizon in rows after converting the 3-minute objective to each granularity.
- `input_size`: number of target-history rows consumed by the LSTM. It covers the same 3-minute lookback as MLP.
- `encoder_n_layers`: number of stacked LSTM layers. Stage 3 tests one layer and two layers.
- `encoder_hidden_size`: LSTM hidden-state width. `match_lookback` sets it equal to the candidate lookback steps.
- `decoder_layers`: MLP decoder depth after the LSTM encoder. It mirrors `encoder_n_layers` in this stage.
- `decoder_hidden_size`: decoder width. `match_encoder` keeps it equal to `encoder_hidden_size`.
- `recurrent`: false, so the model predicts the configured horizon directly instead of recursively stepping through intermediate forecasts.
- `encoder_dropout`: dropout applied to LSTM outputs. It is not the LSTM gate coefficient; it is a regularization value. Stage 4 tests `0.0`, `0.1`, and `0.2`.
- `learning_rate`, `min_steps`, `max_steps`: optimizer/runtime policy. Stage 4 tests only two learning rates for `1min_d1_smooth_none`: the original Stage 4 value `0.01` and the Stage 1 second-best value `0.001`.
- `batch_size`, `windows_batch_size`, `inference_windows_batch_size`: training and inference batching controls reused from MLP.
- `scaler_type`: set to `identity` because the project already scales the target before model fitting.
- `hist_exog_list`: Stage 4 only. These are historical exogenous columns from `subset_B` or `subset_C`; no future-known exogenous variables are assumed.
- `futr_exog_list`: Stage 4 keeps this empty because the operational question does not assume future sensor/control values are known.

For Stage 4, `subset_B` contains the selected physical/process variables, while `subset_C` adds desuperheating control-loop variables. Exogenous columns are train-standardized in level form; only the target uses the selected `1min_d1_smooth_none` transformation. The final LSTM grid keeps the single-layer architecture fixed and searches only two learning rates plus encoder dropout.

### `cross_validation`

Used as the NeuralForecast fit/predict call for a chronological holdout block, not as teacher-style repeated cross-validation.

- `df`: train plus test series in NeuralForecast format (`unique_id`, `ds`, `y`).
- `n_windows`: one evaluation window.
- `val_size`: zero, so no separate validation fold is carved out.
- `test_size`: chronological test-block size.
- `step_size`: test-block size, so there is one final holdout forecast block.

### `StatsForecast`

Used as the container for ARIMA and exponential-smoothing models.

- `models`: list containing the configured ARIMA/ETS-family model.
- `freq`: active time frequency for the granularity.
- `n_jobs`: parallel job count used by StatsForecast.

### `ARIMA`

Used for the Stage 3 classical univariate comparison. ARIMA is run on the selected preprocessed candidate series, so preprocessing differencing and ARIMA `d` are additive.

- `evaluation_modes`: final ARIMA uses `rolling_horizon`; `direct_test_path` was retained only as a diagnostic contrast and dropped from the full grid after drift checks.
- `p_values`, `q_values`: small configured AR and MA lag values. Stage 3 starts from `1, 2, 3`.
- `allow_mixed_p_q`: when true, tests the Cartesian grid of `p_values x q_values`, so p and q can differ.
- `include_local_minima_in_p_q_grid`: adds each candidate's local-minima lag signal as an equal `(p, q)` pair. It is not crossed against the smaller p/q grid values.
- `use_local_minima_as_max_p_q`: estimates the local-minima lag first and uses it as the selected candidate's maximum p/q signal.
- `d_grid`: ARIMA differencing values tested on top of the preprocessing difference order.
- `max_effective_difference_order`: caps `preprocessing_difference_order + arima d` to avoid accidental overdifferencing.
- `rolling_max_windows_by_granularity`: caps repeated rolling-origin fits by granularity while sampling across the test period.
- `include_persistence_baseline`: adds a separate rolling baseline that predicts the 3-minute-ahead value as the last available value.
- `resume_existing_outputs`: loads existing ARIMA metrics and forecasts from the official output folder before writing new rows. This protects long runs when a task is interrupted and later resumed.
- `preserve_existing_forecasting_outputs`: stage-level setting that prevents pruning the official ARIMA output folder before the run starts.
- `timeout_seconds_per_fit` and `timeout_seconds_by_granularity`: child-process timeout caps for each ARIMA order, including the full rolling-horizon order evaluation. Timed-out orders are recorded as failed and the grid continues. Current ARIMA caps are 5 minutes for 1min, 10 minutes for 30s, and 35 minutes for raw.
- `season_length`: one, because the current ARIMA setup is non-seasonal.
- `seasonal_order`: `(0, 0, 0)`, meaning no seasonal ARIMA component.
- `method`: fitting method passed through to StatsForecast.

### Stage 4 `ARIMAX`

Used for the second multivariate Stage 4 family. It uses the same StatsForecast `ARIMA` model with exogenous regressors and carries forward only `1min_d1_smooth_none`.

- `feature_sets`: compares `subset_B` and `subset_C`.
- `grids_by_feature_set`: subset-specific `(p, d, q)` grids. `subset_B` tests 16 orders and `subset_C` tests 12 orders.
- `d_values`: fixed at zero because the selected target candidate is already first-differenced before ARIMAX fitting.
- `exogenous_timing`: `historical_shifted`; a target row at time `t` receives exogenous values from `t - horizon`.
- `X_df`: passed to StatsForecast for the forecast horizon, but it contains shifted historical values rather than true future sensor readings.
- `standardize_exogenous`: exogenous variables are standardized using train rows only.
- `rolling_max_windows`: caps the rolling-origin evaluation at 120 windows for the 1-minute candidate.
- `include_persistence_baseline`: adds one rolling persistence baseline per feature set.
- `preserve_existing_forecasting_outputs`: prevents partial ARIMAX CSVs from being deleted before a resumed run.

### Exponential Smoothing / ETS

Used for the Stage 3 smoothing comparison. The manual SES and Holt grids are the primary parameter evidence; optimized StatsForecast models are reference checks.

- `evaluation_modes`: final ETS uses `rolling_horizon`, matching the 3-minute operational forecasting question.
- `alpha_grid`: manual SES/Holt level-smoothing values tested.
- `beta_grid`: manual Holt trend-smoothing values tested. Pairs are filtered to `beta <= alpha`.
- `include_optimized_references`: adds StatsForecast optimized SES, Holt, and AutoETS reference models.
- `include_persistence_baseline`: adds a separate rolling baseline that predicts the 3-minute-ahead value as the last available value.
- `rolling_max_windows_by_granularity`: caps repeated rolling-origin fits by granularity while sampling across the test period.
- `error_type`: Holt error type passed to StatsForecast for the optimized reference, currently additive.
- `ets_model`: AutoETS model string, currently `ZZN`, allowing automatic error/trend selection with no seasonality.

### `SimpleExponentialSmoothingOptimized`

Used as an optimized SES reference. StatsForecast optimizes alpha internally but does not expose it directly, so the project recomputes alpha from the same SES squared-error objective for reporting.

### `Holt`

Used as an optimized trend-aware reference. The project extracts optimized alpha and beta from `model.model_["par"]`.

### `AutoETS`

Used as an optimized ETS reference. The project extracts alpha, beta, gamma, and phi from `model.model_["par"]` when those parameters are active.

## Runtime Arguments

- `--skip-forecasting`: regenerates Stage 0 preprocessing artifacts without fitting forecasting models.
- `--forecasting-from-derived`: skips preprocessing and loads existing `data/chinese_boiler_dataset/derived/subset_B_*` CSV files for forecasting.
- `--forecasting-stage`: overrides `active_stage` for a single run.
- `--forecasting-models`: comma-separated univariate model families to run without editing JSON. Valid values are `mlp`, `arima`, and `ets`.
- `--forecasting-smoke-test`: runs one candidate and one learning rate for one training step.
- `--max-candidates`: limits MLP candidates for timing tests without editing JSON.
- `--max-learning-rates`: limits learning-rate options for timing tests without editing JSON.

## Offline Plot Scripts

- `python -m python_scripts.plots --compare-archived-stages`: compares two archived Stage 2 MLP runs on the same preprocessing candidates. It writes metric bars and forecast/error overlays under `current/stage_2_horizon_impact/comparison/`.
- `python -m python_scripts.orchestrator --plots-only --forecasting-stage stage_4_multivariate_model_comparison` regenerates the Stage 4 comparison from the current multivariate LSTM and ARIMAX metrics. Use `--output-dir` to point to a separate outputs tree. Both model families need scored metrics. The report uses the ARIMAX run's saved baseline, with the configured reference as a fallback for older outputs.
- `python -m python_scripts.plots --review-stage3-univariate`: writes `current/stage_3_advanced_models/model_comparison/` with best Stage 3 MLP, ARIMA, ETS, and LSTM metrics per granularity, an R2 plot across granularities, and the final univariate conclusion.
- `python -m python_scripts.plots.offline_stage2`: legacy helper for the old advanced univariate result set. Treat its outputs as legacy.

## Legacy Cleanup

After the current-tree migration, review `outputs/chinese_boiler_dataset/legacy/pre_current_refactor/`. Promote only artifacts that support the final story into the staged `current/` folders; exclude or remove the rest from Git commits.
