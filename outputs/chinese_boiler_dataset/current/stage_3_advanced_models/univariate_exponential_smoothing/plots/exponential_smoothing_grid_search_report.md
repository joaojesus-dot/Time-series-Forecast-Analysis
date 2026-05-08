# Stage 3 Exponential Smoothing Grid Search Review

## Scope
This report is generated from saved Stage 3 exponential-smoothing artifacts. It does not rerun models.

## Evaluation Concepts
- `rolling_horizon` repeatedly fits the smoothing model using only observations available before each forecast origin, then predicts the configured 3-minute target.
- `alpha` controls how strongly the model updates the current level from the newest observation.
- `beta` controls how strongly Holt's method updates the trend. The manual Holt grid keeps `beta <= alpha` to avoid unstable combinations.
- Manual SES and Holt grids are the primary evidence for parameter choice; optimized StatsForecast models are included as reference checks.
- `Persistence_rolling_horizon` predicts that the future target equals the last available target value and is the minimum baseline.

## Grid Planning

| Candidate | Rolling Windows | Models |
|---|---:|---:|
| raw_d1_smooth_none | 480 | 66 |
| 30s_d0_smooth_none | 240 | 66 |
| 1min_d1_smooth_none | 120 | 66 |

## Best Model Per Candidate

| Candidate | Family | Model | Alpha | Beta | R2 | MAE | RMSE |
|---|---|---|---:|---:|---:|---:|---:|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.0233 | 0.0001 | 0.8079 | 0.3129 | 0.3923 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | 0.9900 | nan | 0.7992 | 0.3216 | 0.3927 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | 0.1000 | nan | 0.5224 | 0.4967 | 0.6134 |

## Top 3 Parameter Combinations By Candidate And Family

| candidate_label | smoothing_model_family | model | alpha | beta | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.0233 | 0.0001 | 0.3129 | 0.3923 | 0.8079 |
| 1min_d1_smooth_none | Holt | holt_optimized_reference | 0.0227 | 0.0001 | 0.3129 | 0.3924 | 0.8078 |
| 1min_d1_smooth_none | Holt | holt_alpha_0p1_beta_0p1 | 0.1000 | 0.1000 | 0.3841 | 0.4779 | 0.7148 |
| 1min_d1_smooth_none | Holt | holt_alpha_0p2_beta_0p1 | 0.2000 | 0.1000 | 0.3974 | 0.5142 | 0.6699 |
| 1min_d1_smooth_none | SES | ses_optimized_reference | 0.0609 |  | 0.3277 | 0.4155 | 0.7845 |
| 1min_d1_smooth_none | SES | ses_alpha_0p1 | 0.1000 |  | 0.3415 | 0.4310 | 0.7681 |
| 1min_d1_smooth_none | SES | ses_alpha_0p2 | 0.2000 |  | 0.3558 | 0.4530 | 0.7438 |
| 30s_d0_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.9999 | 0.2001 | 0.3293 | 0.4036 | 0.7879 |
| 30s_d0_smooth_none | Holt | holt_optimized_reference | 0.9999 | 0.2001 | 0.3293 | 0.4036 | 0.7879 |
| 30s_d0_smooth_none | Holt | holt_alpha_0p9_beta_0p1 | 0.9000 | 0.1000 | 0.3697 | 0.4704 | 0.7119 |
| 30s_d0_smooth_none | Holt | holt_alpha_0p8_beta_0p1 | 0.8000 | 0.1000 | 0.3718 | 0.4732 | 0.7085 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | 0.9900 |  | 0.3216 | 0.3927 | 0.7992 |
| 30s_d0_smooth_none | SES | ses_alpha_0p9 | 0.9000 |  | 0.3225 | 0.3944 | 0.7975 |
| 30s_d0_smooth_none | SES | ses_alpha_0p8 | 0.8000 |  | 0.3236 | 0.3971 | 0.7947 |
| raw_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.9999 |  | 0.7126 | 0.8773 | 0.0232 |
| raw_d1_smooth_none | Holt | holt_optimized_reference | 0.9999 | 0.0001 | 0.7128 | 0.8775 | 0.0228 |
| raw_d1_smooth_none | Holt | holt_alpha_0p1_beta_0p1 | 0.1000 | 0.1000 | 1.1113 | 1.3867 | -1.4404 |
| raw_d1_smooth_none | Holt | holt_alpha_0p2_beta_0p1 | 0.2000 | 0.1000 | 1.3161 | 1.6695 | -2.5375 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | 0.1000 |  | 0.4967 | 0.6134 | 0.5224 |
| raw_d1_smooth_none | SES | ses_alpha_0p2 | 0.2000 |  | 0.5589 | 0.6918 | 0.3927 |
| raw_d1_smooth_none | SES | ses_alpha_0p3 | 0.3000 |  | 0.5955 | 0.7385 | 0.3078 |

## Exponential Smoothing Versus Persistence

| candidate_label | comparison_model | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- |
| 1min_d1_smooth_none | Best exponential smoothing | auto_ets_nonseasonal_reference | 0.3129 | 0.3923 | 0.8079 |
| 1min_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.3016 | 0.3768 | 0.8228 |
| 30s_d0_smooth_none | Best exponential smoothing | ses_optimized_reference | 0.3216 | 0.3927 | 0.7992 |
| 30s_d0_smooth_none | Persistence | Persistence_rolling_horizon | 0.3216 | 0.3925 | 0.7994 |
| raw_d1_smooth_none | Best exponential smoothing | ses_alpha_0p1 | 0.4967 | 0.6134 | 0.5224 |
| raw_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.3284 | 0.4181 | 0.7781 |

## Parameter Extraction
Optimized reference rows summarize alpha/beta/gamma/phi across rolling refits. Manual-grid rows use the configured fixed values.

## Supporting Artifacts
- `grid_search/*_ses_*_by_alpha.png`
- `grid_search/*_holt_*_alpha_beta_heatmap.png`
- `metrics/best_exponential_smoothing_by_candidate.csv`
- `forecast_windows/*_best_exponential_smoothing_forecast.png`
