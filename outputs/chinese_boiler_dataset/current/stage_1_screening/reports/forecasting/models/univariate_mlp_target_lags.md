# Univariate MLP Target Lags

## Purpose
- This MLP is a screening baseline, not the final forecasting model.
- Its role is to rank preprocessing candidates generated in Stage 0 using a simple target-lag architecture.
- Learning-rate runs are used as robustness evidence around candidate ranking.

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `1step`.
- Lookback window: `3min`.
- Input features: target lags only.
- Architecture: one hidden layer with hidden units matched to the lookback window.

## Screening Summary
- Preprocessing candidates evaluated: `18`.
- Total MLP training runs evaluated: `72`.
- Full per-run metrics remain in `tables/forecasting_summary/univariate_mlp_test_comparison.csv`.

## Top Five MLP Runs Per Granularity
| Granularity | Candidate Label | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 | Training Seconds |
|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | first_difference | none | 0.010 | 1.510 | 1.896 | 0.960 | 65.838 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.0001 | 1.512 | 1.898 | 0.960 | 67.922 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.001 | 1.515 | 1.898 | 0.960 | 66.074 |
| 1min | 1min_d0_smooth_none | level | none | 0.010 | 1.516 | 1.907 | 0.959 | 72.622 |
| 1min | 1min_d0_smooth_none | level | none | 0.005 | 1.517 | 1.908 | 0.959 | 84.032 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.0001 | 0.879 | 1.109 | 0.986 | 86.460 |
| 30s | 30s_d0_smooth_none | level | none | 0.005 | 0.884 | 1.120 | 0.986 | 75.104 |
| 30s | 30s_d0_smooth_none | level | none | 0.010 | 0.884 | 1.111 | 0.986 | 86.206 |
| 30s | 30s_d0_smooth_none | level | none | 0.001 | 0.885 | 1.114 | 0.986 | 79.948 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.010 | 0.899 | 1.134 | 0.986 | 85.392 |
| raw | raw_d1_smooth_none | first_difference | none | 0.0001 | 0.104 | 0.132 | 1.000 | 234.739 |
| raw | raw_d2_smooth_none | second_difference | none | 0.0001 | 0.106 | 0.133 | 1.000 | 93.252 |
| raw | raw_d1_smooth_none | first_difference | none | 0.001 | 0.110 | 0.138 | 1.000 | 218.520 |
| raw | raw_d2_smooth_none | second_difference | none | 0.001 | 0.110 | 0.139 | 1.000 | 129.499 |
| raw | raw_d2_smooth_none | second_difference | none | 0.010 | 0.112 | 0.142 | 1.000 | 86.202 |

## Smoothing Summary
| Granularity | Training Smoothing Window | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1min | 2min | 2.620 | 3.293 | 0.876 |
| 1min | none | 1.554 | 1.953 | 0.957 |
| 30s | 1min | 1.722 | 2.169 | 0.943 |
| 30s | none | 0.906 | 1.145 | 0.985 |
| raw | 30s | 0.271 | 0.344 | 0.999 |
| raw | none | 0.133 | 0.167 | 1.000 |

## Learning-Rate Summary
| Learning Rate Init | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|
| 0.0001 | 1.110 | 1.393 | 0.966 |
| 0.001 | 1.230 | 1.550 | 0.958 |
| 0.005 | 1.249 | 1.578 | 0.957 |
| 0.010 | 1.214 | 1.527 | 0.960 |