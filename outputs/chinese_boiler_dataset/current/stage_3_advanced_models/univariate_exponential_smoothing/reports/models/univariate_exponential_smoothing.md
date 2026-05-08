# Univariate Exponential Smoothing

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.

## Active Configuration
| Key | Value |
|---|---|
| enabled | True |
| season_length | 1 |
| candidate_selection | candidate_per_granularity |
| selected_candidate_combinations | [{"granularity": "raw", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_raw_candidate"}, {"granularity": "30s", "difference_order": 0, "transform_name": "level", "training_smoothing_window": "none", "role": "best_project_horizon_30s_candidate"}, {"granularity": "1min", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_1min_candidate"}] |
| use_selected_candidate_combinations | True |
| evaluation_modes | ["rolling_horizon"] |
| alpha_grid | [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] |
| beta_grid | [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] |
| include_optimized_references | True |
| include_persistence_baseline | True |
| rolling_max_windows_by_granularity.raw | 480 |
| rolling_max_windows_by_granularity.30s | 240 |
| rolling_max_windows_by_granularity.1min | 120 |
| ets_model | ZZN |
| error_type | A |

## Metrics
| Granularity | Candidate Label | Evaluation Mode | Smoothing Model Family | Model | Parameter Source | Alpha | Beta | Gamma | Phi | Mae | Rmse | Mape | Smape | Bias | R2 | Rolling Windows | Rolling Horizon Steps | Forecast Output Scale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | rolling_horizon | persistence | Persistence_rolling_horizon | persistence_baseline |  |  |  |  | 0.302 | 0.377 | 97.853 | 63.560 | 0.003 | 0.823 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 0.023 | 0.0001 |  | 0.800 | 0.313 | 0.392 | 100.621 | 65.672 | -0.001 | 0.808 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0 | manual_grid | 0.100 | 0.000 |  |  | 2.419 | 2.457 | 852.576 | 146.935 | 2.419 | -6.537 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0p1 | manual_grid | 0.100 | 0.100 |  |  | 0.384 | 0.478 | 124.178 | 73.985 | -0.001 | 0.715 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0 | manual_grid | 0.200 | 0.000 |  |  | 1.318 | 1.394 | 463.300 | 124.604 | 1.318 | -1.426 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p1 | manual_grid | 0.200 | 0.100 |  |  | 0.397 | 0.514 | 120.490 | 72.692 | -0.003 | 0.670 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p2 | manual_grid | 0.200 | 0.200 |  |  | 0.437 | 0.574 | 124.776 | 72.757 | -0.007 | 0.588 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0 | manual_grid | 0.300 | 0.000 |  |  | 0.960 | 1.060 | 338.902 | 112.310 | 0.953 | -0.401 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p1 | manual_grid | 0.300 | 0.100 |  |  | 0.399 | 0.521 | 117.183 | 70.597 | -0.003 | 0.661 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p2 | manual_grid | 0.300 | 0.200 |  |  | 0.439 | 0.568 | 126.759 | 74.310 | -0.007 | 0.597 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p3 | manual_grid | 0.300 | 0.300 |  |  | 0.482 | 0.608 | 140.665 | 79.924 | -0.010 | 0.538 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0 | manual_grid | 0.400 | 0.000 |  |  | 0.800 | 0.905 | 283.523 | 100.504 | 0.774 | -0.023 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p1 | manual_grid | 0.400 | 0.100 |  |  | 0.406 | 0.526 | 122.202 | 71.094 | 0.002 | 0.655 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p2 | manual_grid | 0.400 | 0.200 |  |  | 0.449 | 0.572 | 136.785 | 77.659 | -0.0004545 | 0.591 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p3 | manual_grid | 0.400 | 0.300 |  |  | 0.490 | 0.618 | 153.060 | 81.953 | -0.001 | 0.523 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p4 | manual_grid | 0.400 | 0.400 |  |  | 0.520 | 0.664 | 164.881 | 85.588 | 0.0005908 | 0.450 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0 | manual_grid | 0.500 | 0.000 |  |  | 0.715 | 0.824 | 256.609 | 96.255 | 0.670 | 0.153 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p1 | manual_grid | 0.500 | 0.100 |  |  | 0.415 | 0.535 | 133.518 | 73.706 | 0.009 | 0.643 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p2 | manual_grid | 0.500 | 0.200 |  |  | 0.458 | 0.584 | 150.852 | 80.122 | 0.010 | 0.574 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p3 | manual_grid | 0.500 | 0.300 |  |  | 0.493 | 0.634 | 166.273 | 83.830 | 0.013 | 0.498 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p4 | manual_grid | 0.500 | 0.400 |  |  | 0.529 | 0.683 | 179.137 | 84.756 | 0.019 | 0.417 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p5 | manual_grid | 0.500 | 0.500 |  |  | 0.571 | 0.731 | 196.847 | 89.338 | 0.028 | 0.333 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0 | manual_grid | 0.600 | 0.000 |  |  | 0.662 | 0.779 | 240.472 | 90.698 | 0.603 | 0.243 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p1 | manual_grid | 0.600 | 0.100 |  |  | 0.431 | 0.550 | 147.884 | 78.445 | 0.018 | 0.623 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p2 | manual_grid | 0.600 | 0.200 |  |  | 0.472 | 0.603 | 166.215 | 81.955 | 0.022 | 0.545 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p3 | manual_grid | 0.600 | 0.300 |  |  | 0.513 | 0.658 | 183.384 | 85.073 | 0.029 | 0.459 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p4 | manual_grid | 0.600 | 0.400 |  |  | 0.563 | 0.714 | 202.698 | 88.110 | 0.040 | 0.363 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p5 | manual_grid | 0.600 | 0.500 |  |  | 0.608 | 0.771 | 222.644 | 91.586 | 0.052 | 0.258 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p6 | manual_grid | 0.600 | 0.600 |  |  | 0.646 | 0.830 | 241.841 | 94.045 | 0.065 | 0.140 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0 | manual_grid | 0.700 | 0.000 |  |  | 0.629 | 0.755 | 230.412 | 87.796 | 0.558 | 0.288 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p1 | manual_grid | 0.700 | 0.100 |  |  | 0.449 | 0.570 | 163.025 | 80.852 | 0.028 | 0.594 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p2 | manual_grid | 0.700 | 0.200 |  |  | 0.495 | 0.630 | 184.166 | 84.877 | 0.035 | 0.504 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p3 | manual_grid | 0.700 | 0.300 |  |  | 0.545 | 0.692 | 204.017 | 88.143 | 0.046 | 0.402 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p4 | manual_grid | 0.700 | 0.400 |  |  | 0.595 | 0.757 | 225.854 | 90.767 | 0.059 | 0.284 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p5 | manual_grid | 0.700 | 0.500 |  |  | 0.641 | 0.825 | 248.240 | 93.375 | 0.074 | 0.151 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p6 | manual_grid | 0.700 | 0.600 |  |  | 0.691 | 0.896 | 271.946 | 98.003 | 0.090 | -0.001 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p7 | manual_grid | 0.700 | 0.700 |  |  | 0.748 | 0.970 | 296.767 | 101.980 | 0.107 | -0.174 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0 | manual_grid | 0.800 | 0.000 |  |  | 0.611 | 0.747 | 224.834 | 85.011 | 0.526 | 0.304 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p1 | manual_grid | 0.800 | 0.100 |  |  | 0.470 | 0.597 | 178.979 | 82.481 | 0.038 | 0.555 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p2 | manual_grid | 0.800 | 0.200 |  |  | 0.524 | 0.664 | 203.466 | 88.330 | 0.048 | 0.449 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p3 | manual_grid | 0.800 | 0.300 |  |  | 0.578 | 0.736 | 227.060 | 92.123 | 0.061 | 0.324 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p4 | manual_grid | 0.800 | 0.400 |  |  | 0.632 | 0.811 | 250.702 | 94.577 | 0.076 | 0.178 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p5 | manual_grid | 0.800 | 0.500 |  |  | 0.690 | 0.891 | 277.318 | 98.365 | 0.093 | 0.008 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p6 | manual_grid | 0.800 | 0.600 |  |  | 0.753 | 0.975 | 304.536 | 100.565 | 0.110 | -0.187 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p7 | manual_grid | 0.800 | 0.700 |  |  | 0.821 | 1.063 | 334.748 | 103.995 | 0.128 | -0.412 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p8 | manual_grid | 0.800 | 0.800 |  |  | 0.893 | 1.156 | 367.160 | 107.354 | 0.145 | -0.668 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0 | manual_grid | 0.900 | 0.000 |  |  | 0.605 | 0.749 | 227.900 | 84.340 | 0.503 | 0.300 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p1 | manual_grid | 0.900 | 0.100 |  |  | 0.494 | 0.630 | 195.354 | 83.963 | 0.047 | 0.505 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p2 | manual_grid | 0.900 | 0.200 |  |  | 0.554 | 0.707 | 223.188 | 91.439 | 0.059 | 0.377 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p3 | manual_grid | 0.900 | 0.300 |  |  | 0.616 | 0.789 | 250.647 | 96.641 | 0.073 | 0.222 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p4 | manual_grid | 0.900 | 0.400 |  |  | 0.680 | 0.878 | 278.888 | 99.428 | 0.089 | 0.038 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p5 | manual_grid | 0.900 | 0.500 |  |  | 0.747 | 0.972 | 308.662 | 101.205 | 0.106 | -0.180 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p6 | manual_grid | 0.900 | 0.600 |  |  | 0.821 | 1.073 | 341.079 | 103.371 | 0.123 | -0.437 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p7 | manual_grid | 0.900 | 0.700 |  |  | 0.904 | 1.180 | 377.624 | 108.043 | 0.138 | -0.739 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p8 | manual_grid | 0.900 | 0.800 |  |  | 0.994 | 1.295 | 416.898 | 112.485 | 0.151 | -1.093 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p9 | manual_grid | 0.900 | 0.900 |  |  | 1.087 | 1.417 | 457.472 | 115.586 | 0.162 | -1.508 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | Holt | holt_optimized_reference | statsforecast_optimized_reference | 0.023 | 0.0001015 |  | 0.809 | 0.313 | 0.392 | 100.797 | 65.637 | -0.000589 | 0.808 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p1 | manual_grid | 0.100 |  |  |  | 0.342 | 0.431 | 108.831 | 67.980 | 0.001 | 0.768 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p2 | manual_grid | 0.200 |  |  |  | 0.356 | 0.453 | 110.722 | 68.784 | -0.0003155 | 0.744 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p3 | manual_grid | 0.300 |  |  |  | 0.358 | 0.463 | 109.112 | 66.469 | 0.0008402 | 0.733 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p4 | manual_grid | 0.400 |  |  |  | 0.362 | 0.470 | 110.889 | 66.735 | 0.005 | 0.724 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p5 | manual_grid | 0.500 |  |  |  | 0.370 | 0.480 | 119.231 | 68.640 | 0.010 | 0.713 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p6 | manual_grid | 0.600 |  |  |  | 0.383 | 0.493 | 129.502 | 70.345 | 0.017 | 0.697 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p7 | manual_grid | 0.700 |  |  |  | 0.399 | 0.509 | 142.359 | 74.026 | 0.025 | 0.676 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p8 | manual_grid | 0.800 |  |  |  | 0.417 | 0.531 | 155.448 | 75.689 | 0.032 | 0.649 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p9 | manual_grid | 0.900 |  |  |  | 0.436 | 0.556 | 168.691 | 77.217 | 0.039 | 0.614 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | SES | ses_optimized_reference | statsforecast_optimized_reference | 0.061 |  |  |  | 0.328 | 0.416 | 106.551 | 65.587 | 0.012 | 0.784 | 120 | 3 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | persistence | Persistence_rolling_horizon | persistence_baseline |  |  |  |  | 0.322 | 0.393 | 247.733 | 69.213 | -0.023 | 0.799 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 1.000 | 0.200 |  | 0.800 | 0.329 | 0.404 | 276.142 | 69.819 | -0.036 | 0.788 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0 | manual_grid | 0.100 | 0.000 |  |  | 2.704 | 2.749 | 2389.172 | 149.846 | 2.704 | -8.841 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0p1 | manual_grid | 0.100 | 0.100 |  |  | 0.510 | 0.659 | 366.679 | 86.314 | -0.004 | 0.435 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0 | manual_grid | 0.200 | 0.000 |  |  | 1.797 | 1.856 | 1603.044 | 137.950 | 1.797 | -3.485 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p1 | manual_grid | 0.200 | 0.100 |  |  | 0.465 | 0.588 | 371.895 | 81.788 | -0.012 | 0.550 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p2 | manual_grid | 0.200 | 0.200 |  |  | 0.479 | 0.622 | 370.145 | 82.419 | -0.019 | 0.496 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0 | manual_grid | 0.300 | 0.000 |  |  | 1.492 | 1.556 | 1351.092 | 132.132 | 1.492 | -2.151 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p1 | manual_grid | 0.300 | 0.100 |  |  | 0.422 | 0.539 | 338.749 | 77.204 | -0.020 | 0.622 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p2 | manual_grid | 0.300 | 0.200 |  |  | 0.428 | 0.556 | 315.422 | 78.159 | -0.030 | 0.598 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p3 | manual_grid | 0.300 | 0.300 |  |  | 0.430 | 0.569 | 305.463 | 76.332 | -0.041 | 0.579 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0 | manual_grid | 0.400 | 0.000 |  |  | 1.338 | 1.404 | 1231.946 | 128.375 | 1.338 | -1.566 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p1 | manual_grid | 0.400 | 0.100 |  |  | 0.399 | 0.511 | 316.919 | 75.133 | -0.026 | 0.661 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p2 | manual_grid | 0.400 | 0.200 |  |  | 0.410 | 0.532 | 309.292 | 75.565 | -0.039 | 0.631 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p3 | manual_grid | 0.400 | 0.300 |  |  | 0.427 | 0.557 | 346.549 | 75.649 | -0.052 | 0.596 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p4 | manual_grid | 0.400 | 0.400 |  |  | 0.455 | 0.589 | 400.468 | 78.113 | -0.063 | 0.548 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0 | manual_grid | 0.500 | 0.000 |  |  | 1.245 | 1.312 | 1163.723 | 125.413 | 1.245 | -1.241 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p1 | manual_grid | 0.500 | 0.100 |  |  | 0.387 | 0.494 | 308.928 | 75.182 | -0.031 | 0.682 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p2 | manual_grid | 0.500 | 0.200 |  |  | 0.404 | 0.521 | 322.171 | 75.691 | -0.045 | 0.647 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p3 | manual_grid | 0.500 | 0.300 |  |  | 0.426 | 0.550 | 364.997 | 76.083 | -0.057 | 0.607 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p4 | manual_grid | 0.500 | 0.400 |  |  | 0.455 | 0.581 | 405.149 | 78.343 | -0.066 | 0.560 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p5 | manual_grid | 0.500 | 0.500 |  |  | 0.480 | 0.611 | 429.581 | 78.907 | -0.072 | 0.513 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0 | manual_grid | 0.600 | 0.000 |  |  | 1.183 | 1.250 | 1119.586 | 123.419 | 1.183 | -1.035 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p1 | manual_grid | 0.600 | 0.100 |  |  | 0.380 | 0.484 | 309.708 | 74.136 | -0.034 | 0.695 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p2 | manual_grid | 0.600 | 0.200 |  |  | 0.399 | 0.514 | 329.818 | 75.150 | -0.048 | 0.656 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p3 | manual_grid | 0.600 | 0.300 |  |  | 0.426 | 0.545 | 370.374 | 76.553 | -0.059 | 0.614 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p4 | manual_grid | 0.600 | 0.400 |  |  | 0.454 | 0.577 | 399.576 | 77.082 | -0.067 | 0.567 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p5 | manual_grid | 0.600 | 0.500 |  |  | 0.480 | 0.608 | 416.917 | 81.355 | -0.072 | 0.519 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p6 | manual_grid | 0.600 | 0.600 |  |  | 0.507 | 0.640 | 428.479 | 86.216 | -0.075 | 0.467 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0 | manual_grid | 0.700 | 0.000 |  |  | 1.138 | 1.206 | 1088.625 | 121.910 | 1.138 | -0.894 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p1 | manual_grid | 0.700 | 0.100 |  |  | 0.375 | 0.478 | 309.685 | 73.104 | -0.037 | 0.703 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p2 | manual_grid | 0.700 | 0.200 |  |  | 0.398 | 0.510 | 335.575 | 74.534 | -0.050 | 0.662 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p3 | manual_grid | 0.700 | 0.300 |  |  | 0.428 | 0.542 | 371.769 | 76.162 | -0.061 | 0.617 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p4 | manual_grid | 0.700 | 0.400 |  |  | 0.458 | 0.576 | 399.333 | 79.832 | -0.068 | 0.567 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p5 | manual_grid | 0.700 | 0.500 |  |  | 0.486 | 0.611 | 419.829 | 85.412 | -0.072 | 0.513 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p6 | manual_grid | 0.700 | 0.600 |  |  | 0.514 | 0.648 | 434.717 | 87.817 | -0.076 | 0.454 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p7 | manual_grid | 0.700 | 0.700 |  |  | 0.543 | 0.687 | 448.617 | 89.629 | -0.078 | 0.386 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0 | manual_grid | 0.800 | 0.000 |  |  | 1.104 | 1.173 | 1065.665 | 120.720 | 1.104 | -0.792 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p1 | manual_grid | 0.800 | 0.100 |  |  | 0.372 | 0.473 | 309.704 | 73.403 | -0.038 | 0.708 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p2 | manual_grid | 0.800 | 0.200 |  |  | 0.398 | 0.507 | 339.784 | 74.727 | -0.052 | 0.665 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p3 | manual_grid | 0.800 | 0.300 |  |  | 0.432 | 0.542 | 375.518 | 78.103 | -0.061 | 0.617 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p4 | manual_grid | 0.800 | 0.400 |  |  | 0.463 | 0.579 | 404.802 | 82.583 | -0.068 | 0.563 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p5 | manual_grid | 0.800 | 0.500 |  |  | 0.493 | 0.618 | 427.437 | 87.233 | -0.072 | 0.503 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p6 | manual_grid | 0.800 | 0.600 |  |  | 0.525 | 0.658 | 446.162 | 89.948 | -0.074 | 0.436 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p7 | manual_grid | 0.800 | 0.700 |  |  | 0.558 | 0.700 | 464.733 | 92.490 | -0.076 | 0.361 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p8 | manual_grid | 0.800 | 0.800 |  |  | 0.598 | 0.743 | 485.074 | 96.592 | -0.076 | 0.281 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0 | manual_grid | 0.900 | 0.000 |  |  | 1.078 | 1.148 | 1047.948 | 119.728 | 1.078 | -0.716 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p1 | manual_grid | 0.900 | 0.100 |  |  | 0.370 | 0.470 | 309.843 | 72.963 | -0.039 | 0.712 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p2 | manual_grid | 0.900 | 0.200 |  |  | 0.400 | 0.507 | 344.012 | 75.078 | -0.052 | 0.666 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p3 | manual_grid | 0.900 | 0.300 |  |  | 0.436 | 0.544 | 380.694 | 79.794 | -0.061 | 0.614 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p4 | manual_grid | 0.900 | 0.400 |  |  | 0.469 | 0.584 | 411.037 | 84.543 | -0.067 | 0.556 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p5 | manual_grid | 0.900 | 0.500 |  |  | 0.501 | 0.625 | 435.314 | 89.080 | -0.070 | 0.492 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p6 | manual_grid | 0.900 | 0.600 |  |  | 0.535 | 0.667 | 456.232 | 91.958 | -0.071 | 0.421 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p7 | manual_grid | 0.900 | 0.700 |  |  | 0.571 | 0.709 | 475.665 | 94.515 | -0.071 | 0.345 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p8 | manual_grid | 0.900 | 0.800 |  |  | 0.610 | 0.750 | 494.947 | 97.677 | -0.070 | 0.267 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p9 | manual_grid | 0.900 | 0.900 |  |  | 0.645 | 0.789 | 511.887 | 99.963 | -0.068 | 0.190 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Holt | holt_optimized_reference | statsforecast_optimized_reference | 1.000 | 0.200 |  | 0.800 | 0.329 | 0.404 | 276.142 | 69.819 | -0.036 | 0.788 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p1 | manual_grid | 0.100 |  |  |  | 0.383 | 0.498 | 225.278 | 74.052 | 0.003 | 0.677 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p2 | manual_grid | 0.200 |  |  |  | 0.354 | 0.464 | 225.187 | 72.225 | -0.003 | 0.720 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p3 | manual_grid | 0.300 |  |  |  | 0.344 | 0.441 | 233.639 | 70.243 | -0.008 | 0.747 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p4 | manual_grid | 0.400 |  |  |  | 0.337 | 0.425 | 238.085 | 69.353 | -0.012 | 0.765 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p5 | manual_grid | 0.500 |  |  |  | 0.332 | 0.414 | 241.058 | 69.542 | -0.015 | 0.777 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p6 | manual_grid | 0.600 |  |  |  | 0.328 | 0.406 | 242.682 | 68.914 | -0.018 | 0.785 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p7 | manual_grid | 0.700 |  |  |  | 0.325 | 0.401 | 244.442 | 69.319 | -0.020 | 0.791 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p8 | manual_grid | 0.800 |  |  |  | 0.324 | 0.397 | 245.766 | 69.147 | -0.021 | 0.795 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_alpha_0p9 | manual_grid | 0.900 |  |  |  | 0.323 | 0.394 | 246.823 | 69.148 | -0.022 | 0.797 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | SES | ses_optimized_reference | statsforecast_optimized_reference | 0.990 |  |  |  | 0.322 | 0.393 | 247.641 | 69.200 | -0.023 | 0.799 | 240 | 6 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | persistence | Persistence_rolling_horizon | persistence_baseline |  |  |  |  | 0.328 | 0.418 | 175.111 | 66.015 | 0.003 | 0.778 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 1.000 |  |  |  | 0.713 | 0.877 | 527.153 | 99.981 | 0.023 | 0.023 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0 | manual_grid | 0.100 | 0.000 |  |  | 11.057 | 11.074 | 9769.540 | 194.654 | -11.057 | -154.639 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p1_beta_0p1 | manual_grid | 0.100 | 0.100 |  |  | 1.111 | 1.387 | 1184.158 | 116.874 | 0.033 | -1.440 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0 | manual_grid | 0.200 | 0.000 |  |  | 9.039 | 9.065 | 7952.842 | 193.635 | -9.039 | -103.286 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p1 | manual_grid | 0.200 | 0.100 |  |  | 1.316 | 1.670 | 662.360 | 124.866 | 0.054 | -2.537 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p2_beta_0p2 | manual_grid | 0.200 | 0.200 |  |  | 2.090 | 2.625 | 2140.197 | 142.768 | 0.062 | -7.747 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0 | manual_grid | 0.300 | 0.000 |  |  | 8.364 | 8.397 | 7278.002 | 193.198 | -8.364 | -88.484 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p1 | manual_grid | 0.300 | 0.100 |  |  | 1.443 | 1.823 | 1023.928 | 128.200 | 0.054 | -3.217 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p2 | manual_grid | 0.300 | 0.200 |  |  | 2.254 | 2.854 | 2043.599 | 145.282 | 0.054 | -9.339 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p3_beta_0p3 | manual_grid | 0.300 | 0.300 |  |  | 2.988 | 3.785 | 2297.037 | 153.023 | 0.052 | -17.180 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0 | manual_grid | 0.400 | 0.000 |  |  | 8.027 | 8.064 | 6911.805 | 192.953 | -8.027 | -81.522 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p1 | manual_grid | 0.400 | 0.100 |  |  | 1.520 | 1.926 | 1203.114 | 129.632 | 0.055 | -3.705 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p2 | manual_grid | 0.400 | 0.200 |  |  | 2.367 | 3.000 | 2152.550 | 145.547 | 0.063 | -10.421 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p3 | manual_grid | 0.400 | 0.300 |  |  | 3.085 | 3.936 | 2565.567 | 150.266 | 0.074 | -18.664 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p4_beta_0p4 | manual_grid | 0.400 | 0.400 |  |  | 3.729 | 4.742 | 3031.702 | 156.817 | 0.097 | -27.533 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0 | manual_grid | 0.500 | 0.000 |  |  | 7.824 | 7.864 | 6670.391 | 192.794 | -7.824 | -77.488 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p1 | manual_grid | 0.500 | 0.100 |  |  | 1.576 | 2.000 | 1375.260 | 130.280 | 0.058 | -4.078 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p2 | manual_grid | 0.500 | 0.200 |  |  | 2.444 | 3.098 | 2397.194 | 146.062 | 0.071 | -11.180 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p3 | manual_grid | 0.500 | 0.300 |  |  | 3.178 | 4.036 | 3070.216 | 152.494 | 0.088 | -19.671 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p4 | manual_grid | 0.500 | 0.400 |  |  | 3.841 | 4.844 | 3878.407 | 158.200 | 0.111 | -28.778 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p5_beta_0p5 | manual_grid | 0.500 | 0.500 |  |  | 4.438 | 5.565 | 4882.689 | 162.625 | 0.134 | -38.309 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0 | manual_grid | 0.600 | 0.000 |  |  | 7.689 | 7.732 | 6492.747 | 192.682 | -7.689 | -74.866 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p1 | manual_grid | 0.600 | 0.100 |  |  | 1.627 | 2.059 | 1548.386 | 132.689 | 0.060 | -4.382 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p2 | manual_grid | 0.600 | 0.200 |  |  | 2.499 | 3.173 | 2671.443 | 145.583 | 0.076 | -11.775 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p3 | manual_grid | 0.600 | 0.300 |  |  | 3.257 | 4.115 | 3545.579 | 153.958 | 0.093 | -20.488 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p4 | manual_grid | 0.600 | 0.400 |  |  | 3.927 | 4.927 | 4500.974 | 160.116 | 0.112 | -29.804 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p5 | manual_grid | 0.600 | 0.500 |  |  | 4.523 | 5.645 | 5530.167 | 163.093 | 0.128 | -39.447 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p6_beta_0p6 | manual_grid | 0.600 | 0.600 |  |  | 5.055 | 6.287 | 6495.089 | 165.070 | 0.137 | -49.164 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0 | manual_grid | 0.700 | 0.000 |  |  | 7.592 | 7.638 | 6354.120 | 192.598 | -7.592 | -73.031 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p1 | manual_grid | 0.700 | 0.100 |  |  | 1.672 | 2.108 | 1707.363 | 134.616 | 0.061 | -4.641 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p2 | manual_grid | 0.700 | 0.200 |  |  | 2.556 | 3.234 | 2927.132 | 146.134 | 0.076 | -12.270 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p3 | manual_grid | 0.700 | 0.300 |  |  | 3.327 | 4.178 | 3917.505 | 155.263 | 0.091 | -21.157 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p4 | manual_grid | 0.700 | 0.400 |  |  | 3.980 | 4.988 | 4927.925 | 158.848 | 0.105 | -30.572 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p5 | manual_grid | 0.700 | 0.500 |  |  | 4.570 | 5.696 | 5923.658 | 162.843 | 0.111 | -40.170 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p6 | manual_grid | 0.700 | 0.600 |  |  | 5.070 | 6.320 | 6804.570 | 164.470 | 0.109 | -49.687 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p7_beta_0p7 | manual_grid | 0.700 | 0.700 |  |  | 5.493 | 6.873 | 7538.120 | 166.495 | 0.098 | -58.958 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0 | manual_grid | 0.800 | 0.000 |  |  | 7.520 | 7.568 | 6242.479 | 192.533 | -7.520 | -71.683 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p1 | manual_grid | 0.800 | 0.100 |  |  | 1.713 | 2.151 | 1847.045 | 135.720 | 0.060 | -4.870 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p2 | manual_grid | 0.800 | 0.200 |  |  | 2.609 | 3.285 | 3145.127 | 147.475 | 0.074 | -12.698 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p3 | manual_grid | 0.800 | 0.300 |  |  | 3.376 | 4.232 | 4197.530 | 154.903 | 0.085 | -21.725 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p4 | manual_grid | 0.800 | 0.400 |  |  | 4.025 | 5.038 | 5232.513 | 158.015 | 0.092 | -31.206 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p5 | manual_grid | 0.800 | 0.500 |  |  | 4.589 | 5.739 | 6191.463 | 160.982 | 0.091 | -40.798 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p6 | manual_grid | 0.800 | 0.600 |  |  | 5.071 | 6.358 | 7032.780 | 164.241 | 0.081 | -50.306 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p7 | manual_grid | 0.800 | 0.700 |  |  | 5.492 | 6.914 | 7747.753 | 165.235 | 0.062 | -59.675 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p8_beta_0p8 | manual_grid | 0.800 | 0.800 |  |  | 5.874 | 7.425 | 8372.875 | 166.532 | 0.038 | -68.970 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0 | manual_grid | 0.900 | 0.000 |  |  | 7.464 | 7.514 | 6151.129 | 192.481 | -7.464 | -70.655 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p1 | manual_grid | 0.900 | 0.100 |  |  | 1.748 | 2.189 | 1965.285 | 135.474 | 0.058 | -5.082 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p2 | manual_grid | 0.900 | 0.200 |  |  | 2.659 | 3.333 | 3322.586 | 147.822 | 0.070 | -13.095 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p3 | manual_grid | 0.900 | 0.300 |  |  | 3.424 | 4.282 | 4417.639 | 154.126 | 0.077 | -22.266 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p4 | manual_grid | 0.900 | 0.400 |  |  | 4.061 | 5.089 | 5447.256 | 157.182 | 0.078 | -31.871 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p5 | manual_grid | 0.900 | 0.500 |  |  | 4.618 | 5.795 | 6377.485 | 162.155 | 0.070 | -41.614 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p6 | manual_grid | 0.900 | 0.600 |  |  | 5.100 | 6.426 | 7180.763 | 163.319 | 0.055 | -51.397 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p7 | manual_grid | 0.900 | 0.700 |  |  | 5.532 | 7.005 | 7862.291 | 164.031 | 0.034 | -61.273 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p8 | manual_grid | 0.900 | 0.800 |  |  | 5.944 | 7.553 | 8445.008 | 165.600 | 0.008 | -71.398 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_alpha_0p9_beta_0p9 | manual_grid | 0.900 | 0.900 |  |  | 6.350 | 8.087 | 8938.708 | 167.975 | -0.018 | -81.999 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Holt | holt_optimized_reference | statsforecast_optimized_reference | 1.000 | 0.0001 |  | 0.801 | 0.713 | 0.878 | 527.466 | 99.990 | 0.023 | 0.023 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p1 | manual_grid | 0.100 |  |  |  | 0.497 | 0.613 | 481.630 | 81.148 | 0.007 | 0.522 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p2 | manual_grid | 0.200 |  |  |  | 0.559 | 0.692 | 424.565 | 87.700 | 0.014 | 0.393 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p3 | manual_grid | 0.300 |  |  |  | 0.596 | 0.739 | 340.803 | 91.229 | 0.018 | 0.308 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p4 | manual_grid | 0.400 |  |  |  | 0.626 | 0.771 | 300.639 | 94.001 | 0.020 | 0.246 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p5 | manual_grid | 0.500 |  |  |  | 0.647 | 0.795 | 269.424 | 95.554 | 0.022 | 0.198 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p6 | manual_grid | 0.600 |  |  |  | 0.663 | 0.815 | 319.729 | 96.109 | 0.023 | 0.157 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p7 | manual_grid | 0.700 |  |  |  | 0.678 | 0.832 | 382.751 | 97.872 | 0.024 | 0.121 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p8 | manual_grid | 0.800 |  |  |  | 0.690 | 0.848 | 438.164 | 98.607 | 0.024 | 0.087 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_alpha_0p9 | manual_grid | 0.900 |  |  |  | 0.701 | 0.863 | 486.190 | 99.214 | 0.024 | 0.055 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | SES | ses_optimized_reference | statsforecast_optimized_reference | 0.990 |  |  |  | 0.711 | 0.876 | 523.411 | 99.923 | 0.023 | 0.026 | 480 | 36 | scaled |

## Evaluation Concepts
- Stage 3 exponential smoothing uses `rolling_horizon`: each forecast is made from data available at that forecast origin, then evaluated against the 3-minute target.
- `alpha` controls level adaptation. Higher alpha gives more weight to the newest observation.
- `beta` controls trend adaptation in Holt's method. The manual grid keeps `beta <= alpha` to avoid unstable trend updates.
- Manual SES/Holt grids provide defendable parameter evidence; StatsForecast optimized SES, Holt, and AutoETS are included as reference checks.
- `Persistence_rolling_horizon` is the minimum baseline and predicts the future target as the last available target value.
- Rolling window caps: `raw`=480, `30s`=240, `1min`=120.

## Run Findings
### Best Exponential Smoothing Model Per Candidate

| Candidate Label | Smoothing Model Family | Model | Parameter Source | Alpha | Beta | Mae | Rmse | R2 | Rolling Windows |
|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 0.023 | 0.0001 | 0.313 | 0.392 | 0.808 | 120 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | statsforecast_optimized_reference | 0.990 |  | 0.322 | 0.393 | 0.799 | 240 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | manual_grid | 0.100 |  | 0.497 | 0.613 | 0.522 | 480 |

### Top 3 Parameter Combinations

| Candidate Label | Smoothing Model Family | Model | Alpha | Beta | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.023 | 0.0001 | 0.313 | 0.392 | 0.808 |
| 1min_d1_smooth_none | Holt | holt_optimized_reference | 0.023 | 0.0001015 | 0.313 | 0.392 | 0.808 |
| 1min_d1_smooth_none | Holt | holt_alpha_0p1_beta_0p1 | 0.100 | 0.100 | 0.384 | 0.478 | 0.715 |
| 1min_d1_smooth_none | Holt | holt_alpha_0p2_beta_0p1 | 0.200 | 0.100 | 0.397 | 0.514 | 0.670 |
| 1min_d1_smooth_none | SES | ses_optimized_reference | 0.061 |  | 0.328 | 0.416 | 0.784 |
| 1min_d1_smooth_none | SES | ses_alpha_0p1 | 0.100 |  | 0.342 | 0.431 | 0.768 |
| 1min_d1_smooth_none | SES | ses_alpha_0p2 | 0.200 |  | 0.356 | 0.453 | 0.744 |
| 30s_d0_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 1.000 | 0.200 | 0.329 | 0.404 | 0.788 |
| 30s_d0_smooth_none | Holt | holt_optimized_reference | 1.000 | 0.200 | 0.329 | 0.404 | 0.788 |
| 30s_d0_smooth_none | Holt | holt_alpha_0p9_beta_0p1 | 0.900 | 0.100 | 0.370 | 0.470 | 0.712 |
| 30s_d0_smooth_none | Holt | holt_alpha_0p8_beta_0p1 | 0.800 | 0.100 | 0.372 | 0.473 | 0.708 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | 0.990 |  | 0.322 | 0.393 | 0.799 |
| 30s_d0_smooth_none | SES | ses_alpha_0p9 | 0.900 |  | 0.323 | 0.394 | 0.797 |
| 30s_d0_smooth_none | SES | ses_alpha_0p8 | 0.800 |  | 0.324 | 0.397 | 0.795 |
| raw_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 1.000 |  | 0.713 | 0.877 | 0.023 |
| raw_d1_smooth_none | Holt | holt_optimized_reference | 1.000 | 0.0001 | 0.713 | 0.878 | 0.023 |
| raw_d1_smooth_none | Holt | holt_alpha_0p1_beta_0p1 | 0.100 | 0.100 | 1.111 | 1.387 | -1.440 |
| raw_d1_smooth_none | Holt | holt_alpha_0p2_beta_0p1 | 0.200 | 0.100 | 1.316 | 1.670 | -2.537 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | 0.100 |  | 0.497 | 0.613 | 0.522 |
| raw_d1_smooth_none | SES | ses_alpha_0p2 | 0.200 |  | 0.559 | 0.692 | 0.393 |
| raw_d1_smooth_none | SES | ses_alpha_0p3 | 0.300 |  | 0.596 | 0.739 | 0.308 |

### Exponential Smoothing Versus Persistence

| Candidate Label | Comparison Model | Model | Mae | Rmse | R2 |
|---|---|---|---|---|---|
| 1min_d1_smooth_none | Best exponential smoothing | auto_ets_nonseasonal_reference | 0.313 | 0.392 | 0.808 |
| 1min_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.302 | 0.377 | 0.823 |
| 30s_d0_smooth_none | Best exponential smoothing | ses_optimized_reference | 0.322 | 0.393 | 0.799 |
| 30s_d0_smooth_none | Persistence | Persistence_rolling_horizon | 0.322 | 0.393 | 0.799 |
| raw_d1_smooth_none | Best exponential smoothing | ses_alpha_0p1 | 0.497 | 0.613 | 0.522 |
| raw_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.328 | 0.418 | 0.778 |