# Future Work

## Purpose

This project reached a defensible final result for 3-minute-ahead boiler temperature forecasting, but several extensions could strengthen the evidence or improve operational readiness.

## Validation Extensions

- Re-run the final ARIMAX configuration with more rolling forecast origins or full rolling coverage to confirm that the high R2 is stable beyond the current capped evaluation.
- Evaluate the final model on an independent time period if more boiler data becomes available.
- Add robustness checks for process regimes, such as high-load, low-load, and transition periods.
- Track model drift over time before treating the result as production-ready.

## Additional Aggregation Level

- Add a `3min` aggregation dataset as a future candidate.
- This would align the data cadence directly with the forecast horizon and may simplify some model interpretations.
- The tradeoff is fewer training rows and less short-term detail, so it should be tested as a future experiment rather than replacing the current 1-minute result automatically.

## ARIMA And ARIMAX Extensions

- Test ARIMA and ARIMAX using the local-minima lag directly as the main p/q signal without timeout constraints.
- This would check whether the domain-inspired lag choice can outperform the reduced runtime grid used in the current project.
- Because these runs may be expensive, they should preserve partial results after every fit and should be run only after the final report is stable.

## Feature Engineering

- Test explicit lagged exogenous variables for the control-loop features in Candidate C.
- Run an ablation study that removes one control variable group at a time from Candidate C.
- Compare Candidate B and Candidate C under the same final ARIMAX order to isolate the value of the added control variables.
- Add interaction features between load, oxygen, pressure, and desuperheating control variables if the project moves toward interpretability.

## Foundation Models For Time Series

- Test time-series foundation models as a research extension, not as a replacement for the current defensible statistical pipeline.
- The key risk is data leakage: many foundation-model workflows normalize, window, or backtest data internally, so train/test chronology and future-known covariates must be audited carefully.
- Any foundation-model experiment should use the same final target candidate, the same 3-minute horizon, and a strictly chronological split.
- Results should be compared against the final ARIMAX baseline, not only against neural-network baselines.

## Operationalization

- Define the maximum acceptable forecast error for boiler operation.
- Decide whether scaled/differenced forecast metrics should be translated back into original temperature units for operational users.
- Add monitoring for missing sensors and feature-set availability, especially the Candidate C control-loop variables.
- Define a retraining schedule and a fallback model, such as persistence or univariate ARIMA, for periods where exogenous variables are unavailable.

## Limitations To Keep Visible

- Candidate C improving the forecast is predictive evidence that control-loop variables matter, not causal proof.
- ARIMAX and LSTM use different evaluation mechanics, so exact metric comparisons need the evaluation-scope note already included in Stage 4.
- The final ARIMAX result should be treated as the best current model, pending broader validation on additional data.
