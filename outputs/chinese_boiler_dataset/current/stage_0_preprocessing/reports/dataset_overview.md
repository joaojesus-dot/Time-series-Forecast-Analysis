# Dataset And Target Overview

## Scope
- Dataset: Chinese boiler process monitoring data.
- Repaired working dataset: `data/chinese_boiler_dataset/derived/boiler_repaired.csv`.
- Forecast target: `TE_8313B.AV_0#`.
- Project objective: 3-minute-ahead temperature forecasting.

## Reduced Feature Sets
- Candidate A features: `8`.
- Candidate B features: `13`.
- Candidate C features: `15`.

## Feature-Set Design
- Candidate B is the main reduced physical/process feature set used to prepare the forecasting base datasets.
- Candidate C extends Candidate B with desuperheating control-loop variables.
- Candidate C is intentionally retained for Stage 4 because those control variables may explain short-term corrective action around the target temperature.
- Candidate C is not used during univariate screening because Stages 1-3 test target-history models only.

## Raw Target Statistics
- Mean: `774.063`.
- Standard deviation: `10.682`.
- Minimum: `737.700`.
- Maximum: `818.080`.

## Modeling Implications
- The target remains strongly autocorrelated at the 3-minute forecasting horizon, so short-history forecasting is defensible.
- Stationarity tests are diagnostics, not final model-selection rules; Stage 1 still compares level, first-difference, and second-difference candidates empirically.
- Candidate C is retained for Stage 4 because desuperheating control-loop variables may add short-term control context that target history alone cannot provide.

## Granularity Summary
| Id Key | Granularity | Rows | Start Date | End Date |
|---|---|---|---|---|
| subset_B_raw | raw | 86400 | 2022-03-27 14:28:54 | 2022-04-01 14:28:49 |
| subset_B_30s | 30s | 14400 | 2022-03-27 14:29:24 | 2022-04-01 14:28:54 |
| subset_B_1min | 1min | 7200 | 2022-03-27 14:29:54 | 2022-04-01 14:28:54 |

## Autocorrelation Summary
| Granularity | Frequency | Acf 30S | Acf 1Min | Acf 5Min | Acf 10Min |
|---|---|---|---|---|---|
| raw | 5s | 0.992 | 0.977 | 0.846 | 0.716 |
| 30s | 30s | 0.993 | 0.979 | 0.847 | 0.717 |
| 1min | 1min | 0.982 | 0.982 | 0.850 | 0.720 |

## Stationarity Summary
| Granularity | Transform | Adf Pvalue | Kpss Pvalue | Stationary Recommended |
|---|---|---|---|---|
| raw | original | 2.718e-21 | 0.010 | False |
| raw | first_difference | 0.000 | 0.100 | True |
| raw | second_difference | 0.000 | 0.100 | True |
| 30s | original | 1.41e-12 | 0.054 | True |
| 30s | first_difference | 0.000 | 0.100 | True |
| 30s | second_difference | 0.000 | 0.100 | True |
| 1min | original | 3.155e-09 | 0.100 | True |
| 1min | first_difference | 0.000 | 0.100 | True |
| 1min | second_difference | 0.000 | 0.100 | True |

## Strongest Target Correlations
| Granularity | Variable | Correlation | Abs Correlation |
|---|---|---|---|
| 1min | ZZQBCHLL.AV_0# | 0.877 | 0.877 |
| 1min | YFJ3_AI.AV_0# | 0.751 | 0.751 |
| 1min | TE_8319A.AV_0# | 0.586 | 0.586 |
| 1min | TE_8303.AV_0# | 0.397 | 0.397 |
| 1min | PTCA_8322A.AV_0# | 0.395 | 0.395 |
| 30s | ZZQBCHLL.AV_0# | 0.872 | 0.872 |
| 30s | YFJ3_AI.AV_0# | 0.742 | 0.742 |
| 30s | TE_8319A.AV_0# | 0.585 | 0.585 |
| 30s | TE_8303.AV_0# | 0.396 | 0.396 |
| 30s | PTCA_8322A.AV_0# | 0.394 | 0.394 |
| raw | ZZQBCHLL.AV_0# | 0.869 | 0.869 |
| raw | YFJ3_AI.AV_0# | 0.652 | 0.652 |
| raw | TE_8319A.AV_0# | 0.584 | 0.584 |
| raw | TE_8303.AV_0# | 0.396 | 0.396 |
| raw | PTCA_8322A.AV_0# | 0.393 | 0.393 |

## Multivariate Link
- Variables such as steam/load flow, fan state, nearby temperatures, and pressure context are retained because they can explain target movement beyond target history alone.
- Candidate C adds desuperheating control-loop variables to Candidate B, creating the feature-set contrast later used to test whether control context improves forecasting.
- These correlations do not prove causality; they justify feature-set testing later under Stage 4.

## Data Quality
- Sources: `data.csv`, `data_AutoReg.csv`, `columns.csv`, `41597_2025_5096_Fig3_HTML.png`
- Rows: 86,400
- Timestamp column: `date`
- Time range: `2022-03-27 14:28:54` to `2022-04-01 14:28:49`
- Timestamp parse failures: 0
- Duplicate timestamps: 0
- Unique timestamp gaps: 1
- Timestamp gap distribution: 5s x 86399
- Missing cells in `data.csv`: 30
- Missing detail: `YJJWSLL.AV_0#`: 30
- Cells changed by `data_AutoReg.csv`: 30

## Notes
- The raw dataset has a constant 5-second cadence across the full range.
- The only missing values are 30 gaps in `YJJWSLL.AV_0#`.
- `data_AutoReg.csv` only repairs those gaps and preserves the rest of the schema, so it is a natural source for the repaired working dataset.

## Stage 0 Decision
- Use the repaired boiler dataset as the single source for every later stage.
- Treat the target as a short-horizon temperature forecasting problem, not a data-cleaning problem.
- Keep Candidate B/C feature sets available for later multivariate analysis, with Candidate C reserved as the control-context extension tested in Stage 4.