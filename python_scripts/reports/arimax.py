from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import best_metric_rows, dataframe_to_markdown, summarize_metric_group

# ARIMA and ARIMAX model report sections.

def build_arimax_report_sections(
    metrics: pd.DataFrame,
    feature_sets: pd.DataFrame,
    top_models: pd.DataFrame,
    forecasting_policy: dict[str, Any],
) -> list[dict[str, str]]:
    """Explain Stage 4 ARIMAX design and summarize findings after the run."""
    multivariate_config = forecasting_policy.get("multivariate", {})
    baseline = multivariate_config.get("baseline", {})
    concept_lines = [
        "- ARIMAX carries forward only `1min_d1_smooth_none`, the selected candidate for multivariate analysis.",
        "- `X` contains exogenous sensor variables only: timestamp and target columns are excluded.",
        "- Exogenous variables are standardized using train rows only, then shifted by the 3-minute horizon. A target at time `t` therefore receives exogenous values from `t-3min`, which are known at forecast time.",
        "- Future `X_df` values are still passed to StatsForecast because the API requires future rows, but those rows contain shifted historical values. This avoids future-sensor leakage.",
        "- ARIMAX uses `d=0` because the target candidate already applies first differencing before modeling. Adding ARIMA differencing again would create a second differencing layer.",
        "- The grids are subset-specific to keep runtime feasible while using Stage 3 ARIMA evidence around useful p/q values.",
        "- Persistence is included once per feature set as the minimum rolling baseline. ARIMAX must beat it to justify the added regressors and parameter fit.",
    ]
    if isinstance(baseline, dict) and "r2" in baseline:
        concept_lines.append(
            f"- The reference univariate baseline is `{baseline.get('model', 'best univariate model')}` "
            f"with R2 `{float(baseline['r2']):.3f}`."
        )

    sections = [{"title": "ARIMAX Design", "body": "\n".join(concept_lines)}]
    if not feature_sets.empty:
        sections.append(
            {
                "title": "Feature Sets",
                "body": dataframe_to_markdown(
                    feature_sets,
                    [
                        "feature_set",
                        "target_candidate",
                        "granularity",
                        "exogenous_timing",
                        "exogenous_shift_steps",
                        "exogenous_count",
                        "train_rows",
                        "test_rows",
                    ],
                ),
            }
        )
    if metrics.empty or "r2" not in metrics.columns:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored ARIMAX metrics are available yet. Run `Stage 4 - ARIMAX 3min` to populate findings.",
            }
        )
        return sections

    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append({"title": "Run Findings", "body": "The ARIMAX run completed without finite R2 values."})
        return sections

    arimax_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    best_by_feature = (
        arimax_scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
    )
    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    subset_note = build_arimax_subset_c_feature_set_note(best_by_feature)
    finding_lines = [
        "### Best ARIMAX Per Feature Set",
        "",
        dataframe_to_markdown(
            best_by_feature,
            [
                "feature_set",
                "candidate_label",
                "model",
                "p",
                "d",
                "q",
                "mae",
                "rmse",
                "r2",
                "rolling_windows",
                "fit_seconds",
            ],
        ),
        "",
        "### Subset B Versus Subset C",
        "",
        subset_note,
    ]
    if not top_models.empty:
        finding_lines.extend(
            [
                "",
                "### Top ARIMAX Grid Results",
                "",
                dataframe_to_markdown(
                    top_models,
                    ["feature_set", "model", "p", "d", "q", "mae", "rmse", "r2", "rolling_windows", "fit_seconds"],
                ),
            ]
        )
    if not persistence.empty:
        comparison = pd.concat(
            [
                best_by_feature.assign(comparison_model="Best ARIMAX"),
                persistence.assign(comparison_model="Persistence"),
            ],
            ignore_index=True,
        ).sort_values(["feature_set", "comparison_model"])
        finding_lines.extend(
            [
                "",
                "### ARIMAX Versus Persistence",
                "",
                dataframe_to_markdown(
                    comparison,
                    ["feature_set", "comparison_model", "model", "mae", "rmse", "r2", "rolling_windows", "fit_seconds"],
                ),
            ]
        )
    if isinstance(baseline, dict) and "r2" in baseline and not best_by_feature.empty:
        best_project_row = best_by_feature.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).iloc[0]
        delta = float(best_project_row["r2"]) - float(baseline["r2"])
        finding_lines.extend(
            [
                "",
                "### Best ARIMAX Versus Best Univariate Baseline",
                "",
                f"- Best ARIMAX feature set: `{best_project_row['feature_set']}`.",
                f"- Best ARIMAX R2: `{float(best_project_row['r2']):.3f}`.",
                f"- Difference versus univariate baseline R2: `{delta:.3f}`.",
            ]
        )
    sections.append({"title": "Run Findings", "body": "\n".join(finding_lines)})
    return sections

def build_arimax_subset_c_feature_set_note(best_by_feature: pd.DataFrame) -> str:
    if best_by_feature.empty or "feature_set" not in best_by_feature.columns:
        return "No feature-set comparison is available yet."
    indexed = best_by_feature.set_index("feature_set")
    if "subset_B" not in indexed.index or "subset_C" not in indexed.index:
        return "Both `subset_B` and `subset_C` are required to compare the control-loop variables."
    subset_b = indexed.loc["subset_B"]
    subset_c = indexed.loc["subset_C"]
    delta = float(subset_c["r2"]) - float(subset_b["r2"])
    return (
        f"`subset_C` adds desuperheating control-loop variables to `subset_B`. "
        f"For ARIMAX, the best `subset_C` R2 is `{float(subset_c['r2']):.3f}` "
        f"versus `{float(subset_b['r2']):.3f}` for `subset_B`, a delta of `{delta:.3f}`. "
        "The ARIMAX gap is small, but `subset_C` is still the strongest feature set and the result supports the practical value of control-loop context."
    )

def build_arima_report_sections(
    arima_metrics: pd.DataFrame,
    forecasting_policy: dict[str, Any],
) -> list[dict[str, str]]:
    """Build explanatory and findings sections for the ARIMA model report."""
    arima_config = forecasting_policy.get("univariate", {}).get("arima", {})
    concept_lines = [
        "- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the configured 3-minute horizon. This matches the operational question: given data available now, what is the temperature 3 minutes from now?",
        "- `direct_test_path` was used only as a diagnostic contrast. It fits ARIMA once on the train split and forecasts the whole test period, which measured long-path simulation stability and showed severe drift on raw data, so it is not part of the final ARIMA grid.",
        "- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future value will be equal to the last available value. ARIMA must beat this baseline to show value beyond simple process inertia.",
        "- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while covering the test period with evenly spaced forecast origins.",
        "- The p/q grid uses `[1, 2, 3]` plus the local-minima lag signal per granularity; p and q are crossed independently. d is constrained so preprocessing differencing plus ARIMA differencing does not exceed the configured maximum effective differencing order.",
    ]
    if "rolling_max_windows_by_granularity" in arima_config:
        concept_lines.append(
            "- Rolling window caps: "
            + ", ".join(
                f"`{granularity}`={windows}"
                for granularity, windows in arima_config["rolling_max_windows_by_granularity"].items()
            )
            + "."
        )

    sections = [
        {
            "title": "Evaluation Concepts",
            "body": "\n".join(concept_lines),
        }
    ]
    if arima_metrics.empty or "r2" not in arima_metrics.columns:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored ARIMA metrics are available yet. Rerun the official Stage 3 ARIMA task to populate findings.",
            }
        )
        return sections

    scored = arima_metrics[pd.to_numeric(arima_metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append(
            {
                "title": "Run Findings",
                "body": "The ARIMA run completed without scored fits. Check fit status and warning columns before interpreting model quality.",
            }
        )
        return sections
    if "evaluation_mode" not in scored.columns:
        scored["evaluation_mode"] = "direct_test_path"

    arima_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    final_candidate = arima_scored[arima_scored["candidate_label"].astype(str).eq("1min_d1_smooth_none")].copy()
    final_best = (
        final_candidate.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
        if not final_candidate.empty
        else pd.DataFrame()
    )
    best_by_mode = (
        arima_scored.sort_values(["candidate_label", "evaluation_mode", "r2", "rmse", "mae"], ascending=[True, True, False, True, True])
        .groupby(["candidate_label", "evaluation_mode"], as_index=False)
        .head(1)
    )
    finding_lines = [
        "### Final Candidate Result",
        "",
        (
            dataframe_to_markdown(
                final_best,
                [
                    "candidate_label",
                    "evaluation_mode",
                    "model",
                    "p",
                    "d",
                    "q",
                    "mae",
                    "rmse",
                    "bias",
                    "r2",
                    "rolling_windows",
                    "fit_seconds",
                ],
            )
            if not final_best.empty
            else "_No scored ARIMA row was available for `1min_d1_smooth_none`._"
        ),
        "",
        "### Best ARIMA Order Per Candidate And Mode",
        "",
        dataframe_to_markdown(
            best_by_mode,
            [
                "candidate_label",
                "evaluation_mode",
                "model",
                "p",
                "d",
                "q",
                "mae",
                "rmse",
                "bias",
                "r2",
                "rolling_windows",
                "fit_seconds",
            ],
        ),
        "",
        "### Interpretation",
        "",
        "- ARIMA is the strongest Stage 3 univariate family when judged on the final `1min_d1_smooth_none` path.",
        "- Raw and 30s ARIMA rows remain useful as exploratory evidence, but the Stage 2 narrowing decision means they do not drive the Stage 4 dataset choice.",
    ]

    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    rolling_best = best_by_mode[best_by_mode["evaluation_mode"].eq("rolling_horizon")].copy()
    if not persistence.empty and not rolling_best.empty:
        comparison = pd.concat(
            [
                rolling_best.assign(comparison_model="Best rolling ARIMA"),
                persistence.assign(comparison_model="Persistence"),
            ],
            ignore_index=True,
        ).sort_values(["candidate_label", "comparison_model"])
        finding_lines.extend(
            [
                "",
                "### Rolling ARIMA Versus Persistence",
                "",
                dataframe_to_markdown(
                    comparison,
                    ["candidate_label", "comparison_model", "model", "mae", "rmse", "r2", "rolling_windows", "fit_seconds"],
                ),
            ]
        )

    if {"direct_test_path", "rolling_horizon"}.issubset(set(best_by_mode["evaluation_mode"])):
        mode_summary = summarize_metric_group(best_by_mode, ["evaluation_mode"], ["mae", "rmse", "r2"])
        finding_lines.extend(
            [
                "",
                "### Direct Versus Rolling Summary",
                "",
                dataframe_to_markdown(mode_summary, ["evaluation_mode", "mean_mae", "mean_rmse", "mean_r2"]),
            ]
        )

    sections.append({"title": "Run Findings", "body": "\n".join(finding_lines)})
    return sections


def write_arima_review_report(
    metrics: pd.DataFrame,
    planning: pd.DataFrame,
    forecasts: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy() if not metrics.empty else pd.DataFrame()
    lines = [
        "# Stage 3 ARIMA Grid Search Review",
        "",
        "## Scope",
        "This report is generated from saved Stage 3 ARIMA artifacts. It does not rerun ARIMA.",
        "",
        "## Evaluation Concepts",
        "- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the 3-minute target. This matches the operational forecasting question.",
        "- `direct_test_path` was used as a diagnostic contrast. It fits ARIMA once on the training split and forecasts the full test period, which showed severe drift on raw data, so it is not part of the final ARIMA grid.",
        "- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future target equals the last available target value.",
        "- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while preserving coverage across the test period.",
        "",
        "## Fit Status",
        "",
    ]
    if metrics.empty:
        lines.append("No ARIMA metrics were available.")
    else:
        status_counts = metrics["fit_status"].fillna("unknown").value_counts().to_dict()
        lines.extend([f"- `{status}`: {count}" for status, count in status_counts.items()])
    if not planning.empty:
        lines.extend(["", "## Grid Planning", "", "| Candidate | Local Minima Lag | Resolved Max p/q |", "|---|---:|---:|"])
        for row in planning.to_dict("records"):
            lines.append(
                f"| {row.get('candidate_label')} | {row.get('local_minima_lag', '')} | "
                f"{row.get('resolved_max_p_q', '')} |"
            )
    if scored.empty:
        lines.extend(
            [
                "",
                "## Evaluation Metrics",
                "No scored ARIMA fits are available yet. The current metrics table records failed fits only, so metric heatmaps and forecast overlays cannot be produced until ARIMA is rerun after the alignment fix.",
            ]
        )
    else:
        if "evaluation_mode" not in scored.columns:
            scored["evaluation_mode"] = "direct_test_path"
        arima_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
        best = best_metric_rows(arima_scored, ["candidate_label", "evaluation_mode"], "r2")
        lines.extend(
            [
                "",
                "## Best ARIMA Per Candidate And Mode",
                "",
                "| Candidate | Mode | Model | R2 | MAE | RMSE |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for row in best.to_dict("records"):
            lines.append(
                f"| {row['candidate_label']} | {row.get('evaluation_mode', '')} | {row['model']} | {float(row['r2']):.4f} | "
                f"{float(row['mae']):.4f} | {float(row['rmse']):.4f} |"
            )
        persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
        rolling = best[best["evaluation_mode"].eq("rolling_horizon")].copy()
        if not persistence.empty and not rolling.empty:
            lines.extend(
                [
                    "",
                    "## Rolling ARIMA Versus Persistence",
                    "",
                    "| Candidate | Model | R2 | MAE | RMSE |",
                    "|---|---|---:|---:|---:|",
                ]
            )
            comparison = pd.concat(
                [
                    rolling.assign(comparison_model="Best rolling ARIMA"),
                    persistence.assign(comparison_model="Persistence"),
                ],
                ignore_index=True,
            ).sort_values(["candidate_label", "comparison_model"])
            for row in comparison.to_dict("records"):
                lines.append(
                    f"| {row['candidate_label']} | {row['comparison_model']} | {float(row['r2']):.4f} | "
                    f"{float(row['mae']):.4f} | {float(row['rmse']):.4f} |"
                )
    lines.extend(
        [
            "",
            "## Supporting Artifacts",
            "- `grid_search/*_fit_status_heatmap.png`",
            "- `grid_search/*_r2_heatmap.png` when scored fits exist",
            "- `metrics/best_arima_metrics_by_candidate.png` when scored fits exist",
            "- `forecast_windows/*_best_arima_forecast.png` when forecast CSVs exist",
            "",
        ]
    )
    if forecasts.empty:
        lines.append("No `arima_forecasts.csv` file was available when this report was generated.")
    output_path.write_text("\n".join(lines), encoding="utf-8")
