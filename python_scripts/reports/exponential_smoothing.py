from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import best_metric_rows, dataframe_to_markdown, format_grid_review_markdown_table

# Exponential-smoothing model report sections.

def build_exponential_smoothing_report_sections(
    metrics: pd.DataFrame,
    top3_parameters: pd.DataFrame,
    forecasting_policy: dict[str, Any],
) -> list[dict[str, str]]:
    """Build explanatory and findings sections for the exponential-smoothing model report."""
    smoothing_config = forecasting_policy.get("univariate", {}).get("exponential_smoothing", {})
    concept_lines = [
        "- Stage 3 exponential smoothing uses `rolling_horizon`: each forecast is made from data available at that forecast origin, then evaluated against the 3-minute target.",
        "- `alpha` controls level adaptation. Higher alpha gives more weight to the newest observation.",
        "- `beta` controls trend adaptation in Holt's method. The manual grid keeps `beta <= alpha` to avoid unstable trend updates.",
        "- Manual SES/Holt grids provide defendable parameter evidence; StatsForecast optimized SES, Holt, and AutoETS are included as reference checks.",
        "- `Persistence_rolling_horizon` is the minimum baseline and predicts the future target as the last available target value.",
    ]
    if "rolling_max_windows_by_granularity" in smoothing_config:
        concept_lines.append(
            "- Rolling window caps: "
            + ", ".join(
                f"`{granularity}`={windows}"
                for granularity, windows in smoothing_config["rolling_max_windows_by_granularity"].items()
            )
            + "."
        )
    sections = [{"title": "Evaluation Concepts", "body": "\n".join(concept_lines)}]
    if metrics.empty or "r2" not in metrics.columns:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored exponential-smoothing metrics are available yet. Rerun the official Stage 3 ETS task to populate findings.",
            }
        )
        return sections

    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append(
            {
                "title": "Run Findings",
                "body": "The ETS run completed without scored fits. Check fit status and warning columns before interpreting model quality.",
            }
        )
        return sections
    model_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    final_candidate = model_scored[model_scored["candidate_label"].astype(str).eq("1min_d1_smooth_none")].copy()
    final_best = (
        final_candidate.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
        if not final_candidate.empty
        else pd.DataFrame()
    )
    best = (
        model_scored.sort_values(["candidate_label", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("candidate_label", as_index=False)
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
                    "smoothing_model_family",
                    "model",
                    "parameter_source",
                    "alpha",
                    "beta",
                    "mae",
                    "rmse",
                    "bias",
                    "r2",
                    "rolling_windows",
                    "fit_seconds",
                ],
            )
            if not final_best.empty
            else "_No scored exponential-smoothing row was available for `1min_d1_smooth_none`._"
        ),
        "",
        "### Best Exponential Smoothing Model Per Candidate",
        "",
        dataframe_to_markdown(
            best,
            [
                "candidate_label",
                "smoothing_model_family",
                "model",
                "parameter_source",
                "alpha",
                "beta",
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
        "- ETS is retained as a simple smoothing reference, but it does not beat the best Stage 3 univariate ARIMA on the final 1-minute candidate.",
        "- Because persistence is a strong baseline for this temperature signal, ETS must beat persistence clearly to justify carrying it forward.",
    ]
    if not top3_parameters.empty:
        top3_display = (
            top3_parameters[pd.to_numeric(top3_parameters["r2"], errors="coerce").notna()]
            .sort_values(["candidate_label", "r2", "rmse", "mae"], ascending=[True, False, True, True])
            .groupby("candidate_label", as_index=False)
            .head(3)
            .reset_index(drop=True)
        )
        finding_lines.extend(
            [
                "",
                "### Top 3 Parameter Combinations Per Candidate",
                "",
                dataframe_to_markdown(
                    top3_display,
                    [
                        "candidate_label",
                        "smoothing_model_family",
                        "model",
                        "alpha",
                        "beta",
                        "mae",
                        "rmse",
                        "r2",
                        "fit_seconds",
                    ],
                ),
            ]
        )
    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    if not persistence.empty:
        comparison = pd.concat(
            [
                best.assign(comparison_model="Best exponential smoothing"),
                persistence.assign(comparison_model="Persistence"),
            ],
            ignore_index=True,
        ).sort_values(["candidate_label", "comparison_model"])
        finding_lines.extend(
            [
                "",
                "### Exponential Smoothing Versus Persistence",
                "",
                dataframe_to_markdown(
                    comparison,
                    ["candidate_label", "comparison_model", "model", "mae", "rmse", "r2", "fit_seconds"],
                ),
            ]
        )
    sections.append({"title": "Run Findings", "body": "\n".join(finding_lines)})
    return sections


def write_exponential_smoothing_review_report(
    metrics: pd.DataFrame,
    parameters: pd.DataFrame,
    planning: pd.DataFrame,
    forecasts: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy() if not metrics.empty else pd.DataFrame()
    lines = [
        "# Stage 3 Exponential Smoothing Grid Search Review",
        "",
        "## Scope",
        "This report is generated from saved Stage 3 exponential-smoothing artifacts. It does not rerun models.",
        "",
        "## Evaluation Concepts",
        "- `rolling_horizon` repeatedly fits the smoothing model using only observations available before each forecast origin, then predicts the configured 3-minute target.",
        "- `alpha` controls how strongly the model updates the current level from the newest observation.",
        "- `beta` controls how strongly Holt's method updates the trend. The manual Holt grid keeps `beta <= alpha` to avoid unstable combinations.",
        "- Manual SES and Holt grids are the primary evidence for parameter choice; optimized StatsForecast models are included as reference checks.",
        "- `Persistence_rolling_horizon` predicts that the future target equals the last available target value and is the minimum baseline.",
        "",
    ]
    if not planning.empty:
        lines.extend(["## Grid Planning", "", "| Candidate | Rolling Windows | Models |", "|---|---:|---:|"])
        for row in planning.to_dict("records"):
            lines.append(
                f"| {row.get('candidate_label')} | {row.get('rolling_max_windows', '')} | {row.get('total_models', '')} |"
            )
        lines.append("")
    if scored.empty:
        lines.extend(["## Run Findings", "No scored exponential-smoothing fits are available yet."])
    else:
        model_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
        best = best_metric_rows(model_scored, ["candidate_label"], "r2")
        top3 = (
            model_scored.sort_values(["candidate_label", "smoothing_model_family", "r2", "rmse", "mae"], ascending=[True, True, False, True, True])
            .groupby(["candidate_label", "smoothing_model_family"], as_index=False)
            .head(3)
        )
        lines.extend(
            [
                "## Best Model Per Candidate",
                "",
                "| Candidate | Family | Model | Alpha | Beta | R2 | MAE | RMSE |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in best.to_dict("records"):
            lines.append(
                f"| {row.get('candidate_label')} | {row.get('smoothing_model_family')} | {row.get('model')} | "
                f"{float(row.get('alpha', float('nan'))):.4f} | {float(row.get('beta', float('nan'))):.4f} | "
                f"{float(row.get('r2', float('nan'))):.4f} | {float(row.get('mae', float('nan'))):.4f} | "
                f"{float(row.get('rmse', float('nan'))):.4f} |"
            )
        lines.extend(
            [
                "",
                "## Top 3 Parameter Combinations By Candidate And Family",
                "",
                format_grid_review_markdown_table(top3, ["candidate_label", "smoothing_model_family", "model", "alpha", "beta", "mae", "rmse", "r2"]),
            ]
        )
        persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
        if not persistence.empty:
            compare = pd.concat(
                [
                    best.assign(comparison_model="Best exponential smoothing"),
                    persistence.assign(comparison_model="Persistence"),
                ],
                ignore_index=True,
            ).sort_values(["candidate_label", "comparison_model"])
            lines.extend(
                [
                    "",
                    "## Exponential Smoothing Versus Persistence",
                    "",
                    format_grid_review_markdown_table(compare, ["candidate_label", "comparison_model", "model", "mae", "rmse", "r2"]),
                ]
            )
    if not parameters.empty:
        lines.extend(
            [
                "",
                "## Parameter Extraction",
                "Optimized reference rows summarize alpha/beta/gamma/phi across rolling refits. Manual-grid rows use the configured fixed values.",
            ]
        )
    lines.extend(
        [
            "",
            "## Supporting Artifacts",
            "- `grid_search/*_ses_*_by_alpha.png`",
            "- `grid_search/*_holt_*_alpha_beta_heatmap.png`",
            "- `metrics/best_exponential_smoothing_by_candidate.csv`",
            "- `forecast_windows/*_best_exponential_smoothing_forecast.png`",
            "",
        ]
    )
    if forecasts.empty:
        lines.append("No `exponential_smoothing_forecasts.csv` file was available when this report was generated.")
    output_path.write_text("\n".join(lines), encoding="utf-8")
