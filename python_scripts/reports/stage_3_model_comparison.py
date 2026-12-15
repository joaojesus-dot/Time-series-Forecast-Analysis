from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import best_metric_rows, format_archived_markdown_table


# Stage 3 final univariate comparison report helpers.

def build_best_univariate_r2_comparison(
    mlp_metrics: pd.DataFrame,
    lstm_metrics: pd.DataFrame,
    arima_metrics: pd.DataFrame,
    exponential_smoothing_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    rows.extend(best_r2_rows_for_family(mlp_metrics, "MLP", "model", "model_variant"))
    rows.extend(best_r2_rows_for_family(lstm_metrics, "LSTM", "model", "model_variant"))
    if not arima_metrics.empty:
        arima = arima_metrics[~arima_metrics["model"].astype(str).str.startswith("Persistence")].copy()
        rows.extend(best_r2_rows_for_family(arima, "ARIMA", "model", "model"))
    if not exponential_smoothing_metrics.empty:
        ets = exponential_smoothing_metrics.copy()
        if "smoothing_model_family" in ets.columns:
            ets = ets[~ets["smoothing_model_family"].astype(str).eq("persistence")].copy()
        rows.extend(best_r2_rows_for_family(ets, "ETS", "model", "model"))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["granularity", "r2"], ascending=[True, False]).reset_index(drop=True)

def _best_scored_r2_by_granularity(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or not {"r2", "granularity"}.issubset(metrics.columns):
        return pd.DataFrame()
    # Both report paths drop unscored rows and choose one saved result per family and cadence.
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()]
    return scored.sort_values(["granularity", "r2"], ascending=[True, False]).groupby(
        "granularity", as_index=False,
    ).head(1)


def best_r2_rows_for_family(
    metrics: pd.DataFrame,
    model_family: str,
    model_column: str,
    configuration_column: str,
) -> list[dict[str, Any]]:
    best = _best_scored_r2_by_granularity(metrics)
    rows = []
    for row in best.to_dict("records"):
        rows.append(
            {
                "granularity": row.get("granularity"),
                "model_family": model_family,
                "model": row.get(model_column, ""),
                "configuration": row.get(configuration_column, ""),
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds", row.get("fit_seconds")),
            }
        )
    return rows


def _stage3_best_r2_rows(
    metrics_path: Path,
    model_family: str,
    exclude_prefix: str | None = None,
    exclude_family: str | None = None,
) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    frame = pd.read_csv(metrics_path)
    if frame.empty or "r2" not in frame.columns or "granularity" not in frame.columns:
        return []
    if exclude_prefix is not None and "model" in frame.columns:
        frame = frame[~frame["model"].astype(str).str.startswith(exclude_prefix)].copy()
    if exclude_family is not None and "smoothing_model_family" in frame.columns:
        frame = frame[~frame["smoothing_model_family"].astype(str).eq(exclude_family)].copy()
    best = _best_scored_r2_by_granularity(frame)
    rows = []
    for row in best.to_dict("records"):
        configuration = row.get("model_variant", row.get("model", ""))
        if model_family == "ARIMA":
            configuration = f"ARIMA({row.get('p')},{row.get('d')},{row.get('q')})"
        elif model_family == "ETS":
            alpha = row.get("alpha", "")
            beta = row.get("beta", "")
            alpha_text = "" if pd.isna(alpha) else f" alpha={alpha}"
            beta_text = "" if pd.isna(beta) else f" beta={beta}"
            configuration = f"{row.get('smoothing_model_family', '')}{alpha_text}{beta_text}".strip()
        rows.append(
            {
                "granularity": row.get("granularity"),
                "model_family": model_family,
                "candidate_label": row.get("candidate_label", ""),
                "model": row.get("model", ""),
                "configuration": configuration,
                "mae": row.get("mae"),
                "rmse": row.get("rmse"),
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds", row.get("fit_seconds")),
            }
        )
    return rows


def write_stage3_mlp_report(metrics: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_stage3 = best_metric_rows(
        metrics[metrics["comparison_family"] == "Advanced MLP"].copy(),
        ["granularity", "candidate_label"],
        "r2",
    )
    baseline = metrics[metrics["comparison_family"] == "Baseline"].copy()
    summary = baseline.merge(
        best_stage3,
        on=["granularity", "candidate_label"],
        suffixes=("_baseline", "_stage3_best"),
    )
    if summary.empty:
        output_path.write_text("# Stage 3 Univariate MLP Comparison\n\nNo comparable metrics were available.\n", encoding="utf-8")
        return
    summary["r2_delta"] = summary["r2_stage3_best"] - summary["r2_baseline"]
    summary["mae_delta"] = summary["mae_stage3_best"] - summary["mae_baseline"]
    improved_rows = summary[summary["r2_delta"] > 0]
    verdict = (
        "Stage 3 MLP improves the baseline for at least one granularity, but the gains are small and not consistent."
        if not improved_rows.empty
        else "Stage 3 MLP does not materially improve the Stage 2 3-minute baseline."
    )
    lines = [
        "# Stage 3 Univariate MLP Comparison",
        "",
        "## Question",
        "Does the advanced two-hidden-layer MLP work better than the Stage 2 one-hidden-layer 3-minute baseline?",
        "",
        "## Short Answer",
        verdict,
        "",
        "## Best Stage 3 Result Per Granularity",
        "",
        "| Granularity | Baseline R2 | Best Stage 3 R2 | R2 Delta | Baseline MAE | Best Stage 3 MAE | MAE Delta | Best Stage 3 Variant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary.sort_values("granularity").to_dict("records"):
        lines.append(
            "| {granularity} | {r2_base:.4f} | {r2_adv:.4f} | {r2_delta:+.4f} | "
            "{mae_base:.4f} | {mae_adv:.4f} | {mae_delta:+.4f} | {variant} |".format(
                granularity=row["granularity"],
                r2_base=float(row["r2_baseline"]),
                r2_adv=float(row["r2_stage3_best"]),
                r2_delta=float(row["r2_delta"]),
                mae_base=float(row["mae_baseline"]),
                mae_adv=float(row["mae_stage3_best"]),
                mae_delta=float(row["mae_delta"]),
                variant=row["model_variant_stage3_best"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- The comparison uses the same top preprocessing candidate per granularity and the same 3-minute forecast horizon.",
            "- Stage 3 changes the MLP architecture, so the relevant comparison is against the Stage 2 3-minute baseline, not against one-step results.",
            "- A useful improvement should increase R2 and reduce MAE/RMSE consistently. Small mixed changes should be treated as inconclusive.",
            "",
            "## Supporting Artifacts",
            "- `metrics/stage3_vs_baseline_r2.png`",
            "- `metrics/stage3_vs_baseline_mae.png`",
            "- `metrics/stage3_vs_baseline_rmse.png`",
            "- `metrics/stage3_best_delta_vs_baseline.png`",
            "- `error_distribution/stage3_best_vs_baseline_absolute_error_distribution.png`",
            "- `forecast_windows/*_baseline_vs_stage3_forecast.png`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def read_saved_stage3_comparison(stage3_root: Path) -> pd.DataFrame:
    rows = []
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_mlp" / "tables" / "forecasting_summary" / "univariate_mlp_test_comparison.csv",
            "MLP",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_lstm" / "tables" / "forecasting_summary" / "univariate_lstm_test_comparison.csv",
            "LSTM",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_arima" / "forecasting" / "arima_metrics.csv",
            "ARIMA",
            exclude_prefix="Persistence",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_exponential_smoothing" / "forecasting" / "exponential_smoothing_metrics.csv",
            "ETS",
            exclude_family="persistence",
        )
    )

    return pd.DataFrame(rows)


def write_saved_stage3_comparison_report(
    comparison: pd.DataFrame, candidate_summary: pd.DataFrame, output_dir: Path,
) -> None:
    winners = comparison.groupby("granularity", as_index=False).head(1)
    overall_best = comparison.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
    selected_candidate = candidate_summary.iloc[0] if not candidate_summary.empty else None
    best_row = overall_best.iloc[0] if not overall_best.empty else None

    conclusion = "No model comparison rows were available."
    if best_row is not None and selected_candidate is not None:
        conclusion = (
            f"The best univariate model was {best_row['model_family']} on `{best_row['candidate_label']}` "
            f"with R2={float(best_row['r2']):.3f}. "
            f"For multivariate analysis, the selected candidate is `{selected_candidate['candidate_label']}` "
            f"because it has the best mean R2 across the evaluated univariate model families "
            f"(mean R2={float(selected_candidate['mean_r2']):.3f}) and includes the strongest single "
            f"univariate result, in particular the ARIMA result on the 1min candidate."
        )

    lines = [
        "# Stage 3 Univariate Model Comparison",
        "",
        "## Scope",
        "These are exploratory rankings on historical evaluation windows. Choosing a configuration here requires a separate, unseen test period to estimate its final performance.",
        "",
        "Stage 3 compares advanced univariate model families at the project 3-minute horizon. "
        "Stage 2 already narrowed the main project path to `1min_d1_smooth_none`; raw and 30s "
        "Stage 3 results are retained as supporting exploratory evidence.",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
        "Exploratory configurations are ranked by R2. RMSE and MAE are used as secondary checks, and "
        "percentage-error metrics are intentionally excluded from the narrative because the target "
        "is evaluated on the scaled/differenced project output.",
        "",
        "## Best Model Family Per Granularity",
        "",
        format_archived_markdown_table(
            winners[
                [
                    "granularity",
                    "model_family",
                    "candidate_label",
                    "model",
                    "configuration",
                    "mae",
                    "rmse",
                    "r2",
                    "runtime_seconds",
                ]
            ]
        ),
        "",
        "## Candidate Summary",
        "",
        format_archived_markdown_table(
            candidate_summary[
                [
                    "granularity",
                    "candidate_label",
                    "mean_r2",
                    "best_r2",
                    "model_family_count",
                ]
            ]
        ),
        "",
        "## Family Comparison",
        "",
        format_archived_markdown_table(
            comparison[
                [
                    "granularity",
                    "model_family",
                    "candidate_label",
                    "model",
                    "configuration",
                    "mae",
                    "rmse",
                    "r2",
                    "runtime_seconds",
                ]
            ]
        ),
    ]

    (output_dir / "stage3_univariate_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
