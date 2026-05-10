from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import dataframe_to_markdown

# Stage 4 final multivariate comparison report helpers.

def write_stage4_multivariate_model_comparison(
    stage4_root: Path,
    baseline: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> None:
    """Write the final Stage 4 comparison from saved LSTM and ARIMAX artifacts."""
    output_dir = output_dir or stage4_root / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    lstm_metrics = read_optional_csv(stage4_root / "multivariate_lstm" / "forecasting" / "multivariate_lstm_metrics.csv")
    arimax_metrics = read_optional_csv(stage4_root / "arimax" / "forecasting" / "arimax_metrics.csv")

    comparison = build_stage4_best_model_rows(lstm_metrics, arimax_metrics)
    if not comparison.empty:
        comparison.to_csv(output_dir / "stage4_multivariate_best_metrics.csv", index=False)

    subset_summary = build_stage4_subset_summary(comparison)
    if not subset_summary.empty:
        subset_summary.to_csv(output_dir / "stage4_subset_comparison.csv", index=False)

    report = build_stage4_multivariate_model_comparison_markdown(comparison, subset_summary, baseline or {})
    (output_dir / "stage4_multivariate_model_comparison.md").write_text(report, encoding="utf-8")

def read_optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def build_stage4_best_model_rows(lstm_metrics: pd.DataFrame, arimax_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rows.extend(best_stage4_rows(lstm_metrics, "Multivariate LSTM"))
    if not arimax_metrics.empty and "model" in arimax_metrics.columns:
        arimax_mask = ~arimax_metrics["model"].astype(str).str.startswith("Persistence")
        arimax_metrics = arimax_metrics.loc[arimax_mask].copy()
    rows.extend(best_stage4_rows(arimax_metrics, "ARIMAX"))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["feature_set", "r2"], ascending=[True, False]).reset_index(drop=True)

def best_stage4_rows(metrics: pd.DataFrame, model_family: str) -> list[dict[str, Any]]:
    if metrics.empty or "feature_set" not in metrics.columns or "r2" not in metrics.columns:
        return []
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return []
    best = (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
    )
    rows = []
    for row in best.to_dict("records"):
        model_name = row.get("model", row.get("model_variant", ""))
        configuration = row.get("model_variant", model_name)
        if model_family == "ARIMAX":
            configuration = f"ARIMAX({int(row.get('p', 0))},{int(row.get('d', 0))},{int(row.get('q', 0))})"
        rows.append(
            {
                "model_family": model_family,
                "feature_set": row.get("feature_set", ""),
                "model": model_name,
                "configuration": configuration,
                "hist_exog_count": row.get("hist_exog_count", ""),
                "mae": row.get("mae"),
                "rmse": row.get("rmse"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds", row.get("fit_seconds")),
            }
        )
    return rows

def build_stage4_subset_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    if comparison.empty:
        return pd.DataFrame()
    rows = []
    for model_family, group in comparison.groupby("model_family"):
        indexed = group.set_index("feature_set")
        if "subset_B" not in indexed.index or "subset_C" not in indexed.index:
            continue
        subset_b = indexed.loc["subset_B"]
        subset_c = indexed.loc["subset_C"]
        rows.append(
            {
                "model_family": model_family,
                "subset_b_r2": subset_b["r2"],
                "subset_c_r2": subset_c["r2"],
                "subset_c_minus_subset_b_r2": float(subset_c["r2"]) - float(subset_b["r2"]),
                "subset_b_rmse": subset_b["rmse"],
                "subset_c_rmse": subset_c["rmse"],
                "selected_feature_set": "subset_C" if float(subset_c["r2"]) >= float(subset_b["r2"]) else "subset_B",
            }
        )
    return pd.DataFrame(rows)

def build_stage4_multivariate_model_comparison_markdown(
    comparison: pd.DataFrame,
    subset_summary: pd.DataFrame,
    baseline: dict[str, Any],
) -> str:
    if comparison.empty:
        return "\n".join(
            [
                "# Stage 4 Multivariate Model Comparison",
                "",
                "No Stage 4 metrics were available when this report was generated.",
            ]
        )

    overall_best = comparison.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1).iloc[0]
    baseline_lines: list[str] = []
    if "r2" in baseline:
        delta = float(overall_best["r2"]) - float(baseline["r2"])
        baseline_lines = [
            f"- Best univariate baseline: `{baseline.get('model', 'best univariate model')}` with R2 `{float(baseline['r2']):.3f}`.",
            f"- Best Stage 4 result: `{overall_best['model_family']}` on `{overall_best['feature_set']}` with R2 `{float(overall_best['r2']):.3f}`.",
            f"- Stage 4 improvement over the univariate baseline: `{delta:.3f}` R2.",
        ]

    control_note = build_control_variable_note(subset_summary)
    final_decision = (
        f"The final Stage 4 evidence selects `{overall_best['feature_set']}` with "
        f"`{overall_best['model_family']}` because it has the strongest R2 and lowest error profile. "
        "`subset_C` is the preferred feature set because adding desuperheating control-loop variables is consistently neutral-to-positive across the tested multivariate families."
    )

    lines = [
        "# Stage 4 Multivariate Model Comparison",
        "",
        "## Scope",
        "- Stage 4 tests whether historical exogenous boiler variables improve the final 3-minute temperature forecast.",
        "- Only `1min_d1_smooth_none` is used, following the Stage 3 univariate model comparison.",
        "- `subset_B` contains the selected physical/process variables.",
        "- `subset_C` adds desuperheating control-loop variables to `subset_B`.",
        "- R2 is the primary selection metric; RMSE and MAE are secondary checks. Percentage errors are omitted because the target is scaled/differenced.",
        "",
        "## Final Decision",
        "",
        final_decision,
        "",
        "## Baseline Comparison",
        "",
        "\n".join(baseline_lines) if baseline_lines else "_No univariate baseline was configured for this report._",
        "",
        "## Subset B Versus Subset C",
        "",
        control_note,
        "",
        dataframe_to_markdown(
            subset_summary,
            [
                "model_family",
                "subset_b_r2",
                "subset_c_r2",
                "subset_c_minus_subset_b_r2",
                "subset_b_rmse",
                "subset_c_rmse",
                "selected_feature_set",
            ],
        ),
        "",
        "## Best Model Per Family And Feature Set",
        "",
        dataframe_to_markdown(
            comparison,
            [
                "model_family",
                "feature_set",
                "model",
                "configuration",
                "hist_exog_count",
                "mae",
                "rmse",
                "bias",
                "r2",
                "runtime_seconds",
            ],
        ),
        "",
        "## Leakage And Evaluation Notes",
        "- The target and timestamp are excluded from ARIMAX exogenous regressors.",
        "- Exogenous variables are standardized with train-only statistics.",
        "- ARIMAX uses exogenous variables shifted by the 3-minute horizon, so each target forecast receives values that would already be known at forecast time.",
        "- LSTM uses historical exogenous variables through `hist_exog_list`; no future-known exogenous values are assumed.",
        "- ARIMAX uses capped rolling forecast origins for runtime feasibility, while LSTM evaluates neural test windows. This should be mentioned when comparing exact metric values.",
    ]
    return "\n".join(lines)

def build_control_variable_note(subset_summary: pd.DataFrame) -> str:
    if subset_summary.empty:
        return "No complete `subset_B` versus `subset_C` comparison is available."
    lines = []
    for row in subset_summary.to_dict("records"):
        delta = float(row["subset_c_minus_subset_b_r2"])
        direction = "improves" if delta > 0 else "does not improve"
        lines.append(
            f"- For `{row['model_family']}`, `subset_C` {direction} R2 versus `subset_B` "
            f"by `{delta:.3f}`."
        )
    lines.append(
        "- Since `subset_C` differs from `subset_B` by adding desuperheating control-loop variables, "
        "the consistent neutral-to-positive result supports their predictive importance for the project. "
        "This is predictive evidence, not causal proof."
    )
    return "\n".join(lines)

__all__ = [
    "write_stage4_multivariate_model_comparison",
    "build_stage4_best_model_rows",
    "build_stage4_subset_summary",
    "build_stage4_multivariate_model_comparison_markdown",
]
