"""Build the forecast tables shared by CSV exports and Markdown reports."""

from __future__ import annotations

import pandas as pd


def build_forecasting_model_catalog(forecasting_results: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    families = {
        "univariate": (
            ("arima_metrics", "univariate_arima", "Univariate ARIMA"),
            ("exponential_smoothing_metrics", "univariate_exponential_smoothing", "Univariate Exponential Smoothing"),
            ("mlp_test_comparison", "univariate_mlp_target_lags", "Univariate MLP Target Lags"),
            ("lstm_test_comparison", "univariate_lstm", "Univariate LSTM"),
        ),
        "multivariate": (
            ("multivariate_lstm_metrics", "multivariate_lstm", "Multivariate LSTM"),
            ("arimax_metrics", "arimax", "ARIMAX"),
        ),
    }
    for analysis, model_tables in families.items():
        results = forecasting_results.get(analysis, {})
        for input_table, model_key, model_label in model_tables:
            metrics = results.get(input_table)
            if metrics is not None and not metrics.empty:
                rows.append({
                    "model_key": model_key,
                    "model_label": model_label,
                    "status": "evaluated",
                    "granularity_count": int(metrics["granularity"].nunique()),
                    "report_path": f"models/{model_key}.md",
                })
    return pd.DataFrame(rows)


def build_forecasting_comparison_frame(
    forecasting_results: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    # Normalize metric column names while retaining each model's saved split and configuration label.
    rows = []
    univariate_results = forecasting_results.get("univariate", {})
    for row in univariate_results.get("arima_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_arima",
                "model_label": "Univariate ARIMA",
                "split": "test",
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('evaluation_mode', 'direct_test_path')} | "
                    f"ARIMA({row['p']},{row['d']},{row['q']})"
                ),
            }
        )
    for row in univariate_results.get("exponential_smoothing_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_exponential_smoothing",
                "model_label": "Univariate Exponential Smoothing",
                "split": "test",
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('evaluation_mode', 'rolling_horizon')} | {row.get('smoothing_model_family', '')} | "
                    f"alpha={row.get('alpha', '')} beta={row.get('beta', '')}"
                ),
            }
        )
    for row in univariate_results.get("mlp_test_comparison", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_mlp_target_lags",
                "model_label": "Univariate MLP Target Lags",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['transform_name']} | smooth={row['training_smoothing_window']} | "
                    f"lr={row['learning_rate_init']}"
                ),
            }
        )
    for row in univariate_results.get("lstm_test_comparison", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_lstm",
                "model_label": "Univariate LSTM",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['model_variant']} | "
                    f"encoder_layers={row['encoder_n_layers']} | "
                    f"hidden={row['encoder_hidden_size']} | lr={row['learning_rate_init']}"
                ),
            }
        )
    multivariate_results = forecasting_results.get("multivariate", {})
    for row in multivariate_results.get("multivariate_lstm_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "multivariate_lstm",
                "model_label": "Multivariate LSTM",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['feature_set']} | hist_exog={row.get('hist_exog_count', '')} | "
                    f"encoder_layers={row.get('encoder_n_layers', '')} | "
                    f"dropout={row.get('encoder_dropout', '')} | lr={row.get('learning_rate_init', '')}"
                ),
            }
        )
    for row in multivariate_results.get("arimax_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "arimax",
                "model_label": "ARIMAX",
                "split": row.get("split", "test"),
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('feature_set', '')} | {row.get('evaluation_mode', 'rolling_horizon')} | "
                    f"ARIMAX({row.get('p', '')},{row.get('d', '')},{row.get('q', '')})"
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["mae_rank"] = frame.groupby(["split", "granularity"])["mae"].rank(method="dense")
    frame["r2_rank"] = frame.groupby(["split", "granularity"])["r2"].rank(method="dense", ascending=False)
    return frame.sort_values(["split", "granularity", "r2_rank", "rmse", "mae"]).reset_index(drop=True)
