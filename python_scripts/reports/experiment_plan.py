"""Describe the effective forecasting configuration before a run starts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .helpers import flatten_config_to_markdown_table, forecasting_horizon_notes


def write_experiment_plan(
    output_path: Path,
    target_column: str,
    forecasting_policy: dict[str, Any],
    resampling_policy: dict[str, Any],
) -> None:
    protocol = forecasting_policy["experimental_protocol"]
    univariate = forecasting_policy.get("univariate", {})
    multivariate = forecasting_policy.get("multivariate", {})
    stage = forecasting_policy.get("active_stage") or "default"
    horizon = str(protocol["forecast_horizon"])
    lines = [
        "# Experiment Plan",
        "",
        f"- Stage: `{stage}`.",
        f"- Target variable: `{target_column}`.",
        f"- Raw input cadence: `{resampling_policy.get('input_frequency', 'unknown')}`.",
        f"- Forecast horizon: `{horizon}`.",
        *forecasting_horizon_notes(horizon),
        f"- Lookback window: `{protocol['lookback_window']}`.",
        f"- Chronological split: `{float(protocol['splits']['train']):.0%}` train, "
        f"`{float(protocol['splits']['test']):.0%}` test.",
        f"- Scaling: `{protocol['scaling']['method']}`, fitted on train only.",
        "- Evaluation scope: exploratory. The historical evaluation block can inform configuration selection.",
        "- Final evaluation requires frozen choices and a separate, unseen chronological block.",
    ]
    if univariate.get("enabled", True):
        lines.extend(["", f"- Univariate granularities: `{', '.join(protocol['target_granularities'])}`."])
        for family, label in (
            ("mlp", "Univariate MLP"),
            ("lstm", "Univariate LSTM"),
            ("arima", "Univariate ARIMA"),
            ("exponential_smoothing", "Univariate exponential smoothing"),
        ):
            settings = univariate.get(family, {})
            if settings.get("enabled", False):
                lines.extend(["", f"## {label}", "", flatten_config_to_markdown_table(settings)])

    if multivariate.get("enabled", False):
        family = str(multivariate.get("model_family", "arimax")).lower()
        # The dispatcher falls back to ARIMAX when LSTM is not enabled.
        if family != "lstm" or not multivariate.get("lstm", {}).get("enabled", False):
            family = "arimax"
        settings = {key: value for key, value in multivariate.items() if key not in {"arimax", "lstm"}}
        settings["target_granularities"] = multivariate.get("target_granularities", ["1min"])
        settings[family] = multivariate.get(family, {})
        label = "ARIMAX" if family == "arimax" else "Multivariate LSTM"
        lines.extend(["", f"## {label}", "", flatten_config_to_markdown_table(settings)])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
