"""Plot writers called by the pipeline and offline commands."""

from importlib import import_module
from typing import Any

# Replay plots can run in an environment that only provides Matplotlib.
_EXPORT_MODULES = {
    "build_arimax_top_models": ".stage_4_arimax",
    "compare_archived_mlp_stage_runs": ".stage_2_horizon_impact",
    "compare_stage3_univariate_mlp_to_baseline": ".stage_3_univariate_mlp",
    "first_forecast_output_scale": ".helpers",
    "main": ".cli_actions",
    "write_historical_model_metric_plots": ".stage_1_screening",
    "write_mlp_training_diagnostic_plots": ".stage_1_screening",
    "write_plot_specs": ".stage_0_preprocessing",
    "write_stage0_data_trust_and_aggregation_plots": ".stage_0_preprocessing",
    "write_stage3_arima_review": ".stage_3_univariate_arima",
    "write_stage3_exponential_smoothing_review": ".stage_3_univariate_exponential_smoothing",
    "write_stage3_univariate_r2_review": ".stage_3_model_comparison",
    "write_stage4_arimax_plots": ".stage_4_arimax",
    "write_target_correlation_barplots": ".stage_0_preprocessing",
    "write_target_profiling_plots": ".stage_0_preprocessing",
    "write_test_comparison_metric_plots": ".stage_1_screening",
    "write_test_comparison_plots": ".stage_1_screening",
    "write_univariate_comparison_plots": ".stage_1_screening",
    "write_univariate_forecast_overlays": ".stage_1_screening",
    "write_univariate_metric_comparison": ".stage_1_screening",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
