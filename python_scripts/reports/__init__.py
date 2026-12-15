"""Report entry points used by the forecasting pipeline and its tests."""

from importlib import import_module
from typing import Any

# Replay reports can run with only the standard library.
_EXPORT_MODULES = {
    "build_arima_report_sections": ".arimax",
    "build_exponential_smoothing_report_sections": ".exponential_smoothing",
    "build_forecasting_comparison_frame": ".forecasting_tables",
    "build_forecasting_model_catalog": ".forecasting_tables",
    "build_stage4_best_model_rows": ".stage_4_model_comparison",
    "build_stage4_multivariate_model_comparison_markdown": ".stage_4_model_comparison",
    "build_stage4_subset_summary": ".stage_4_model_comparison",
    "match_selected_candidate_rows": ".helpers",
    "write_documentation_outputs": ".stage_0_preprocessing",
    "write_experiment_plan": ".experiment_plan",
    "write_forecasting_report_suite": ".forecasting_suite",
    "write_stage4_multivariate_model_comparison": ".stage_4_model_comparison",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
