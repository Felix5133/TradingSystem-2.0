"""Immutable experiment registry, independent verification, and statistical inference."""

from .bundle_export import export_audit_bundle, verify_audit_bundle
from .calendar_report import build_monthly_return_calendar, export_monthly_calendar_report
from .drawdown_anatomy import (
    CRISIS_WINDOWS,
    decompose_drawdown_episodes,
    evaluate_crisis_stress_windows,
    run_drawdown_anatomy_study,
)
from .registry import ExperimentRun
from .stats import ch3_regression, compute_vif_table, evaluate_matrix, hac_se
from .verify import verify_experiment

__all__ = [
    "CRISIS_WINDOWS",
    "ExperimentRun",
    "build_monthly_return_calendar",
    "ch3_regression",
    "compute_vif_table",
    "decompose_drawdown_episodes",
    "evaluate_crisis_stress_windows",
    "evaluate_matrix",
    "export_audit_bundle",
    "export_monthly_calendar_report",
    "hac_se",
    "run_drawdown_anatomy_study",
    "verify_audit_bundle",
    "verify_experiment",
]
