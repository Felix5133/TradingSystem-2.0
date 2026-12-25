"""Immutable experiment registry, independent verification, and statistical inference."""

from .registry import ExperimentRun
from .stats import ch3_regression, compute_vif_table, evaluate_matrix, hac_se
from .verify import verify_experiment

__all__ = [
    "ExperimentRun",
    "ch3_regression",
    "compute_vif_table",
    "evaluate_matrix",
    "hac_se",
    "verify_experiment",
]
