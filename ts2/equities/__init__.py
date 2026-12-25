"""Track A: A-share orthogonal multi-factor 2.0, position-aware entry-gap portfolio, and dynamic hedge."""

from .capacity import run_capacity_stress_study
from .execution import audit_holdings, calculate_fees, replay, round_lot
from .factors import TS2_RECIPES, build_ts2_equity_panel, compute_ivol_vectorized
from .hedge import (
    apply_asymmetric_overlay,
    diagnose_hedge_fracture,
    estimate_rolling_beta,
    replay_dual_index_hedged,
    replay_index_hedged,
)
from .ortho import cross_sectional_orthogonalize, group_pct_rank, orthogonalize_and_rank
from .portfolio import allocate_industry_seats, build_targets, compute_entry_gap_flags
from .study import run_equities_study

__all__ = [
    "TS2_RECIPES",
    "allocate_industry_seats",
    "apply_asymmetric_overlay",
    "audit_holdings",
    "build_targets",
    "build_ts2_equity_panel",
    "calculate_fees",
    "compute_entry_gap_flags",
    "compute_ivol_vectorized",
    "cross_sectional_orthogonalize",
    "diagnose_hedge_fracture",
    "estimate_rolling_beta",
    "group_pct_rank",
    "orthogonalize_and_rank",
    "replay",
    "replay_dual_index_hedged",
    "replay_index_hedged",
    "round_lot",
    "run_capacity_stress_study",
    "run_equities_study",
]
