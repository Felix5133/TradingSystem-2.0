"""Track A: A-share orthogonal multi-factor 2.0, position-aware entry-gap portfolio, and dynamic hedge."""

from .capacity import run_capacity_stress_study
from .dividend_alpha import (
    attach_orthogonal_dividend_scores,
    compute_pit_ttm_dividend_yield,
    run_dividend_factor_ablation_study,
)
from .execution import audit_holdings, calculate_fees, replay, round_lot
from .factors import TS2_RECIPES, build_ts2_equity_panel, compute_ivol_vectorized
from .hedge import (
    apply_asymmetric_overlay,
    diagnose_hedge_fracture,
    estimate_rolling_beta,
    replay_dual_index_hedged,
    replay_index_hedged,
)
from .hedging_reality import (
    audit_fifo_dividend_withholding_tax,
    dividend_tax_rate_for_holding_days,
    replay_discrete_futures_hedged,
    replay_dual_discrete_futures_hedged,
    replay_etf_short_hedged,
    run_hedging_reality_study,
)
from .neutral_allocator import (
    apply_free_margin_cash_yield,
    compute_causal_band_residual_weights,
    replay_dynamic_dual_discrete_futures_hedged,
    run_neutral_enhancement_study,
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
    "replay_discrete_futures_hedged",
    "replay_dual_discrete_futures_hedged",
    "replay_dual_index_hedged",
    "replay_dynamic_dual_discrete_futures_hedged",
    "replay_etf_short_hedged",
    "replay_index_hedged",
    "round_lot",
    "run_capacity_stress_study",
    "run_dividend_factor_ablation_study",
    "run_equities_study",
    "run_hedging_reality_study",
    "run_neutral_enhancement_study",
    "apply_free_margin_cash_yield",
    "attach_orthogonal_dividend_scores",
    "audit_fifo_dividend_withholding_tax",
    "compute_causal_band_residual_weights",
    "compute_pit_ttm_dividend_yield",
    "dividend_tax_rate_for_holding_days",
]
