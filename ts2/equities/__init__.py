"""Track A: A-share orthogonal multi-factor 2.0, position-aware entry-gap portfolio, and dynamic hedge."""

from .capacity import run_capacity_stress_study
from .dividend_alpha import (
    attach_orthogonal_dividend_scores,
    compute_pit_ttm_dividend_yield,
    run_dividend_factor_ablation_study,
)
from .execution import audit_holdings, calculate_fees, replay, round_lot
from .factor_expansion import (
    V27_EXPANSION_RECIPES,
    attach_v27_expansion_scores,
    audit_cross_sectional_rank_ic,
    compute_pit_net_buyback_yield,
    compute_vwap_dev_and_abn_turn,
    run_factor_expansion_study,
)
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
from .intraday_exec_audit import (
    EXEC_5M_ALGOS,
    evaluate_5m_execution_algorithms_on_bars,
    run_ashare_5m_execution_audit,
)
from .neutral_allocator import (
    apply_free_margin_cash_yield,
    compute_causal_band_residual_weights,
    replay_dynamic_dual_discrete_futures_hedged,
    run_neutral_enhancement_study,
)
from .ortho import cross_sectional_orthogonalize, group_pct_rank, orthogonalize_and_rank
from .portfolio import allocate_industry_seats, build_targets, compute_entry_gap_flags
from .structural_invariance import (
    INVARIANCE_WINDOWS,
    build_custom_pit_equity_panel,
    build_r3_direct_filings_ttm,
    load_csrc_pit_sector,
    load_r3_direct_filings_ttm,
    map_csrc_code_to_group,
    run_structural_invariance_study,
)
from .study import run_equities_study

__all__ = [
    "EXEC_5M_ALGOS",
    "INVARIANCE_WINDOWS",
    "TS2_RECIPES",
    "V27_EXPANSION_RECIPES",
    "allocate_industry_seats",
    "apply_asymmetric_overlay",
    "apply_free_margin_cash_yield",
    "attach_orthogonal_dividend_scores",
    "attach_v27_expansion_scores",
    "audit_cross_sectional_rank_ic",
    "audit_fifo_dividend_withholding_tax",
    "audit_holdings",
    "build_custom_pit_equity_panel",
    "build_r3_direct_filings_ttm",
    "build_targets",
    "build_ts2_equity_panel",
    "calculate_fees",
    "compute_causal_band_residual_weights",
    "compute_entry_gap_flags",
    "compute_ivol_vectorized",
    "compute_pit_net_buyback_yield",
    "compute_pit_ttm_dividend_yield",
    "compute_vwap_dev_and_abn_turn",
    "cross_sectional_orthogonalize",
    "diagnose_hedge_fracture",
    "dividend_tax_rate_for_holding_days",
    "estimate_rolling_beta",
    "evaluate_5m_execution_algorithms_on_bars",
    "group_pct_rank",
    "load_csrc_pit_sector",
    "load_r3_direct_filings_ttm",
    "map_csrc_code_to_group",
    "orthogonalize_and_rank",
    "replay",
    "replay_discrete_futures_hedged",
    "replay_dual_discrete_futures_hedged",
    "replay_dual_index_hedged",
    "replay_dynamic_dual_discrete_futures_hedged",
    "replay_etf_short_hedged",
    "replay_index_hedged",
    "round_lot",
    "run_ashare_5m_execution_audit",
    "run_capacity_stress_study",
    "run_dividend_factor_ablation_study",
    "run_equities_study",
    "run_factor_expansion_study",
    "run_hedging_reality_study",
    "run_neutral_enhancement_study",
    "run_structural_invariance_study",
]
