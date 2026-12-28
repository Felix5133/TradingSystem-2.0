"""Cross-track sleeve capital allocation and hard portfolio risk gate (`ts2.risk`)."""

from .allocator import ALLOCATION_METHODS, allocate_sleeves, shrunk_covariance
from .drift_monitor import (
    compute_causal_cusum_drift,
    compute_rolling_cross_track_correlation,
    run_drift_monitor_study,
)
from .event_radar import (
    DeterministicLexiconEventClassifier,
    EventCategory,
    EventClassifier,
    EventRiskRadar,
    EventRiskSignal,
    EventScope,
    RawAnnouncement,
    RiskEvent,
    build_event_radar_hash_chain,
    verify_event_radar_hash_chain,
    verify_signal_causality,
)
from .event_radar_audit import run_event_radar_audit_study
from .guard import apply_hard_risk_guard, replay_guarded_portfolio
from .joint_scale_audit import (
    DEFAULT_ASHARE_ALLOC_RATIO,
    JOINT_SCALE_CAPITALS,
    classify_scale_verdict,
    crypto_scale_cost_multiplier,
    replay_dual_etf_short_hedged,
    run_joint_scale_audit_study,
)
from .production_gate import (
    INSTITUTIONAL_BUDGET_METHODS,
    PRODUCTION_GATE_METHODS,
    align_24x7_crypto_to_trading_sessions,
    build_production_sleeve_matrices,
    compute_circular_block_bootstrap_tail_risk,
    replay_fixed_budget_guarded_portfolio,
    run_production_gate_study,
)

__all__ = [
    "ALLOCATION_METHODS",
    "DEFAULT_ASHARE_ALLOC_RATIO",
    "DeterministicLexiconEventClassifier",
    "EventCategory",
    "EventClassifier",
    "EventRiskRadar",
    "EventRiskSignal",
    "EventScope",
    "INSTITUTIONAL_BUDGET_METHODS",
    "JOINT_SCALE_CAPITALS",
    "PRODUCTION_GATE_METHODS",
    "RawAnnouncement",
    "RiskEvent",
    "align_24x7_crypto_to_trading_sessions",
    "allocate_sleeves",
    "apply_hard_risk_guard",
    "build_event_radar_hash_chain",
    "build_production_sleeve_matrices",
    "classify_scale_verdict",
    "compute_causal_cusum_drift",
    "compute_circular_block_bootstrap_tail_risk",
    "compute_rolling_cross_track_correlation",
    "crypto_scale_cost_multiplier",
    "replay_dual_etf_short_hedged",
    "replay_fixed_budget_guarded_portfolio",
    "replay_guarded_portfolio",
    "run_drift_monitor_study",
    "run_event_radar_audit_study",
    "run_joint_scale_audit_study",
    "run_production_gate_study",
    "shrunk_covariance",
    "verify_event_radar_hash_chain",
    "verify_signal_causality",
]
