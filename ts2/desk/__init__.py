"""Offline paper-trading desk, intraday signal workstation, and zero-dependency HTML portal."""

from .briefing import build_briefing_markdown, generate_cross_track_briefing
from .paper_reconcile import reconcile_return_series, run_paper_reconciliation
from .paper import (
    TS2_PAPER_PRESETS,
    apply_simulated_fills,
    compute_paper_mark_snapshot,
    init_paper_book,
    load_paper_book,
    mark_paper_book,
    plan_rebalance_from_sample,
    preview_intraday_signal,
    run_paper_plan,
)
from .portal import (
    build_experiment_dashboard,
    build_research_portal,
    discover_audited_runs,
    pair_audited_runs,
)
from .walkforward import roll_paper_book_walkforward, simulate_paper_walkforward_frames

__all__ = [
    "TS2_PAPER_PRESETS",
    "apply_simulated_fills",
    "build_briefing_markdown",
    "build_experiment_dashboard",
    "build_research_portal",
    "compute_paper_mark_snapshot",
    "discover_audited_runs",
    "generate_cross_track_briefing",
    "init_paper_book",
    "load_paper_book",
    "mark_paper_book",
    "pair_audited_runs",
    "plan_rebalance_from_sample",
    "preview_intraday_signal",
    "reconcile_return_series",
    "roll_paper_book_walkforward",
    "run_paper_plan",
    "run_paper_reconciliation",
    "simulate_paper_walkforward_frames",
]
