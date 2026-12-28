"""Strictly offline decoupled OMS / EMS execution & TCA slippage-feedback package (TS 3.0 Stage 4)."""
from __future__ import annotations

from .ems import AShareOfflineEMSAdapter, CryptoOfflineEMSAdapter, ExecutionRouter, ExecutionVenueAdapter
from .oms import (
    FillEvent,
    OfflineOMS,
    OrderIntent,
    OrderRecord,
    OrderState,
    PreTradeRiskGate,
    PreTradeRiskLimits,
    verify_oms_audit_chain,
)
from .tca import analyze_order_tca, run_execution_tca_audit_study, summarize_tca_records

__all__ = [
    "AShareOfflineEMSAdapter",
    "CryptoOfflineEMSAdapter",
    "ExecutionRouter",
    "ExecutionVenueAdapter",
    "FillEvent",
    "OfflineOMS",
    "OrderIntent",
    "OrderRecord",
    "OrderState",
    "PreTradeRiskGate",
    "PreTradeRiskLimits",
    "analyze_order_tca",
    "run_execution_tca_audit_study",
    "summarize_tca_records",
    "verify_oms_audit_chain",
]
