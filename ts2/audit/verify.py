"""Independent experiment auditor for both Track A (equities) and Track B (intraday) ledgers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.ashare import sha256_file


def verify_experiment(exp_dir: Path, replica_dir: Path | None = None) -> dict[str, object]:
    """Audit SHA256 completeness, zero-lookahead order causality, accounting, and replica parity."""
    complete_path = exp_dir / "complete.json"
    protocol_path = exp_dir / "protocol.json"
    if not protocol_path.exists() or not complete_path.exists():
        raise FileNotFoundError(f"missing protocol.json or complete.json in {exp_dir}")
    if (exp_dir / "failed.json").exists():
        raise ValueError(f"experiment {exp_dir} contains failed.json")

    protocol = json.loads(protocol_path.read_bytes())
    if protocol.get("deployable") is True or protocol.get("holdout_promoted") is True:
        raise ValueError("protocol violates offline research boundary (deployable/holdout_promoted=True)")

    hashes: dict[str, str] = json.loads(complete_path.read_bytes())
    if not hashes:
        raise ValueError(f"empty complete.json in {exp_dir}")
    for name, expected in hashes.items():
        path = exp_dir / name
        if not path.exists():
            raise FileNotFoundError(f"missing recorded output {path}")
        if sha256_file(path) != expected:
            raise ValueError(f"SHA256 mismatch on {path}")

    checked_strategies = 0
    daily_rows = 0
    orders_rows = 0

    # 1) Standard daily / bar-level ledger verification if `daily.parquet` exists
    daily_path = exp_dir / "daily.parquet"
    orders_path = exp_dir / "orders.parquet"
    trades_path = exp_dir / "trades.parquet"

    if daily_path.exists():
        daily = pd.read_parquet(daily_path)
        daily_rows = len(daily)
        if "cash" in daily.columns and (daily["cash"] < -1e-9).any():
            raise ValueError("negative cash balance detected in daily.parquet")

        orders = pd.read_parquet(orders_path) if orders_path.exists() else None
        if orders is not None:
            orders_rows += len(orders)
            if (orders["signal_date"] >= orders["date"]).any():
                raise ValueError("look-ahead order execution detected (signal_date >= date)")
            if orders.duplicated(["strategy", "date", "code"]).any():
                raise ValueError("duplicate intraday equity order per strategy/date/code detected")

        time_col = "date" if "date" in daily.columns else "time"
        for strat, grp in daily.groupby("strategy", sort=False):
            grp = grp.sort_values(time_col)
            init_cap = float(grp["equity"].iloc[0])
            # Support both convention A (row 0 has r_0=0, eq_0=init_cap) and convention B (eq_0=(1+r_0)*base_cap)
            r0 = float(grp["returns"].iloc[0])
            if abs(r0) <= 1e-15:
                compounded = (1.0 + grp["returns"]).cumprod() * init_cap
            else:
                base_cap = init_cap / (1.0 + r0)
                compounded = (1.0 + grp["returns"]).cumprod() * base_cap
            np.testing.assert_allclose(grp["equity"].to_numpy(), compounded.to_numpy(), rtol=1e-8, atol=1e-4)

            if orders is not None and "costs" in grp.columns and not str(strat).startswith(("combo/", "hedged/", "gate/")):
                ord_s = orders[orders["strategy"] == strat]
                if len(ord_s) > 0:
                    np.testing.assert_allclose(float(grp["costs"].sum()), float(ord_s["costs"].sum()), rtol=1e-8, atol=1e-5)
            checked_strategies += 1

    # 2) Intraday episode / trade causality verification if `trades.parquet` exists
    if trades_path.exists():
        trades = pd.read_parquet(trades_path)
        orders_rows += len(trades)
        if len(trades) > 0:
            if (trades["signal_time"] >= trades["entry_time"]).any():
                raise ValueError("look-ahead intraday trade detected (signal_time >= entry_time)")
            if (trades["entry_time"] > trades["exit_time"]).any():
                raise ValueError("invalid intraday trade span (entry_time > exit_time)")
            if (trades["costs"] < -1e-12).any():
                raise ValueError("negative trading costs detected in trades.parquet")
            if checked_strategies == 0 and "variant" in trades.columns:
                checked_strategies = int(trades["variant"].nunique())

    replica_matched = False
    if replica_dir is not None:
        rep_complete = replica_dir / "complete.json"
        if not rep_complete.exists():
            raise FileNotFoundError(f"missing complete.json in replica {replica_dir}")
        rep_hashes = json.loads(rep_complete.read_bytes())
        comparable = [k for k in hashes if not k.endswith(".html")]
        for name in comparable:
            if rep_hashes.get(name) != hashes[name]:
                raise ValueError(f"replica SHA256 mismatch on {name}")
        replica_matched = True

    return {
        "experiment": exp_dir.name,
        "version": protocol.get("version"),
        "files_verified": len(hashes),
        "strategies_verified": checked_strategies,
        "orders_or_trades_verified": orders_rows,
        "daily_rows_verified": daily_rows,
        "replica_matched": replica_matched,
    }
