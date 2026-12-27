"""One-shot Sealed Holdout evaluation gate for Track B crypto (`ts2.cli eval-crypto-holdout`).

Guarantees:
- Refuses execution if `DEPLOYABLE` or `HOLDOUT_PROMOTED` is mutated or if `config_lock` drifts.
- Refuses execution if `check-ingest-readiness` does not return `READY_FOR_SEALED_HOLDOUT`.
- Records consumed holdout windows in an immutable ledger (`paper_desk/holdout/holdout_consumption_ledger.json`)
  to prevent silent re-evaluation / holdout tuning.
- Evaluates locked default parameters with zero tuning using strictly sliced holdout-window returns.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, INTRADAY_TF_SECONDS, DataPaths
from ..data.ashare import verify_experiment_file
from ..data.ingest_contract import SEEN_CRYPTO_END_MONTH, SEEN_CRYPTO_END_UTC_TS, run_ingest_readiness_check
from ..data.intraday import _read_verified_binance_zip, attach_bar_indicators, resample_bars_causally
from ..intraday.carry import simulate_funding_carry
from ..intraday.robustness import blend_cross_symbol_vol_adaptive
from ..intraday.trend import simulate_4h_trend_micro
from ..risk.production_gate import _discover_latest_run_by_version
from .config_lock import build_canonical_config_snapshot, diff_config_snapshots
from .registry import ExperimentRun, save_json


def _read_1h_month_frame(root: Path, symbol: str, month: str) -> pd.DataFrame:
    step = INTRADAY_TF_SECONDS["1h"]
    kdf = _read_verified_binance_zip(root, symbol, "1h", month)
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin()
    expected_open_s = np.arange(int(start.timestamp()), int(end.timestamp()), step, dtype=np.int64)
    open_s = pd.to_numeric(kdf["open_time"], errors="raise").to_numpy(dtype=np.int64) // 1000
    if len(open_s) != len(expected_open_s) or not np.array_equal(open_s, expected_open_s):
        raise ValueError(f"misaligned or incomplete {symbol} 1h grid in {month}")

    part = pd.DataFrame(
        {
            "time": open_s,
            "open": kdf["open"].astype(float),
            "high": kdf["high"].astype(float),
            "low": kdf["low"].astype(float),
            "close": kdf["close"].astype(float),
            "volume": kdf["volume"].astype(float),
            "tick_volume": kdf["volume"].astype(float),
            "quote_volume": kdf["quote_volume"].astype(float),
            "trade_count": kdf["count"].astype(np.int64),
            "taker_buy_volume": kdf["taker_buy_volume"].astype(float),
            "taker_buy_quote_volume": kdf["taker_buy_quote_volume"].astype(float),
        }
    )

    f_zip = root / f"{symbol}-fundingRate-{month}.zip"
    if f_zip.exists():
        fdf = _read_verified_binance_zip(root, symbol, "fundingRate", month)
        f_sec = ((pd.to_numeric(fdf["calc_time"], errors="raise").to_numpy(dtype=np.int64) // 1000) // step) * step
        f_map = dict(zip(f_sec, fdf["last_funding_rate"].astype(float)))
        part["funding"] = [f_map.get(int(t), np.nan) for t in open_s]
    else:
        part["funding"] = np.nan
    return part


def load_stitched_crypto_holdout_bars(
    symbol: str,
    holdout_dir: Path,
    paths: DataPaths,
    *,
    warmup_months: tuple[str, ...] = ("2025-03", "2025-04"),
    seen_end_month: str = SEEN_CRYPTO_END_MONTH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load strictly non-overlapping holdout 1h archives stitched after read-only warmup months."""
    pat = re.compile(rf"^{re.escape(symbol)}-1h-(20\d{{2}}-\d{{2}})\.zip$")
    hold_months = sorted(m.group(1) for p in holdout_dir.glob(f"{symbol}-1h-*.zip") if (m := pat.match(p.name)))
    if not hold_months:
        raise FileNotFoundError(f"no {symbol} 1h holdout zip archives found in {holdout_dir}")
    for m in hold_months:
        if m <= seen_end_month:
            raise ValueError(f"holdout month {m} overlaps already-viewed window (<= {seen_end_month})")

    frames: list[pd.DataFrame] = []
    used_warmup: list[str] = []
    for wm in warmup_months:
        if (paths.crypto_raw_root / f"{symbol}-1h-{wm}.zip").exists():
            frames.append(_read_1h_month_frame(paths.crypto_raw_root, symbol, wm))
            used_warmup.append(wm)

    for hm in hold_months:
        frames.append(_read_1h_month_frame(holdout_dir, symbol, hm))

    merged_1h = pd.concat(frames, ignore_index=True).sort_values("time").reset_index(drop=True)
    if merged_1h["time"].duplicated().any() or (merged_1h["time"].diff().dropna() <= 0).any():
        raise ValueError(f"non-monotonic or duplicate 1h timestamps detected while stitching {symbol}")
    full_1h = attach_bar_indicators(merged_1h, interval="1h")
    bars_4h = resample_bars_causally(full_1h, "4h")
    bars_1d = resample_bars_causally(full_1h, "1d")

    meta = {
        "symbol": symbol,
        "warmup_months": used_warmup,
        "holdout_months": hold_months,
        "holdout_start_month": hold_months[0],
        "holdout_end_month": hold_months[-1],
    }
    return bars_4h, bars_1d, meta


def _summarize_holdout_ledger(ledger: pd.DataFrame, strategy_label: str, holdout_start_ts: int) -> tuple[pd.DataFrame, dict[str, object]]:
    sub = ledger.loc[ledger["time"] >= int(holdout_start_ts)].copy().reset_index(drop=True)
    if len(sub) < 2:
        raise ValueError(f"insufficient holdout bars ({len(sub)}) for {strategy_label}")
    # Zero out initial anchor return so equity starts cleanly at 1.0000 inside holdout window
    sub.loc[0, "returns"] = 0.0
    r = sub["returns"].to_numpy(dtype=float)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd = eq / pk - 1.0
    sub["equity"] = eq
    sub["drawdown"] = dd
    sub["strategy"] = strategy_label

    n_bars = len(r)
    n_days = max(n_bars / 6.0, 1e-9)
    n_yr = max(n_days / 365.0, 1e-9)
    net_ret = float(eq[-1] - 1.0)
    annual = float(eq[-1] ** (1.0 / n_yr) - 1.0) if eq[-1] > 0.0 else -1.0
    sd = float(np.std(r[1:], ddof=1)) if n_bars > 2 else 0.0
    vol = float(sd * sqrt(365.0 * 6.0))
    sharpe = float(np.mean(r[1:]) / sd * sqrt(365.0 * 6.0)) if sd > 1e-12 else 0.0
    max_dd = float(np.min(dd))

    stats: dict[str, object] = {
        "strategy": strategy_label,
        "n_bars": int(n_bars),
        "n_days": float(n_days),
        "net_return": net_ret,
        "annual": annual,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
    }
    keep_cols = ["time", "equity", "returns", "drawdown", "cash", "costs", "strategy"]
    return sub[keep_cols], stats


def _ledger_path(paths: DataPaths) -> Path:
    return paths.paper_root / "holdout" / "holdout_consumption_ledger.json"


def _load_consumption_ledger(paths: DataPaths) -> list[dict[str, object]]:
    lp = _ledger_path(paths)
    if not lp.exists():
        return []
    raw = json.loads(lp.read_text(encoding="utf8"))
    return list(raw) if isinstance(raw, list) else []


def check_holdout_consumption_guard(
    paths: DataPaths,
    window_key: str,
    config_lock_sha256: str,
    *,
    allow_replay_audit: bool = False,
) -> None:
    """Block repeated evaluation of an already-consumed Sealed Holdout window."""
    records = _load_consumption_ledger(paths)
    matches = [r for r in records if str(r.get("window_key")) == window_key]
    if not matches:
        return
    prev = matches[-1]
    if not allow_replay_audit:
        raise RuntimeError(
            f"Sealed Holdout window {window_key!r} already consumed by experiment {prev.get('experiment_id')}; "
            "re-evaluation blocked to prevent holdout tuning"
        )
    if str(prev.get("config_lock_sha256")) != config_lock_sha256:
        raise RuntimeError(
            f"config_lock_sha256 mismatch on replay audit for {window_key!r}: "
            f"locked={prev.get('config_lock_sha256')}, current={config_lock_sha256}"
        )


def _append_consumption_record(paths: DataPaths, record: dict[str, object]) -> None:
    lp = _ledger_path(paths)
    lp.parent.mkdir(parents=True, exist_ok=True)
    records = _load_consumption_ledger(paths)
    records.append(record)
    lp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf8")


def _verify_config_lock_gate(paths: DataPaths, lock_baseline_path: Path | None) -> str:
    live = build_canonical_config_snapshot()
    live_sha = str(live["snapshot_sha256"])
    base_p = lock_baseline_path or (paths.paper_root / "ops" / "config_lock_snapshot.json")
    if not base_p.exists():
        raise RuntimeError(f"missing config lock baseline ({base_p}); refusing to evaluate Sealed Holdout")
    base = json.loads(base_p.read_text(encoding="utf8"))
    exp_payload = base.get("payload")
    if not isinstance(exp_payload, dict):
        raise RuntimeError(f"invalid config lock baseline format in {base_p}")
    diffs = diff_config_snapshots(exp_payload, dict(live["payload"]))  # type: ignore[arg-type]
    if diffs:
        raise RuntimeError(f"config lock drift detected ({len(diffs)} fields); refusing to evaluate Sealed Holdout")
    return live_sha


def _compute_dir_manifest_sha256(holdout_dir: Path) -> str:
    entries = []
    for p in sorted(holdout_dir.iterdir()):
        if p.is_file() and p.name.endswith((".zip", ".CHECKSUM")):
            entries.append(f"{p.name}:{sha256(p.read_bytes()).hexdigest()}")
    return sha256("\n".join(entries).encode("utf8")).hexdigest()


def run_crypto_holdout_evaluation(
    holdout_dir: Path,
    *,
    paths: DataPaths | None = None,
    lock_baseline_path: Path | None = None,
    warmup_months: tuple[str, ...] = ("2025-03", "2025-04"),
    allow_replay_audit: bool = False,
    record_consumption: bool = True,
    robustness_exp_dir: Path | None = None,
) -> Path:
    """Execute locked, strictly one-shot Track B Sealed Holdout evaluation."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    lock_sha = _verify_config_lock_gate(paths, lock_baseline_path)

    _, _, readiness = run_ingest_readiness_check(
        asset_class="crypto",
        candidate_dir=holdout_dir,
        interval="1h",
        paths=paths,
    )
    if str(readiness["overall_verdict"]) != "READY_FOR_SEALED_HOLDOUT":
        raise ValueError(f"holdout staging failed ingest readiness: {readiness['overall_verdict']}")

    btc_4h, btc_1d, btc_meta = load_stitched_crypto_holdout_bars("BTCUSDT", holdout_dir, paths, warmup_months=warmup_months)
    eth_4h, eth_1d, eth_meta = load_stitched_crypto_holdout_bars("ETHUSDT", holdout_dir, paths, warmup_months=warmup_months)

    common_months = sorted(set(btc_meta["holdout_months"]) & set(eth_meta["holdout_months"]))  # type: ignore[arg-type]
    if not common_months:
        raise ValueError("BTCUSDT and ETHUSDT holdout directories have no overlapping months")
    window_start, window_end = common_months[0], common_months[-1]
    window_key = f"crypto:{window_start}..{window_end}"
    holdout_start_ts = max(
        int(pd.Timestamp(window_start + "-01", tz="UTC").timestamp()),
        SEEN_CRYPTO_END_UTC_TS + 1,
    )

    check_holdout_consumption_guard(paths, window_key, lock_sha, allow_replay_audit=allow_replay_audit)

    manifest_sha = _compute_dir_manifest_sha256(holdout_dir)
    protocol: dict[str, object] = {
        "track": "crypto_sealed_holdout_eval_3_0",
        "window_key": window_key,
        "window_start": window_start,
        "window_end": window_end,
        "warmup_months": list(warmup_months),
        "config_lock_sha256": lock_sha,
        "data_manifest_sha256": manifest_sha,
        "allow_replay_audit": bool(allow_replay_audit),
    }

    with ExperimentRun("ts3_crypto_holdout_eval_v30", protocol, paths=paths) as run:
        daily_parts: list[pd.DataFrame] = []
        summary_rows: list[dict[str, object]] = []

        for cm_val, cm_tag in ((1.0, "cost_1x"), (2.0, "cost_2x")):
            tr_btc, _ = simulate_4h_trend_micro(
                btc_4h, btc_1d, micro_gated=True, donchian_entry=20, chandelier_atr_mult=3.2, cost_mult=cm_val
            )
            tr_eth, _ = simulate_4h_trend_micro(
                eth_4h, eth_1d, micro_gated=True, donchian_entry=20, chandelier_atr_mult=3.2, cost_mult=cm_val
            )
            cr_btc, _ = simulate_funding_carry(btc_4h, cost_mult=cm_val)
            cr_eth, _ = simulate_funding_carry(eth_4h, cost_mult=cm_val)

            # Align all 4 sleeves on common 4H timestamps before blending
            common_t = sorted(
                set(tr_btc["time"].to_numpy(dtype=np.int64))
                & set(tr_eth["time"].to_numpy(dtype=np.int64))
                & set(cr_btc["time"].to_numpy(dtype=np.int64))
                & set(cr_eth["time"].to_numpy(dtype=np.int64))
            )
            tr_btc_a = tr_btc[tr_btc["time"].isin(common_t)].sort_values("time").reset_index(drop=True)
            tr_eth_a = tr_eth[tr_eth["time"].isin(common_t)].sort_values("time").reset_index(drop=True)
            cr_btc_a = cr_btc[cr_btc["time"].isin(common_t)].sort_values("time").reset_index(drop=True)
            cr_eth_a = cr_eth[cr_eth["time"].isin(common_t)].sort_values("time").reset_index(drop=True)
            btc_b_a = btc_4h[btc_4h["time"].isin(common_t)].sort_values("time").reset_index(drop=True)
            eth_b_a = eth_4h[eth_4h["time"].isin(common_t)].sort_values("time").reset_index(drop=True)

            multi = blend_cross_symbol_vol_adaptive(tr_btc_a, tr_eth_a, cr_btc_a, cr_eth_a, btc_b_a, eth_b_a)

            for lbl, raw_led in (
                (f"MULTI/4h/vol_adaptive_core/{cm_tag}", multi),
                (f"BTCUSDT/4h/micro_d20_c3p2/{cm_tag}", tr_btc_a),
                (f"ETHUSDT/4h/micro_d20_c3p2/{cm_tag}", tr_eth_a),
                (f"BTCUSDT/4h/funding_carry_8h/{cm_tag}", cr_btc_a),
                (f"ETHUSDT/4h/funding_carry_8h/{cm_tag}", cr_eth_a),
            ):
                part_d, st = _summarize_holdout_ledger(raw_led, lbl, holdout_start_ts)
                daily_parts.append(part_d)
                summary_rows.append(st)

        sum_df = pd.DataFrame(summary_rows)
        daily_out = pd.concat(daily_parts, ignore_index=True)

        m1 = sum_df[sum_df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_1x"].iloc[0]
        m2 = sum_df[sum_df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_2x"].iloc[0]
        sr1, sr2, dd1 = float(m1["sharpe"]), float(m2["sharpe"]), float(m1["max_dd"])
        if sr1 >= 0.80 and sr2 >= 0.50 and dd1 >= -0.10:
            verdict = "HOLDOUT_PASSED"
        elif sr1 > 0.0:
            verdict = "HOLDOUT_DEGRADED"
        else:
            verdict = "HOLDOUT_FAILED"

        # Optional comparison against sealed seen research baseline
        comp_rows: list[dict[str, object]] = []
        rb_dir = robustness_exp_dir
        if rb_dir is None:
            try:
                rb_dir = _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")
            except FileNotFoundError:
                rb_dir = None
        if rb_dir is not None and (rb_dir / "plateau_grid_summary.csv").exists():
            pg = pd.read_csv(verify_experiment_file(rb_dir, "plateau_grid_summary.csv"))
            sr_col = "sharpe_ann" if "sharpe_ann" in pg.columns else "sharpe"
            if "strategy" in pg.columns and sr_col in pg.columns:
                seen_map = {str(r["strategy"]): float(r[sr_col]) for _, r in pg.iterrows()}
                for _, hr in sum_df.iterrows():
                    sn = str(hr["strategy"])
                    seen_sr = seen_map.get(sn, float("nan"))
                    h_sr = float(hr["sharpe"])
                    ratio = float(h_sr / seen_sr) if (np.isfinite(seen_sr) and abs(seen_sr) > 1e-12) else float("nan")
                    comp_rows.append(
                        dict(
                            strategy=sn,
                            seen_sharpe=seen_sr,
                            holdout_sharpe=h_sr,
                            holdout_vs_seen_sharpe_ratio=ratio,
                        )
                    )
        comp_df = pd.DataFrame(comp_rows)

        daily_out.to_parquet(run.dir / "daily.parquet", index=False)
        sum_df.to_csv(run.dir / "holdout_eval_summary.csv", index=False)
        comp_df.to_csv(run.dir / "holdout_vs_seen_comparison.csv", index=False)
        save_json(
            run.dir / "tests.json",
            {
                "window_key": window_key,
                "verdict": verdict,
                "multi_1x_sharpe": sr1,
                "multi_2x_sharpe": sr2,
                "multi_1x_net_return": float(m1["net_return"]),
                "multi_1x_max_dd": dd1,
                "config_lock_sha256": lock_sha,
                "data_manifest_sha256": manifest_sha,
            },
        )

    if record_consumption:
        _append_consumption_record(
            paths,
            {
                "window_key": window_key,
                "asset_class": "crypto",
                "window_start": window_start,
                "window_end": window_end,
                "data_manifest_sha256": manifest_sha,
                "config_lock_sha256": lock_sha,
                "experiment_id": run.dir.name,
                "verdict": verdict,
                "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            },
        )
    return run.dir
