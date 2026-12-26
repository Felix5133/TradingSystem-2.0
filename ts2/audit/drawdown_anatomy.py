"""Cross-Track Underwater Drawdown 4-Factor Carino Decomposition & Historical Crisis Stress Matrix."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from .registry import ExperimentRun

CRISIS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2024Q1_ashare_microcap_liquidity_crisis", "2024-01-02", "2024-02-08"),
    ("2024Q3_policy_short_squeeze_spike", "2024-09-18", "2024-10-18"),
    ("2025Q1_crypto_45pct_deleveraging", "2025-01-15", "2025-04-15"),
    ("2026_seen_style_decoupling_window", "2026-01-05", "2026-09-30"),
)


def _carino_k(r: np.ndarray) -> np.ndarray:
    """Carino (1999) logarithmic linking coefficient `ln(1 + r) / r` with smooth limit at `r -> 0`."""
    safe_r = np.clip(r, -0.999999, None)
    return np.where(np.abs(safe_r) > 1e-9, np.log1p(safe_r) / np.where(np.abs(safe_r) > 1e-9, safe_r, 1.0), 1.0 - 0.5 * safe_r)


def decompose_drawdown_episodes(
    ledger: pd.DataFrame,
    market_ret: pd.Series,
    style_spread_ret: pd.Series,
    *,
    top_k: int = 5,
    min_depth: float = 0.01,
) -> pd.DataFrame:
    """Identify top-K underwater drawdown episodes and decompose `peak_to_trough_return` into 4 exact Carino components.

    Components (summing identically to `peak_to_trough_return` to machine precision):
    1. `market_beta_contrib`: systematic directional market exposure PnL;
    2. `style_basis_contrib`: orthogonalized size/cross-asset style spread PnL (`style_orth = style - gamma * mkt`);
    3. `idiosyncratic_alpha_contrib`: pure cross-sectional / microstructure alpha + intercept residual;
    4. `friction_carry_drag`: explicit trading commissions, taxes, slippage, and basis/funding carry costs (`<= 0`).
    """
    cols = [
        "episode_rank",
        "peak_date",
        "trough_date",
        "recovery_date",
        "recovered",
        "peak_to_trough_days",
        "recovery_days",
        "peak_to_trough_return",
        "market_beta_contrib",
        "style_basis_contrib",
        "idiosyncratic_alpha_contrib",
        "friction_carry_drag",
        "dominant_driver",
    ]
    if ledger.empty or len(ledger) < 10:
        return pd.DataFrame(columns=cols)

    work = ledger.sort_index().copy()
    idx = pd.DatetimeIndex(pd.to_datetime(work.index).normalize())
    work.index = idx

    eq = work["equity"].to_numpy(dtype=float)
    r_net = work["returns"].to_numpy(dtype=float)
    costs = work["costs"].to_numpy(dtype=float) if "costs" in work.columns else np.zeros(len(work), dtype=float)
    prev_eq = np.concatenate([[eq[0]], eq[:-1]])
    cost_rate = np.where(prev_eq > 0, np.maximum(costs, 0.0) / prev_eq, 0.0)
    cost_rate[0] = 0.0
    r_gross = r_net + cost_rate

    m_arr = market_ret.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    s_raw = style_spread_ret.reindex(idx).fillna(0.0).to_numpy(dtype=float)

    # Orthogonalize style spread against market benchmark
    vm = float(np.var(m_arr[1:], ddof=1)) if len(m_arr) > 2 else 0.0
    gamma = float(np.cov(s_raw[1:], m_arr[1:], ddof=1)[0, 1] / vm) if vm > 1e-15 else 0.0
    s_orth = s_raw - gamma * m_arr

    # 2-factor orthogonal OLS on gross returns (t >= 1)
    if len(r_gross) > 5:
        X = np.column_stack([np.ones(len(r_gross) - 1), m_arr[1:], s_orth[1:]])
        coef, _, _, _ = np.linalg.lstsq(X, r_gross[1:], rcond=None)
        alpha_hat, b_mkt, b_style = float(coef[0]), float(coef[1]), float(coef[2])
    else:
        alpha_hat = b_mkt = b_style = 0.0

    c_mkt = b_mkt * m_arr
    c_sty = b_style * s_orth
    c_fric = -cost_rate
    c_idio = r_net - (c_mkt + c_sty + c_fric)

    # Scan full underwater episodes (Peak -> Trough -> New High Recovery)
    episodes: list[tuple[int, int, int | None, float]] = []
    peak_i = 0
    peak_val = eq[0]
    in_dd = False
    trough_i = 0
    trough_val = eq[0]

    for i in range(1, len(eq)):
        if eq[i] >= peak_val - 1e-12:
            if in_dd:
                depth = trough_val / peak_val - 1.0
                if depth <= -min_depth:
                    episodes.append((peak_i, trough_i, i, depth))
                in_dd = False
            peak_i = i
            peak_val = eq[i]
            trough_i = i
            trough_val = eq[i]
        else:
            in_dd = True
            if eq[i] < trough_val:
                trough_i = i
                trough_val = eq[i]

    if in_dd:
        depth = trough_val / peak_val - 1.0
        if depth <= -min_depth:
            episodes.append((peak_i, trough_i, None, depth))

    episodes.sort(key=lambda x: x[3])  # deepest negative return first
    selected = episodes[:top_k]

    out_rows: list[dict[str, object]] = []
    for rank, (p_i, t_i, rec_i, tot_ret) in enumerate(selected, start=1):
        sl = slice(p_i + 1, t_i + 1)
        r_seg = r_net[sl]
        kt = _carino_k(r_seg)
        K_tot = float(_carino_k(np.array([tot_ret]))[0])
        weights = kt / K_tot

        m_c = float(np.sum(weights * c_mkt[sl]))
        s_c = float(np.sum(weights * c_sty[sl]))
        i_c = float(np.sum(weights * c_idio[sl]))
        f_c = float(np.sum(weights * c_fric[sl]))

        comp_map = {
            "market_beta": m_c,
            "style_basis_fracture": s_c,
            "idiosyncratic_alpha": i_c,
            "friction_and_carry": f_c,
        }
        dom = min(comp_map.items(), key=lambda kv: kv[1])[0]

        p_dt = idx[p_i]
        t_dt = idx[t_i]
        r_dt = idx[rec_i] if rec_i is not None else None
        out_rows.append(
            dict(
                episode_rank=rank,
                peak_date=str(p_dt.date()),
                trough_date=str(t_dt.date()),
                recovery_date=str(r_dt.date()) if r_dt is not None else "UNRECOVERED",
                recovered=rec_i is not None,
                peak_to_trough_days=int((t_dt - p_dt).days),
                recovery_days=int((r_dt - t_dt).days) if r_dt is not None else None,
                peak_to_trough_return=float(tot_ret),
                market_beta_contrib=m_c,
                style_basis_contrib=s_c,
                idiosyncratic_alpha_contrib=i_c,
                friction_carry_drag=f_c,
                dominant_driver=dom,
            )
        )
    return pd.DataFrame(out_rows, columns=cols)


def evaluate_crisis_stress_windows(
    ledgers_map: dict[str, pd.DataFrame],
    windows: list[tuple[str, str, str]] | tuple[tuple[str, str, str], ...] = CRISIS_WINDOWS,
) -> pd.DataFrame:
    """Evaluate multi-track strategy performance across historical liquidity, squeeze, and deleveraging crises."""
    rows: list[dict[str, object]] = []
    for w_name, start_s, end_s in windows:
        t0, t1 = pd.Timestamp(start_s), pd.Timestamp(end_s)
        for strat, led in ledgers_map.items():
            sub = led.loc[(led.index >= t0) & (led.index <= t1)]
            if len(sub) < 5:
                continue
            r = sub["returns"].to_numpy(dtype=float)
            wealth = np.cumprod(1.0 + r)
            net_ret = float(wealth[-1] - 1.0)
            pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
            mdd = float(np.min(wealth / pk - 1.0))
            vol = float(np.std(r, ddof=1) * sqrt(252.0)) if len(r) >= 2 else 0.0
            worst_day = float(np.min(r))
            prev_eq = sub["equity"].shift(1).bfill().to_numpy(dtype=float)
            c_arr = sub["costs"].to_numpy(dtype=float) if "costs" in sub.columns else np.zeros(len(sub))
            cost_drag = float(np.sum(np.where(prev_eq > 0, c_arr / prev_eq, 0.0)))
            rows.append(
                dict(
                    crisis_window=w_name,
                    window_start=str(sub.index[0].date()),
                    window_end=str(sub.index[-1].date()),
                    sessions=len(sub),
                    strategy=strat,
                    net_return=net_ret,
                    max_drawdown=mdd,
                    vol_ann=vol,
                    worst_day_return=worst_day,
                    total_cost_drag=cost_drag,
                )
            )
    return pd.DataFrame(rows)


def _normalize_daily_ledger(df_sub: pd.DataFrame, base_cap: float = 1_000_000.0) -> pd.DataFrame:
    """Ensure clean normalized daily ledger meeting `verify_experiment` compounding and cash>=0 invariants."""
    g = df_sub.sort_values("date").copy()
    idx = pd.DatetimeIndex(pd.to_datetime(g["date"]).dt.normalize())
    r = g["returns"].to_numpy(dtype=float).copy()
    r[0] = 0.0
    eq = base_cap * np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(eq)
    dd = eq / pk - 1.0
    orig_eq = g["equity"].to_numpy(dtype=float)
    scale = np.where(orig_eq > 0, eq / orig_eq, 1.0)
    costs = np.maximum(0.0, g["costs"].to_numpy(dtype=float) * scale) if "costs" in g else np.zeros(len(g))
    cash = np.maximum(0.0, g["cash"].to_numpy(dtype=float) * scale) if "cash" in g else np.zeros(len(g))
    return pd.DataFrame(
        {"equity": eq, "returns": r, "drawdown": dd, "cash": cash, "costs": costs},
        index=idx,
    )


def run_drawdown_anatomy_study(
    equities_exp_dir: Path,
    *,
    intraday_exp_dir: Path | None = None,
    gate_exp_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> Path:
    """Execute sealed Cross-Track Top-5 Drawdown 4-Factor Anatomy & 4-Crisis Stress Matrix study."""
    store = CausalStore(paths)
    ds = store.load_ashare()

    r_300 = ds.indices["000300"]["close"].pct_change(fill_method=None).fillna(0.0)
    r_1000 = ds.indices["000852"]["close"].pct_change(fill_method=None).fillna(0.0)
    ashare_style = r_1000 - r_300

    eq_daily = pd.read_parquet(verify_experiment_file(equities_exp_dir, "daily.parquet"))
    ledgers_map: dict[str, pd.DataFrame] = {}
    bench_map: dict[str, tuple[pd.Series, pd.Series]] = {}

    for eq_strat in (
        "combo/all4_long",
        "overlay/all4_asym_downvol",
        "hedged/sm_im_b6_fracture_guard",
        "hedged/all4_dual_ic_im",
        "neutral/equal_rf_cash",
        "neutral/inv_resid_downvol_rf_cash",
    ):
        sub = eq_daily[eq_daily["strategy"] == eq_strat]
        if not sub.empty:
            ledgers_map[eq_strat] = _normalize_daily_ledger(sub)
            bench_map[eq_strat] = (r_300, ashare_style)

    if intraday_exp_dir is not None:
        in_daily = pd.read_parquet(verify_experiment_file(intraday_exp_dir, "daily.parquet"))
        in_daily["date"] = pd.to_datetime(in_daily["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()

        btc_1d = store.load_bars("BTCUSDT", "1d", months=None)
        eth_1d = store.load_bars("ETHUSDT", "1d", months=None)
        btc_idx = pd.to_datetime(btc_1d["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        eth_idx = pd.to_datetime(eth_1d["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        r_btc = pd.Series(btc_1d["close"].to_numpy(dtype=float), index=btc_idx).pct_change(fill_method=None).fillna(0.0)
        r_eth = pd.Series(eth_1d["close"].to_numpy(dtype=float), index=eth_idx).pct_change(fill_method=None).fillna(0.0)
        crypto_style = r_eth.reindex(r_btc.index).fillna(0.0) - r_btc

        for c_strat in (
            "MULTI/4h/vol_adaptive_core/cost_1x",
            "ETHUSDT/4h/trend_4h_micro/cost_1x",
            "BTCUSDT/4h/trend_4h_base/cost_1x",
            "ETHUSDT/4h/funding_carry_8h/cost_1x",
        ):
            sub_c = in_daily[in_daily["strategy"] == c_strat]
            if not sub_c.empty:
                agg = (
                    sub_c.groupby("date", as_index=False)
                    .agg(
                        returns=("returns", lambda s: float(np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0)),
                        costs=("costs", "sum"),
                        equity=("equity", "last"),
                        cash=("cash", "last"),
                    )
                    .sort_values("date")
                )
                key = f"crypto/{c_strat.replace('/cost_1x', '')}"
                ledgers_map[key] = _normalize_daily_ledger(agg)
                bench_map[key] = (r_btc, crypto_style)

    if gate_exp_dir is not None:
        gt_daily = pd.read_parquet(verify_experiment_file(gate_exp_dir, "daily.parquet"))
        for g_strat in ("gate/hrp", "gate/risk_parity", "gate/inverse_vol"):
            sub_g = gt_daily[gt_daily["strategy"] == g_strat]
            if not sub_g.empty:
                ledgers_map[g_strat] = _normalize_daily_ledger(sub_g)
                bench_map[g_strat] = (r_300, ashare_style)

    protocol = {
        "track": "cross_track_drawdown_4factor_anatomy_2_6",
        "parent_equities": equities_exp_dir.name,
        "parent_intraday": intraday_exp_dir.name if intraday_exp_dir else None,
        "parent_gate": gate_exp_dir.name if gate_exp_dir else None,
        "strategies_analyzed": list(ledgers_map.keys()),
        "crisis_windows": [w[0] for w in CRISIS_WINDOWS],
    }

    with ExperimentRun("ts2_drawdown_anatomy_v26", protocol, paths=store.paths) as run:
        ep_frames = []
        for s_name, led in ledgers_map.items():
            m_ser, st_ser = bench_map[s_name]
            ep_df = decompose_drawdown_episodes(led, m_ser, st_ser, top_k=5, min_depth=0.002)
            if not ep_df.empty:
                ep_frames.append(ep_df.assign(strategy=s_name))

        if ep_frames:
            all_ep = pd.concat(ep_frames, ignore_index=True)
            col_order = ["strategy", *[c for c in all_ep.columns if c != "strategy"]]
            all_ep[col_order].to_csv(run.dir / "drawdown_episodes.csv", index=False)
        else:
            pd.DataFrame(columns=["strategy", "episode_rank", "peak_to_trough_return"]).to_csv(
                run.dir / "drawdown_episodes.csv", index=False
            )

        crisis_df = evaluate_crisis_stress_windows(ledgers_map, CRISIS_WINDOWS)
        crisis_df.to_csv(run.dir / "crisis_stress_matrix.csv", index=False)

        daily_out = [
            led.assign(strategy=s_name).reset_index().rename(columns={"index": "date"})
            for s_name, led in ledgers_map.items()
        ]
        pd.concat(daily_out, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir
