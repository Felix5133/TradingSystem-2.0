"""A-share multi-scale capital capacity & 1% ADV liquidity queuing stress test (1M to 100M CNY)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

DEFAULT_SLEEVE_CAPITALS: tuple[float, ...] = (
    1_000_000.0,   # 100万 / 单档 (全四档合计 400万)
    5_000_000.0,   # 500万 / 单档 (全四档合计 2000万)
    10_000_000.0,  # 1000万 / 单档 (全四档合计 4000万)
    25_000_000.0,  # 2500万 / 单档 (全四档合计 1亿元)
)


def run_capacity_stress_study(
    paths: DataPaths | None = None,
    *,
    sleeve_capitals: tuple[float, ...] = DEFAULT_SLEEVE_CAPITALS,
    adv_cap_ratio: float = 0.01,
) -> Path:
    """Audit real board-lot & 1%-ADV partial-fill degradation across 100W..1Y CNY capital scales."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_capacity_stress_2_0",
        "bands": list(ALL_BANDS),
        "sleeve_capitals_cny": list(sleeve_capitals),
        "adv_cap_ratio": adv_cap_ratio,
    }

    with ExperimentRun("ts2_equities_capacity_v22", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)

        band_plans: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            band_plans[band] = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )

        daily_frames: list[pd.DataFrame] = []
        orders_frames: list[pd.DataFrame] = []
        summary_rows: list[dict[str, object]] = []
        band_ledgers: dict[tuple[str, float], pd.DataFrame] = {}
        base_sharpes: dict[str, float] = {}

        for cap in sleeve_capitals:
            cap_wan = int(round(cap / 10_000.0))
            for band in ALL_BANDS:
                strat_key = f"{band}/cap_{cap_wan}w"
                led, ords = replay(
                    ds.panel,
                    band_plans[band],
                    capital=cap,
                    cost_mult=1.0,
                    adv_cap_ratio=adv_cap_ratio,
                )
                audit_holdings(ds.panel, led, ords)
                band_ledgers[(band, cap)] = led
                daily_frames.append(
                    led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                    .assign(strategy=strat_key)
                    .reset_index()
                    .rename(columns={"index": "date"})
                )
                orders_frames.append(ords.assign(strategy=strat_key))

                hist_stat = summarize_daily_ledger(led.iloc[1:].loc["2020":"2025"], 72, annualize=True)
                new_stat = summarize_daily_ledger(led.iloc[1:].loc["2026":"2026"], 9, annualize=False)
                if cap == sleeve_capitals[0]:
                    base_sharpes[band] = float(hist_stat["sharpe"])
                ref_sr = base_sharpes.get(band, float("nan"))
                sr_ret = float(hist_stat["sharpe"]) / ref_sr if ref_sr and ref_sr > 0 else float("nan")

                n_ords = max(len(ords), 1)
                cap_delayed = int(ords["status"].isin(["partial", "capacity"]).sum())
                lot_skipped = int((ords["status"] == "lot").sum())

                summary_rows.append(
                    dict(
                        strategy=strat_key,
                        portfolio_group=band,
                        capital_wan=cap_wan,
                        annual_return=hist_stat["annual"],
                        sharpe=hist_stat["sharpe"],
                        sharpe_retention=sr_ret,
                        max_drawdown=hist_stat["drawdown"],
                        net_2026_ext=new_stat["net"],
                        total_orders=len(ords),
                        adv_queued_ratio=cap_delayed / n_ords,
                        lot_skipped_ratio=lot_skipped / n_ords,
                        turnover_year=hist_stat["turnover_year"],
                    )
                )

            # Multi-band composite capacity curves (`combo_sm` = 2x cap, `combo_all4` = 4x cap)
            for cname, b_list in [("combo_sm", ("20-50", "50-100")), ("combo_all4", ALL_BANDS)]:
                tot_wan = cap_wan * len(b_list)
                ckey = f"combo/{cname}_{tot_wan}w"
                sum_eq = sum(band_ledgers[(b, cap)]["equity"] for b in b_list)
                sum_cash = sum(band_ledgers[(b, cap)]["cash"] for b in b_list)
                sum_costs = sum(band_ledgers[(b, cap)]["costs"] for b in b_list)
                rets = sum_eq.pct_change().fillna(0.0)
                dd = sum_eq / sum_eq.cummax() - 1.0
                cled = pd.DataFrame(
                    {"equity": sum_eq, "returns": rets, "drawdown": dd, "cash": sum_cash, "turnover": 0.0, "costs": sum_costs},
                    index=sum_eq.index,
                )
                daily_frames.append(cled.assign(strategy=ckey).reset_index().rename(columns={"index": "date"}))
                hist_c = summarize_daily_ledger(cled.iloc[1:].loc["2020":"2025"], 72, annualize=True)
                new_c = summarize_daily_ledger(cled.iloc[1:].loc["2026":"2026"], 9, annualize=False)
                if cap == sleeve_capitals[0]:
                    base_sharpes[cname] = float(hist_c["sharpe"])
                ref_csr = base_sharpes.get(cname, float("nan"))
                summary_rows.append(
                    dict(
                        strategy=ckey,
                        portfolio_group=cname,
                        capital_wan=tot_wan,
                        annual_return=hist_c["annual"],
                        sharpe=hist_c["sharpe"],
                        sharpe_retention=float(hist_c["sharpe"]) / ref_csr if ref_csr and ref_csr > 0 else float("nan"),
                        max_drawdown=hist_c["drawdown"],
                        net_2026_ext=new_c["net"],
                        total_orders=0,
                        adv_queued_ratio=0.0,
                        lot_skipped_ratio=0.0,
                        turnover_year=0.0,
                    )
                )

        pd.DataFrame(summary_rows).to_csv(run.dir / "capacity_summary.csv", index=False)
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        pd.concat(orders_frames, ignore_index=True).to_parquet(run.dir / "orders.parquet", index=False)
        return run.dir
