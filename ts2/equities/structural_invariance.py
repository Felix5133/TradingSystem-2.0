"""A-share institutional structural invariance audit across independent filing sources and sector taxonomies.

Tests whether TS2 Track A orthogonal multi-factor & discrete IC/IM hedged portfolios remain invariant
under a strict 2x2 replacement of two foundational data assumptions over the common PIT coverage window
(`2021-11-30`..`2026-08-31` signals -> `2021-12`..`2026-09` execution months):
1. Filing cash-flow/equity source: derived `quarter.parquet` (`ocfps * report_shares` / `bps * report_shares`)
   vs direct statement `r3_filings/filings.parquet` (`cash` / `book`, falling back only when missing).
2. Sector taxonomy: Shenwan 20 industry groups vs official CSRC (`r3_sector`) 18 balanced industry groups
   (with `J**` mapped to `"金融"` so `FINANCIAL_INDUSTRIES` accrual exemption triggers identically).
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import compute_vif_table, evaluate_matrix
from ..config import ALL_BANDS, MIN_ADV_CNY, DataPaths
from ..data.ashare import asof_attach, bucket_market_cap, sha256_file
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import (
    TS2_RECIPES,
    attach_orthogonal_scores,
    compute_ivol_vectorized,
    compute_micro_ohlcv_features,
    compute_price_and_gap_features,
    compute_roe_stability,
)
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE

_CSRC_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.csv$")
_CODE6_RE = re.compile(r"(\d{6})$")

_CSRC_PREFIX3_MAP: dict[str, str] = {
    "C39": "CSRC_电子通信",
    "C38": "CSRC_电气器材",
    "C34": "CSRC_通用专用设备",
    "C35": "CSRC_通用专用设备",
    "C36": "CSRC_汽车交运设备",
    "C37": "CSRC_汽车交运设备",
    "C26": "CSRC_化工橡塑",
    "C28": "CSRC_化工橡塑",
    "C29": "CSRC_化工橡塑",
    "C27": "CSRC_医药制造",
    "C30": "CSRC_金属非金属",
    "C31": "CSRC_金属非金属",
    "C32": "CSRC_金属非金属",
    "C33": "CSRC_金属非金属",
    "C13": "CSRC_食品酒饮农副",
    "C14": "CSRC_食品酒饮农副",
    "C15": "CSRC_食品酒饮农副",
    "C16": "CSRC_食品酒饮农副",
}

_CSRC_LETTER_MAP: dict[str, str] = {
    "J": "金融",
    "I": "CSRC_信息技术软件",
    "F": "CSRC_商贸住宿餐饮",
    "H": "CSRC_商贸住宿餐饮",
    "D": "CSRC_公用电力环保",
    "N": "CSRC_公用电力环保",
    "G": "CSRC_交通运输仓储",
    "K": "CSRC_房地产",
    "E": "CSRC_建筑工程",
    "L": "CSRC_科研商务服务",
    "M": "CSRC_科研商务服务",
    "A": "CSRC_农林采矿能源",
    "B": "CSRC_农林采矿能源",
}

INVARIANCE_WINDOWS: dict[str, tuple[str, str]] = {
    "common_2021_12_2025_12": ("2021-12-01", "2025-12-31"),
    "ext_2026": ("2026-01-01", "2026-09-30"),
    "full_2021_12_2026_09": ("2021-12-01", "2026-09-30"),
}


def map_csrc_code_to_group(raw_industry: object) -> str | None:
    """Map a raw CSRC industry label (e.g. `'J66货币金融服务'`) to one of 18 balanced groups."""
    if raw_industry is None or (isinstance(raw_industry, float) and not np.isfinite(raw_industry)):
        return None
    txt = str(raw_industry).strip().upper()
    if not txt or txt in ("NAN", "NONE", "NULL"):
        return None
    prefix3 = txt[:3]
    if prefix3 in _CSRC_PREFIX3_MAP:
        return _CSRC_PREFIX3_MAP[prefix3]
    letter = txt[0]
    if letter == "C":
        return "CSRC_轻工其他制造"
    if letter in _CSRC_LETTER_MAP:
        return _CSRC_LETTER_MAP[letter]
    if letter.isalpha():
        return "CSRC_综合社会服务"
    return None


def build_r3_direct_filings_ttm(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert cumulative `r3_filings` rows into strictly causal TTM flows preferring direct `cash` and `book`.

    Matches `ts2.data.ashare.build_trailing_quarterly` statutory disclosure floors and YTD->TTM
    formulas exactly, while preferring direct statement `cash` and `book` over per-share derivations.
    """
    table = raw.copy()
    table["report_date"] = pd.to_datetime(table["report_date"]).dt.normalize()
    table["available_date"] = pd.to_datetime(table["available_date"]).dt.normalize()

    if (
        table.duplicated(["code", "report_date"]).any()
        or not table["report_date"].dt.is_quarter_end.all()
        or table["available_date"].isna().any()
        or (table["available_date"] <= table["report_date"]).any()
    ):
        raise ValueError("invalid r3_filings release timestamps or duplicate (code, report_date)")

    q = table["report_date"].dt.quarter
    year = table["report_date"].dt.year
    floor = pd.to_datetime(
        dict(
            year=year + 1 + q.eq(4).astype(int),
            month=q.map({1: 4, 2: 8, 3: 10, 4: 5}),
            day=q.map({1: 30, 2: 31, 3: 31, 4: 1}),
        )
    )
    table["known"] = table["available_date"].where(table["available_date"] >= floor, floor)
    table["p"] = year * 4 + q

    shares = pd.to_numeric(table["report_shares"], errors="coerce")
    shares_pos = shares.where(shares > 0.0)
    fallback_cash = pd.to_numeric(table["ocfps"], errors="coerce") * shares_pos
    fallback_book = pd.to_numeric(table["bps"], errors="coerce") * shares_pos

    if "cash" in table.columns:
        direct_cash = pd.to_numeric(table["cash"], errors="coerce")
        table["cash"] = direct_cash.where(np.isfinite(direct_cash), fallback_cash)
    else:
        table["cash"] = fallback_cash

    if "book" in table.columns:
        direct_book = pd.to_numeric(table["book"], errors="coerce")
        table["q_book"] = direct_book.where(np.isfinite(direct_book) & (direct_book > 0.0), fallback_book)
    else:
        table["q_book"] = fallback_book

    table["profit"] = pd.to_numeric(table["profit"], errors="coerce")

    series = table.set_index(["code", "p"])[["profit", "cash", "known"]]
    annual_rows = table[q == 4].copy()
    interim = table[q != 4].copy()
    interim["fy"] = interim["report_date"].dt.year * 4
    interim["prev"] = interim["p"] - 4
    for tag in ("fy", "prev"):
        interim = interim.join(series.add_suffix(f"_{tag}"), on=["code", tag], how="inner")
    for col in ("profit", "cash"):
        interim[col] = interim[col] + interim[f"{col}_fy"] - interim[f"{col}_prev"]
    interim["known"] = interim[["known", "known_fy", "known_prev"]].max(axis=1)

    full = pd.concat([annual_rows, interim], ignore_index=True)
    full = full[["code", "report_date", "p", "known", "profit", "cash", "q_book"]].rename(
        columns={
            "report_date": "period_end",
            "known": "available_date",
            "profit": "q_profit",
            "cash": "q_cash",
        }
    )
    full["q_roe"] = full["q_profit"] / full["q_book"].where(full["q_book"] > 0.0)
    return (
        full[["code", "period_end", "available_date", "q_profit", "q_cash", "q_book", "q_roe"]]
        .drop_duplicates(["code", "period_end"], keep="last")
        .sort_values(["available_date", "code", "period_end"])
        .reset_index(drop=True)
    )


def load_r3_direct_filings_ttm(paths: DataPaths) -> pd.DataFrame:
    """Load and SHA256-verify `r3_filings/filings.parquet`, returning causal direct-statement TTM flows."""
    fil_dir = paths.ashare_root / "r3_filings"
    manifest_path = fil_dir / "manifest.json"
    pq_path = fil_dir / "filings.parquet"
    if not manifest_path.exists() or not pq_path.exists():
        raise FileNotFoundError(f"missing r3_filings archive under {fil_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    expected_sha = str(manifest["sha256"])
    if sha256_file(pq_path) != expected_sha:
        raise ValueError(f"r3_filings/filings.parquet SHA256 mismatch: expected {expected_sha}")
    raw = pd.read_parquet(pq_path)
    return build_r3_direct_filings_ttm(raw)


def load_csrc_pit_sector(paths: DataPaths) -> pd.DataFrame:
    """Load and SHA256-verify all archived CSRC (`r3_sector`) point-in-time snapshots."""
    sec_dir = paths.ashare_root / "r3_sector"
    manifest_path = sec_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing r3_sector manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    dates_meta: dict[str, dict[str, object]] = manifest["dates"]

    parts: list[pd.DataFrame] = []
    for csv_path in sorted(sec_dir.glob("*.csv"), key=lambda p: p.name):
        m = _CSRC_DATE_RE.match(csv_path.name)
        if m is None:
            continue
        stem = m.group(1)
        if stem not in dates_meta:
            raise ValueError(f"unregistered CSRC snapshot {csv_path.name} not in manifest")
        expected_sha = str(dates_meta[stem]["sha256"])
        if sha256_file(csv_path) != expected_sha:
            raise ValueError(f"CSRC sector snapshot SHA256 mismatch: {csv_path}")

        df = pd.read_csv(csv_path, usecols=["code", "industry"])
        codes_6 = df["code"].astype(str).str.extract(_CODE6_RE)[0]
        mapped_ind = df["industry"].map(map_csrc_code_to_group)
        valid_mask = codes_6.notna() & mapped_ind.notna()
        avail_ts = pd.Timestamp(stem).as_unit("ns")
        snap_df = pd.DataFrame(
            {
                "code": codes_6.loc[valid_mask].astype(str),
                "industry": mapped_ind.loc[valid_mask].astype(str),
                "available_date": avail_ts,
                "snapshot_date": (avail_ts - pd.Timedelta(days=1)).as_unit("ns"),
            }
        )
        parts.append(snap_df.drop_duplicates(["code"], keep="last"))

    if not parts:
        raise FileNotFoundError(f"no YYYY-MM-DD.csv CSRC snapshots found in {sec_dir}")
    out = (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(["available_date", "code"], keep="last")
        .sort_values(["available_date", "code"])
        .reset_index(drop=True)
    )
    return out


def build_custom_pit_equity_panel(
    store: CausalStore,
    signal_dates: pd.DatetimeIndex,
    *,
    bands: tuple[str, ...] = ALL_BANDS,
    trailing_quarterly_override: pd.DataFrame | None = None,
    industries_override: pd.DataFrame | None = None,
    max_industry_age_days: int = 365,
    precomputed_feats: pd.DataFrame | None = None,
    precomputed_ohlcv: dict[str, pd.DataFrame] | None = None,
    precomputed_ivol_by_tax: dict[str, pd.DataFrame] | None = None,
    taxonomy_key: str = "default",
) -> pd.DataFrame:
    """Build strictly causal orthogonalized A-share panel with pluggable filing source and sector taxonomy."""
    ds = store.load_ashare()
    ohlca = ds.ohlca_matrices
    trailing_q = ds.trailing_quarterly if trailing_quarterly_override is None else trailing_quarterly_override
    industries_tbl = ds.industries if industries_override is None else industries_override

    feats = (
        compute_price_and_gap_features(
            ohlca["adj_close"], ohlca["amount"], ohlca["open"], ohlca["pre_close"], signal_dates
        )
        if precomputed_feats is None
        else precomputed_feats
    )
    raw_sig = ds.panel.loc[(signal_dates, slice(None)), ["close", "tradable", "st"]]
    frame = raw_sig.join(feats).reset_index()

    frame = asof_attach(frame, ds.share_history, "end_date", ["shares"])
    frame["mv"] = frame["shares"] * frame["close"]
    frame["band"] = bucket_market_cap(frame["mv"])
    frame = asof_attach(
        frame, ds.annual_financials, "report_date", ["roe", "ocfps", "eps", "bps", "profit"]
    )
    age = (frame["date"] - frame["report_date"]).dt.days
    frame["liquid"] = (
        frame["tradable"]
        & ~frame["st"]
        & frame["band"].notna()
        & frame["vol"].notna()
        & frame["impact"].notna()
        & frame["adv"].ge(MIN_ADV_CNY)
    )
    fin_cols = ["roe", "ocfps", "eps", "bps", "profit"]
    frame["eligible"] = (
        frame["liquid"]
        & age.between(1, 1095)
        & frame["bps"].gt(0)
        & np.isfinite(frame[fin_cols]).all(axis=1)
    )
    scoped = frame.loc[frame["eligible"] & frame["band"].isin(bands)].copy()
    scoped["control"] = scoped["code"].map(
        {c: sha256(("ts2/" + c).encode()).hexdigest() for c in sorted(scoped["code"].unique())}
    )

    ind_right = industries_tbl[["code", "available_date", "industry"]].rename(
        columns={"available_date": "classified"}
    )
    vintages = ind_right[["classified"]].drop_duplicates().sort_values("classified")
    attached = asof_attach(scoped, trailing_q, "period_end", ["q_profit", "q_cash", "q_book", "q_roe"])
    table = pd.merge_asof(
        attached.sort_values("date"),
        vintages,
        left_on="date",
        right_on="classified",
        allow_exact_matches=False,
    ).merge(ind_right, on=["classified", "code"], how="left", validate="m:1")

    table["q_age"] = (table["date"] - table["period_end"]).dt.days
    table["industry_age"] = (table["date"] - table["classified"]).dt.days
    table["has_quarter"] = (
        table["q_age"].between(1, 730)
        & table["q_book"].gt(0)
        & np.isfinite(table[["q_profit", "q_cash", "q_book"]]).all(axis=1)
    )
    table["has_sector"] = table["industry"].notna() & table["industry_age"].between(1, int(max_industry_age_days))
    table["matched"] = table["has_sector"] & table["has_quarter"]

    sample = table.loc[table["matched"]].sort_values(["date", "code"]).reset_index(drop=True)
    if (sample["classified"] >= sample["date"]).any() or (sample["period_end_known"] >= sample["date"]).any():
        raise ValueError("point-in-time causality violation in custom structural invariance panel")

    # Cache leave-one-out industry ivol by sector taxonomy (invariant to filing cash/book source)
    if precomputed_ivol_by_tax is not None and taxonomy_key in precomputed_ivol_by_tax:
        ivol_df = precomputed_ivol_by_tax[taxonomy_key]
    else:
        ivol_df = compute_ivol_vectorized(ds.warmup_adj, ds.indices["000300"]["close"], sample)
        if precomputed_ivol_by_tax is not None:
            precomputed_ivol_by_tax[taxonomy_key] = ivol_df

    sample = sample.merge(ivol_df, on=["date", "code"], how="left", validate="1:1")
    sample["ivol_clean"] = sample["ivol"].combine_first(sample["vol"])

    sample["raw_roe_stability"] = compute_roe_stability(sample[["date", "code"]], trailing_q)
    ohlcv_complete = (
        store.load_ashare_complete_ohlcv(sorted(sample["code"].unique().tolist()))
        if precomputed_ohlcv is None
        else precomputed_ohlcv
    )
    micro_df = compute_micro_ohlcv_features(ohlcv_complete, ohlca, sample)
    sample = sample.merge(micro_df, on=["date", "code"], how="left", validate="1:1")

    scored = attach_orthogonal_scores(sample)
    return scored


def _summarize_window(ledger: pd.DataFrame, start_s: str, end_s: str) -> dict[str, float]:
    blk = ledger.iloc[1:].loc[start_s:end_s]
    if blk.empty:
        return dict(
            net_return=float("nan"),
            annual_return=float("nan"),
            annual_vol=float("nan"),
            sharpe=float("nan"),
            sortino=float("nan"),
            max_drawdown=float("nan"),
            calmar=float("nan"),
        )
    r = blk["returns"].astype(float)
    wealth = (1.0 + r).cumprod()
    n_months = len(blk.index.to_period("M").unique())
    net_ret = float(wealth.iloc[-1] - 1.0)
    if n_months >= 12:
        ann_ret = float(wealth.iloc[-1] ** (12.0 / n_months) - 1.0)
    else:
        ann_ret = float("nan")
    sd = float(r.std(ddof=1))
    ann_vol = sd * sqrt(242.0) if np.isfinite(sd) else float("nan")
    sr = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    down = r[r < 0.0]
    down_sd = float(np.sqrt(np.mean(np.square(down.to_numpy(dtype=float))))) if len(down) > 0 else 0.0
    sortino = float(r.mean() / down_sd * sqrt(242.0)) if down_sd > 1e-12 else 0.0
    max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    calmar = float(ann_ret / abs(max_dd)) if np.isfinite(ann_ret) and abs(max_dd) > 1e-9 else float("nan")
    return dict(
        net_return=net_ret,
        annual_return=ann_ret,
        annual_vol=ann_vol,
        sharpe=sr,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
    )


def run_structural_invariance_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Run sealed 2x2 A-share structural invariance audit (filing source x sector taxonomy, after-tax)."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()
    r3_ttm = load_r3_direct_filings_ttm(store.paths)
    csrc_sector = load_csrc_pit_sector(store.paths)

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    signal_dates = ends[(ends >= pd.Timestamp("2021-11-30")) & (ends <= pd.Timestamp("2026-08-31"))]
    if len(signal_dates) < 24:
        raise ValueError(f"insufficient common-window signal dates: {len(signal_dates)}")

    sleeve_capital = float(capital) / float(len(ALL_BANDS))
    panel_slice = ds.panel.loc[signal_dates[0] :]
    im_close = ds.indices["000852"]["close"].reindex(panel_slice.index.unique("date")).ffill()
    ic_close = ds.indices["000905"]["close"].reindex(panel_slice.index.unique("date")).ffill()

    variant_specs = (
        ("sw_std", "sw", ds.trailing_quarterly, ds.industries, 365),
        ("sw_r3filings", "sw", r3_ttm, ds.industries, 365),
        ("csrc_std", "csrc", ds.trailing_quarterly, csrc_sector, 600),
        ("csrc_r3filings", "csrc", r3_ttm, csrc_sector, 600),
    )

    protocol = {
        "track": "equities_structural_invariance_2_8",
        "capital_cny": float(capital),
        "sleeve_capital_cny": sleeve_capital,
        "bands": list(ALL_BANDS),
        "signal_start": str(signal_dates[0].date()),
        "signal_end": str(signal_dates[-1].date()),
        "signal_months": len(signal_dates),
        "variants": [v[0] for v in variant_specs],
        "includes_fifo_dividend_tax": True,
        "includes_discrete_ic_im_and_rf_cash": True,
        "csrc_max_industry_age_days": 600,
    }

    with ExperimentRun("ts2_structural_invariance_v28", protocol, paths=store.paths) as run:
        # Shared caches across all 4 variants for fast deterministic execution
        ohlca = ds.ohlca_matrices
        shared_feats = compute_price_and_gap_features(
            ohlca["adj_close"], ohlca["amount"], ohlca["open"], ohlca["pre_close"], signal_dates
        )
        all_codes_sorted = sorted(panel_slice.index.unique("code").tolist())
        shared_ohlcv = store.load_ashare_complete_ohlcv(all_codes_sorted)
        ivol_cache: dict[str, pd.DataFrame] = {}

        ledgers: dict[str, pd.DataFrame] = {}
        selections_by_variant: dict[str, dict[pd.Timestamp, set[str]]] = {}
        vif_frames: list[pd.DataFrame] = []
        sample_counts: dict[str, int] = {}

        for tag, tax_key, q_df, ind_df, max_ind_age in variant_specs:
            scored = build_custom_pit_equity_panel(
                store,
                signal_dates,
                bands=ALL_BANDS,
                trailing_quarterly_override=q_df,
                industries_override=ind_df,
                max_industry_age_days=max_ind_age,
                precomputed_feats=shared_feats,
                precomputed_ohlcv=shared_ohlcv,
                precomputed_ivol_by_tax=ivol_cache,
                taxonomy_key=tax_key,
            )
            sample_counts[tag] = int(len(scored))

            v_vif = compute_vif_table(
                scored,
                {
                    "ts2_small_def3": TS2_RECIPES["ts2_small_def3"],
                    "ts2_ortho_mid": TS2_RECIPES["ts2_ortho_mid"],
                    "ts2_ortho_large": TS2_RECIPES["ts2_ortho_large"],
                },
            ).assign(variant=tag)
            vif_frames.append(v_vif)

            band_ledgers_post: dict[str, pd.DataFrame] = {}
            sel_map: dict[pd.Timestamp, set[str]] = {}
            for band in ALL_BANDS:
                sub = scored[scored["band"] == band]
                is_small = band == "20-50"
                plan = build_targets(
                    sub,
                    BAND_FLAGSHIP_SCORE[band],
                    signal_dates,
                    industry_neutral=True,
                    buffer_mult=2 if is_small else 3,
                    holding_bonus=0.0 if is_small else 0.06,
                    entry_gap_exclude_fraction=0.20,
                    weighting="equal" if is_small else "score_invvol",
                )
                for sig_dt, w_map in sorted(plan.items()):
                    items = w_map.items() if isinstance(w_map, dict) else w_map.items()
                    sel_map.setdefault(pd.Timestamp(sig_dt), set()).update(
                        str(c) for c, wv in items if float(wv) > 0.0
                    )

                led_pre, ords = replay(panel_slice, plan, capital=sleeve_capital, cost_mult=1.0)
                audit_holdings(panel_slice, led_pre, ords)
                led_post, _ = audit_fifo_dividend_withholding_tax(panel_slice, led_pre, ords, dividends)
                band_ledgers_post[band] = led_post

            selections_by_variant[tag] = sel_map

            # 1) Equal-weighted all-4-band after-tax long composite
            long_ret = pd.concat([band_ledgers_post[b]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
            long_ret.iloc[0] = 0.0
            long_eq = float(capital) * (1.0 + long_ret).cumprod()
            long_dd = long_eq / long_eq.cummax() - 1.0
            long_cash = sum(band_ledgers_post[b]["cash"] for b in ALL_BANDS).clip(lower=0.0)
            long_cost = sum(band_ledgers_post[b]["costs"] for b in ALL_BANDS)
            long_to = pd.concat([band_ledgers_post[b]["turnover"] for b in ALL_BANDS], axis=1).mean(axis=1)
            ledgers[f"long_all4_post_tax/{tag}"] = pd.DataFrame(
                {
                    "equity": long_eq,
                    "returns": long_ret,
                    "drawdown": long_dd,
                    "cash": long_cash,
                    "turnover": long_to,
                    "costs": long_cost,
                },
                index=long_ret.index,
            )

            # 2) 20M CNY post-tax discrete IC/IM integer-lot market-neutral + lagged CH-3 free cash yield
            sm_ret = 0.5 * (band_ledgers_post["20-50"]["returns"] + band_ledgers_post["50-100"]["returns"])
            ml_ret = 0.5 * (band_ledgers_post["100-200"]["returns"] + band_ledgers_post["200-500"]["returns"])
            neu_led, _ = replay_dual_discrete_futures_hedged(
                sm_ret,
                ml_ret,
                im_close.reindex(sm_ret.index).ffill(),
                ic_close.reindex(ml_ret.index).ffill(),
                capital=float(capital),
                small_mid_weight=0.50,
                equity_alloc=0.80,
                fracture_guard=True,
            )
            neu_rf_led, _ = apply_free_margin_cash_yield(neu_led, ds.ch3)
            neu_rf_led = neu_rf_led.copy()
            neu_rf_led.iloc[0, neu_rf_led.columns.get_loc("returns")] = 0.0
            neu_rf_led["equity"] = float(capital) * (1.0 + neu_rf_led["returns"]).cumprod()
            neu_rf_led["drawdown"] = neu_rf_led["equity"] / neu_rf_led["equity"].cummax() - 1.0
            neu_rf_led["cash"] = neu_rf_led["cash"].clip(lower=0.0)
            ledgers[f"neutral_dual_post_tax/{tag}"] = neu_rf_led

        vif_df = pd.concat(vif_frames, ignore_index=True)
        vif_df.to_csv(run.dir / "vif_audit.csv", index=False)

        # Monthly returns matrix
        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in ledgers.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()

        # Windowed performance summary
        summary_rows: list[dict[str, object]] = []
        for win_name, (ws, we) in INVARIANCE_WINDOWS.items():
            for strat_key, led in ledgers.items():
                row = _summarize_window(led, ws, we)
                row.update(window=win_name, strategy=strat_key)
                summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(run.dir / "structural_invariance_summary.csv", index=False)

        # Cross-source congruence vs `sw_std` baseline
        base_sel = selections_by_variant["sw_std"]
        congruence_rows: list[dict[str, object]] = []
        for line in ("long_all4_post_tax", "neutral_dual_post_tax"):
            b_key = f"{line}/sw_std"
            b_led = ledgers[b_key]
            b_m = monthly_df[b_key].loc["2021-12":"2025-12"]
            b_stats = _summarize_window(b_led, "2021-12-01", "2025-12-31")
            b_d = b_led["returns"].iloc[1:].loc["2021-12-01":"2025-12-31"]
            for tag in ("sw_r3filings", "csrc_std", "csrc_r3filings"):
                v_key = f"{line}/{tag}"
                v_led = ledgers[v_key]
                v_m = monthly_df[v_key].loc["2021-12":"2025-12"]
                v_stats = _summarize_window(v_led, "2021-12-01", "2025-12-31")
                v_d = v_led["returns"].iloc[1:].loc["2021-12-01":"2025-12-31"]

                jaccards: list[float] = []
                for sig_dt in sorted(base_sel.keys()):
                    s_a = base_sel.get(sig_dt, set())
                    s_b = selections_by_variant[tag].get(sig_dt, set())
                    union_n = len(s_a | s_b)
                    if union_n > 0:
                        jaccards.append(len(s_a & s_b) / float(union_n))

                sr_ret = (
                    float(v_stats["sharpe"] / b_stats["sharpe"])
                    if abs(b_stats["sharpe"]) > 1e-9
                    else float("nan")
                )
                congruence_rows.append(
                    dict(
                        portfolio_line=line,
                        variant=tag,
                        baseline_sample_rows=sample_counts["sw_std"],
                        variant_sample_rows=sample_counts[tag],
                        sample_coverage_ratio=sample_counts[tag] / float(max(sample_counts["sw_std"], 1)),
                        daily_return_corr=float(b_d.corr(v_d)),
                        monthly_return_corr=float(b_m.corr(v_m)),
                        annual_return_diff_bps=(v_stats["annual_return"] - b_stats["annual_return"]) * 10_000.0,
                        sharpe_retention_ratio=sr_ret,
                        max_dd_diff_bps=(v_stats["max_drawdown"] - b_stats["max_drawdown"]) * 10_000.0,
                        mean_jaccard_holdings_overlap=float(np.mean(jaccards)) if jaccards else 0.0,
                    )
                )
        pd.DataFrame(congruence_rows).to_csv(run.dir / "cross_source_congruence.csv", index=False)

        # Multiple-testing audit on common history (2021-12..2025-12)
        hist_m = monthly_df.loc["2021-12":"2025-12"]
        cols = list(hist_m.columns)
        inf = evaluate_matrix(hist_m[cols].to_numpy(dtype=float))
        inf["names"] = cols
        save_json(run.dir / "tests.json", inf)
        mt_rows = [
            dict(
                strategy=nm,
                mean_month_return=doc["mean"],
                sharpe_month=doc["sharpe_per_period"],
                psr=doc["psr"],
                dsr=doc["dsr"],
                hac_p=doc["hac_p"],
                fdr_by=doc["fdr_by"],
                family_pbo=inf["pbo"],
            )
            for nm, doc in zip(cols, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        daily_frames = [
            v[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
            .assign(strategy=k)
            .reset_index()
            .rename(columns={"index": "date"})
            for k, v in ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "INVARIANCE_WINDOWS",
    "build_custom_pit_equity_panel",
    "build_r3_direct_filings_ttm",
    "load_csrc_pit_sector",
    "load_r3_direct_filings_ttm",
    "map_csrc_code_to_group",
    "run_structural_invariance_study",
]
