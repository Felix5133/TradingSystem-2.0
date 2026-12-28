"""Offline synthetic unit tests for TS 3.0 Stage 2 (v3.1): Track A Pillar 2 orthogonal Alpha."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun
from ts2.audit.stats import compute_vif_table
from ts2.config import ALL_BANDS, DataPaths
from ts2.equities.pillar2_alpha import (
    PILLAR1_CONTROL_FACTORS,
    PILLAR2_RECIPES,
    attach_pillar2_scores,
    compute_moneyflow_high_proximity,
    compute_pillar_orthogonality_audit,
    compute_pit_roe_cfo_acceleration,
    compute_residual_momentum_60d,
)


def _make_synth_market(n_days: int = 120, n_stocks: int = 80, seed: int = 42) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.Series, dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"{i:06d}" for i in range(1, n_stocks + 1)]
    mkt_ret = rng.normal(0.0003, 0.01, n_days)
    mkt_close = pd.Series(3500.0 * np.cumprod(1.0 + mkt_ret), index=dates, name="close")

    rets = np.zeros((n_days, n_stocks), dtype=float)
    for j in range(n_stocks):
        drift = 0.002 if j == 0 else (-0.002 if j == 1 else rng.normal(0.0, 0.0006))
        beta = 0.8 + 0.4 * (j % 3) / 2.0
        rets[:, j] = beta * mkt_ret + drift + rng.normal(0.0, 0.012, n_days)

    closes = 20.0 * np.cumprod(1.0 + rets, axis=0)
    opens = closes * (1.0 + rng.normal(0.0, 0.003, (n_days, n_stocks)))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.015, (n_days, n_stocks)))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.015, (n_days, n_stocks)))
    amounts = rng.uniform(2e7, 2e8, (n_days, n_stocks))

    warmup_adj = pd.DataFrame(closes, index=dates, columns=codes)
    ohlcv = {
        "open": pd.DataFrame(opens, index=dates, columns=codes),
        "high": pd.DataFrame(highs, index=dates, columns=codes),
        "low": pd.DataFrame(lows, index=dates, columns=codes),
        "close": pd.DataFrame(closes, index=dates, columns=codes),
        "amount": pd.DataFrame(amounts, index=dates, columns=codes),
    }

    sig_date = dates[85]
    inds = ["电子", "化工", "医药", "汽车机械"]
    rows = []
    for j, code in enumerate(codes):
        band = ALL_BANDS[j % len(ALL_BANDS)]
        rows.append(
            dict(
                date=sig_date,
                code=code,
                band=band,
                industry=inds[j % len(inds)],
                f_lowvol_blend=float(rng.uniform(0.05, 0.95)),
                f_quality_clean=float(rng.uniform(0.05, 0.95)),
                f_value_ep=float(rng.uniform(0.05, 0.95)),
                f_value_bp=float(rng.uniform(0.05, 0.95)),
                f_value_blend=float(rng.uniform(0.05, 0.95)),
                f_roe_stability=float(rng.uniform(0.05, 0.95)),
                f_ivol=float(rng.uniform(0.05, 0.95)),
                f_upper_shadow_ortho=float(rng.uniform(0.05, 0.95)),
            )
        )
    sample = pd.DataFrame(rows)
    sample["band"] = pd.Categorical(sample["band"], categories=list(ALL_BANDS))

    q_rows = []
    for j, code in enumerate(codes):
        roe_base = 0.08 + 0.02 * (j % 4)
        roe_jump = 0.06 if j % 5 == 0 else -0.02
        q_rows.append(
            dict(
                code=code,
                period_end=pd.Timestamp("2023-03-31"),
                available_date=pd.Timestamp("2023-04-28"),
                q_roe=roe_base,
                q_cash=1e8 * (1.0 + 0.1 * (j % 3)),
                q_book=1e9,
            )
        )
        q_rows.append(
            dict(
                code=code,
                period_end=pd.Timestamp("2024-03-31"),
                available_date=pd.Timestamp("2024-04-25"),
                q_roe=roe_base + roe_jump,
                q_cash=1e8 * (1.2 + 0.1 * (j % 3)),
                q_book=1e9,
            )
        )
    trailing_q = pd.DataFrame(q_rows)
    return dates, warmup_adj, mkt_close, ohlcv, sample.assign(_dummy=0).drop(columns="_dummy"), trailing_q


def test_residual_momentum_zero_lookahead_and_skip5() -> None:
    dates, warmup_adj, mkt_close, _, sample, _ = _make_synth_market()
    sig_date = dates[85]
    base_df = compute_residual_momentum_60d(warmup_adj, mkt_close, sample)
    bmap = base_df.set_index("code")["raw_resid_mom"]
    assert bmap["000001"] > bmap["000002"]

    # Mutate future prices (> sig_date) AND most recent 5 trading days (skipped window)
    tampered = warmup_adj.copy()
    tampered.iloc[81:] = tampered.iloc[81:] * 5.0
    after_df = compute_residual_momentum_60d(tampered, mkt_close, sample)
    pd.testing.assert_frame_equal(base_df, after_df)


def test_pit_roe_cfo_acceleration_strict_causality() -> None:
    dates, _, _, _, sample, trailing_q = _make_synth_market()
    sig_date = dates[85]
    base = compute_pit_roe_cfo_acceleration(sample[["date", "code"]], trailing_q)

    # Inject future filing on/after sig_date -> must have zero effect
    future_row = pd.DataFrame(
        [
            dict(
                code="000001",
                period_end=pd.Timestamp("2024-06-30"),
                available_date=sig_date,
                q_roe=0.99,
                q_cash=9e9,
                q_book=1e9,
            )
        ]
    )
    after = compute_pit_roe_cfo_acceleration(sample[["date", "code"]], pd.concat([trailing_q, future_row], ignore_index=True))
    pd.testing.assert_frame_equal(base, after)

    # Verify exact YoY ROE jump on code 000001 (j=0 -> +0.06) and CFO/Book jump (+0.02)
    idx0 = sample.index[sample["code"] == "000001"][0]
    assert abs(float(base.at[idx0, "raw_roe_accel"]) - 0.06) < 1e-12
    assert abs(float(base.at[idx0, "raw_cfo_accel"]) - 0.02) < 1e-12


def test_moneyflow_high_proximity_bounds_and_causality() -> None:
    dates, warmup_adj, _, ohlcv, sample, _ = _make_synth_market()
    base = compute_moneyflow_high_proximity(ohlcv, warmup_adj, sample)
    cmf = base["raw_cmf_20"].dropna()
    hp = base["raw_high_prox_60"].dropna()
    assert len(cmf) > 0 and ((cmf >= -1.0) & (cmf <= 1.0)).all()
    assert len(hp) > 0 and ((hp > 0.0) & (hp <= 1.0)).all()

    # Mutate > sig_date -> strictly identical
    t_adj = warmup_adj.copy()
    t_adj.iloc[86:] *= 10.0
    t_ohlcv = {k: v.copy() for k, v in ohlcv.items()}
    for v in t_ohlcv.values():
        v.iloc[86:] *= 10.0
    after = compute_moneyflow_high_proximity(t_ohlcv, t_adj, sample)
    pd.testing.assert_frame_equal(base, after)


def test_attach_pillar2_scores_enforces_vif_under_1_5_and_low_corr() -> None:
    _, warmup_adj, mkt_close, ohlcv, sample, trailing_q = _make_synth_market(n_stocks=160, seed=7)
    out = attach_pillar2_scores(sample, warmup_adj, mkt_close, trailing_q, ohlcv)
    assert "ts3_pillar2_core" in out.columns
    assert "p1_band_score" in out.columns

    vif_df = compute_vif_table(out, PILLAR2_RECIPES)
    assert not vif_df.empty
    assert float(vif_df["vif"].max()) < 1.5, f"Unexpected high VIF:\n{vif_df}"

    for ccol in PILLAR1_CONTROL_FACTORS:
        corr = float(out["ts3_pillar2_core"].corr(out[ccol], method="spearman"))
        assert abs(corr) < 0.25, f"Pillar 2 too correlated with {ccol}: {corr}"


def test_pillar_orthogonality_audit_structure() -> None:
    _, warmup_adj, mkt_close, ohlcv, sample, trailing_q = _make_synth_market(n_stocks=120, seed=11)
    out = attach_pillar2_scores(sample, warmup_adj, mkt_close, trailing_q, ohlcv)
    # Give sample dates inside 2020-2025 window for coverage
    idx = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(1)
    r1 = pd.DataFrame({"returns": rng.normal(0.0005, 0.01, len(idx))}, index=idx)
    r2 = pd.DataFrame({"returns": rng.normal(0.0004, 0.01, len(idx))}, index=idx)
    oa = compute_pillar_orthogonality_audit(
        out,
        {"combo/pillar1_long": r1, "combo/pillar2_long": r2},
        {"neutral/pillar1_base": r1, "neutral/pillar2_pure": r2},
    )
    assert not oa.empty
    assert {"metric_type", "window", "pair", "n_obs", "mean_corr", "max_abs_corr"}.issubset(oa.columns)
    assert (oa["mean_corr"].abs() <= 1.0 + 1e-12).all()


def test_cli_v31_pillar2_subcommand_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ts2.cli", "pillar2-alpha-audit", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--replica" in proc.stdout


def test_dossier_picks_up_pillar2_alpha_study(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True, exist_ok=True)
    paths.paper_root.mkdir(parents=True, exist_ok=True)
    with ExperimentRun("ts3_pillar2_alpha_v31", {"track": "equities_pillar2_alpha_3_1"}, paths=paths) as r:
        pd.DataFrame(
            [
                dict(strategy="neutral/pillar1_base", sharpe_history=1.02, net_return_new=-0.05),
                dict(strategy="neutral/dual_70_30", sharpe_history=1.18, net_return_new=-0.01),
            ]
        ).to_csv(r.dir / "pillar2_neutral_summary.csv", index=False)
        pd.DataFrame(
            [
                dict(
                    metric_type="daily_return_pearson",
                    window="2020_2025",
                    pair="neutral_20m:p2_vs_p1",
                    n_obs=100,
                    mean_corr=0.22,
                    max_abs_corr=0.22,
                )
            ]
        ).to_csv(r.dir / "pillar_orthogonality_audit.csv", index=False)
    dos = collect_executive_dossier(paths=paths)
    assert any("第二正交 Alpha 支柱" in row["module"] for row in dos["track_a_audit"])


def test_config_lock_unchanged_after_pillar2_import() -> None:
    snap = build_canonical_config_snapshot()
    assert snap["snapshot_sha256"] == "bec86fb14b9987623e4aa6633f4d08ce7482fd8bae0260612cec6bdd4d1e0352"
