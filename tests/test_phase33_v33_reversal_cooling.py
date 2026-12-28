"""Offline synthetic unit tests for TS 3.0 v3.3: A-share residual reversal + money-flow cooling hypothesis."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun, save_json
from ts2.audit.stats import compute_vif_table
from ts2.config import ALL_BANDS, DataPaths
from ts2.equities.pillar2_alpha import (
    compute_moneyflow_high_proximity,
    compute_residual_momentum_60d,
)
from ts2.equities.reversal_cooling_audit import (
    REV_COOL_ATOMS,
    REV_COOL_RECIPES,
    attach_reversal_cooling_scores,
    audit_reversal_horizon_decay,
    audit_reversal_yearly_ic,
    evaluate_reversal_cooling_verdict,
)


def _make_synth_data(n_days: int = 260, n_stocks: int = 160, seed: int = 19) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.Series, dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"{i:06d}" for i in range(1, n_stocks + 1)]
    mkt_ret = rng.normal(0.0002, 0.01, n_days)
    mkt_close = pd.Series(3500.0 * np.cumprod(1.0 + mkt_ret), index=dates, name="close")

    rets = np.zeros((n_days, n_stocks), dtype=float)
    for j in range(n_stocks):
        beta = 0.8 + 0.4 * (j % 3) / 2.0
        rets[:, j] = beta * mkt_ret + rng.normal(0.0, 0.012, n_days)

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

    sig_dates = dates[[90, 112, 134, 156, 178]]
    inds = ["电子", "化工", "医药", "汽车机械"]
    rows = []
    for dt in sig_dates:
        for j, code in enumerate(codes):
            rows.append(
                dict(
                    date=dt,
                    code=code,
                    band=ALL_BANDS[j % len(ALL_BANDS)],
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
    return sig_dates, warmup_adj, mkt_close, ohlcv, sample


def test_reversal_cooling_zero_lookahead_and_exact_sign_duality() -> None:
    sig_dates, warmup_adj, mkt_close, ohlcv, sample = _make_synth_data()
    one_dt = sample[sample["date"] == sig_dates[0]].reset_index(drop=True)
    out = attach_reversal_cooling_scores(one_dt, warmup_adj, mkt_close, ohlcv)

    # Exact negative sign duality relative to pillar2_alpha raw signals
    rmom = compute_residual_momentum_60d(warmup_adj, mkt_close, one_dt)
    mf = compute_moneyflow_high_proximity(ohlcv, warmup_adj, one_dt)
    np.testing.assert_allclose(out["raw_resid_rev"].to_numpy(), -rmom["raw_resid_mom"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(out["raw_cmf_cool"].to_numpy(), -mf["raw_cmf_20"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(out["raw_high_pullback"].to_numpy(), -mf["raw_high_prox_60"].to_numpy(), equal_nan=True)

    # Zero lookahead: mutate prices strictly after sig_dates[0]
    cut_pos = warmup_adj.index.get_loc(sig_dates[0]) + 1
    t_adj = warmup_adj.copy()
    t_adj.iloc[cut_pos:] *= 5.0
    t_ohlcv = {k: v.copy() for k, v in ohlcv.items()}
    for v in t_ohlcv.values():
        v.iloc[cut_pos:] *= 5.0
    after = attach_reversal_cooling_scores(one_dt, t_adj, mkt_close, t_ohlcv)
    pd.testing.assert_series_equal(out["ts3_rev_cool_core"], after["ts3_rev_cool_core"])


def test_attach_reversal_cooling_scores_vif_under_1_5() -> None:
    sig_dates, warmup_adj, mkt_close, ohlcv, sample = _make_synth_data()
    one_dt = sample[sample["date"] == sig_dates[0]].reset_index(drop=True)
    out = attach_reversal_cooling_scores(one_dt, warmup_adj, mkt_close, ohlcv)
    vif_df = compute_vif_table(out, REV_COOL_RECIPES)
    assert not vif_df.empty
    assert float(vif_df["vif"].max()) < 1.5, f"High VIF detected:\n{vif_df}"
    corr = float(out["ts3_rev_cool_core"].corr(out["f_lowvol_blend"], method="spearman"))
    assert abs(corr) < 0.25


def test_horizon_decay_and_yearly_ic_outputs() -> None:
    sig_dates, warmup_adj, mkt_close, ohlcv, sample = _make_synth_data()
    out = attach_reversal_cooling_scores(sample, warmup_adj, mkt_close, ohlcv)
    decay_df = audit_reversal_horizon_decay(
        out, warmup_adj, sig_dates, [*REV_COOL_ATOMS, "ts3_rev_cool_core"], horizons=(1, 2)
    )
    assert not decay_df.empty
    assert {"factor", "horizon_months", "window", "mean_ic", "hac_t", "ls_spread_mean"}.issubset(decay_df.columns)
    assert (decay_df["mean_ic"].abs() <= 1.0 + 1e-12).all()

    yr_df = audit_reversal_yearly_ic(out, warmup_adj, sig_dates, ["ts3_rev_cool_core"])
    assert not yr_df.empty
    assert {"factor", "year", "months", "mean_ic", "ic_pos_ratio", "ls_spread_mean"}.issubset(yr_df.columns)


def test_mf_cool_only_excludes_resid_rev() -> None:
    sig_dates, warmup_adj, mkt_close, ohlcv, sample = _make_synth_data()
    one_dt = sample[sample["date"] == sig_dates[0]].reset_index(drop=True)
    out = attach_reversal_cooling_scores(one_dt, warmup_adj, mkt_close, ohlcv)
    expected = 0.5 * out["f_cmf_cool_ortho"].fillna(0.5) + 0.5 * out["f_high_pullback_ortho"].fillna(0.5)
    pd.testing.assert_series_equal(out["ts3_mf_cool_only"], expected, check_names=False)


def test_protocol_blocks_direct_promotion() -> None:
    v_good = evaluate_reversal_cooling_verdict(
        p1_1x_sharpe_hist=0.89,
        pure_2x_sharpe_hist=0.95,
        dual_80_20_1x_sharpe_hist=1.25,
        dual_80_20_1x_dd_hist=-0.06,
        p1_1x_dd_hist=-0.095,
        dual_80_20_2x_sharpe_hist=1.10,
        p1_2x_sharpe_hist=0.70,
    )
    assert v_good == "CANDIDATE_PENDING_FUTURE_SEALED_HOLDOUT"
    assert "PROMOTE" not in v_good

    v_bad = evaluate_reversal_cooling_verdict(
        p1_1x_sharpe_hist=0.89,
        pure_2x_sharpe_hist=-0.10,
        dual_80_20_1x_sharpe_hist=1.05,
        dual_80_20_1x_dd_hist=-0.08,
        p1_1x_dd_hist=-0.095,
        dual_80_20_2x_sharpe_hist=0.80,
        p1_2x_sharpe_hist=0.70,
    )
    assert v_bad == "REJECTED_FRICTION_OR_NO_INCREMENT"


def test_cli_v33_reversal_cooling_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ts2.cli", "reversal-cooling-audit", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--replica" in proc.stdout


def test_dossier_picks_up_reversal_cooling_study(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True, exist_ok=True)
    paths.paper_root.mkdir(parents=True, exist_ok=True)
    with ExperimentRun("ts3_reversal_cooling_v33", {"track": "equities_reversal_cooling_3_3"}, paths=paths) as r:
        save_json(
            r.dir / "tests.json",
            {
                "verdict": "CANDIDATE_PENDING_FUTURE_SEALED_HOLDOUT",
                "p1_1x_sharpe_history": 0.89,
                "dual_80_20_1x_sharpe_history": 1.04,
                "pure_2x_sharpe_history": 0.45,
            },
        )
        pd.DataFrame(
            [
                dict(
                    metric_type="daily_return_pearson",
                    window="2020_2025",
                    pair="neutral_20m:rev_cool_pure_1x_vs_pillar1_1x",
                    n_obs=100,
                    mean_corr=0.18,
                    max_abs_corr=0.18,
                )
            ]
        ).to_csv(r.dir / "rev_cool_orthogonality.csv", index=False)
    dos = collect_executive_dossier(paths=paths)
    assert any("残差反转+资金流降温" in row["module"] for row in dos["track_a_audit"])


def test_config_lock_unchanged_after_v33_import() -> None:
    snap = build_canonical_config_snapshot()
    assert snap["snapshot_sha256"] == "bec86fb14b9987623e4aa6633f4d08ce7482fd8bae0260612cec6bdd4d1e0352"
