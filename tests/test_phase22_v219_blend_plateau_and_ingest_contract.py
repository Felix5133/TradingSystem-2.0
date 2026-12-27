"""Phase 22 (v2.19) offline synthetic contract tests:
- `blend_cross_symbol_vol_adaptive` backward compatibility & parameter validation
- `blend_static_fixed_weights` periodic rebalance cost accounting & strict causality
- `validate_candidate_ingest` for A-share clean holdout / overlap / schema rejection
- `validate_candidate_ingest` for Crypto zip checksum / tamper / overlap rejection
- `validate_candidate_ingest` for MT5 parquet & `run_ingest_readiness_check` report output
- Dossier & portal rendering for `intraday_blend_sensitivity_2_19`
- CLI `--help` & non-zero exit code on rejected candidate directory
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.data.ingest_contract import run_ingest_readiness_check, validate_candidate_ingest
from ts2.desk.portal import build_experiment_dashboard
from ts2.intraday.blend_sensitivity import blend_static_fixed_weights
from ts2.intraday.robustness import blend_cross_symbol_vol_adaptive


def _synth_sleeves(n: int = 180) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261227)
    t_arr = np.array([1_704_067_200 + i * 14400 for i in range(n)], dtype=np.int64)

    def _make_led(mu: float, sigma: float) -> pd.DataFrame:
        r = rng.normal(mu, sigma, size=n)
        r[0] = 0.0
        eq = 10_000.0 * np.cumprod(1.0 + r)
        pk = np.maximum.accumulate(eq)
        return pd.DataFrame(
            {
                "time": t_arr,
                "equity": eq,
                "returns": r,
                "drawdown": eq / pk - 1.0,
                "cash": eq,
                "costs": np.full(n, 0.5),
            }
        )

    btc_tr = _make_led(0.0005, 0.010)
    eth_tr = _make_led(0.0004, 0.014)
    btc_cy = _make_led(0.0002, 0.001)
    eth_cy = _make_led(0.0002, 0.0012)
    f_vals = np.where(np.arange(n) % 2 == 0, 0.00012, np.nan)
    btc_bars = pd.DataFrame({"time": t_arr, "funding": f_vals})
    eth_bars = pd.DataFrame({"time": t_arr, "funding": f_vals * 0.9})
    return btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars


def _write_binance_zip(dest_dir: Path, name: str, df: pd.DataFrame, *, tamper_checksum: bool = False) -> Path:
    buf = BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr(name.replace(".zip", ".csv"), df.to_csv(index=False))
    raw = buf.getvalue()
    zp = dest_dir / name
    zp.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    if tamper_checksum:
        digest = "0" * len(digest)
    (dest_dir / f"{name}.CHECKSUM").write_text(f"{digest}  {name}\n", encoding="ascii")
    return zp


def test_blend_default_params_backward_compatible_and_validation() -> None:
    btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars = _synth_sleeves(160)
    a = blend_cross_symbol_vol_adaptive(btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars)
    b = blend_cross_symbol_vol_adaptive(
        btc_tr,
        eth_tr,
        btc_cy,
        eth_cy,
        btc_bars,
        eth_bars,
        vol_lookback_bars=90,
        rebalance_every_bars=6,
        carry_ann_threshold=0.10,
        high_carry_trend_budget=0.45,
        low_carry_trend_budget=0.65,
    )
    pd.testing.assert_frame_equal(a, b)

    with pytest.raises(ValueError):
        blend_cross_symbol_vol_adaptive(btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars, vol_lookback_bars=3)
    with pytest.raises(ValueError):
        blend_cross_symbol_vol_adaptive(btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars, rebalance_every_bars=0)
    with pytest.raises(ValueError):
        blend_cross_symbol_vol_adaptive(btc_tr, eth_tr, btc_cy, eth_cy, btc_bars, eth_bars, high_carry_trend_budget=1.2)


def test_blend_static_fixed_weights_and_causality() -> None:
    btc_tr, eth_tr, btc_cy, eth_cy, _, _ = _synth_sleeves(120)
    out1 = blend_static_fixed_weights(btc_tr, eth_tr, btc_cy, eth_cy, (0.25, 0.25, 0.25, 0.25), rebalance_every_bars=6)

    # Perturb future bar returns after index 60 and ensure rows [0..60] remain identical
    btc_tr_fut = btc_tr.copy()
    btc_tr_fut.loc[61:, "returns"] = 0.05
    out2 = blend_static_fixed_weights(btc_tr_fut, eth_tr, btc_cy, eth_cy, (0.25, 0.25, 0.25, 0.25), rebalance_every_bars=6)
    pd.testing.assert_frame_equal(out1.iloc[:61], out2.iloc[:61])

    with pytest.raises(ValueError):
        blend_static_fixed_weights(btc_tr, eth_tr, btc_cy, eth_cy, (0.5, 0.5, 0.2, 0.0))


def test_ingest_ashare_clean_holdout_passes_and_overlap_rejected(tmp_path: Path) -> None:
    clean_dir = tmp_path / "ashare_clean"
    clean_dir.mkdir()
    clean_df = pd.DataFrame(
        {
            "date": ["2026-10-08", "2026-10-09"],
            "code": ["000001", "000001"],
            "open": [10.0, 10.2],
            "high": [10.4, 10.5],
            "low": [9.9, 10.1],
            "close": [10.2, 10.3],
            "volume": [100_000.0, 120_000.0],
        }
    )
    clean_df.to_parquet(clean_dir / "2026_10.parquet", index=False)
    rep_ok = validate_candidate_ingest(clean_dir, asset_class="ashare")
    assert rep_ok["verdict"] == "READY_FOR_SEALED_HOLDOUT"
    assert rep_ok["overlap_detected"] is False
    assert "2026_10.parquet" in rep_ok["file_manifest"]

    ov_dir = tmp_path / "ashare_overlap"
    ov_dir.mkdir()
    ov_df = clean_df.copy()
    ov_df.loc[0, "date"] = "2026-09-30"
    ov_df.to_parquet(ov_dir / "overlap.parquet", index=False)
    rep_ov = validate_candidate_ingest(ov_dir, asset_class="ashare")
    assert rep_ov["verdict"] == "REJECTED_OVERLAP"
    assert rep_ov["overlap_detected"] is True

    bad_dir = tmp_path / "ashare_bad"
    bad_dir.mkdir()
    bad_df = clean_df.copy()
    bad_df.loc[0, "high"] = 9.0  # high < low
    bad_df.to_parquet(bad_dir / "bad.parquet", index=False)
    rep_bad = validate_candidate_ingest(bad_dir, asset_class="ashare")
    assert rep_bad["verdict"] == "REJECTED_SCHEMA"


def test_ingest_crypto_zip_checksum_overlap_and_tamper(tmp_path: Path) -> None:
    t_may = int(pd.Timestamp("2025-05-01 00:00:00", tz="UTC").timestamp() * 1000)
    kdf = pd.DataFrame(
        {
            "open_time": [t_may, t_may + 3_600_000],
            "open": [95000.0, 95100.0],
            "high": [95200.0, 95300.0],
            "low": [94900.0, 95000.0],
            "close": [95100.0, 95250.0],
            "volume": [100.0, 120.0],
        }
    )

    ok_dir = tmp_path / "crypto_ok"
    ok_dir.mkdir()
    _write_binance_zip(ok_dir, "BTCUSDT-1h-2025-05.zip", kdf)
    assert validate_candidate_ingest(ok_dir, asset_class="crypto")["verdict"] == "READY_FOR_SEALED_HOLDOUT"

    tamper_dir = tmp_path / "crypto_tamper"
    tamper_dir.mkdir()
    _write_binance_zip(tamper_dir, "BTCUSDT-1h-2025-05.zip", kdf, tamper_checksum=True)
    assert validate_candidate_ingest(tamper_dir, asset_class="crypto")["verdict"] == "REJECTED_CHECKSUM"

    ov_dir = tmp_path / "crypto_ov"
    ov_dir.mkdir()
    t_apr = int(pd.Timestamp("2025-04-30 22:00:00", tz="UTC").timestamp() * 1000)
    kdf_ov = kdf.copy()
    kdf_ov["open_time"] = [t_apr, t_apr + 3_600_000]
    _write_binance_zip(ov_dir, "BTCUSDT-1h-2025-04.zip", kdf_ov)
    assert validate_candidate_ingest(ov_dir, asset_class="crypto")["verdict"] == "REJECTED_OVERLAP"


def test_ingest_mt5_parquet_validation_and_baseline_report(tmp_path: Path) -> None:
    mt5_dir = tmp_path / "mt5_cand"
    mt5_dir.mkdir()
    t0 = 1_746_057_600
    df = pd.DataFrame(
        {
            "time": [t0 + i * 14400 for i in range(25)],
            "open": np.linspace(3000.0, 3020.0, 25),
            "high": np.linspace(3002.0, 3022.0, 25),
            "low": np.linspace(2998.0, 3018.0, 25),
            "close": np.linspace(3001.0, 3021.0, 25),
            "volume": np.full(25, 500.0),
        }
    )
    df.to_parquet(mt5_dir / "XAUUSD_H4.parquet", index=False)
    rep = validate_candidate_ingest(mt5_dir, asset_class="mt5", interval="4h")
    assert rep["verdict"] == "READY_FOR_SEALED_HOLDOUT"
    assert rep["total_rows"] == 25

    jp, mp, base_rep = run_ingest_readiness_check(output_dir=tmp_path / "ops", paths=DataPaths(experiments_root=tmp_path / "exps", paper_root=tmp_path / "paper"))
    assert jp.exists() and mp.exists()
    assert base_rep["overall_verdict"] == "BASELINE_ONLY"
    assert (tmp_path / "ops" / "latest_ingest_readiness.md").exists()


def test_dossier_and_portal_render_v219_blend_artifacts(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "blend_v219_unit"
    exp_dir.mkdir(parents=True)
    proto = {"version": "ts2_intraday_blend_sensitivity_v219", "track": "intraday_blend_sensitivity_2_19", "created_utc": "2026-12-27T05:00:00Z"}
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")

    env_df = pd.DataFrame(
        [
            {
                "cost_mult": 1.0,
                "n_grid": 48,
                "positive_count": 48,
                "positive_rate": 1.0,
                "beats_static_equal_rate": 0.9,
                "base_sharpe": 1.75,
                "min_sharpe": 1.50,
                "median_sharpe": 1.72,
                "max_sharpe": 1.90,
                "min_retention_vs_base": 0.86,
                "max_retention_vs_base": 1.09,
                "static_equal_sharpe": 1.55,
                "static_trend_sharpe": 1.40,
                "static_carry_sharpe": 1.20,
            }
        ]
    )
    env_df.to_csv(exp_dir / "blend_envelope_summary.csv", index=False)
    hashes = {"blend_envelope_summary.csv": sha256_file(exp_dir / "blend_envelope_summary.csv")}
    (exp_dir / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper"))
    tb_mods = [r["module"] for r in dos["track_b_audit"]]  # type: ignore[index]
    assert any("v2.19" in m for m in tb_mods)

    dash = build_experiment_dashboard(exp_dir)
    html = dash.read_text(encoding="utf8")
    assert "48 组参数高原包络汇总" in html


def test_cli_v219_subcommands_help_and_reject_exit_code(tmp_path: Path) -> None:
    for cmd in ("intraday-blend-sensitivity", "check-ingest-readiness"):
        with pytest.raises(SystemExit) as exc_info:
            cli_main([cmd, "--help"])
        assert exc_info.value.code == 0

    ov_dir = tmp_path / "ov_cli"
    ov_dir.mkdir()
    pd.DataFrame(
        {
            "date": ["2026-09-30"],
            "code": ["000001"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.8],
            "close": [10.2],
            "volume": [1000.0],
        }
    ).to_parquet(ov_dir / "bad_ov.parquet", index=False)
    rc = cli_main(["check-ingest-readiness", "--asset-class", "ashare", "--candidate-dir", str(ov_dir), "--output-dir", str(tmp_path / "ops")])
    assert rc == 1
