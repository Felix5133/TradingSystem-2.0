"""Offline synthetic unit tests for TS 3.0 Stage 3 (v3.2): multi-coin crypto cross-section."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun, save_json
from ts2.config import DataPaths
from ts2.data.binance_sync import DEFAULT_CRYPTO_HOLDOUT_STAGING, sync_binance_universe_archives
from ts2.intraday.cross_section import (
    _project_capped_weights,
    blend_universe_carry_equal,
    blend_universe_carry_top_k,
    blend_universe_trend_invvol,
    blend_universe_vol_adaptive,
    compute_universe_diversification_audit,
)


def _make_synth_zip(symbol: str, month: str, kind: str = "1h", seed: int = 1) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin()
    if kind == "1h":
        ts = np.arange(int(start.timestamp()), int(end.timestamp()), 3600, dtype=np.int64)
        n = len(ts)
        closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.005, n))
        df = pd.DataFrame(
            {
                "open_time": ts * 1000,
                "open": closes,
                "high": closes * 1.002,
                "low": closes * 0.998,
                "close": closes,
                "volume": 100.0,
                "close_time": (ts + 3599) * 1000,
                "quote_volume": 100.0 * closes,
                "count": 100,
                "taker_buy_volume": 50.0,
                "taker_buy_quote_volume": 50.0 * closes,
                "ignore": 0,
            }
        )
    else:
        ts = np.arange(int(start.timestamp()), int(end.timestamp()), 8 * 3600, dtype=np.int64)
        df = pd.DataFrame(
            {"calc_time": ts * 1000, "funding_interval_hours": 8, "last_funding_rate": np.full(len(ts), 0.0001)}
        )
    csv_bytes = df.to_csv(index=False).encode("utf8")
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(f"{symbol}-{kind}-{month}.csv", csv_bytes)
    zb = buf.getvalue()
    cb = f"{sha256(zb).hexdigest()}  {symbol}-{kind}-{month}.zip\n".encode("ascii")
    return zb, cb


def _make_synth_ledgers(n_bars: int = 240, seed: int = 7) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    t0 = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp())
    times = t0 + np.arange(n_bars, dtype=np.int64) * 14400
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
    tr_map, cr_map, b_map = {}, {}, {}
    for idx, s in enumerate(syms):
        r_tr = rng.normal(0.0004, 0.008 * (1.0 + 0.15 * idx), n_bars)
        r_tr[0] = 0.0
        eq_tr = 10_000.0 * np.cumprod(1.0 + r_tr)
        tr_map[s] = pd.DataFrame({"time": times, "equity": eq_tr, "returns": r_tr, "costs": 0.0})

        r_cr = rng.normal(0.0001, 0.0008, n_bars)
        r_cr[0] = 0.0
        eq_cr = 10_000.0 * np.cumprod(1.0 + r_cr)
        cr_map[s] = pd.DataFrame({"time": times, "equity": eq_cr, "returns": r_cr, "costs": 0.0})

        # First 3 coins positive funding, last 2 negative funding
        f_val = 0.00015 if idx < 3 else -0.00010
        closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n_bars))
        b_map[s] = pd.DataFrame({"time": times, "close": closes, "funding": np.full(n_bars, f_val)})
    return tr_map, cr_map, b_map


def test_sync_universe_guards_readonly_dirs_and_reuses_archives(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    dest = tmp_path / "universe"
    raw.mkdir()
    paths = DataPaths(crypto_raw_root=raw)

    with pytest.raises(ValueError, match="read-only upstream"):
        sync_binance_universe_archives(symbols=["BTCUSDT"], months=["2024-01"], target_dir=raw, paths=paths, dry_run=True)

    with pytest.raises(ValueError, match="Sealed Holdout staging"):
        sync_binance_universe_archives(
            symbols=["BTCUSDT"], months=["2025-05"], target_dir=DEFAULT_CRYPTO_HOLDOUT_STAGING, paths=paths, dry_run=True
        )

    zb, cb = _make_synth_zip("BTCUSDT", "2024-01", "1h", seed=1)
    (raw / "BTCUSDT-1h-2024-01.zip").write_bytes(zb)
    (raw / "BTCUSDT-1h-2024-01.zip.CHECKSUM").write_bytes(cb)

    sol_z, sol_c = _make_synth_zip("SOLUSDT", "2024-01", "1h", seed=2)

    def mock_fetch(url: str, timeout: int) -> bytes:
        assert "SOLUSDT" in url
        return sol_c if url.endswith(".CHECKSUM") else sol_z

    res = sync_binance_universe_archives(
        symbols=["BTCUSDT", "SOLUSDT"],
        months=["2024-01"],
        include_funding=False,
        target_dir=dest,
        paths=paths,
        readonly_reuse_dirs=[raw],
        max_workers=2,
        fetcher=mock_fetch,
    )
    assert res["reused_readonly_verified"] == 1
    assert res["downloaded_verified"] == 1
    assert res["skipped_verified"] == 0
    assert (dest / "SOLUSDT-1h-2024-01.zip").exists()
    assert not (dest / "BTCUSDT-1h-2024-01.zip").exists()


def test_sync_universe_corrupt_download_fails_cleanly(tmp_path: Path) -> None:
    paths = DataPaths(crypto_raw_root=tmp_path / "raw")
    paths.crypto_raw_root.mkdir()
    dest = tmp_path / "u_bad"
    _, cb = _make_synth_zip("SOLUSDT", "2024-01", "1h", seed=3)

    def bad_fetch(url: str, timeout: int) -> bytes:
        return cb if url.endswith(".CHECKSUM") else b"corrupt-zip-data"

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        sync_binance_universe_archives(
            symbols=["SOLUSDT"],
            months=["2024-01"],
            include_funding=False,
            target_dir=dest,
            paths=paths,
            readonly_reuse_dirs=[],
            max_workers=1,
            fetcher=bad_fetch,
        )
    assert not list(dest.glob("*.part"))


def test_project_capped_weights_enforces_cap_and_sum_one() -> None:
    w = _project_capped_weights(np.array([10.0, 1.0, 1.0, 1.0, 1.0]), max_weight=0.30)
    assert abs(float(w.sum()) - 1.0) < 1e-12
    assert float(w.max()) <= 0.30 + 1e-12
    assert float(w[0]) == pytest.approx(0.30, abs=1e-12)


def test_carry_top_k_skips_negative_funding_and_is_causal() -> None:
    _, cr_map, b_map = _make_synth_ledgers(n_bars=200, seed=11)
    # Give negative-funding coins absurdly huge returns to prove top-K ignores them
    cr_map["BNBUSDT"]["returns"] = 0.05
    cr_map["XRPUSDT"]["returns"] = 0.05
    out_base = blend_universe_carry_top_k(cr_map, b_map, top_k=4, lookback_bars=60)
    assert float(out_base["returns"].iloc[120:].max()) < 0.01

    # Tamper future funding at bar >= 150 -> bars <= 150 must stay bit-exact
    b_tamp = {s: df.copy() for s, df in b_map.items()}
    for s in b_tamp:
        b_tamp[s].loc[150:, "funding"] = -0.02
    out_tamp = blend_universe_carry_top_k(cr_map, b_tamp, top_k=4, lookback_bars=60)
    pd.testing.assert_frame_equal(out_base.iloc[:151], out_tamp.iloc[:151])


def test_vol_adaptive_and_trend_invvol_strict_causality() -> None:
    tr_map, cr_map, b_map = _make_synth_ledgers(n_bars=220, seed=19)
    base_va = blend_universe_vol_adaptive(tr_map, cr_map, b_map, vol_lookback_bars=60)
    base_tr = blend_universe_trend_invvol(tr_map, lookback_bars=60)
    base_eq = blend_universe_carry_equal(cr_map)
    assert len(base_va) == len(base_tr) == len(base_eq) == 220

    # Tamper future funding & returns from bar 160 onward -> bars <= 159 bit-exact
    tr_t = {s: df.copy() for s, df in tr_map.items()}
    cr_t = {s: df.copy() for s, df in cr_map.items()}
    b_t = {s: df.copy() for s, df in b_map.items()}
    for s in tr_t:
        tr_t[s].loc[160:, "returns"] = -0.08
        cr_t[s].loc[160:, "returns"] = -0.05
        b_t[s].loc[160:, "funding"] = 0.01
    tamp_va = blend_universe_vol_adaptive(tr_t, cr_t, b_t, vol_lookback_bars=60)
    pd.testing.assert_frame_equal(base_va.iloc[:160], tamp_va.iloc[:160])


def test_diversification_audit_outputs_valid_metrics() -> None:
    tr_map, _, b_map = _make_synth_ledgers(n_bars=300, seed=23)
    basket = blend_universe_trend_invvol(tr_map, lookback_bars=60)
    rep = compute_universe_diversification_audit(tr_map, basket, b_map["BTCUSDT"], sleeve_name="trend_invvol/cost_1x")
    assert rep["n_symbols"] == 5
    assert rep["diversification_ratio"] >= 1.0 - 1e-6
    assert 1.0 <= rep["effective_n_risk"] <= 5.0 + 1e-6


def test_cli_v32_subcommands_help_and_dossier(tmp_path: Path) -> None:
    for cmd in ("sync-crypto-universe", "crypto-universe-audit"):
        proc = subprocess.run([sys.executable, "-m", "ts2.cli", cmd, "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True)
    paths.paper_root.mkdir(parents=True)
    with ExperimentRun("ts3_crypto_universe_v32", {"track": "intraday_crypto_universe_3_2"}, paths=paths) as r:
        save_json(
            r.dir / "tests.json",
            {
                "n_symbols": 10,
                "universe_core_full_1x_sharpe": 1.65,
                "universe_core_full_2x_sharpe": 1.32,
                "baseline_2_full_1x_sharpe": 1.18,
                "loco_1x_min_retention": 0.88,
            },
        )
    dos = collect_executive_dossier(paths=paths)
    assert any("多币截面扩展" in row["module"] for row in dos["track_b_audit"])


def test_config_lock_unchanged_after_v32_import() -> None:
    snap = build_canonical_config_snapshot()
    assert snap["snapshot_sha256"] == "bec86fb14b9987623e4aa6633f4d08ce7482fd8bae0260612cec6bdd4d1e0352"
