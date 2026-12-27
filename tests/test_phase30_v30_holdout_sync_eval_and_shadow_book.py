"""Offline synthetic tests for TS 3.0 Stage 1 (v3.0-alpha): crypto holdout sync, one-shot eval gate & hash-chained shadow book."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.holdout_eval import run_crypto_holdout_evaluation
from ts2.audit.registry import ExperimentRun, save_json
from ts2.config import DataPaths
from ts2.data.binance_sync import sync_binance_holdout_archives
from ts2.desk.shadow_book import append_shadow_step, build_shadow_report, init_shadow_book, verify_shadow_chain


def _make_synth_binance_1h_zip(symbol: str, month: str, base_px: float = 50000.0, seed: int = 7) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin()
    open_s = np.arange(int(start.timestamp()), int(end.timestamp()), 3600, dtype=np.int64)
    n = len(open_s)
    rets = rng.normal(0.0002, 0.004, n)
    closes = base_px * np.cumprod(1.0 + rets)
    opens = np.concatenate([[base_px], closes[:-1]])
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0005, 0.003, n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0005, 0.003, n))
    vols = rng.uniform(100.0, 500.0, n)
    df = pd.DataFrame(
        {
            "open_time": open_s * 1000,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "close_time": (open_s + 3599) * 1000,
            "quote_volume": vols * closes,
            "count": rng.integers(500, 2000, n),
            "taker_buy_volume": vols * rng.uniform(0.4, 0.6, n),
            "taker_buy_quote_volume": vols * closes * 0.5,
            "ignore": 0,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf8")
    buf = BytesIO()
    fname = f"{symbol}-1h-{month}.csv"
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(fname, csv_bytes)
    zip_bytes = buf.getvalue()
    chk_bytes = f"{sha256(zip_bytes).hexdigest()}  {symbol}-1h-{month}.zip\n".encode("ascii")
    return zip_bytes, chk_bytes


def _make_synth_binance_funding_zip(symbol: str, month: str, rate: float = 0.0001) -> tuple[bytes, bytes]:
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin()
    calc_s = np.arange(int(start.timestamp()), int(end.timestamp()), 8 * 3600, dtype=np.int64)
    df = pd.DataFrame(
        {
            "calc_time": calc_s * 1000,
            "funding_interval_hours": 8,
            "last_funding_rate": np.full(len(calc_s), rate, dtype=float),
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf8")
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(f"{symbol}-fundingRate-{month}.csv", csv_bytes)
    zip_bytes = buf.getvalue()
    chk_bytes = f"{sha256(zip_bytes).hexdigest()}  {symbol}-fundingRate-{month}.zip\n".encode("ascii")
    return zip_bytes, chk_bytes


def _write_archive(root: Path, filename: str, zip_bytes: bytes, chk_bytes: bytes) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_bytes(zip_bytes)
    (root / f"{filename}.CHECKSUM").write_bytes(chk_bytes)


def _setup_holdout_workspace(tmp_path: Path) -> tuple[DataPaths, Path, Path]:
    raw_root = tmp_path / "upstream_raw"
    hold_dir = tmp_path / "staging_holdout"
    exp_root = tmp_path / "experiments"
    paper_root = tmp_path / "paper_desk"
    ops_dir = paper_root / "ops"
    ops_dir.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    # Warmup (2025-03, 2025-04) in read-only upstream
    for idx_s, (sym, px) in enumerate((("BTCUSDT", 80000.0), ("ETHUSDT", 2000.0))):
        for idx_m, m in enumerate(("2025-03", "2025-04")):
            zb, cb = _make_synth_binance_1h_zip(sym, m, base_px=px, seed=10 + idx_s * 10 + idx_m)
            _write_archive(raw_root, f"{sym}-1h-{m}.zip", zb, cb)
        for idx_m, m in enumerate(("2025-05", "2025-06")):
            zb, cb = _make_synth_binance_1h_zip(sym, m, base_px=px * 1.05, seed=50 + idx_s * 10 + idx_m)
            _write_archive(hold_dir, f"{sym}-1h-{m}.zip", zb, cb)

    snap = build_canonical_config_snapshot()
    lock_p = ops_dir / "config_lock_snapshot.json"
    lock_p.write_text(json.dumps(snap, indent=2), encoding="utf8")

    paths = DataPaths(
        crypto_raw_root=raw_root,
        experiments_root=exp_root,
        paper_root=paper_root,
    )
    return paths, hold_dir, lock_p


def test_sync_crypto_holdout_blocks_seen_months_and_upstream_dir(tmp_path: Path) -> None:
    paths = DataPaths(crypto_raw_root=tmp_path / "raw")
    paths.crypto_raw_root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="overlaps already-viewed"):
        sync_binance_holdout_archives(months=["2025-04"], target_dir=tmp_path / "staging", paths=paths, dry_run=True)

    with pytest.raises(ValueError, match="read-only upstream"):
        sync_binance_holdout_archives(months=["2025-05"], target_dir=paths.crypto_raw_root, paths=paths, dry_run=True)


def test_sync_crypto_holdout_dry_run_and_verified_mock_download(tmp_path: Path) -> None:
    paths = DataPaths(crypto_raw_root=tmp_path / "raw", paper_root=tmp_path / "paper")
    paths.crypto_raw_root.mkdir(parents=True, exist_ok=True)
    dest = tmp_path / "staging"

    # Dry-run writes nothing
    dr = sync_binance_holdout_archives(symbols=["BTCUSDT"], months=["2025-05"], include_funding=False, target_dir=dest, paths=paths, dry_run=True)
    assert dr["dry_run"] is True and dr["planned_count"] == 1
    assert not dest.exists()

    zb, cb = _make_synth_binance_1h_zip("BTCUSDT", "2025-05", base_px=90000.0)

    def good_fetcher(url: str, timeout: int) -> bytes:
        return cb if url.endswith(".CHECKSUM") else zb

    res1 = sync_binance_holdout_archives(
        symbols=["BTCUSDT"], months=["2025-05"], include_funding=False, target_dir=dest, paths=paths, fetcher=good_fetcher
    )
    assert res1["downloaded_verified"] == 1 and res1["skipped_verified"] == 0
    assert res1["ingest_readiness_verdict"] == "READY_FOR_SEALED_HOLDOUT"

    # Second run is idempotent
    res2 = sync_binance_holdout_archives(
        symbols=["BTCUSDT"], months=["2025-05"], include_funding=False, target_dir=dest, paths=paths, fetcher=good_fetcher
    )
    assert res2["downloaded_verified"] == 0 and res2["skipped_verified"] == 1

    # Corrupt payload fails loudly and leaves no .part file
    bad_dest = tmp_path / "staging_bad"

    def bad_fetcher(url: str, timeout: int) -> bytes:
        return cb if url.endswith(".CHECKSUM") else b"corrupted"

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        sync_binance_holdout_archives(
            symbols=["BTCUSDT"], months=["2025-05"], include_funding=False, target_dir=bad_dest, paths=paths, fetcher=bad_fetcher
        )
    assert not list(bad_dest.glob("*.part"))


def test_sync_and_ingest_readiness_with_funding_rate_archives(tmp_path: Path) -> None:
    paths = DataPaths(crypto_raw_root=tmp_path / "raw", paper_root=tmp_path / "paper")
    paths.crypto_raw_root.mkdir(parents=True, exist_ok=True)
    dest = tmp_path / "staging_funding"

    kz, kc = _make_synth_binance_1h_zip("BTCUSDT", "2025-05", base_px=90000.0)
    fz, fc = _make_synth_binance_funding_zip("BTCUSDT", "2025-05", rate=0.0001)

    def mixed_fetcher(url: str, timeout: int) -> bytes:
        if "fundingRate" in url:
            return fc if url.endswith(".CHECKSUM") else fz
        return kc if url.endswith(".CHECKSUM") else kz

    res = sync_binance_holdout_archives(
        symbols=["BTCUSDT"],
        months=["2025-05"],
        include_funding=True,
        target_dir=dest,
        paths=paths,
        fetcher=mixed_fetcher,
    )
    assert res["downloaded_verified"] == 2
    assert res["ingest_readiness_verdict"] == "READY_FOR_SEALED_HOLDOUT"

    # Inject overlapping 2025-04 fundingRate archive and ensure REJECTED_OVERLAP
    fz_old, fc_old = _make_synth_binance_funding_zip("BTCUSDT", "2025-04", rate=0.0001)
    _write_archive(dest, "BTCUSDT-fundingRate-2025-04.zip", fz_old, fc_old)
    from ts2.data.ingest_contract import validate_candidate_ingest

    rep = validate_candidate_ingest(dest, asset_class="crypto", interval="1h")
    assert rep["verdict"] == "REJECTED_OVERLAP"
    assert rep["overlap_detected"] is True


def test_holdout_eval_end_to_end_and_one_shot_consumption_guard(tmp_path: Path) -> None:
    paths, hold_dir, lock_p = _setup_holdout_workspace(tmp_path)
    out1 = run_crypto_holdout_evaluation(hold_dir, paths=paths, lock_baseline_path=lock_p)
    assert (out1 / "daily.parquet").exists()
    assert (out1 / "holdout_eval_summary.csv").exists()
    daily = pd.read_parquet(out1 / "daily.parquet")
    cutoff = int(pd.Timestamp("2025-05-01 00:00:00", tz="UTC").timestamp())
    assert int(daily["time"].min()) >= cutoff

    # Default re-run is strictly blocked
    with pytest.raises(RuntimeError, match="already consumed"):
        run_crypto_holdout_evaluation(hold_dir, paths=paths, lock_baseline_path=lock_p)

    # Explicit replay audit with identical config lock succeeds without double-consuming
    out2 = run_crypto_holdout_evaluation(
        hold_dir, paths=paths, lock_baseline_path=lock_p, allow_replay_audit=True, record_consumption=False
    )
    assert (out2 / "tests.json").exists()
    tj1 = json.loads((out1 / "tests.json").read_text(encoding="utf8"))
    tj2 = json.loads((out2 / "tests.json").read_text(encoding="utf8"))
    assert tj1 == tj2


def test_holdout_eval_blocks_on_config_lock_drift(tmp_path: Path) -> None:
    paths, hold_dir, lock_p = _setup_holdout_workspace(tmp_path)
    tampered = json.loads(lock_p.read_text(encoding="utf8"))
    tampered["payload"]["safety"]["deployable"] = True
    lock_p.write_text(json.dumps(tampered, indent=2), encoding="utf8")

    with pytest.raises(RuntimeError, match="config lock drift"):
        run_crypto_holdout_evaluation(hold_dir, paths=paths, lock_baseline_path=lock_p)


def test_shadow_book_append_only_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    bdir = tmp_path / "shadow_demo"
    init_shadow_book(bdir, strategy_name="MULTI/4h/vol_adaptive_core", initial_capital=1_000_000.0)
    rets = [0.005, -0.002, 0.008, 0.001, -0.003]
    for i, r in enumerate(rets, start=1):
        append_shadow_step(
            bdir,
            as_of_date=f"2026-10-0{i}",
            period_return=r,
            weights={"BTCUSDT": 0.5, "ETHUSDT": 0.5},
            data_sha256="a" * 64,
            turnover=0.1,
            costs_bps=2.0,
        )
    v_ok = verify_shadow_chain(bdir)
    assert v_ok["valid"] is True and v_ok["entries"] == 5

    jp, mp, hp, rep = build_shadow_report(bdir)
    assert jp.exists() and mp.exists() and hp.exists() and rep["chain_valid"] is True

    # Tamper line 2 return value
    chain_p = bdir / "shadow_chain.jsonl"
    lines = chain_p.read_text(encoding="utf8").splitlines()
    obj = json.loads(lines[1])
    obj["period_return"] = 0.05
    lines[1] = json.dumps(obj, sort_keys=True)
    chain_p.write_text("\n".join(lines) + "\n", encoding="utf8")

    v_bad = verify_shadow_chain(bdir)
    assert v_bad["valid"] is False
    assert any("tamper" in e or "identity" in e for e in v_bad["errors"])


def test_shadow_book_blocks_non_monotonic_backdating(tmp_path: Path) -> None:
    bdir = tmp_path / "shadow_mono"
    init_shadow_book(bdir, strategy_name="TEST")
    append_shadow_step(bdir, as_of_date="2026-10-05", period_return=0.001, weights={}, data_sha256="b" * 64)
    with pytest.raises(ValueError, match="strictly greater"):
        append_shadow_step(bdir, as_of_date="2026-10-04", period_return=0.002, weights={}, data_sha256="b" * 64)


def test_cli_v30_subcommands_help() -> None:
    for cmd in ("sync-crypto-holdout", "eval-crypto-holdout", "shadow-init", "shadow-step", "shadow-report"):
        proc = subprocess.run([sys.executable, "-m", "ts2.cli", cmd, "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"


def test_dossier_picks_up_sealed_holdout_eval(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True, exist_ok=True)
    paths.paper_root.mkdir(parents=True, exist_ok=True)
    with ExperimentRun("ts3_crypto_holdout_eval_v30", {"track": "crypto_sealed_holdout_eval_3_0"}, paths=paths) as r:
        save_json(
            r.dir / "tests.json",
            {
                "window_key": "crypto:2025-05..2025-06",
                "verdict": "HOLDOUT_PASSED",
                "multi_1x_sharpe": 1.42,
                "multi_2x_sharpe": 1.15,
                "multi_1x_max_dd": -0.04,
            },
        )
    dos = collect_executive_dossier(paths=paths)
    assert any("TS 3.0" in row["module"] for row in dos["track_b_audit"])
