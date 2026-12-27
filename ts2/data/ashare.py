"""Read-only, strictly point-in-time A-share market, filing, industry, index, and CH-3 loaders."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from xml.etree import ElementTree
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd

from ..config import ALL_BANDS, ASHARE_STUDY_END, ASHARE_STUDY_START, BAND_EDGES, DataPaths

INDUSTRY_GROUPS: dict[str, tuple[str, ...]] = {
    "农业": ("农林牧渔",),
    "能源": ("煤炭", "石油石化"),
    "化工": ("基础化工",),
    "金属": ("有色金属", "钢铁"),
    "电子": ("电子",),
    "家电": ("家用电器",),
    "食品饮料": ("食品饮料",),
    "消费制造": ("纺织服饰", "轻工制造", "美容护理"),
    "医药": ("医药生物",),
    "公用环保": ("公用事业", "环保"),
    "交通": ("交通运输",),
    "地产": ("房地产",),
    "商贸服务": ("商贸零售", "社会服务"),
    "综合": ("综合",),
    "建筑建材": ("建筑材料", "建筑装饰"),
    "电力设备": ("电力设备",),
    "军工": ("国防军工",),
    "信息传媒": ("计算机", "传媒", "通信"),
    "金融": ("银行", "非银金融"),
    "汽车机械": ("汽车", "机械设备"),
}

_FINANCIAL_FIELDS = {
    "f10": {
        "NOTICE_DATE": "notice_date",
        "REPORT_DATE": "report_date",
        "UPDATE_DATE": "update_date",
        "EPSJB": "eps",
        "EPSKCJB": "deduct_eps",
        "BPS": "bps",
        "ROEJQ": "roe",
        "MGJYXJJE": "ocfps",
        "PARENTNETPROFIT": "profit",
        "TOTAL_SHARE": "report_shares",
        "NETCASH_OPERATE_PK": "ocf",
        "TOTAL_ASSETS_PK": "assets",
    },
    "annual": {
        "NOTICE_DATE": "notice_date",
        "REPORTDATE": "report_date",
        "UPDATE_DATE": "update_date",
        "EITIME": "entry_date",
        "BASIC_EPS": "eps",
        "DEDUCT_BASIC_EPS": "deduct_eps",
        "BPS": "bps",
        "WEIGHTAVG_ROE": "roe",
        "MGJYXJJE": "ocfps",
        "PARENT_NETPROFIT": "profit",
        "PUBLISHNAME": "industry",
    },
    "shares": {
        "NOTICE_DATE": "notice_date",
        "END_DATE": "end_date",
        "TOTAL_SHARES": "shares",
        "TOTAL_A_SHARES": "a_shares",
        "IS_USE": "is_use",
    },
}

CH3_FILENAME = "CH3_factors_monthly_202610.xlsx"
CH3_EXPECTED_SHA256 = "57291f3702dae934c2564ced2da5837f4d4b64ac24a087a37a789eb4f21615c3"
QLIB_ST_RANGE_EXPECTED_SHA256 = "00311e2dc7a49690da1aebe19bd0400df6b86575a088872de33bb3e66ff53dda"


def sha256_file(path: Path) -> str:
    """Compute SHA256 digest of a file without loading it all at once."""
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_experiment_file(directory: Path, filename: str) -> Path:
    """Verify an artifact inside an audited experiment directory against complete.json."""
    complete_path = directory / "complete.json"
    hashes = json.loads(complete_path.read_bytes())
    target = directory / filename
    if filename not in hashes or sha256_file(target) != hashes[filename]:
        raise ValueError(f"integrity check failed for {target}")
    return target


def bucket_market_cap(mv: pd.Series) -> pd.Series:
    """Bucket total market cap (CNY) into fixed 100M CNY intervals."""
    return pd.cut(mv / 1e8, BAND_EDGES, labels=list(ALL_BANDS), right=False)


def asof_attach(
    left: pd.DataFrame,
    records: pd.DataFrame,
    period_col: str,
    value_cols: list[str],
) -> pd.DataFrame:
    """Strictly causal point-in-time backward join (`available_date < signal date`).

    Guarantees a late revision to an older fiscal period never overwrites a newer known period.
    """
    right = (
        records[["code", "available_date", period_col, *value_cols]]
        .dropna(subset=["available_date", period_col])
        .sort_values(["available_date", "code", period_col])
    )
    if right.duplicated(["code", "available_date", period_col]).any():
        raise ValueError(f"ambiguous dated records on {period_col}")
    right = right[right[period_col].eq(right.groupby("code")[period_col].cummax())]
    if (right[period_col] > right["available_date"]).any():
        raise ValueError(f"record effective after available_date on {period_col}")
    left_norm = left.astype({"date": "datetime64[ns]"})
    right_norm = right.astype({"available_date": "datetime64[ns]"})
    merged = pd.merge_asof(
        left_norm.sort_values("date"),
        right_norm,
        by="code",
        left_on="date",
        right_on="available_date",
        allow_exact_matches=False,
    )
    return merged.rename(columns={"available_date": f"{period_col}_known"})


def load_indices(paths: DataPaths) -> dict[str, pd.DataFrame]:
    """Load SHA256/manifest-verified CSI300 (000300), CSI500 (000905), and CSI1000 (000852)."""
    manifest = json.loads((paths.index_dir / "manifest.json").read_bytes())
    result: dict[str, pd.DataFrame] = {}
    for code in ("000300", "000905", "000852"):
        df = pd.read_parquet(paths.index_dir / f"{code}.parquet")
        if df.empty or not df.index.is_monotonic_increasing or not df.index.is_unique:
            raise ValueError(f"invalid index series {code}")
        if str(df.index[0].date()) != manifest["start"] or str(df.index[-1].date()) != manifest["end"]:
            raise ValueError(f"index span mismatch for {code}")
        result[code] = df
    return result


def load_industry(paths: DataPaths) -> pd.DataFrame:
    """Load SHA256-verified monthly point-in-time Shenwan industry snapshots."""
    manifest = json.loads((paths.industry_dir / "manifest.json").read_bytes())
    archive = paths.industry_dir / "qlib.zip.range"
    payload = archive.read_bytes()
    if sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("industry archive SHA256 mismatch")

    members: dict[str, bytes] = {}
    buf = payload
    while buf:
        if buf[:4] != b"PK\x03\x04" or struct.unpack_from("<H", buf, 8)[0] != 8:
            raise ValueError("unexpected zip member in industry archive")
        crc, size, rawsize, n, extra = struct.unpack_from("<IIIHH", buf, 14)
        name = buf[30 : 30 + n].decode()
        offset = 30 + n + extra
        raw = zlib.decompress(buf[offset : offset + size], -15)
        if len(raw) != rawsize or zlib.crc32(raw) != crc or name in members:
            raise ValueError("damaged member in industry archive")
        members[name] = raw
        buf = buf[offset + size :]

    labels = json.loads(members["cn_data/industry_names.json"])["names"]
    mapping = {name: group for group, names in INDUSTRY_GROUPS.items() for name in names}
    if set(labels.values()) != set(mapping):
        raise ValueError("unknown industry labels in archive")

    parts = []
    for idx_code, label in labels.items():
        frame = pd.read_csv(
            BytesIO(members[f"cn_data/industry/{idx_code}.txt"]),
            sep="\t",
            names=["symbol", "start", "end"],
            parse_dates=["start", "end"],
        )
        parts.append(frame.assign(industry=mapping[label], detail=label, industry_code=idx_code))
    history = pd.concat(parts, ignore_index=True)
    history["code"] = history["symbol"].str[:6]
    history = history.sort_values(["code", "start"])
    if history.isna().any().any() or history["start"].gt(history["end"]).any():
        raise ValueError("invalid industry membership intervals")

    snapshots = []
    for day in pd.date_range("2019-11-01", "2026-10-01", freq="MS"):
        as_of = day - pd.Timedelta(days=1)
        current = history[(history["start"] <= as_of) & (history["end"] >= as_of)]
        if current.empty or current["code"].duplicated().any():
            raise ValueError(f"empty or ambiguous industry snapshot at {day}")
        snapshots.append(
            current[["code", "industry", "detail", "industry_code"]].assign(
                available_date=day.as_unit("ns"),
                snapshot_date=as_of.as_unit("ns"),
            )
        )
    return pd.concat(snapshots, ignore_index=True)


def _read_verified_envelope(path: Path) -> list[dict]:
    cached = json.loads(path.read_text(encoding="utf8"))
    if sha256(cached["body"].encode()).hexdigest() != cached["sha256"]:
        raise ValueError(f"corrupt cached financial payload: {path}")
    return json.loads(cached["body"])["result"]["data"]


def _load_json_history(folder: Path, kind: str, years: range) -> pd.DataFrame:
    fields = _FINANCIAL_FIELDS[kind]
    frames = []
    for year in years:
        pages = sorted((folder / kind).glob(f"{year}-*.json"))
        rows: list[dict] = []
        for page in pages:
            rows.extend(_read_verified_envelope(page))
        if not rows:
            if kind == "f10":
                continue
            raise ValueError(f"missing {kind} pages for {year}")
        raw = pd.DataFrame(rows)
        valid = raw.loc[
            raw["SECUCODE"].str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)"),
            ["SECUCODE", *fields],
        ].rename(columns={"SECUCODE": "symbol", **fields})
        for col in fields.values():
            if col.endswith("_date"):
                valid[col] = pd.to_datetime(valid[col], errors="raise").dt.normalize()
            elif col not in ("industry", "is_use"):
                valid[col] = valid[col].astype(float)
        frames.append(valid.assign(code=valid["symbol"].str[:6], source=kind))
    return pd.concat(frames, ignore_index=True)


def _latest_monotone(table: pd.DataFrame, period_col: str) -> pd.DataFrame:
    if table.duplicated(["code", period_col]).any():
        raise ValueError(f"duplicate {period_col} records")
    ordered = table.sort_values(["available_date", "code", period_col])
    latest = ordered.groupby("code")[period_col].cummax()
    return (
        ordered[ordered[period_col].eq(latest)]
        .drop_duplicates(["code", "available_date"], keep="last")
        .reset_index(drop=True)
    )


def load_share_history(paths: DataPaths) -> pd.DataFrame:
    """Load total-share history strictly dated by max(end_date, notice_date)."""
    base = _load_json_history(paths.financial_dir, "shares", range(1995, 2026))
    ext = _load_json_history(paths.extension_dir, "shares", range(2026, 2027))
    combined = pd.concat([base, ext], ignore_index=True)
    combined["available_date"] = combined[["end_date", "notice_date"]].max(axis=1)
    combined = combined[combined["available_date"] <= ASHARE_STUDY_END].drop(columns="is_use")
    if not combined["shares"].gt(0).all():
        raise ValueError("non-positive total shares encountered")
    return _latest_monotone(combined, "end_date")


def load_annual_financials(paths: DataPaths) -> pd.DataFrame:
    """Load annual financial reports (2017-2025) with conservative statutory embargo floor."""
    annual = _load_json_history(paths.financial_dir, "annual", range(2017, 2026))
    f10 = _load_json_history(paths.financial_dir, "f10", range(2017, 2026))
    merged = pd.concat([annual, f10], ignore_index=True)
    if merged.duplicated(["code", "report_date"]).any():
        raise ValueError("duplicate annual report_date across CPD and F10")
    merged["available_date"] = merged[["notice_date", "update_date", "entry_date"]].max(axis=1)
    floor = pd.to_datetime((merged["report_date"].dt.year + 2).astype(str) + "-05-01")
    merged["available_date"] = merged["available_date"].mask(merged["available_date"] < floor, floor)
    return merged.sort_values(["available_date", "code", "report_date"]).reset_index(drop=True)


def load_quarterly_filings(paths: DataPaths) -> pd.DataFrame:
    """Load SHA256-verified 2017 seed + 2018-2026Q3 quarterly filings."""
    parts = []
    for folder in (paths.quarter_seed_dir, paths.quarter_dir):
        manifest = json.loads((folder / "manifest.json").read_bytes())
        pq_path = folder / "quarter.parquet"
        if sha256_file(pq_path) != manifest["sha256"]:
            raise ValueError(f"quarterly snapshot SHA256 mismatch: {pq_path}")
        parts.append(pd.read_parquet(pq_path))
    return pd.concat(parts, ignore_index=True)


def build_trailing_quarterly(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert cumulative YTD quarterly filings into point-in-time TTM flows and q_roe."""
    table = raw.copy()
    if (
        table.duplicated(["code", "report_date"]).any()
        or not table["report_date"].dt.is_quarter_end.all()
        or table["available_date"].isna().any()
        or (table["available_date"] <= table["report_date"]).any()
    ):
        raise ValueError("invalid quarterly release timestamps")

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
    shares = table["report_shares"].where(table["report_shares"] > 0)
    table["cash"] = table["ocfps"] * shares
    table["q_book"] = table["bps"] * shares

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
    full["q_roe"] = full["q_profit"] / full["q_book"].where(full["q_book"] > 0)
    return (
        full[["code", "period_end", "available_date", "q_profit", "q_cash", "q_book", "q_roe"]]
        .sort_values(["available_date", "code", "period_end"])
        .reset_index(drop=True)
    )


def load_daily_panel(paths: DataPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Load 2019-12-31..2026-09-30 execution panel and 2019-07..2026-09 warm-up adjusted prices."""
    indices = load_indices(paths)
    calendar = indices["000300"].loc[ASHARE_STUDY_START:ASHARE_STUDY_END].index

    base = pd.read_parquet(verify_experiment_file(paths.panel_source, "history.parquet"))
    ext_manifest = json.loads((paths.extension_dir / "manifest.json").read_bytes())
    ext_path = paths.extension_dir / "2026.parquet"
    if sha256_file(ext_path) != ext_manifest["files"]["2026.parquet"]:
        raise ValueError("2026 extension parquet SHA256 mismatch")
    extra = pd.read_parquet(ext_path)
    extra["tradable"] = ~extra["suspended"]
    extra["delisted"] = False
    new_rows = extra.rename(columns={"is_st": "st"}).set_index(["date", "code"])[base.columns]

    roster = pd.read_parquet(paths.daily_dir / "stock_basic.parquet").set_index("stock_code")
    ends = pd.to_datetime(roster["out_date"]).dropna()
    ends = ends[ends.between("2026-01-01", calendar[-1])]
    delist_idx = pd.MultiIndex.from_arrays(
        [calendar[calendar.searchsorted(ends)], ends.index], names=base.index.names
    )
    if len(delist_idx.intersection(new_rows.index)):
        raise ValueError("trading observation found after delisting date")
    removed = pd.DataFrame(index=delist_idx, columns=base.columns[:5], dtype=float)
    panel = pd.concat(
        [base, new_rows, removed.assign(delisted=True, tradable=False, st=False)]
    ).sort_index()
    if not panel.index.is_unique or not panel.index.unique("date").equals(calendar):
        raise ValueError("daily panel calendar or key mismatch")

    raw_2019 = pd.read_parquet(
        paths.daily_dir / "2019.parquet",
        columns=["date", "code", "close", "factor", "suspended"],
    )
    raw_2019 = raw_2019[raw_2019["date"].between("2019-07-01", "2019-12-30")].copy()
    raw_2019["adj_close"] = (raw_2019["close"] * raw_2019["factor"]).where(~raw_2019["suspended"])
    warm_2019 = raw_2019.pivot(index="date", columns="code", values="adj_close")

    main_adj = (panel["close"] * panel["factor"]).where(panel["tradable"]).unstack()
    warmup_adj = pd.concat([warm_2019, main_adj]).sort_index()
    warmup_adj = warmup_adj[~warmup_adj.index.duplicated(keep="last")]
    return panel, warmup_adj, calendar


def load_warmup_ohlca(paths: DataPaths, panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load wide (date x code) matrices for open, close, pre_close, amount, adj_close (2019-07..2026-09)."""
    raw_2019 = pd.read_parquet(
        paths.daily_dir / "2019.parquet",
        columns=["date", "code", "open", "close", "pre_close", "amount", "factor", "suspended"],
    )
    raw_2019 = raw_2019[raw_2019["date"].between("2019-07-01", "2019-12-30")].copy()
    raw_2019["tradable"] = ~raw_2019["suspended"]
    w19 = raw_2019.set_index(["date", "code"])[
        ["open", "close", "pre_close", "amount", "factor", "tradable"]
    ]
    base = panel[["open", "close", "pre_close", "amount", "factor", "tradable"]]
    full = pd.concat([w19, base]).sort_index()
    full = full[~full.index.duplicated(keep="last")]

    active = full["tradable"].astype(bool)
    return dict(
        open=full["open"].where(active).unstack(),
        close=full["close"].where(active).unstack(),
        pre_close=full["pre_close"].where(active).unstack(),
        amount=full["amount"].where(active).unstack(),
        adj_close=(full["close"] * full["factor"]).where(active).unstack(),
    )


def load_complete_ohlcv(paths: DataPaths, valid_codes: list[str] | set[str]) -> dict[str, pd.DataFrame]:
    """Read-only load of unadjusted OHLCV from daily-complete.parquet (for Parkinson & Upper Shadow)."""
    code_set = set(valid_codes)
    df = pd.read_parquet(
        paths.daily_dir / "daily-complete.parquet",
        columns=["stock_code", "date", "open", "high", "low", "close", "volume", "amount"],
        filters=[
            ("date", ">=", pd.Timestamp("2019-07-01")),
            ("date", "<=", pd.Timestamp("2026-09-30")),
        ],
    )
    df = df[df["stock_code"].isin(code_set)].copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    valid = (
        (df["volume"] > 0)
        & (df["amount"] > 0)
        & (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
    )
    df = df.loc[valid].drop_duplicates(["date", "stock_code"], keep="last")
    return {
        col: df.pivot(index="date", columns="stock_code", values=col).sort_index()
        for col in ("open", "high", "low", "close", "volume", "amount")
    }


def load_ch3_factors(paths: DataPaths) -> pd.DataFrame:
    """Read and SHA256-verify archived CH-3 monthly factors without external Excel readers."""
    path = paths.academic_dir / CH3_FILENAME
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != CH3_EXPECTED_SHA256:
        raise ValueError(f"CH-3 workbook SHA256 mismatch: {path}")

    with ZipFile(path) as archive:
        strings = [
            node.text
            for node in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).iterfind(".//{*}t")
        ]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = [[cell.findtext("{*}v") for cell in row] for row in sheet.findall(".//{*}row")]

    cols = [strings[int(v)] for v in rows[0]]
    table = pd.DataFrame(rows[1:], columns=cols)
    table.index = pd.to_datetime(table.pop("mnthdt"), format="%Y%m%d")
    table = table.astype(float)
    required = ["rf_mon", "mktrf", "SMB", "VMG"]
    if list(table.columns) != required or not np.isfinite(table.to_numpy()).all():
        raise ValueError("unexpected CH-3 columns or non-finite values")
    return table


def load_broad_etfs(
    paths: DataPaths,
    codes: tuple[str, ...] = ("510300", "510500", "512100"),
) -> dict[str, pd.DataFrame]:
    """Load and SHA256-verify archived CSI300 (510300), CSI500 (510500), and CSI1000 (512100) ETF daily series.

    Every JSON shard in `paths.etf_dir` is verified against its companion `.meta` SHA256 digest before parsing.
    Returns a dict mapping ETF code -> DataFrame indexed by `date` with `raw_open`, `raw_close`, `raw_high`,
    `raw_low`, `hfq_open`, `hfq_close`, `hfq_high`, `hfq_low`, `volume`, and dividend-inclusive `total_return`.
    """
    if not paths.etf_dir.exists():
        raise FileNotFoundError(f"missing ETF archive directory: {paths.etf_dir}")

    result: dict[str, pd.DataFrame] = {}
    for code in codes:
        sym_key = f"sh{code}" if code.startswith("5") else f"sz{code}"
        mode_frames: dict[str, pd.DataFrame] = {}
        for mode, field_key in (("raw", "day"), ("hfq", "hfqday")):
            shards = sorted(paths.etf_dir.glob(f"{code}-*-{mode}.json"))
            if not shards:
                raise FileNotFoundError(f"missing {mode} ETF shards for {code} in {paths.etf_dir}")
            rows: list[tuple[str, float, float, float, float, float]] = []
            for jf in shards:
                mf = jf.with_suffix(".meta")
                if not mf.exists():
                    raise FileNotFoundError(f"missing .meta checksum file for {jf}")
                meta = json.loads(mf.read_text(encoding="utf8"))
                raw_bytes = jf.read_bytes()
                if sha256(raw_bytes).hexdigest() != meta["sha256"]:
                    raise ValueError(f"ETF shard SHA256 mismatch: {jf}")
                payload = json.loads(raw_bytes.decode("utf8"))
                sec_block = payload["data"][sym_key]
                k_rows = sec_block.get(field_key) or sec_block.get("day") or []
                for item in k_rows:
                    rows.append(
                        (
                            str(item[0]),
                            float(item[1]),
                            float(item[2]),
                            float(item[3]),
                            float(item[4]),
                            float(item[5]),
                        )
                    )
            df_m = pd.DataFrame(
                rows,
                columns=["date", f"{mode}_open", f"{mode}_close", f"{mode}_high", f"{mode}_low", f"{mode}_vol"],
            )
            df_m["date"] = pd.to_datetime(df_m["date"]).dt.normalize()
            df_m = df_m.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
            if (df_m[f"{mode}_low"] <= 0).any() or (df_m[f"{mode}_high"] < df_m[f"{mode}_low"]).any():
                raise ValueError(f"invalid ETF OHLC bounds in {code} ({mode})")
            mode_frames[mode] = df_m

        merged = mode_frames["raw"].join(mode_frames["hfq"], how="inner")
        merged["volume"] = merged["raw_vol"]
        merged = merged.drop(columns=["raw_vol", "hfq_vol"])
        merged["total_return"] = merged["hfq_close"].pct_change(fill_method=None).fillna(0.0)
        if merged.empty or not merged.index.is_monotonic_increasing:
            raise ValueError(f"empty or unsorted merged ETF table for {code}")
        result[code] = merged
    return result


def load_cash_dividends(paths: DataPaths) -> pd.DataFrame:
    """Load double-SHA256-verified (manifest + envelope) A-share cash dividend & ex-dividend records (2018-2026).

    `PRETAX_BONUS_RMB` in EastMoney `RPT_SHAREBONUS_DET` is pre-tax cash dividend per 10 shares (CNY),
    converted here to `div_per_share = PRETAX_BONUS_RMB / 10.0`.
    """
    manifest_path = paths.dividend_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing dividend manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    files_map: dict[str, str] = manifest["files"]
    if not files_map:
        raise ValueError("empty dividend manifest")

    raw_rows: list[dict] = []
    for fname, expected_sha in sorted(files_map.items()):
        fpath = paths.dividend_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"missing dividend page: {fpath}")
        if sha256_file(fpath) != expected_sha:
            raise ValueError(f"dividend manifest SHA256 mismatch: {fpath}")
        page_rows = _read_verified_envelope(fpath)
        if page_rows:
            raw_rows.extend(page_rows)

    df = pd.DataFrame(raw_rows)
    valid_sec = df["SECUCODE"].astype(str).str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")
    df = df.loc[valid_sec].copy()
    df["code"] = df["SECUCODE"].str[:6]
    df["notice_date"] = pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.normalize()
    df["ex_date"] = pd.to_datetime(df["EX_DIVIDEND_DATE"], errors="coerce").dt.normalize()
    df["report_date"] = pd.to_datetime(df["REPORT_DATE"], errors="coerce").dt.normalize()
    df["pretax_bonus_per_10"] = pd.to_numeric(df["PRETAX_BONUS_RMB"], errors="coerce").fillna(0.0)
    df["div_per_share"] = df["pretax_bonus_per_10"] / 10.0

    cash_div = df.loc[df["ex_date"].notna() & (df["div_per_share"] > 0.0)].copy()
    cash_div["available_date"] = cash_div[["notice_date", "report_date"]].max(axis=1).fillna(cash_div["ex_date"])
    grouped = (
        cash_div.groupby(["code", "ex_date"], as_index=False)
        .agg(
            div_per_share=("div_per_share", "sum"),
            notice_date=("notice_date", "max"),
            report_date=("report_date", "max"),
            available_date=("available_date", "max"),
        )
        .sort_values(["ex_date", "code"])
        .reset_index(drop=True)
    )
    return grouped


def load_qlib_st_intervals(paths: DataPaths) -> pd.DataFrame:
    """Load SHA256-verified Qlib ST risk-warning intervals from raw ZIP range archive (`gap_hf/st.zip.range`)."""
    archive = paths.gap_hf_dir / "st.zip.range"
    if not archive.exists():
        raise FileNotFoundError(f"missing Qlib ST archive: {archive}")
    payload = archive.read_bytes()
    if sha256(payload).hexdigest() != QLIB_ST_RANGE_EXPECTED_SHA256:
        raise ValueError(f"Qlib ST archive SHA256 mismatch: {archive}")

    members: dict[str, bytes] = {}
    buf = payload
    while buf:
        if buf[:4] != b"PK\x03\x04" or struct.unpack_from("<H", buf, 8)[0] != 8:
            raise ValueError("unexpected zip member in Qlib ST archive")
        crc, size, rawsize, n, extra = struct.unpack_from("<IIIHH", buf, 14)
        name = buf[30 : 30 + n].decode()
        offset = 30 + n + extra
        raw = zlib.decompress(buf[offset : offset + size], -15)
        if len(raw) != rawsize or zlib.crc32(raw) != crc or name in members:
            raise ValueError("damaged member in Qlib ST archive")
        members[name] = raw
        buf = buf[offset + size :]

    target = "cn_data/instruments/st.txt"
    if target not in members:
        raise ValueError(f"missing {target} inside Qlib ST archive")
    df = pd.read_csv(
        BytesIO(members[target]),
        sep="\t",
        names=["symbol", "start", "end"],
        parse_dates=["start", "end"],
    )
    df["code"] = df["symbol"].astype(str).str[:6]
    df["start"] = pd.to_datetime(df["start"]).dt.normalize().astype("datetime64[ns]")
    df["end"] = pd.to_datetime(df["end"]).dt.normalize().astype("datetime64[ns]")
    if df[["code", "start", "end"]].isna().any().any() or df["start"].gt(df["end"]).any():
        raise ValueError("invalid Qlib ST membership intervals")
    return df[["code", "start", "end"]].sort_values(["code", "start", "end"]).reset_index(drop=True)


def load_baostock_st_daily(paths: DataPaths) -> pd.DataFrame:
    """Load SHA256- and row-count-verified Baostock per-stock ST daily CSVs (`st/manifest.json`)."""
    manifest_path = paths.st_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing Baostock ST manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    files_map: dict[str, dict[str, object]] = manifest.get("files", {})
    if not files_map:
        raise ValueError("empty Baostock ST manifest")

    frames: list[pd.DataFrame] = []
    for key, meta in sorted(files_map.items()):
        code_6 = str(key).split(".")[-1]
        fpath = paths.st_dir / f"{code_6}.csv"
        if not fpath.exists():
            raise FileNotFoundError(f"missing Baostock ST file: {fpath}")
        if sha256_file(fpath) != str(meta["sha256"]):
            raise ValueError(f"Baostock ST SHA256 mismatch: {fpath}")
        df = pd.read_csv(fpath)
        if len(df) != int(meta["rows"]):  # type: ignore[arg-type]
            raise ValueError(f"Baostock ST row-count mismatch for {fpath}: {len(df)} != {meta['rows']}")
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]"),
                "code": df["code"].astype(str).str.split(".").str[-1],
                "open": pd.to_numeric(df["open"], errors="coerce").astype(float),
                "close": pd.to_numeric(df["close"], errors="coerce").astype(float),
                "amount": pd.to_numeric(df["amount"], errors="coerce").astype(float),
                "pre_close": pd.to_numeric(df["preclose"], errors="coerce").astype(float),
                "is_st": pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(int) == 1,
                "tradable": pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(int) == 1,
            }
        )
        frames.append(out)

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values(["date", "code"])
        .drop_duplicates(["date", "code"], keep="last")
        .reset_index(drop=True)
    )
    return combined


def verify_gap_archive_manifest(paths: DataPaths) -> int:
    """Verify SHA256 digests of every JSON patch file listed in `gap/manifest.json`."""
    manifest_path = paths.gap_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing gap manifest: {manifest_path}")
    manifest: dict[str, dict[str, object]] = json.loads(manifest_path.read_bytes())
    if not manifest:
        raise ValueError("empty gap manifest")

    verified = 0
    for fname, meta in sorted(manifest.items()):
        fpath = paths.gap_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"missing gap patch file: {fpath}")
        if sha256_file(fpath) != str(meta["sha256"]):
            raise ValueError(f"gap patch SHA256 mismatch: {fpath}")
        verified += 1
    return verified


def load_boundary_snapshots(
    paths: DataPaths,
    *,
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
) -> pd.DataFrame:
    """Load SHA256-verified independent monthly-boundary unadjusted OHLCV snapshots (`boundary/manifest.json`).

    Note: raw `amount` in `boundary/*.parquet` is denominated in 10k CNY (万元) and is converted
    here to `amount_cny` (元) for exact unit parity with the main execution panel.
    """
    manifest_path = paths.boundary_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing boundary manifest: {manifest_path}")
    manifest: dict[str, dict[str, object]] = json.loads(manifest_path.read_bytes())
    if not manifest:
        raise ValueError("empty boundary manifest")

    t_start = pd.Timestamp(start_date).normalize()
    t_end = pd.Timestamp(end_date).normalize()
    frames: list[pd.DataFrame] = []
    for key, meta in sorted(manifest.items()):
        dt_key = pd.Timestamp(f"{key[:4]}-{key[4:6]}-{key[6:8]}").normalize()
        if dt_key < t_start or dt_key > t_end:
            continue
        pq_path = paths.boundary_dir / f"{key}.parquet"
        if not pq_path.exists():
            raise FileNotFoundError(f"missing boundary parquet: {pq_path}")
        if sha256_file(pq_path) != str(meta["sha256"]):
            raise ValueError(f"boundary snapshot SHA256 mismatch: {pq_path}")
        raw = pd.read_parquet(pq_path)
        code_6 = raw["symbol"].astype(str).str[:6]
        valid_mask = code_6.str.fullmatch(r"[036]\d{5}")
        sub = raw.loc[valid_mask]
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(sub["time"]).dt.normalize().astype("datetime64[ns]"),
                    "code": code_6.loc[valid_mask].astype(str),
                    "open": pd.to_numeric(sub["open"], errors="coerce").astype(float),
                    "high": pd.to_numeric(sub["high"], errors="coerce").astype(float),
                    "low": pd.to_numeric(sub["low"], errors="coerce").astype(float),
                    "close": pd.to_numeric(sub["close"], errors="coerce").astype(float),
                    "volume": pd.to_numeric(sub["volume"], errors="coerce").astype(float),
                    "amount_cny": pd.to_numeric(sub["amount"], errors="coerce").astype(float) * 10_000.0,
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume", "amount_cny"])

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values(["date", "code"])
        .drop_duplicates(["date", "code"], keep="last")
        .reset_index(drop=True)
    )
    return combined
