"""Build 1m/5m/15m/30m/1h/2h/4h bars from cached base intervals.

Equities: buckets are anchored to the exchange session open (09:30 America/New_York,
09:15 Asia/Kolkata) in exchange wall-clock time and never span two trading days.
FX/metals/CFDs/crypto: UTC buckets aligned to the Unix epoch (4h -> 00/04/08... UTC).

    python resample.py --symbols INTC,HAL.NS     # materialize resampled caches
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config as C
from providers.base import OHLCV, normalize_ohlcv

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample_utc(df: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    if tf_min == 1 or len(df) == 0:
        return df
    out = df.resample(f"{tf_min}min", origin="epoch", label="left", closed="left").agg(AGG)
    return out.dropna(subset=["open"])


def resample_session(df: pd.DataFrame, tf_min: int, tz: str, open_hhmm: str) -> pd.DataFrame:
    """Session-anchored resample in exchange wall-clock time (DST-safe)."""
    if len(df) == 0:
        return df
    hh, mm = (int(x) for x in open_hhmm.split(":"))
    local = df.index.tz_convert(tz).tz_localize(None)          # naive wall clock
    day = local.normalize()
    open_ts = day + pd.Timedelta(hours=hh, minutes=mm)
    offset = ((local - open_ts) / pd.Timedelta(minutes=1)).to_numpy()
    bucket = np.floor(offset / tf_min).astype(np.int64)
    label = open_ts + pd.to_timedelta(bucket * tf_min, unit="min")
    g = df.groupby(pd.DatetimeIndex(label).rename("ts"), sort=True).agg(AGG)
    g = g.dropna(subset=["open"])
    g.index = pd.DatetimeIndex(g.index).tz_localize(tz, ambiguous="raise",
                                                    nonexistent="raise").tz_convert("UTC")
    return g


def _meta(asset: dict) -> dict:
    f = C.DATA_DIR / asset["key"] / "meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def source_interval(asset: dict, tf: str) -> str:
    if asset.get("equity") or _meta(asset).get("fallback"):
        return C.EQUITY_TF_SOURCE[tf]
    return C.UTC_TF_SOURCE[tf]


def resample_bars(df: pd.DataFrame, asset: dict, tf: str) -> pd.DataFrame:
    tf_min = C.TF_MINUTES[tf]
    if asset.get("equity"):
        return resample_session(df, tf_min, asset["tz"], asset["session_open"])
    return resample_utc(df, tf_min)


def load_bars(asset: dict, tf: str, use_cache: bool = True) -> pd.DataFrame:
    adir = C.DATA_DIR / asset["key"]
    src = adir / f"{source_interval(asset, tf)}.parquet"
    if not src.exists():
        return normalize_ohlcv(None)
    cache = adir / "resampled" / f"{tf}.parquet"
    if use_cache and cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return pd.read_parquet(cache)
    df = resample_bars(pd.read_parquet(src)[OHLCV], asset, tf)
    return df


def load_daily(asset: dict) -> pd.DataFrame:
    f = C.DATA_DIR / asset["key"] / "1d.parquet"
    return pd.read_parquet(f) if f.exists() else normalize_ohlcv(None)


def main(argv=None):
    from fetch_data import select_assets
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols")
    ap.add_argument("--only-class")
    args = ap.parse_args(argv)
    for a in select_assets(args.symbols, args.only_class):
        out_dir = C.DATA_DIR / a["key"] / "resampled"
        out_dir.mkdir(parents=True, exist_ok=True)
        for tf in C.TIMEFRAMES:
            df = load_bars(a, tf, use_cache=False)
            if len(df):
                df.to_parquet(out_dir / f"{tf}.parquet")
            print(f"{a['symbol']:16s} {tf:>3s} {len(df):9d} bars")


if __name__ == "__main__":
    main()
