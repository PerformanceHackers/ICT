"""Binance Spot public-data provider (data.binance.vision monthly/daily ZIP archives).

CRITICAL: spot kline timestamps are milliseconds (13 digits) before 2025-01-01 and
microseconds (16 digits) from 2025-01-01 on. `parse_kline_csv` handles both, row by row.
"""
from __future__ import annotations

import io
import json
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .base import DataProvider, normalize_ohlcv, retry

log = logging.getLogger("providers.binance")

VISION = "https://data.binance.vision/data"
REST = "https://data-api.binance.vision/api/v3/klines"   # public market-data mirror
US_THRESHOLD = 10 ** 14   # anything above is microseconds (16 digits)


class NotFound(Exception):
    pass


def normalize_binance_ts(ts) -> pd.DatetimeIndex:
    """Mixed ms/us epoch integers -> UTC DatetimeIndex."""
    ts = np.asarray(ts, dtype="int64")
    ms = np.where(ts >= US_THRESHOLD, ts // 1000, ts)
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True)).as_unit("ns")


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """Parse a Binance kline CSV (with or without header) into a UTC OHLCV frame."""
    text = raw.decode("utf-8", errors="replace")
    first = text.lstrip()[:1]
    skip = 0 if first.isdigit() else 1
    df = pd.read_csv(io.StringIO(text), header=None, skiprows=skip, usecols=range(6),
                     names=["ts", "open", "high", "low", "close", "volume"],
                     dtype={"ts": "int64"})
    df.index = normalize_binance_ts(df.pop("ts").to_numpy())
    return normalize_ohlcv(df)


class BinanceProvider(DataProvider):
    name = "binance"

    def __init__(self, threads: int = 6):
        self.threads = threads
        self._session = requests.Session()

    # -- low level ---------------------------------------------------------
    def _get_zip_csv(self, url: str) -> bytes:
        def call():
            r = self._session.get(url, timeout=60)
            if r.status_code == 404:
                raise NotFound(url)
            r.raise_for_status()
            return r.content
        try:
            content = retry(call, tries=5, base_delay=2.0, what=url, giveup=(NotFound,))
        except NotFound:
            raise
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            return zf.read(zf.namelist()[0])

    def _exists(self, url: str) -> bool:
        try:
            return self._session.head(url, timeout=30).status_code == 200
        except requests.RequestException:
            return False

    # -- 1m ------------------------------------------------------------------
    def _month(self, sym: str, m0: pd.Timestamp, end: pd.Timestamp, ck_dir: Path,
               state: dict, refresh: bool) -> pd.DataFrame | None:
        tag = f"{m0:%Y-%m}"
        ck = ck_dir / f"{tag}.parquet"
        if ck.exists() and not refresh:
            return pd.read_parquet(ck)
        if tag in state["missing"] and not refresh:
            return None
        m1 = m0 + pd.offsets.MonthBegin(1)
        complete = m1 <= end
        df = None
        if complete:
            url = f"{VISION}/spot/monthly/klines/{sym}/1m/{sym}-1m-{tag}.zip"
            try:
                df = parse_kline_csv(self._get_zip_csv(url))
            except NotFound:
                df = None
        recent = m0 >= (end - pd.DateOffset(months=2)).normalize().replace(day=1)
        if df is None and recent:
            # Current/incomplete month, or monthly archive not yet published: daily ZIPs.
            # (Older 404 months are simply pre-listing and skipped.)
            days = pd.date_range(m0, min(m1, end) - pd.Timedelta(days=1), freq="D", tz="UTC")
            parts = []
            for d in days:
                url = f"{VISION}/spot/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip"
                try:
                    parts.append(parse_kline_csv(self._get_zip_csv(url)))
                except NotFound:
                    continue
            df = pd.concat(parts) if parts else None
        if df is None or len(df) == 0:
            if complete:
                state["missing"].append(tag)
            return None
        if complete:
            df.to_parquet(ck)
        return df

    def fetch_intraday(self, asset, interval, start, end, cache_dir: Path, refresh=False):
        assert interval == "1m", "Binance base interval is 1m; resample locally"
        sym = asset["provider_symbol"]
        ck_dir = cache_dir / "binance_1m_chunks"
        ck_dir.mkdir(parents=True, exist_ok=True)
        state_file = ck_dir / "_state.json"
        state = json.loads(state_file.read_text()) if state_file.exists() and not refresh \
            else {"missing": []}
        months = list(pd.date_range(start.normalize().replace(day=1), end, freq="MS", tz="UTC"))
        with ThreadPoolExecutor(self.threads) as ex:
            frames = list(ex.map(lambda m: self._month(sym, m, end, ck_dir, state, refresh), months))
        state["missing"] = sorted(set(state["missing"]))
        state_file.write_text(json.dumps(state, indent=1))
        frames = [f for f in frames if f is not None and len(f)]
        if not frames:
            fut = f"{VISION}/futures/um/monthly/klines/{sym}/1m/" \
                  f"{sym}-1m-{(end - pd.offsets.MonthBegin(1)):%Y-%m}.zip"
            where = "exists on USD-M FUTURES only" if self._exists(fut) else "not found on Binance"
            raise NotFound(f"{sym}: no Binance SPOT 1m data ({where}); skipped")
        df = normalize_ohlcv(pd.concat(frames))
        return df[(df.index >= start) & (df.index < end)]

    # -- REST klines (data-api.binance.vision public mirror only; geo-safe) ------
    def fetch_klines(self, asset, interval: str, start, end) -> pd.DataFrame:
        """Native klines (e.g. 30m, 1h, 1d) in [start, end). Includes the still-open candle
        if `end` is in the future; callers drop incomplete bars."""
        sym = asset["provider_symbol"]
        rows = []
        t = int(start.timestamp() * 1000)
        t_end = int(end.timestamp() * 1000) - 1
        while t <= t_end:
            def call():
                r = self._session.get(REST, params=dict(symbol=sym, interval=interval, startTime=t,
                                                        endTime=t_end, limit=1000), timeout=30)
                if r.status_code == 400:
                    raise NotFound(r.text)
                r.raise_for_status()
                return r.json()
            batch = retry(call, what=f"binance {interval} {sym}", giveup=(NotFound,))
            if not batch:
                break
            rows.extend(batch)
            t = int(batch[-1][6]) + 1             # next open after the last close time
            if len(batch) < 1000:
                break
        if not rows:
            return normalize_ohlcv(None)
        arr = np.array([r[:6] for r in rows], dtype=object)
        df = pd.DataFrame(arr[:, 1:6].astype(float), columns=["open", "high", "low", "close", "volume"],
                          index=normalize_binance_ts(arr[:, 0].astype("int64")))
        return normalize_ohlcv(df)

    # -- 1d ------------------------------------------------------------------
    def fetch_daily(self, asset, start, end, cache_dir: Path, refresh=False):
        sym = asset["provider_symbol"]
        rows = []
        t = int(start.timestamp() * 1000)
        t_end = int(end.timestamp() * 1000)
        while t < t_end:
            def call():
                r = self._session.get(REST, params=dict(symbol=sym, interval="1d", startTime=t,
                                                        endTime=t_end, limit=1000), timeout=30)
                if r.status_code == 400:
                    raise NotFound(r.text)
                r.raise_for_status()
                return r.json()
            batch = retry(call, what=f"binance 1d {sym}", giveup=(NotFound,))
            if not batch:
                break
            rows.extend(batch)
            t = int(batch[-1][0]) + 86_400_000
            if len(batch) < 1000:
                break
        if not rows:
            return normalize_ohlcv(None)
        arr = np.array([r[:6] for r in rows], dtype=object)
        df = pd.DataFrame(arr[:, 1:6].astype(float), columns=["open", "high", "low", "close", "volume"],
                          index=normalize_binance_ts(arr[:, 0].astype("int64")))
        return normalize_ohlcv(df)
