"""yfinance provider for US and NSE equities (auto-adjusted)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from .base import DataProvider, normalize_ohlcv, retry

log = logging.getLogger("providers.yfinance")

# Yahoo lookback limits for intraday intervals (days back from now).
LOOKBACK_DAYS = {"1m": 29, "5m": 59, "15m": 59, "30m": 59, "1h": 729}
CHUNK_DAYS = {"1m": 7}   # 1m requests are limited to 8 days each


class YFinanceProvider(DataProvider):
    name = "yfinance"

    def _history(self, ticker: str, **kw) -> pd.DataFrame:
        def call():
            return yf.Ticker(ticker).history(auto_adjust=True, prepost=False, actions=False, **kw)
        return retry(call, what=f"yfinance {ticker} {kw}")

    def fetch_intraday(self, asset, interval, start, end, cache_dir: Path, refresh=False):
        sym = asset["provider_symbol"]
        now = pd.Timestamp.now(tz="UTC")
        days = LOOKBACK_DAYS[interval]
        if interval in CHUNK_DAYS:
            frames = []
            step = pd.Timedelta(days=CHUNK_DAYS[interval])
            t0 = now - pd.Timedelta(days=days)
            while t0 < now:
                t1 = min(t0 + step, now)
                try:
                    frames.append(self._history(sym, interval=interval, start=t0.to_pydatetime(),
                                                end=t1.to_pydatetime()))
                except Exception as exc:  # noqa: BLE001
                    log.warning("%s %s chunk %s..%s failed: %s", sym, interval, t0, t1, exc)
                t0 = t1
            df = pd.concat([f for f in frames if len(f)]) if any(len(f) for f in frames) else None
        else:
            df = self._history(sym, interval=interval, period=f"{days}d")
            if (df is None or len(df) == 0):
                # Recently listed tickers: Yahoo rejects a lookback before the listing date.
                # Start from the first daily bar (or the lookback limit, whichever is later).
                first = self._history(sym, interval="1d", period="max")
                if first is not None and len(first):
                    t0 = max(pd.Timestamp(first.index[0]).tz_convert("UTC") + pd.Timedelta(days=1),
                             now - pd.Timedelta(days=days))
                    df = self._history(sym, interval=interval, start=t0.to_pydatetime(),
                                       end=now.to_pydatetime())
        return normalize_ohlcv(df)

    def fetch_daily(self, asset, start, end, cache_dir: Path, refresh=False):
        df = self._history(asset.get("fallback_yf") or asset["provider_symbol"],
                           interval="1d", period="max")
        if df is not None and len(df):
            # Daily bars are dated by exchange session; keep the local date at 00:00 UTC
            # so day-matching is done on the session date, not a shifted UTC instant.
            local_dates = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
            df.index = local_dates.tz_localize("UTC")
        return normalize_ohlcv(df)
