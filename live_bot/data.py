"""Latest completed candles for a locked setup, via the existing providers.

Binance: data-api.binance.vision REST klines (public mirror, works on GitHub runners).
Dukascopy: dukascopy-python native candles (5m / 1h), resampled UTC like the backtest.
"""
from __future__ import annotations

import pandas as pd

import config as C
from resample import resample_utc

INTRADAY_LOOKBACK_DAYS = 180   # 90 days already reproduces the full backtest exactly
DAILY_LOOKBACK_DAYS = 600      # EMA50 seed fully converged

# fetch resolution per locked timeframe (resampled to the setup timeframe if different)
DUKASCOPY_BASE = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 60, "4h": 60}


def completed(df: pd.DataFrame, tf_min: int, now: pd.Timestamp) -> pd.DataFrame:
    """Keep only bars whose period has fully ended by `now`."""
    if len(df) == 0:
        return df
    return df[df.index + pd.Timedelta(minutes=tf_min) <= now]


def fetch_setup_data(setup: dict, now: pd.Timestamp, providers: dict | None = None):
    """-> (completed bars at the setup timeframe, daily bars)."""
    from providers import get_provider
    asset = C.ASSETS[setup["asset"]]
    tf = setup["timeframe"]
    tf_min = C.TF_MINUTES[tf]
    prov = (providers or {}).get(asset["provider"]) or get_provider(asset["provider"])
    start = (now - pd.Timedelta(days=INTRADAY_LOOKBACK_DAYS)).floor("D")
    d_start = (now - pd.Timedelta(days=DAILY_LOOKBACK_DAYS)).floor("D")
    end = now + pd.Timedelta(minutes=1)
    if asset["provider"] == "binance":
        bars = prov.fetch_klines(asset, tf, start, end)
        daily = prov.fetch_klines(asset, "1d", d_start, end)
    elif asset["provider"] == "dukascopy":
        base = DUKASCOPY_BASE[tf]
        raw = completed(prov.fetch_recent(asset, base, start, end), base, now)
        bars = raw if base == tf_min else resample_utc(raw, tf_min)
        daily = prov.fetch_recent(asset, 1440, d_start, end)
    else:
        raise ValueError(f"live bot does not support provider {asset['provider']}")
    return completed(bars, tf_min, now), daily
