"""Angel One SmartAPI provider stub — NSE intraday history.

To enable: `pip install smartapi-python pyotp` inside .venv, export ANGEL_API_KEY,
ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET, and implement the methods with
`SmartConnect.getCandleData({"exchange": "NSE", "symboltoken": ..., "interval":
"ONE_MINUTE", "fromdate": ..., "todate": ...})` in <=30-day windows (API limit for 1m),
mapping `HAL.NS` -> NSE symbol token via the instrument master JSON. Timestamps are IST;
return `normalize_ohlcv(df)` (UTC). Then set `provider="angelone"` for NSE_STOCK assets
in config.py. Resampling stays anchored to 09:15 Asia/Kolkata.
"""
from __future__ import annotations

from .base import DataProvider


class AngelOneProvider(DataProvider):
    name = "angelone"

    def fetch_intraday(self, asset, interval, start, end, cache_dir, refresh=False):
        raise NotImplementedError("Angel One provider not configured; see module docstring")

    def fetch_daily(self, asset, start, end, cache_dir, refresh=False):
        raise NotImplementedError("Angel One provider not configured; see module docstring")
