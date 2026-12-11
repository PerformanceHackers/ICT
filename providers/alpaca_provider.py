"""Alpaca provider stub — multi-year 1m US equity history.

To enable: `pip install alpaca-py` inside .venv, export ALPACA_API_KEY / ALPACA_SECRET_KEY,
implement the two methods below with `alpaca.data.historical.StockHistoricalDataClient`
(`StockBarsRequest(symbol_or_symbols=..., timeframe=TimeFrame.Minute, adjustment="all",
feed="sip" or "iex")`), return `normalize_ohlcv(df)`, then set `provider="alpaca"` for the
US_STOCK assets in config.py and add "alpaca" to `providers.get_provider`. Because Alpaca
gives multi-year 1m data, you can also set the equity base_intervals to ["1m"] and let
resample.py build every timeframe (session-anchored at 09:30 NY) from 1m.
No strategy or backtest code needs to change.
"""
from __future__ import annotations

from .base import DataProvider


class AlpacaProvider(DataProvider):
    name = "alpaca"

    def fetch_intraday(self, asset, interval, start, end, cache_dir, refresh=False):
        raise NotImplementedError("Alpaca provider not configured; see module docstring")

    def fetch_daily(self, asset, start, end, cache_dir, refresh=False):
        raise NotImplementedError("Alpaca provider not configured; see module docstring")
