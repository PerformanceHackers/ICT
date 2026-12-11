"""Pluggable data providers."""
from __future__ import annotations

from .base import DataProvider, normalize_ohlcv  # noqa: F401


def get_provider(name: str) -> DataProvider:
    if name == "yfinance":
        from .yfinance_provider import YFinanceProvider
        return YFinanceProvider()
    if name == "dukascopy":
        from .dukascopy_provider import DukascopyProvider
        return DukascopyProvider()
    if name == "binance":
        from .binance_provider import BinanceProvider
        return BinanceProvider()
    if name == "alpaca":
        from .alpaca_provider import AlpacaProvider
        return AlpacaProvider()
    if name == "angelone":
        from .angelone_provider import AngelOneProvider
        return AngelOneProvider()
    raise ValueError(f"Unknown provider {name!r}")
