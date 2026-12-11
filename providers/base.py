"""Provider interface. Strategy/backtest code only ever sees clean UTC OHLCV frames."""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
log = logging.getLogger("providers")


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a UTC-indexed, sorted, de-duplicated float OHLCV frame."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="ts"))
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    if "volume" not in out.columns:
        out["volume"] = 0.0
    out = out[OHLCV].astype("float64")
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx.as_unit("ns").rename("ts")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    return out


def retry(fn, *, tries: int = 5, base_delay: float = 2.0, what: str = "request", giveup=()):
    """Call fn() with exponential backoff. Exceptions in `giveup` (e.g. HTTP 404) are
    re-raised immediately; anything else is retried and the final failure re-raised."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except giveup:
            raise
        except Exception as exc:  # noqa: BLE001
            if attempt == tries:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("%s failed (%s: %s); retry %d/%d in %.0fs",
                        what, type(exc).__name__, exc, attempt, tries - 1, delay)
            time.sleep(delay)


class DataProvider(ABC):
    """Pluggable data source.

    Implementations return frames normalized by `normalize_ohlcv` (UTC index,
    columns open/high/low/close/volume). `cache_dir` is a per-symbol scratch
    directory the provider may use for checkpoints (monthly chunks, etc.).
    """

    name = "base"

    @abstractmethod
    def fetch_intraday(self, asset: dict, interval: str, start: pd.Timestamp,
                       end: pd.Timestamp, cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
        ...

    @abstractmethod
    def fetch_daily(self, asset: dict, start: pd.Timestamp, end: pd.Timestamp,
                    cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
        ...

    def notes(self, asset: dict) -> dict:
        """Optional provider-specific metadata (listing date, resolved instrument, ...)."""
        return {}
