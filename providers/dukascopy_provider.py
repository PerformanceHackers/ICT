"""Dukascopy provider (FX, metals, index CFDs) via dukascopy-python 7.x.

Note: dukascopy-python 7.x replaced the old `fetch(..., INTERVAL_MIN_1, OFFER_SIDE_BID)`
API with `fetch_candles(instrument, interval, TimeUnit.MINUTE, OfferSide.BID, ...)`.
Instrument constants are resolved dynamically from `dukascopy_python.instruments`.
1m data is fetched sequentially in monthly chunks, each checkpointed to Parquet, so an
interrupted download resumes where it stopped.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .base import DataProvider, normalize_ohlcv, retry

log = logging.getLogger("providers.dukascopy")
_quiet = logging.getLogger("dukascopy.quiet")
_quiet.setLevel(logging.WARNING)
_quiet.propagate = False
_quiet.addHandler(logging.NullHandler())


def resolve_instrument(candidates: list[str]) -> str | None:
    import dukascopy_python.instruments as instruments
    for name in candidates:
        val = getattr(instruments, name, None)
        if val is not None and val in instruments.INSTRUMENT_CODE_TO_DATA:
            return val
    return None


def _candles_to_df(candles) -> pd.DataFrame:
    rows = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
    if not rows:
        return normalize_ohlcv(None)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
    return normalize_ohlcv(df)


class DukascopyProvider(DataProvider):
    name = "dukascopy"

    def __init__(self):
        import dukascopy_python as dk
        self.dk = dk

    def instrument(self, asset) -> str | None:
        return resolve_instrument(asset["provider_symbol"])

    def _fetch(self, inst: str, unit, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        dk = self.dk

        def call():
            return _candles_to_df(list(dk.fetch_candles(
                inst, 1, unit, dk.OfferSide.BID, start.to_pydatetime(), end.to_pydatetime(),
                logger=_quiet)))
        return retry(call, tries=5, base_delay=5.0, what=f"dukascopy {inst} {start:%Y-%m-%d}")

    def fetch_intraday(self, asset, interval, start, end, cache_dir: Path, refresh=False):
        assert interval == "1m", "Dukascopy base interval is 1m; resample locally"
        inst = self.instrument(asset)
        if inst is None:
            raise LookupError(f"No Dukascopy instrument for {asset['symbol']}")
        ck_dir = cache_dir / "dukascopy_1m_chunks"
        ck_dir.mkdir(parents=True, exist_ok=True)
        months = pd.date_range(start.normalize().replace(day=1), end, freq="MS", tz="UTC")
        frames = []
        for m0 in months:
            m1 = min(m0 + pd.offsets.MonthBegin(1), end)
            s0 = max(m0, start)
            if s0 >= m1:
                continue
            ck = ck_dir / f"{m0:%Y-%m}.parquet"
            complete_month = (m0 + pd.offsets.MonthBegin(1)) <= end
            if ck.exists() and not refresh:
                frames.append(pd.read_parquet(ck))
                continue
            df = self._fetch(inst, self.dk.TimeUnit.MINUTE, s0, m1)
            log.info("%s %s: %d bars", asset["symbol"], f"{m0:%Y-%m}", len(df))
            if complete_month:          # never checkpoint a partial month
                df.to_parquet(ck)
            frames.append(df)
        frames = [f for f in frames if len(f)]
        return normalize_ohlcv(pd.concat(frames) if frames else None)

    def fetch_recent(self, asset, minutes: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Native candles (5m, 1h, ...) for the live bot. Dukascopy's native 5m/1h BID candles
        are identical to the backtest's 1m resample (UTC epoch-aligned)."""
        inst = self.instrument(asset)
        if inst is None:
            raise LookupError(f"No Dukascopy instrument for {asset['symbol']}")
        dk = self.dk
        if minutes % 1440 == 0:
            n, unit = minutes // 1440, dk.TimeUnit.DAY
        elif minutes % 60 == 0:
            n, unit = minutes // 60, dk.TimeUnit.HOUR
        else:
            n, unit = minutes, dk.TimeUnit.MINUTE

        def call():
            return _candles_to_df(list(dk.fetch_candles(
                inst, n, unit, dk.OfferSide.BID, start.to_pydatetime(), end.to_pydatetime(),
                logger=_quiet)))
        return retry(call, tries=4, base_delay=5.0, what=f"dukascopy {inst} {minutes}m recent")

    def fetch_daily(self, asset, start, end, cache_dir: Path, refresh=False):
        inst = self.instrument(asset)
        if inst is None:
            raise LookupError(f"No Dukascopy instrument for {asset['symbol']}")
        return self._fetch(inst, self.dk.TimeUnit.DAY, start, end)

    def notes(self, asset):
        return {"instrument": self.instrument(asset)}
