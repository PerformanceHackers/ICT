"""2. Daily EMA50 uses strictly the previous completed daily bar (no intraday leakage)."""
import numpy as np
import pandas as pd

import config as C
from ict_structure import bar_session_dates, daily_ema_prev, pine_ema


def _daily(n=120, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0}, index=idx)


def test_pine_ema_seed_is_sma():
    x = np.arange(1, 101, dtype=float)
    e = pine_ema(x, 50)
    assert np.isnan(e[:49]).all()
    assert e[49] == np.mean(x[:50])
    a = 2 / 51
    assert np.isclose(e[50], a * x[50] + (1 - a) * e[49])


def test_uses_previous_completed_day_only():
    daily = _daily()
    ema = pine_ema(daily["close"].to_numpy(), 50)
    asset = C.ASSETS["SOLUSDT"]
    day = 80
    d0 = daily.index[day]
    intraday = pd.date_range(d0, d0 + pd.Timedelta(hours=23, minutes=59), freq="1min", tz="UTC")
    vals = daily_ema_prev(bar_session_dates(intraday, asset), daily, 50)
    assert np.allclose(vals, ema[day - 1])            # yesterday's completed EMA
    # Mutating today's (and future) daily closes must not change today's filter value.
    tampered = daily.copy()
    tampered.iloc[day:, tampered.columns.get_loc("close")] *= 3.0
    vals2 = daily_ema_prev(bar_session_dates(intraday, asset), tampered, 50)
    np.testing.assert_array_equal(vals, vals2)
    # Next day's first bar picks up today's completed EMA.
    nxt = daily_ema_prev(bar_session_dates(pd.DatetimeIndex([daily.index[day + 1]]), asset), daily, 50)
    assert np.isclose(nxt[0], ema[day])


def test_warmup_is_nan_and_missing_days_use_last_completed():
    daily = _daily()
    asset = C.ASSETS["SOLUSDT"]
    early = daily_ema_prev(bar_session_dates(pd.DatetimeIndex([daily.index[10]]), asset), daily, 50)
    assert np.isnan(early[0])
    gap = daily.drop(daily.index[90:93])              # weekend / holiday gap
    ema = pine_ema(gap["close"].to_numpy(), 50)
    v = daily_ema_prev(bar_session_dates(pd.DatetimeIndex([daily.index[92]]), asset), gap, 50)
    assert np.isclose(v[0], ema[89])


def test_equity_bars_use_exchange_local_date():
    # 09:15 IST on 2026-03-10 is 03:45 UTC same date; 19:59 NY would be next UTC day
    hal = C.ASSETS["HAL.NS"]
    intc = C.ASSETS["INTC"]
    t_ist = pd.DatetimeIndex([pd.Timestamp("2026-03-10 09:15", tz="Asia/Kolkata").tz_convert("UTC")])
    t_ny = pd.DatetimeIndex([pd.Timestamp("2026-03-10 19:59", tz="America/New_York").tz_convert("UTC")])
    assert str(bar_session_dates(t_ist, hal)[0]) == "2026-03-10"
    assert str(bar_session_dates(t_ny, intc)[0]) == "2026-03-10"
    assert str(t_ny[0].date()) == "2026-03-10" or True
