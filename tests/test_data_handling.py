"""4. Binance ms/us timestamps, 5. session-anchored resampling, 6. fixed_points guard."""
import numpy as np
import pandas as pd
import pytest

import config as C
from providers.binance_provider import normalize_binance_ts, parse_kline_csv
from resample import resample_session, resample_utc
from run_screener import evaluate_pair
from strategy_common import fixed_points_invalid
from tests.helpers import random_bars


# ---------------------------------------------------------------- 4. Binance timestamps
def _row(ts, px):
    return f"{ts},{px},{px + 1},{px - 1},{px + 0.5},10,{ts + 59999},0,1,0,0,0"


def test_mixed_ms_and_us_timestamps():
    ms_2024 = 1735689540000            # 2024-12-31 23:59:00 UTC (13 digits, ms)
    us_2025 = 1735689600000000         # 2025-01-01 00:00:00 UTC (16 digits, us)
    us_2025b = 1735689660000000        # 2025-01-01 00:01:00 UTC
    csv = "\n".join([_row(ms_2024, 100), _row(us_2025, 101), _row(us_2025b, 102)]).encode()
    df = parse_kline_csv(csv)
    assert list(df.index) == [pd.Timestamp("2024-12-31 23:59", tz="UTC"),
                              pd.Timestamp("2025-01-01 00:00", tz="UTC"),
                              pd.Timestamp("2025-01-01 00:01", tz="UTC")]
    assert df.index.is_monotonic_increasing and df["open"].tolist() == [100, 101, 102]
    # header row variant (some archives ship headers)
    hdr = b"open_time,open,high,low,close,volume,close_time,qv,n,tb,tq,ignore\n" + csv
    pd.testing.assert_frame_equal(parse_kline_csv(hdr), df)
    idx = normalize_binance_ts(np.array([ms_2024, us_2025]))
    assert (idx[1] - idx[0]) == pd.Timedelta(minutes=1)


# ---------------------------------------------------------------- 5. session resampling
def _session_bars(tz, open_hm, close_hm, days, freq):
    idx = []
    for d in days:
        t = pd.Timestamp(f"{d} {open_hm}", tz=tz)
        end = pd.Timestamp(f"{d} {close_hm}", tz=tz)
        idx.extend(pd.date_range(t, end, freq=freq, inclusive="left"))
    idx = pd.DatetimeIndex(idx).tz_convert("UTC")
    n = len(idx)
    px = np.arange(n, dtype=float) + 100
    return pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px + 0.25,
                         "volume": 1.0}, index=idx)


# 2026-03-06 (EST) and 2026-03-09 (EDT, after the 2026-03-08 DST change)
US_DAYS = ["2026-03-06", "2026-03-09"]
IN_DAYS = ["2026-03-06", "2026-03-09"]


@pytest.mark.parametrize("symbol,days,open_hm,close_hm,exp", [
    ("INTC", US_DAYS, "09:30", "16:00", {
        15: [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 15, 30, 45) if (h, m) >= (9, 30)],
        30: ["09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30",
             "14:00", "14:30", "15:00", "15:30"]}),
    ("HAL.NS", IN_DAYS, "09:15", "15:30", {
        15: [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 15, 30, 45)
             if (9, 15) <= (h, m) < (15, 30)],
        30: ["09:15", "09:45", "10:15", "10:45", "11:15", "11:45", "12:15", "12:45", "13:15",
             "13:45", "14:15", "14:45", "15:15"]}),
])
def test_intraday_buckets_anchor_to_open(symbol, days, open_hm, close_hm, exp):
    a = C.ASSETS[symbol]
    five = _session_bars(a["tz"], open_hm, close_hm, days, "5min")
    for tf, labels in exp.items():
        out = resample_session(five, tf, a["tz"], a["session_open"])
        loc = out.index.tz_convert(a["tz"])
        for d in days:
            got = [t.strftime("%H:%M") for t in loc if str(t.date()) == d]
            assert got == labels, (symbol, tf, d)
        # OHLC integrity and no cross-day merge: each bucket's bars share its date
        lab_src = five.index.tz_convert(a["tz"])
        for t, row in out.iterrows():
            tl = t.tz_convert(a["tz"])
            members = five[(lab_src >= tl) & (lab_src < tl + pd.Timedelta(minutes=tf))]
            assert set(members.index.tz_convert(a["tz"]).date) == {tl.date()}
            assert row["open"] == members["open"].iloc[0] and row["close"] == members["close"].iloc[-1]
            assert row["high"] == members["high"].max() and row["low"] == members["low"].min()


@pytest.mark.parametrize("symbol,days,open_hm,close_hm,two_h,four_h", [
    ("INTC", US_DAYS, "09:30", "16:00", ["09:30", "11:30", "13:30", "15:30"], ["09:30", "13:30"]),
    ("HAL.NS", IN_DAYS, "09:15", "15:30", ["09:15", "11:15", "13:15", "15:15"], ["09:15", "13:15"]),
])
def test_2h_4h_buckets_from_hourly(symbol, days, open_hm, close_hm, two_h, four_h):
    a = C.ASSETS[symbol]
    hourly = _session_bars(a["tz"], open_hm, close_hm, days, "60min")   # yfinance-style 1h bars
    for tf, labels in ((120, two_h), (240, four_h)):
        out = resample_session(hourly, tf, a["tz"], a["session_open"])
        loc = out.index.tz_convert(a["tz"])
        for d in days:
            assert [t.strftime("%H:%M") for t in loc if str(t.date()) == d] == labels
        # last bucket of day 1 closes with day 1's last hourly bar, never day 2's first
        day1_last = hourly[hourly.index.tz_convert(a["tz"]).date == pd.Timestamp(days[0]).date()].iloc[-1]
        day1_out = out[loc.date == pd.Timestamp(days[0]).date()].iloc[-1]
        assert day1_out["close"] == day1_last["close"]


def test_utc_resample_epoch_aligned():
    one = random_bars(n=600, freq="1min", start="2026-03-02 01:37")
    out = resample_utc(one, 240)
    assert all(t.hour % 4 == 0 and t.minute == 0 for t in out.index)


# ---------------------------------------------------------------- 6. fixed_points guard
@pytest.mark.parametrize("price,invalid", [(0.0000112, True), (0.85, True), (15.9, True), (16.5, False),
                                           (150.0, False), (4000.0, False)])
def test_fixed_points_guard_threshold(price, invalid):
    assert bool(fixed_points_invalid(price)) == invalid


@pytest.mark.parametrize("symbol,price", [("PEPEUSDT", 0.0000112), ("EUR/GBP", 0.85)])
def test_guard_flags_low_price_assets_instead_of_negative_stops(symbol, price):
    bars = random_bars(n=4000, seed=5, freq="5min", price=100.0)
    bars[["open", "high", "low", "close"]] *= price / 100.0      # rescale to asset price
    rows = evaluate_pair(bars, None, C.ASSETS[symbol], "5m")
    fp = [r for r in rows if r["Risk_Mode"] == "fixed_points"]
    atr = [r for r in rows if r["Risk_Mode"] == "atr_scaled"]
    assert fp and all("INVALID_SCALE" in r["Sample_Flag"] and r["Total_Trades"] == 0 and not r["Pass"]
                      for r in fp)
    assert all("INVALID_SCALE" not in r["Sample_Flag"] for r in atr)
    assert any(r["Total_Trades"] > 0 for r in atr)
    # Without the guard a long's stop would be negative: close - 8 < 0
    assert (bars["close"] - C.STRATEGY_PARAMS["sl_buffer"]).max() < 0 or price > 1
