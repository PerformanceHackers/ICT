import numpy as np
import pandas as pd


def random_bars(n=3000, seed=7, start="2026-03-02 00:00", freq="5min", price=100.0):
    rng = np.random.default_rng(seed)
    c = price + np.cumsum(rng.normal(0, 0.6, n))
    o = np.concatenate([[price], c[:-1]]) + rng.normal(0, 0.1, n)
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.4, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.4, n))
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)


def daily_from(bars):
    return bars.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                    "close": "last", "volume": "sum"}).dropna()
