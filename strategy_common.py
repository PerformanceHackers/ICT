"""Shared execution helpers: costs, SL/TP resolution, trade records, metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as C


@dataclass
class CostModel:
    commission_bps: float = 0.0
    slippage_bps: float = 0.0

    @classmethod
    def for_class(cls, asset_class: str) -> "CostModel":
        return cls(**C.COSTS.get(asset_class, {}))


def risk_distances(mode: str, c: np.ndarray, atr: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar (sl_dist, tp_dist) measured from the signal bar close."""
    n = len(c)
    if mode == "fixed_points":
        return np.full(n, p["sl_buffer"]), np.full(n, p["tp_points"])
    if mode == "atr_scaled":
        return atr * p["atr_sl_mult"], atr * p["atr_tp_mult"]
    if mode == "pct":
        sl = c * p["pct_sl"]
        return sl, sl * p["rr"]
    raise ValueError(mode)


def fixed_points_invalid(median_price: float, p: dict | None = None) -> bool:
    p = p or C.STRATEGY_PARAMS
    return not np.isfinite(median_price) or p["sl_buffer"] >= C.FIXED_POINTS_MAX_SL_FRACTION * median_price


def first_touch(h: np.ndarray, l: np.ndarray, start: int, sl: float, tp: float, d: int) -> int:
    """First index >= start where the bar touches SL or TP (galloping numpy search)."""
    n = len(h)
    j = start
    step = 64
    while j < n:
        e = min(n, j + step)
        if d == 1:
            m = (l[j:e] <= sl) | (h[j:e] >= tp)
        else:
            m = (h[j:e] >= sl) | (l[j:e] <= tp)
        k = int(np.argmax(m))
        if m[k]:
            return j + k
        j = e
        step = min(step * 2, 65536)
    return -1


def resolve_exit(o_: float, h_: float, l_: float, d: int, sl: float, tp: float):
    """Exit price/reason for one bar. Gaps fill at the open; SL wins if both touched."""
    if d == 1:
        if o_ <= sl:
            return o_, "SL"
        if o_ >= tp:
            return o_, "TP"
        if l_ <= sl:
            return sl, "SL"
        if h_ >= tp:
            return tp, "TP"
    else:
        if o_ >= sl:
            return o_, "SL"
        if o_ <= tp:
            return o_, "TP"
        if h_ >= sl:
            return sl, "SL"
        if l_ <= tp:
            return tp, "TP"
    return None


def make_trade(kind: str, d: int, signal_i: int, entry_i: int, exit_i: int, entry_raw: float,
               exit_raw: float, sl: float, tp: float, risk: float, reason: str,
               costs: CostModel) -> dict:
    slip = costs.slippage_bps * 1e-4
    comm = costs.commission_bps * 1e-4
    entry = entry_raw * (1 + d * slip)
    exitp = exit_raw * (1 - d * slip)
    pnl = d * (exitp - entry) - comm * (abs(entry) + abs(exitp))
    return dict(kind=kind, dir=d, signal_i=int(signal_i), entry_i=int(entry_i), exit_i=int(exit_i),
                entry=entry, exit=exitp, sl=sl, tp=tp, risk=risk, reason=reason, pnl=pnl,
                ret=pnl / entry if entry else 0.0, r=pnl / risk if risk > 0 else np.nan,
                gross_ret=d * (exit_raw - entry_raw) / entry_raw if entry_raw else 0.0)


def _pf(ret: np.ndarray) -> float:
    gp = ret[ret > 0].sum()
    gl = -ret[ret < 0].sum()
    return gp / gl if gl > 0 else (np.inf if gp > 0 else np.nan)


def full_calendar_years(index) -> list[int]:
    """Calendar years the bar data covers end to end (7-day tolerance at each edge)."""
    if index is None or len(index) == 0:
        return []
    import pandas as pd
    first, last = index[0], index[-1]
    years = []
    for y in range(first.year, last.year + 1):
        y0 = pd.Timestamp(f"{y}-01-01", tz="UTC")
        y1 = pd.Timestamp(f"{y}-12-31 23:59", tz="UTC")
        if first <= y0 + pd.Timedelta(days=7) and last >= y1 - pd.Timedelta(days=7):
            years.append(y)
    return years


def extended_metrics(trades: list[dict], index) -> dict:
    """PF before costs, PF without the 3 best trades, worst trade, full calendar years won."""
    years = full_calendar_years(index)
    out = dict(pf_gross=np.nan, pf_ex_top3=np.nan, worst_trade=np.nan,
               years_won=0, full_years=len(years))
    if not trades:
        return out
    ret = np.array([t["ret"] for t in trades])
    out["pf_gross"] = _pf(np.array([t["gross_ret"] for t in trades]))
    out["pf_ex_top3"] = _pf(np.sort(ret)[:-3]) if len(ret) > 3 else np.nan
    out["worst_trade"] = 100.0 * ret.min()
    if years:
        exit_years = np.array([index[t["exit_i"]].year for t in trades])
        for y in years:
            r = ret[exit_years == y]
            if len(r) and np.prod(1.0 + r) > 1.0:
                out["years_won"] += 1
    return out


def compute_metrics(trades: list[dict]) -> dict:
    n = len(trades)
    if n == 0:
        return dict(trades=0, win_rate=np.nan, pf=np.nan, net_return=0.0, net_points=0.0,
                    max_dd=0.0, expectancy_r=np.nan)
    pnl = np.array([t["pnl"] for t in trades])
    ret = np.array([t["ret"] for t in trades])
    r = np.array([t["r"] for t in trades])
    gp = ret[ret > 0].sum()
    gl = -ret[ret < 0].sum()
    pf = gp / gl if gl > 0 else (np.inf if gp > 0 else np.nan)
    eq = np.cumprod(1.0 + np.maximum(ret, -0.999999))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = (1.0 - eq / peak).max()
    return dict(trades=n, win_rate=100.0 * (pnl > 0).mean(), pf=pf, net_return=100.0 * (eq[-1] - 1),
                net_points=float(pnl.sum()), max_dd=100.0 * dd, expectancy_r=float(np.nanmean(r)))
