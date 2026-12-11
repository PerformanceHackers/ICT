"""Shared deterministic engine: 3-tier ICT structure (ST -> IT -> LT), LT BoS triggers,
Daily EMA50 (previous completed day, no repaint), ATR, and NY session helpers.

Every value at bar i depends only on bars 0..i (zero look-ahead).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C

NAN = float("nan")


# ---------------------------------------------------------------------------
# 3-tier market structure
# ---------------------------------------------------------------------------
def compute_structure(high, low, close) -> dict[str, np.ndarray]:
    """Exact bar-by-bar port of the Pine ST/IT/LT swing + LT BoS logic.

    Returns boolean arrays `lt_high_broken`, `lt_low_broken` (evaluated at bar close)
    and the LT levels in force at each bar close.
    """
    h = np.asarray(high, dtype=float).tolist()
    l = np.asarray(low, dtype=float).tolist()
    c = np.asarray(close, dtype=float).tolist()
    n = len(c)
    hb = np.zeros(n, dtype=bool)
    lb = np.zeros(n, dtype=bool)
    lth_arr = np.full(n, np.nan)
    ltl_arr = np.full(n, np.nan)

    sh_p = sh_m = sh_l = NAN      # stHigh prev/mid/last
    sl_p = sl_m = sl_l = NAN      # stLow
    ih_p = ih_m = ih_l = NAN      # itHigh
    il_p = il_m = il_l = NAN      # itLow
    lth = ltl = NAN               # ltHigh.last / ltLow.last
    lth_x = ltl_x = False         # isCrossed
    p_ith = p_itl = p_lth = p_ltl = False   # previous-bar condition values (rising edge)

    for i in range(2, n):
        h1 = h[i - 1]
        l1 = l[i - 1]
        # --- Short-term swings (3-bar pivot confirmed at bar i) ---
        if h[i - 2] < h1 and h1 >= h[i]:
            sh_p, sh_m, sh_l = sh_m, sh_l, h1
        if l[i - 2] > l1 and l1 <= l[i]:
            sl_p, sl_m, sl_l = sl_m, sl_l, l1
        # --- Intermediate-term swings on the ST sequence (rising edge) ---
        cith = sh_p < sh_m and sh_m >= sh_l
        if cith and not p_ith:
            ih_p, ih_m, ih_l = ih_m, ih_l, sh_m
        p_ith = cith
        citl = sl_p > sl_m and sl_m <= sl_l
        if citl and not p_itl:
            il_p, il_m, il_l = il_m, il_l, sl_m
        p_itl = citl
        # --- Long-term swings on the IT sequence (rising edge) ---
        clth = ih_p < ih_m and ih_m >= ih_l
        if clth and not p_lth:
            lth = ih_m
            lth_x = False
        p_lth = clth
        cltl = il_p > il_m and il_m <= il_l
        if cltl and not p_ltl:
            ltl = il_m
            ltl_x = False
        p_ltl = cltl
        # --- LT break of structure at bar close ---
        ci = c[i]
        if ci > lth and not lth_x:
            hb[i] = True
            lth_x = True
        if ci < ltl and not ltl_x:
            lb[i] = True
            ltl_x = True
        lth_arr[i] = lth
        ltl_arr[i] = ltl
    return {"lt_high_broken": hb, "lt_low_broken": lb, "lt_high": lth_arr, "lt_low": ltl_arr}


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def pine_ema(values, length: int) -> np.ndarray:
    """Pine ta.ema: NaN until `length` values, seeded with their SMA, then recursive."""
    x = np.asarray(values, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < length:
        return out
    alpha = 2.0 / (length + 1)
    prev = float(np.mean(x[:length]))
    out[length - 1] = prev
    for i in range(length, len(x)):
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def pine_atr(high, low, close, length: int = 14) -> np.ndarray:
    """Pine ta.atr: RMA of true range, seeded with the SMA of the first `length` TRs."""
    h = np.asarray(high, float)
    l = np.asarray(low, float)
    c = np.asarray(close, float)
    n = len(c)
    out = np.full(n, np.nan)
    if n < length:
        return out
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    tr[0] = h[0] - l[0]
    prev = float(np.mean(tr[:length]))
    out[length - 1] = prev
    a = 1.0 / length
    trl = tr.tolist()
    for i in range(length, n):
        prev = a * trl[i] + (1 - a) * prev
        out[i] = prev
    return out


def bar_session_dates(index: pd.DatetimeIndex, asset: dict) -> np.ndarray:
    """Trading-day of each bar: exchange-local date for equities, UTC date otherwise."""
    tz = asset["tz"] if asset.get("equity") else "UTC"
    return index.tz_convert(tz).tz_localize(None).normalize().values.astype("datetime64[D]")


def daily_ema_prev(bar_dates: np.ndarray, daily: pd.DataFrame, length: int = 50) -> np.ndarray:
    """EMA(close, length) of the most recent *completed* daily bar strictly before each
    bar's trading day. Equivalent to Pine
    `request.security(syminfo.tickerid, 'D', ta.ema(close, 50)[1], lookahead=on)`.
    """
    if daily is None or len(daily) == 0:
        return np.full(len(bar_dates), np.nan)
    d_dates = daily.index.tz_localize(None).normalize().values.astype("datetime64[D]") \
        if daily.index.tz is not None else daily.index.normalize().values.astype("datetime64[D]")
    ema = pine_ema(daily["close"].to_numpy(), length)
    pos = np.searchsorted(d_dates, np.asarray(bar_dates, dtype="datetime64[D]"), side="left") - 1
    out = np.where(pos >= 0, ema[np.clip(pos, 0, None)], np.nan)
    return out


# ---------------------------------------------------------------------------
# Sessions (America/New_York wall clock, evaluated on bar open time)
# ---------------------------------------------------------------------------
def _in_window(m: np.ndarray, start: int, end: int) -> np.ndarray:
    if start <= end:
        return (m >= start) & (m < end)
    return (m >= start) | (m < end)


def _last_bar_of_window(m: np.ndarray, tf_min: int, start: int, end: int) -> np.ndarray:
    """True on the last bar (by clock) that opens inside the window."""
    inside = _in_window(m, start, end)
    rel = (m - start) % 1440
    length = (end - start) % 1440 or 1440
    return inside & (rel + tf_min >= length)


def session_arrays(index: pd.DatetimeIndex, tf_min: int, sessions: dict | None = None) -> dict:
    s = sessions or C.SESSIONS
    ny = index.tz_convert(C.SESSION_TZ)
    m = (ny.hour * 60 + ny.minute).to_numpy()
    in_asia = _in_window(m, *s["asia"][:2])
    in_london = _in_window(m, *s["london"][:2])
    in_ny = _in_window(m, *s["ny"][:2])
    in_skip = _in_window(m, *s["skip"][:2]) & s["skip"][2]
    on = np.zeros(len(m), dtype=bool)
    for name, flag in (("asia", in_asia), ("london", in_london), ("ny", in_ny)):
        if s[name][2]:
            on |= flag
    sess_id = np.where(in_asia, 1, np.where(in_london, 2, np.where(in_ny, 3, 0))).astype(np.int8)
    last = {1: _last_bar_of_window(m, tf_min, *s["asia"][:2]),
            2: _last_bar_of_window(m, tf_min, *s["london"][:2]),
            3: _last_bar_of_window(m, tf_min, *s["ny"][:2])}
    return {"allowed_strict": on & ~in_skip, "allowed_noskip": on, "in_skip": in_skip,
            "sess_id": sess_id,
            "sess_last": last, "ny_minute": m}


# ---------------------------------------------------------------------------
# Feature bundle per (asset, timeframe)
# ---------------------------------------------------------------------------
@dataclass
class Features:
    index: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    lt_high_broken: np.ndarray
    lt_low_broken: np.ndarray
    daily_ema: np.ndarray
    atr: np.ndarray
    allowed_strict: np.ndarray      # (Asia or NY) and not Skip Window
    allowed_noskip: np.ndarray      # (Asia or NY), Skip Window disabled
    in_skip: np.ndarray
    sess_id: np.ndarray
    sess_last: dict


def compute_features(bars: pd.DataFrame, daily: pd.DataFrame, asset: dict, tf_min: int,
                     params: dict | None = None) -> Features:
    p = params or C.STRATEGY_PARAMS
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    st = compute_structure(h, l, c)
    ema = daily_ema_prev(bar_session_dates(bars.index, asset), daily, p["ema_len"])
    sa = session_arrays(bars.index, tf_min)
    return Features(bars.index, o, h, l, c, st["lt_high_broken"], st["lt_low_broken"], ema,
                    pine_atr(h, l, c, p["atr_len"]), sa["allowed_strict"], sa["allowed_noskip"], sa["in_skip"],
                    sa["sess_id"], sa["sess_last"])


def entry_signals(f: Features, session_mode: str, use_skip: bool = True,
                  allowed_strict: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(sig_long, sig_short) at bar close, before the isFlat condition.

    `use_skip` applies the 09:00-10:00 NY Skip Window (pine_strict only).
    `allowed_strict` overrides the session mask (e.g. Strategy B's own session settings).
    """
    if session_mode == "pine_strict" and allowed_strict is not None:
        allowed = allowed_strict
    elif session_mode == "pine_strict":
        allowed = f.allowed_strict if use_skip else f.allowed_noskip
    else:
        allowed = np.ones(len(f.c), bool)
    ema_nan = np.isnan(f.daily_ema)
    with np.errstate(invalid="ignore"):
        trend_long = ema_nan | (f.c > f.daily_ema)
        trend_short = ema_nan | (f.c < f.daily_ema)
    sig_short = allowed & f.lt_high_broken & trend_short
    sig_long = allowed & f.lt_low_broken & trend_long & ~sig_short
    return sig_long, sig_short
