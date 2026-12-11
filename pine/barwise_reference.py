"""Bar-by-bar Strategy B engine written exactly like pine/ICT_Strategy_B.pine.

The Pine script cannot run here, so this file mirrors its per-bar state machine line for
line, and tests/test_pine_reference.py proves it reproduces strategy_b.run_strategy_b
(the locked backtest engine) trade for trade. Keep both files in sync.
"""
from __future__ import annotations

import math

import numpy as np

IDLE, ARMED, IN_TRADE = 0, 1, 2


def resolve_exit(o_, h_, l_, d, sl, tp):
    """-> (price, reason) reason 1 = SL, 2 = TP, 0 = none."""
    if d == 1:
        if o_ <= sl:
            return o_, 1
        if o_ >= tp:
            return o_, 2
        if l_ <= sl:
            return sl, 1
        if h_ >= tp:
            return tp, 2
    else:
        if o_ >= sl:
            return o_, 1
        if o_ <= tp:
            return o_, 2
        if h_ >= sl:
            return sl, 1
        if l_ <= tp:
            return tp, 2
    return math.nan, 0


def try_fill(d, is_limit, level, o_, h_, l_):
    """-> (fill price or nan, gapped)."""
    if d == -1:
        if is_limit:
            if o_ >= level:
                return o_, True
            if h_ >= level:
                return level, False
        else:
            if o_ <= level:
                return o_, True
            if l_ <= level:
                return level, False
    else:
        if is_limit:
            if o_ <= level:
                return o_, True
            if l_ <= level:
                return level, False
        else:
            if o_ >= level:
                return o_, True
            if h_ >= level:
                return level, False
    return math.nan, False


def run_barwise(o, h, l, c, sig_long, sig_short, sl_dist, tp_dist, re_tp_dist, sess_id, sess_last,
                in_skip, comm_bps, slip_bps, p, strict, min_risk_arr=None):
    n = len(c)
    slip, comm = slip_bps * 1e-4, comm_bps * 1e-4
    max_re, re_buf, re_confirm = int(p["max_re"]), float(p["re_sl_buffer"]), int(p["re_confirm"])
    same_sess = bool(p["re_same_sess"]) and strict
    use_sl_level = p["re_level_mode"] == "Original SL Level"
    tp_mode = p["re_tp_mode"]
    same_tp = tp_mode == "Same TP as 1st Trade" or (tp_mode == "Auto" and not use_sl_level)

    trades = []
    # original (virtual) trade
    o_state, o_dir, o_sl, o_tp, o_entry, o_sess, o_sig, o_ebar = 0, 0, np.nan, np.nan, np.nan, 0, 0, 0
    # re-entry machine
    re_state, re_dir, re_level, re_tp, re_ext, re_ext_bar, re_arm_bar = IDLE, 0, np.nan, np.nan, np.nan, 0, 0
    re_count, fresh = 0, False
    ord_active, ord_limit, ord_sl, ord_risk = False, False, np.nan, np.nan
    t_entry, t_sl, t_risk, t_ebar, t_sig = np.nan, np.nan, np.nan, 0, 0

    def mk(kind, d, sig_i, e_i, x_i, e_raw, x_raw, sl, tp, risk, reason):
        e = e_raw * (1 + d * slip)
        x = x_raw * (1 - d * slip)
        pnl = d * (x - e) - comm * (abs(e) + abs(x))
        t = dict(kind=kind, dir=d, signal_i=sig_i, entry_i=e_i, exit_i=x_i, entry=e, exit=x, sl=sl, tp=tp,
                 risk=risk, reason="SL" if reason == 1 else "TP", pnl=pnl)
        trades.append(t)
        return pnl

    for b in range(n):
        sig = bool(sig_long[b] or sig_short[b])

        def arm(from_orig):
            nonlocal re_state, re_dir, re_level, re_tp, re_ext, re_ext_bar, re_arm_bar, fresh, ord_active
            if from_orig:
                re_dir = o_dir
                re_level = o_sl if use_sl_level else o_entry
                re_tp = o_tp if same_tp else re_level + re_dir * re_tp_dist[b]
            re_ext = h[b] if re_dir == -1 else l[b]
            re_ext_bar = re_arm_bar = b
            re_state, fresh, ord_active = ARMED, True, False

        def close_re(x_raw, reason):
            nonlocal re_count, re_state
            pnl = mk("re", re_dir, t_sig, t_ebar, b, t_entry, x_raw, t_sl, re_tp, t_risk, reason)
            re_count += 1
            if pnl < 0 and re_count < max_re:
                arm(False)
            else:
                re_state = IDLE

        # A. original virtual trade: entry at this bar's open, then exit check
        if o_state == 1:
            o_entry, o_state, o_ebar = o[b], 2, b
        if o_state == 2:
            px, rsn = resolve_exit(o[b], h[b], l[b], o_dir, o_sl, o_tp)
            if rsn != 0:
                pnl = mk("orig", o_dir, o_sig, o_ebar, b, o_entry, px, o_sl, o_tp, abs(o_entry - o_sl), rsn)
                o_state = 0
                if pnl < 0:
                    re_count = 0
                    arm(True)
        # B. pending re-entry order (placed on the previous bar) may fill
        filled_now = False
        if re_state == ARMED and not fresh and ord_active:
            fpx, gapped = try_fill(re_dir, ord_limit, re_level, o[b], h[b], l[b])
            ord_active = False
            if not math.isnan(fpx):
                filled_now = True
                t_entry, t_sl, t_risk, t_ebar, t_sig = fpx, ord_sl, ord_risk, b, b - 1
                if gapped:
                    xp, xr = resolve_exit(o[b], h[b], l[b], re_dir, t_sl, re_tp)
                elif re_dir == -1:
                    xp, xr = (t_sl, 1) if h[b] >= t_sl else ((re_tp, 2) if l[b] <= re_tp else (math.nan, 0))
                else:
                    xp, xr = (t_sl, 1) if l[b] <= t_sl else ((re_tp, 2) if h[b] >= re_tp else (math.nan, 0))
                if xr != 0:
                    close_re(xp, xr)
                else:
                    re_state = IN_TRADE
        # C. open re-entry trade
        if re_state == IN_TRADE and not filled_now:
            xp, xr = resolve_exit(o[b], h[b], l[b], re_dir, t_sl, re_tp)
            if xr != 0:
                close_re(xp, xr)
        # D. armed: swing tracking, cancellations, order for the next bar
        if re_state == ARMED:
            if not fresh:
                if re_dir == -1 and h[b] > re_ext:
                    re_ext, re_ext_bar = h[b], b
                elif re_dir == 1 and l[b] < re_ext:
                    re_ext, re_ext_bar = l[b], b
            fresh = False
            ord_active = False
            re_sl = re_ext - re_dir * re_buf
            risk = re_dir * (re_level - re_sl)
            if sig and b < n - 1:
                re_state = IDLE                                   # cx_signal
            elif same_sess and o_sess != 0 and (sess_id[b] != o_sess or sess_last[o_sess][b]):
                re_state = IDLE                                   # cx_session
            elif p["re_expiry"] > 0 and b - re_arm_bar >= p["re_expiry"]:
                re_state = IDLE                                   # cx_expiry
            elif p["re_max_risk"] > 0 and risk > p["re_max_risk"]:
                re_state = IDLE                                   # cx_wide
            elif not (np.isfinite(re_level) and np.isfinite(re_tp)) or re_dir * (re_tp - re_level) <= 0:
                re_state = IDLE                                   # cx_invalid
            else:
                mr = p["re_min_risk"] if min_risk_arr is None else max(p["re_min_risk"], min_risk_arr[b])
                if b - re_ext_bar >= re_confirm and risk > 0 and risk >= mr and not (strict and in_skip[b]):
                    ord_active = True
                    ord_limit = (c[b] < re_level) if re_dir == -1 else (c[b] > re_level)
                    ord_sl, ord_risk = re_sl, risk
        # E. new LT BoS signal -> virtual original trade (entry next bar open)
        if o_state == 0 and re_state == IDLE and sig and b < n - 1:
            d = -1 if sig_short[b] else 1
            sd, td = sl_dist[b], tp_dist[b]
            if sd > 0 and td > 0:
                o_state, o_dir, o_sig, o_sess = 1, d, b, int(sess_id[b])
                o_sl, o_tp = c[b] - d * sd, c[b] + d * td
    return trades
