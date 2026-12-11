"""Strategy B — ICT LT BoS Reversal v4 = Strategy A + re-entry after stop loss.

Re-entry state machine (all decisions at bar close, orders live on the next bar):

  stop-out (pnl < 0) of an original trade, or of a re-entry while reCount < maxRe
    -> ARM: reDir = trade dir, reLevel = origSL (or origEntry),
            reTP = reLevel -/+ reTpDistance (fixed tp_points / 3.75*ATR at arming / pct),
            reExtreme = stop-out bar high (short) / low (long), reExtBar = stop-out bar.
  each bar while armed & flat:
    1. a resting order from the previous bar may fill (Limit/Stop at reLevel; gap -> open);
       on the fill bar SL is assumed to hit before TP if both are touched.
    2. new higher high (short) / lower low (long) -> update reExtreme/reExtBar
       (the order is pulled until confirmed again).
    3. cancel if: fresh LT BoS entry signal (cx_signal, then that original trade is taken);
       pine_strict & reSameSess and the original trade's session ended or this is its
       last bar (cx_session); reExpiry exceeded (cx_expiry); reRisk > reMaxRisk (cx_wide);
       reTP on the wrong side of reLevel (cx_invalid).
    4. if bar_index - reExtBar >= reConfirm, reRisk > 0 and >= reMinRisk, and not in the
       Skip Window (pine_strict): place an order for the next bar at reLevel
       (short: Limit if close < reLevel else Stop; long: Limit if close > reLevel else Stop)
       with stop = reSL = reExtreme +/- reSlBuffer and limit = reTP.
"""
from __future__ import annotations

import numpy as np

import config as C
from strategy_a import open_trade
from strategy_common import CostModel, first_touch, make_trade, resolve_exit

FUNNEL_KEYS = ("armed", "filled", "cx_session", "cx_signal", "cx_expiry", "cx_wide",
               "cx_invalid", "pending_end")


def try_fill(d: int, otype: str, level: float, o_: float, h_: float, l_: float):
    """Return (fill_price, gapped) or None."""
    if d == -1:
        if otype == "limit":                     # sell limit above the market
            if o_ >= level:
                return o_, True
            if h_ >= level:
                return level, False
        else:                                    # sell stop below the market
            if o_ <= level:
                return o_, True
            if l_ <= level:
                return level, False
    else:
        if otype == "limit":                     # buy limit below the market
            if o_ <= level:
                return o_, True
            if l_ <= level:
                return level, False
        else:                                    # buy stop above the market
            if o_ >= level:
                return o_, True
            if h_ >= level:
                return level, False
    return None


def run_strategy_b(o, h, l, c, sig_long, sig_short, sl_dist, tp_dist, re_tp_dist,
                   sess_id, sess_last: dict, in_skip, costs: CostModel,
                   params: dict | None = None, strict: bool = True,
                   re_min_risk_arr=None, detail: dict | None = None):
    """`detail` (optional, for the live bot): if a dict is passed it receives
    detail["armed"] = [{bar, dir, level, tp, sl, from_orig}, ...] and
    detail["final"] = end-of-data state: {"state": "armed", dir, level, tp, sl, arm_bar,
    order} when a re-entry is still pending at the last bar, else {"state": "idle"}.
    Open positions at the last bar are the trades with reason "EOD"."""
    p = params or C.STRATEGY_PARAMS
    n = len(c)
    max_re = int(p["max_re"])
    re_buf = float(p["re_sl_buffer"])
    re_confirm = int(p["re_confirm"])
    re_same_sess = bool(p["re_same_sess"]) and strict
    re_expiry = int(p["re_expiry"])
    re_max_risk = float(p["re_max_risk"])
    re_min_risk = float(p["re_min_risk"])
    # Optional per-bar minimum re-entry SL distance (e.g. k * ATR) on top of Pine's reMinRisk.
    mr_arr = None if re_min_risk_arr is None else np.asarray(re_min_risk_arr, float)
    level_mode = p["re_level_mode"]
    tp_mode = p["re_tp_mode"]

    sig_any = sig_long | sig_short
    sig = np.flatnonzero(sig_any)
    sig = sig[sig < n - 1]
    trades: list[dict] = []
    funnel = dict.fromkeys(FUNNEL_KEYS, 0)
    events: list[tuple[int, str]] = []          # (bar, event) for tests/debugging
    armed_log: list[dict] = []
    final = {"state": "idle"}

    i = 0
    while True:
        # ------------------------------------------------ flat, idle: next signal
        p_ = int(np.searchsorted(sig, i, side="left"))
        if p_ >= len(sig):
            break
        s = int(sig[p_])
        d = -1 if sig_short[s] else 1
        sd, td = sl_dist[s], tp_dist[s]
        if not (sd > 0 and td > 0):
            i = s + 1
            continue
        t, j = open_trade(o, h, l, c, s, d, sd, td, costs, kind="orig")
        trades.append(t)
        # Pine: origSL/origTP from the signal bar; "Original Entry Price" is the actual fill
        # (strategy.closedtrades.entry_price = next bar open, before our slippage model).
        orig_sl, orig_tp, orig_entry, orig_sess = t["sl"], t["tp"], o[s + 1], int(sess_id[s])
        re_count = 0
        if not (t["pnl"] < 0 and t["reason"] != "EOD"):
            i = j
            continue

        # ------------------------------------------------ armed
        def arm(bar, from_orig):
            nonlocal re_dir, re_level, re_tp, re_ext, re_ext_bar, arm_bar
            re_dir = d
            if from_orig:   # Pine sets reLevel / reTP only when an ORIGINAL trade stops out
                use_sl_level = level_mode == "Original SL Level"
                re_level = orig_sl if use_sl_level else orig_entry
                same_tp = tp_mode == "Same TP as 1st Trade" or (tp_mode == "Auto" and not use_sl_level)
                re_tp = orig_tp if same_tp else re_level + d * re_tp_dist[bar]
            re_ext = h[bar] if d == -1 else l[bar]
            re_ext_bar = arm_bar = bar
            funnel["armed"] += 1
            events.append((bar, "armed"))
            armed_log.append({"bar": int(bar), "dir": int(d), "level": float(re_level),
                              "tp": float(re_tp), "sl": float(re_ext - d * re_buf),
                              "from_orig": bool(from_orig)})

        re_dir = d
        re_level = re_tp = re_ext = np.nan
        re_ext_bar = arm_bar = j
        arm(j, True)
        k = j
        fresh = True
        order = None            # (otype, reSL, reRisk) resting for bar k
        next_i = None
        while True:
            if not fresh and order is not None:
                otype, o_sl, o_risk = order
                fill = try_fill(re_dir, otype, re_level, o[k], h[k], l[k])
                if fill is not None:
                    px, gapped = fill
                    funnel["filled"] += 1
                    events.append((k, "filled"))
                    if gapped:
                        ex = resolve_exit(o[k], h[k], l[k], re_dir, o_sl, re_tp)
                    elif re_dir == -1:
                        ex = (o_sl, "SL") if h[k] >= o_sl else ((re_tp, "TP") if l[k] <= re_tp else None)
                    else:
                        ex = (o_sl, "SL") if l[k] <= o_sl else ((re_tp, "TP") if h[k] >= re_tp else None)
                    if ex is not None:
                        j2 = k
                    else:
                        j2 = first_touch(h, l, k + 1, o_sl, re_tp, re_dir)
                        if j2 < 0:
                            j2 = n - 1
                            ex = (c[j2], "EOD")
                        else:
                            ex = resolve_exit(o[j2], h[j2], l[j2], re_dir, o_sl, re_tp)
                    rt = make_trade("re", re_dir, k - 1, k, j2, px, ex[0], o_sl, re_tp, o_risk, ex[1], costs)
                    trades.append(rt)
                    re_count += 1
                    order = None
                    if rt["pnl"] < 0 and rt["reason"] != "EOD" and re_count < max_re:
                        k = j2
                        arm(k, False)
                        fresh = True
                    else:
                        next_i = j2
                        break
            if not fresh:   # update swing extreme (order pulled until reconfirmed)
                if re_dir == -1 and h[k] > re_ext:
                    re_ext, re_ext_bar = h[k], k
                elif re_dir == 1 and l[k] < re_ext:
                    re_ext, re_ext_bar = l[k], k
            fresh = False
            order = None
            # ---- cancellations (bar close)
            if sig_any[k] and k < n - 1:
                funnel["cx_signal"] += 1
                events.append((k, "cx_signal"))
                next_i = k
                break
            if re_same_sess and orig_sess != 0 and (sess_id[k] != orig_sess or
                                 (orig_sess in sess_last and sess_last[orig_sess][k])):
                funnel["cx_session"] += 1
                events.append((k, "cx_session"))
                next_i = k + 1
                break
            if re_expiry > 0 and k - arm_bar >= re_expiry:
                funnel["cx_expiry"] += 1
                events.append((k, "cx_expiry"))
                next_i = k + 1
                break
            re_sl = re_ext - re_dir * re_buf
            re_risk = re_dir * (re_level - re_sl)
            if re_max_risk > 0 and re_risk > re_max_risk:
                funnel["cx_wide"] += 1
                events.append((k, "cx_wide"))
                next_i = k + 1
                break
            if not np.isfinite(re_level) or not np.isfinite(re_tp) or re_dir * (re_tp - re_level) <= 0:
                funnel["cx_invalid"] += 1
                events.append((k, "cx_invalid"))
                next_i = k + 1
                break
            # ---- order placement for bar k+1
            min_risk_k = re_min_risk if mr_arr is None else max(re_min_risk, mr_arr[k])
            if (k - re_ext_bar >= re_confirm and re_risk > 0 and re_risk >= min_risk_k
                    and not (strict and in_skip[k])):
                if re_dir == -1:
                    otype = "limit" if c[k] < re_level else "stop"
                else:
                    otype = "limit" if c[k] > re_level else "stop"
                order = (otype, re_sl, re_risk)
                events.append((k, f"order_{otype}"))
            k += 1
            if k >= n:
                final = {"state": "armed", "dir": int(re_dir), "level": float(re_level),
                         "tp": float(re_tp), "sl": float(re_sl), "arm_bar": int(arm_bar),
                         "order": None if order is None else order[0]}
                funnel["pending_end"] += 1
                next_i = n
                break
        i = next_i
        if i >= n:
            break
    if detail is not None:
        detail["armed"] = armed_log
        detail["final"] = final
    return trades, funnel, events
