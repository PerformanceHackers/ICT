"""Strategy A — ICT LT BoS Reversal v2.

* Pyramiding 0: only enters when flat.
* Signal at bar i close -> market fill at bar i+1 open.
* SL/TP measured from the signal bar close (Pine `close -/+ sl/tp`).
* Exits: gaps fill at the open; if SL and TP are both touched in a bar, SL first.
"""
from __future__ import annotations

import numpy as np

from strategy_common import CostModel, first_touch, make_trade, resolve_exit


def open_trade(o, h, l, c, s: int, d: int, sd: float, td: float, costs: CostModel, kind="orig"):
    """Enter at bar s+1 open from a signal at bar s; return (trade, exit_bar)."""
    n = len(c)
    sl = c[s] - d * sd
    tp = c[s] + d * td
    e = s + 1
    j = first_touch(h, l, e, sl, tp, d)
    if j < 0:
        j = n - 1
        px, reason = c[j], "EOD"
    else:
        px, reason = resolve_exit(o[j], h[j], l[j], d, sl, tp)
    return make_trade(kind, d, s, e, j, o[e], px, sl, tp, sd, reason, costs), j


def run_strategy_a(o, h, l, c, sig_long, sig_short, sl_dist, tp_dist, costs: CostModel) -> list[dict]:
    n = len(c)
    sig = np.flatnonzero(sig_long | sig_short)
    sig = sig[sig < n - 1]
    trades: list[dict] = []
    i = 0
    while True:
        p = int(np.searchsorted(sig, i, side="left"))
        if p >= len(sig):
            break
        s = int(sig[p])
        d = -1 if sig_short[s] else 1
        sd, td = sl_dist[s], tp_dist[s]
        if not (sd > 0 and td > 0):          # NaN ATR warm-up etc.
            i = s + 1
            continue
        t, j = open_trade(o, h, l, c, s, d, sd, td, costs)
        trades.append(t)
        i = j       # flat at close of exit bar -> a signal on that bar may enter
    return trades
