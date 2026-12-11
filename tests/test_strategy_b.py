"""3. Strategy B re-entry state machine on hand-crafted bars.

Common setup: short signal at bar 2 close (100) -> fills bar 3 open; SL = 108, TP = 70.
Bar 3 spikes to 109 -> stop-out at 108 -> re-entry armed with reLevel = 108 (orig SL),
reTP = 108 - 30 = 78, reExtreme = 109.
"""
import numpy as np

import config as C
from strategy_b import run_strategy_b
from strategy_common import CostModel

BASE = [
    (100, 101, 99, 100),
    (100, 101, 99, 100),
    (100, 101, 99, 100),      # 2: short signal
    (100, 109, 99, 107),      # 3: stop-out at 108, arm (extreme 109)
]
FLAT = (80, 80.5, 79.5, 80)


def run(bars, *, sig_short_at=(2,), sig_long_at=(), strict=True, sess=None, last=None, skip=None,
        params=None):
    bars = list(bars) + [FLAT] * 3
    a = np.array(bars, dtype=float)
    o, h, l, c = a.T
    n = len(a)
    ss = np.zeros(n, bool)
    sl_ = np.zeros(n, bool)
    ss[list(sig_short_at)] = True
    if sig_long_at:
        sl_[list(sig_long_at)] = True
    sess_id = np.full(n, 3, np.int8) if sess is None else np.asarray(sess, np.int8)
    sess_last = {1: np.zeros(n, bool), 2: np.zeros(n, bool), 3: np.zeros(n, bool)}
    if last is not None:
        sess_last[3][last] = True
    in_skip = np.zeros(n, bool)
    if skip is not None:
        in_skip[skip] = True
    p = dict(C.STRATEGY_PARAMS, **(params or {}))
    return run_strategy_b(o, h, l, c, sl_, ss, np.full(n, 8.0), np.full(n, 30.0), np.full(n, 30.0),
                          sess_id, sess_last, in_skip, CostModel(0, 0), p, strict)


def names(ev):
    return [(b, e) for b, e in ev]


def test_stopout_arms_confirms_fills_and_hits_tp():
    bars = BASE + [(107, 108.5, 106, 107),     # 4: no new extreme -> confirmed, Limit (107 < 108)
                   (107, 108.2, 106, 106.5),   # 5: limit fills at 108; reSL 109 untouched
                   (106, 106.5, 77, 80)]       # 6: TP 78
    trades, funnel, ev = run(bars)
    assert [t["kind"] for t in trades] == ["orig", "re"]
    o, r = trades
    assert o["reason"] == "SL" and o["exit"] == 108 and o["exit_i"] == 3
    assert r["entry"] == 108 and r["entry_i"] == 5 and r["sl"] == 109 and r["tp"] == 78
    assert r["reason"] == "TP" and r["exit_i"] == 6 and np.isclose(r["pnl"], 30)
    assert funnel["armed"] == 1 and funnel["filled"] == 1
    assert names(ev)[:3] == [(3, "armed"), (4, "order_limit"), (5, "filled")]


def test_waits_for_confirmation_after_new_extreme():
    bars = BASE + [(107, 110, 106, 107),       # 4: new extreme 110 -> not confirmed, no order
                   (107, 109, 106, 107),       # 5: confirmed -> order (reSL 110)
                   (107, 108.5, 100, 101),     # 6: fill at 108
                   (101, 101, 77, 78)]         # 7: TP
    trades, funnel, ev = run(bars)
    r = trades[1]
    assert (4, "order_limit") not in ev and (5, "order_limit") in ev
    assert r["entry_i"] == 6 and r["sl"] == 110 and r["reason"] == "TP"


def test_resting_stop_order_pulled_on_new_extreme():
    bars = BASE + [(108.4, 108.6, 108.2, 108.5),   # 4: confirmed, close >= 108 -> Stop order
                   (108.5, 111, 108.3, 110),       # 5: stop at 108 not hit; new extreme 111 -> pulled
                   (110, 110.5, 108.2, 108.4),     # 6: confirmed again -> Stop, reSL 111
                   (108.4, 108.6, 100, 101),       # 7: stop fills at 108
                   (101, 101, 77, 78)]             # 8: TP
    trades, funnel, ev = run(bars)
    assert (4, "order_stop") in ev and (5, "filled") not in ev
    assert not any(b == 5 and e.startswith("order") for b, e in ev)
    assert (6, "order_stop") in ev and (7, "filled") in ev
    r = trades[1]
    assert r["entry"] == 108 and r["sl"] == 111 and r["reason"] == "TP"


def test_sl_first_when_fill_bar_touches_both():
    bars = BASE + [(107, 108.5, 106, 107),     # 4: order
                   (107, 109.5, 77, 80)]       # 5: fills at 108, touches SL 109 AND TP 78 -> SL
    trades, funnel, _ = run(bars)
    r = trades[1]
    assert r["reason"] == "SL" and r["exit"] == 109 and np.isclose(r["pnl"], -1)
    assert funnel["armed"] == 1   # maxRe = 1 -> no second re-entry after the re-entry stop


def test_max_re_allows_chain_when_raised():
    bars = BASE + [(107, 108.5, 106, 107), (107, 109.5, 77, 80)]
    _, funnel, _ = run(bars, params={"max_re": 2})
    assert funnel["armed"] == 2


def test_cancel_on_session_end():
    bars = BASE + [(107, 108.5, 106, 107), (107, 108.2, 106, 106.5), (106, 106.5, 77, 80)]
    n = len(bars) + 3
    sess = [3] * n
    sess[4] = 0                                  # bar 4 is outside the NY session
    trades, funnel, ev = run(bars, sess=sess)
    assert funnel["cx_session"] == 1 and funnel["filled"] == 0
    assert (4, "cx_session") in ev and len(trades) == 1
    # final bar of the session also cancels (here: the stop-out bar itself)
    trades, funnel, ev = run(bars, last=3)
    assert (3, "cx_session") in ev and funnel["filled"] == 0
    # all_sessions mode ignores reSameSess
    trades, funnel, _ = run(bars, sess=sess, strict=False)
    assert funnel["cx_session"] == 0 and funnel["filled"] == 1


def test_cancel_on_fresh_lt_bos_signal():
    bars = BASE + [(107, 108.5, 106, 107),       # 4: fresh short signal -> cx_signal
                   (107, 108.2, 106, 106.5),     # 5: new original entry at open 107
                   (106, 106.5, 70, 75)]         # 6: TP for new original (107 - 30 = 77)
    trades, funnel, ev = run(bars, sig_short_at=(2, 4))
    assert funnel["cx_signal"] == 1 and funnel["filled"] == 0
    assert [t["kind"] for t in trades] == ["orig", "orig"]
    assert trades[1]["signal_i"] == 4 and trades[1]["entry_i"] == 5 and trades[1]["reason"] == "TP"


def test_no_order_in_skip_window_strict_only():
    bars = BASE + [(107, 107.5, 106, 107),       # 4: in skip window -> no order
                   (107, 107.5, 106, 107),       # 5: order
                   (107, 108.2, 106, 106.5),     # 6: fill
                   (106, 106.5, 77, 80)]
    trades, _, ev = run(bars, skip=[4])
    assert not any(b == 4 and e.startswith("order") for b, e in ev)
    assert (5, "order_limit") in ev and trades[1]["entry_i"] == 6


def test_long_mirror():
    bars = [(100, 101, 99, 100)] * 3 + [
        (100, 101, 91, 93),       # 3: long stop-out at 92, extreme 91
        (93, 94, 91.5, 93),       # 4: confirmed, close 93 > 92 -> Limit buy at 92
        (93, 94, 91.8, 93.5),     # 5: fill at 92
        (93.5, 123, 93, 120)]     # 6: TP 122
    trades, funnel, ev = run(bars, sig_short_at=(), sig_long_at=(2,))
    assert trades[0]["dir"] == 1 and trades[0]["reason"] == "SL"
    r = trades[1]
    assert r["dir"] == 1 and r["entry"] == 92 and r["sl"] == 91 and r["tp"] == 122 and r["reason"] == "TP"


# ---------------------------------------------------------------- Pine v4 alignment
def _run_custom(bars, re_tp_dist=None, **params):
    bars = list(bars) + [FLAT] * 3
    a = np.array(bars, dtype=float)
    o, h, l, c = a.T
    n = len(a)
    ss = np.zeros(n, bool)
    ss[2] = True
    rtd = np.full(n, 30.0) if re_tp_dist is None else np.asarray(re_tp_dist[:n], float)
    p = dict(C.STRATEGY_PARAMS, **params)
    last = {1: np.zeros(n, bool), 2: np.zeros(n, bool), 3: np.zeros(n, bool)}
    return run_strategy_b(o, h, l, c, np.zeros(n, bool), ss, np.full(n, 8.0), np.full(n, 30.0), rtd,
                          np.full(n, 3, np.int8), last, np.zeros(n, bool), CostModel(0, 0), p, True)


def test_rearm_keeps_level_and_tp_from_original():
    # 1st re-entry stops out at bar 5; re-arm must reuse reLevel=108 and reTP=78 even though
    # re_tp_dist (e.g. ATR) has changed by then.
    bars = BASE + [(107, 108.5, 106, 107),      # 4 order
                   (107, 109.5, 106, 107),      # 5 fill 108 + SL 109 -> re-arm (ext 109.5)
                   (107, 108.5, 106, 107),      # 6 confirmed -> order
                   (107, 108.2, 106, 106.5),    # 7 fill 108
                   (106, 106.5, 77, 80)]        # 8 TP 78
    rtd = [30.0] * 5 + [99.0] * 20
    trades, funnel, _ = _run_custom(bars, re_tp_dist=rtd, max_re=2)
    re = [t for t in trades if t["kind"] == "re"]
    assert funnel["armed"] == 2 and len(re) == 2
    assert re[0]["tp"] == 78 and re[1]["tp"] == 78 and re[1]["entry"] == 108 and re[1]["reason"] == "TP"


def test_entry_price_level_uses_fill_and_auto_uses_first_tp():
    # signal close 100 but bar 3 opens at 101 -> Original Entry Price = 101 (actual fill);
    # Auto + entry-price level -> TP = 1st trade's TP = 100 - 30 = 70.
    bars = [(100, 101, 99, 100)] * 3 + [
        (101, 109, 99, 107),        # 3 fill 101, SL 108 hit -> arm, ext 109
        (107, 108.5, 100, 102),     # 4 confirmed; close 102 > 101 -> Stop order at 101
        (102, 103, 100, 100.5),     # 5 stop fills at 101
        (100, 100.5, 69, 70)]       # 6 TP 70
    trades, _, ev = _run_custom(bars, re_level_mode="Original Entry Price")
    r = trades[1]
    assert (4, "order_stop") in ev
    assert r["entry"] == 101 and r["tp"] == 70 and r["sl"] == 109 and r["reason"] == "TP"


def test_same_tp_as_first_trade_mode():
    bars = BASE + [(107, 108.5, 106, 107), (107, 108.2, 106, 106.5), (106, 106.5, 69, 75)]
    trades, _, _ = _run_custom(bars, re_tp_mode="Same TP as 1st Trade")
    assert trades[1]["entry"] == 108 and trades[1]["tp"] == 70 and trades[1]["reason"] == "TP"


def test_min_risk_blocks_small_stop_reentries():
    # Base scenario: reRisk = 109 - 108 = 1.0 point.
    bars = BASE + [(107, 108.5, 106, 107), (107, 108.2, 106, 106.5), (106, 106.5, 77, 80)]
    trades, funnel, _ = run(bars, params={"re_min_risk": 1.0})      # 1.0 >= 1.0 -> allowed
    assert funnel["filled"] == 1
    trades, funnel, ev = run(bars, params={"re_min_risk": 1.5})     # too small -> waits, no order
    assert funnel["filled"] == 0 and not any(e.startswith("order") for _, e in ev)
    # per-bar (ATR-style) threshold behaves the same
    a = np.array(list(bars) + [FLAT] * 3, float)
    o, h, l, c = a.T
    n = len(a)
    ss = np.zeros(n, bool); ss[2] = True
    z = {k: np.zeros(n, bool) for k in (1, 2, 3)}
    _, fn, _ = run_strategy_b(o, h, l, c, np.zeros(n, bool), ss, np.full(n, 8.0), np.full(n, 30.0),
                              np.full(n, 30.0), np.full(n, 3, np.int8), z, np.zeros(n, bool),
                              CostModel(0, 0), C.STRATEGY_PARAMS, True, re_min_risk_arr=np.full(n, 2.0))
    assert fn["filled"] == 0
