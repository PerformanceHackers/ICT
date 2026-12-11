"""Skip Window: ON for Strategy A (v2), OFF by default for Strategy B (v4 re-entry)."""
import numpy as np
import pandas as pd

import config as C
from ict_structure import compute_features, entry_signals
from tests.helpers import random_bars


def test_defaults():
    assert C.SKIP_WINDOW_ENABLED["A_v2"] is True
    assert C.SKIP_WINDOW_ENABLED["B_v4"] is False


def test_skip_toggle_only_changes_0900_1000_ny_bars():
    bars = random_bars(n=6000, seed=21, freq="5min", start="2026-03-02 00:00")
    f = compute_features(bars, None, C.ASSETS["SOLUSDT"], 5)
    f.lt_high_broken[:] = True                       # force candidate signals on every bar
    _, s_skip = entry_signals(f, "pine_strict", use_skip=True)
    _, s_noskip = entry_signals(f, "pine_strict", use_skip=False)
    ny = bars.index.tz_convert("America/New_York")
    m = ny.hour * 60 + ny.minute
    in_skip = (m >= 540) & (m < 600)
    assert not s_skip[in_skip].any() and s_noskip[in_skip].all()
    np.testing.assert_array_equal(s_skip[~in_skip], s_noskip[~in_skip])
    # all_sessions is unaffected by the toggle
    a1 = entry_signals(f, "all_sessions", use_skip=True)[1]
    a2 = entry_signals(f, "all_sessions", use_skip=False)[1]
    np.testing.assert_array_equal(a1, a2)


def test_strategy_b_scored_on_reentry_trades_only():
    from run_screener import evaluate_pair
    assert C.B_METRIC_SCOPE == "reentry_only"
    bars = random_bars(n=8000, seed=9, freq="5min", price=100.0)
    rows = evaluate_pair(bars, None, C.ASSETS["SOLUSDT"], "5m", risk_modes=["atr_scaled"])
    for r in (x for x in rows if x["Strategy"] == "B_v4"):
        assert r["Total_Trades"] == r["Re_Trades"]
        assert r["Comb_Trades"] == r["Orig_Trades"] + r["Re_Trades"]
        assert (np.isnan(r["Win_Rate_%"]) and np.isnan(r["Re_Win_%"])) or r["Win_Rate_%"] == r["Re_Win_%"]
        assert r["B_Metric_Scope"] == "reentry_only"


def test_screener_applies_atr_min_risk_to_b_in_atr_mode_only():
    from run_screener import evaluate_pair
    assert C.STRATEGY_PARAMS["re_min_risk_atr"] == 1.0
    bars = random_bars(n=8000, seed=9, freq="5min", price=100.0)
    a = C.ASSETS["SOLUSDT"]
    on = evaluate_pair(bars, None, a, "5m", params=dict(C.STRATEGY_PARAMS, sl_buffer=1.0, tp_points=4.0))
    off = evaluate_pair(bars, None, a, "5m", params=dict(C.STRATEGY_PARAMS, sl_buffer=1.0, tp_points=4.0,
                                                         re_min_risk_atr=0.0))
    key = lambda r: (r["Strategy"], r["Risk_Mode"], r["Session_Mode"])  # noqa: E731
    off_by = {key(r): r for r in off}
    for r in on:
        o = off_by[key(r)]
        if r["Strategy"] == "A_v2" or r["Risk_Mode"] == "fixed_points":
            assert r["Total_Trades"] == o["Total_Trades"]          # untouched
        else:
            assert r["Re_Filled"] <= o["Re_Filled"]                # filter only removes re-entries
    assert any(r["Re_Filled"] < off_by[key(r)]["Re_Filled"] for r in on
               if r["Strategy"] == "B_v4" and r["Risk_Mode"] == "atr_scaled")


def test_strategy_b_sessions_match_screenshot():
    from ict_structure import session_arrays
    s = C.SESSIONS_BY_STRATEGY["B_v4"]
    assert s["asia"] == (1200, 1440, True) and s["london"] == (120, 300, True)
    assert s["ny"] == (480, 660, True) and s["skip"] == (540, 600, False)
    idx = pd.date_range("2026-03-02 00:00", periods=288, freq="5min", tz="America/New_York").tz_convert("UTC")
    m = idx.tz_convert("America/New_York")
    mins = m.hour * 60 + m.minute
    a = session_arrays(idx, 5, C.SESSIONS_BY_STRATEGY["A_v2"])["allowed_strict"]
    b = session_arrays(idx, 5, C.SESSIONS_BY_STRATEGY["B_v4"])
    london = (mins >= 120) & (mins < 300)
    skip = (mins >= 540) & (mins < 600)
    assert b["allowed_strict"][london].all() and not a[london].any()      # London: B on, A off
    assert b["allowed_strict"][skip].all() and not a[skip].any()          # 09-10 NY: B trades, A skips
    assert not b["in_skip"].any()
    expected_b = london | ((mins >= 480) & (mins < 660)) | (mins >= 1200)
    np.testing.assert_array_equal(b["allowed_strict"], expected_b)
    # London re-entries are cancelled on the session's last bar (04:55 NY on 5m)
    assert b["sess_last"][2][list(mins).index(295)]
