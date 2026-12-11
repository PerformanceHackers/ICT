"""The bar-by-bar engine used for the Pine script reproduces the locked backtest exactly."""
import numpy as np
import pytest

import config as C
from ict_structure import compute_features, entry_signals, session_arrays
from pine.barwise_reference import run_barwise
from resample import load_bars, load_daily
from run_locked import LOCKED_SETUPS, load_frozen, simulate
from strategy_common import risk_distances


@pytest.mark.parametrize("sid", [s["id"] for s in LOCKED_SETUPS])
def test_barwise_engine_matches_locked_backtest(sid):
    fr = load_frozen()
    s = next(x for x in fr["setups"] if x["id"] == sid)
    a = C.ASSETS[s["asset"]]
    bars, daily = load_bars(a, s["timeframe"]), load_daily(a)
    if len(bars) < 1000:
        pytest.skip("data not cached")
    p = fr["strategy_params"]
    tf_min = C.TF_MINUTES[s["timeframe"]]
    sessions = {k: tuple(v) for k, v in fr["sessions_b"].items()}
    f = compute_features(bars, daily, a, tf_min, p)
    sa = session_arrays(bars.index, tf_min, sessions)
    L, S = entry_signals(f, s["session_mode"], allowed_strict=sa["allowed_strict"])
    rm = s["risk_mode"]
    sl_d, tp_d = risk_distances(rm, f.c, f.atr, p)
    re_tp_d = np.full(len(f.c), p["re_tp_points"]) if rm == "fixed_points" else tp_d
    mra = f.atr * p["re_min_risk_atr"] if rm != "fixed_points" else None
    cost = fr["costs"][a["cls"]]
    got = run_barwise(f.o, f.h, f.l, f.c, L, S, sl_d, tp_d, re_tp_d, sa["sess_id"], sa["sess_last"],
                      sa["in_skip"], cost["commission_bps"], cost["slippage_bps"], p,
                      s["session_mode"] == "pine_strict", mra)
    ref, _ = simulate(s, fr, bars, daily)
    ref = [t for t in ref if t["reason"] != "EOD"]          # open at the end of data
    key = lambda t: (t["kind"], t["dir"], t["entry_i"], t["exit_i"], t["reason"])  # noqa: E731
    assert [key(t) for t in got] == [key(t) for t in ref]
    assert np.allclose([t["pnl"] for t in got], [t["pnl"] for t in ref])
    assert sum(t["kind"] == "re" for t in got) == sum(t["kind"] == "re" for t in ref)
    assert len(got) > 20
