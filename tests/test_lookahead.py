"""1. Zero look-ahead: truncating future bars never changes anything up to the cutoff."""
import numpy as np
import pytest

import config as C
from ict_structure import compute_features, compute_structure, entry_signals
from strategy_a import run_strategy_a
from strategy_b import run_strategy_b
from strategy_common import CostModel, risk_distances
from tests.helpers import daily_from, random_bars

ASSET = C.ASSETS["SOLUSDT"]
CUTS = [400, 1111, 2345, 3999]


@pytest.fixture(scope="module")
def data():
    bars = random_bars(n=5000, seed=11)
    # sprinkle a structural trend change so EMA filter flips both ways
    return bars, daily_from(random_bars(n=5000, seed=3, freq="1D", start="2025-06-01"))


def test_structure_truncation_identical(data):
    bars, _ = data
    h, l, c = (bars[k].to_numpy() for k in ("high", "low", "close"))
    full = compute_structure(h, l, c)
    assert full["lt_high_broken"].sum() > 5 and full["lt_low_broken"].sum() > 5
    for k in CUTS:
        tr = compute_structure(h[:k], l[:k], c[:k])
        for key in full:
            np.testing.assert_array_equal(full[key][:k], tr[key], err_msg=f"{key} cut={k}")


def test_features_and_signals_truncation_identical(data):
    bars, daily = data
    f_full = compute_features(bars, daily, ASSET, 5)
    for sm in C.SESSION_MODES:
        L, S = entry_signals(f_full, sm)
        for k in CUTS:
            f_tr = compute_features(bars.iloc[:k], daily, ASSET, 5)
            l2, s2 = entry_signals(f_tr, sm)
            np.testing.assert_array_equal(L[:k], l2)
            np.testing.assert_array_equal(S[:k], s2)
            np.testing.assert_allclose(f_full.atr[:k], f_tr.atr, equal_nan=True)
            np.testing.assert_allclose(f_full.daily_ema[:k], f_tr.daily_ema, equal_nan=True)


def _closed_before(trades, k):
    return [t for t in trades if t["exit_i"] < k - 1 and t["reason"] != "EOD"]


@pytest.mark.parametrize("risk_mode", ["fixed_points", "atr_scaled"])
@pytest.mark.parametrize("session_mode", ["pine_strict", "all_sessions"])
def test_strategies_truncation_identical(data, risk_mode, session_mode):
    bars, daily = data
    params = dict(C.STRATEGY_PARAMS, sl_buffer=1.5, tp_points=5.0)   # scale to ~100 price
    costs = CostModel(1.0, 1.0)
    f = compute_features(bars, daily, ASSET, 5)
    L, S = entry_signals(f, session_mode)
    sl, tp = risk_distances(risk_mode, f.c, f.atr, params)
    strict = session_mode == "pine_strict"
    ta = run_strategy_a(f.o, f.h, f.l, f.c, L, S, sl, tp, costs)
    tb, _, ev = run_strategy_b(f.o, f.h, f.l, f.c, L, S, sl, tp, tp, f.sess_id, f.sess_last,
                               f.in_skip, costs, params, strict)
    assert len(ta) > 3
    for k in CUTS:
        cut = lambda a: a[:k]  # noqa: E731
        ta_k = run_strategy_a(cut(f.o), cut(f.h), cut(f.l), cut(f.c), cut(L), cut(S), cut(sl), cut(tp), costs)
        tb_k, _, ev_k = run_strategy_b(cut(f.o), cut(f.h), cut(f.l), cut(f.c), cut(L), cut(S), cut(sl),
                                       cut(tp), cut(tp), cut(f.sess_id),
                                       {s: cut(v) for s, v in f.sess_last.items()}, cut(f.in_skip),
                                       costs, params, strict)
        assert _closed_before(ta, k) == _closed_before(ta_k, k)
        assert _closed_before(tb, k) == _closed_before(tb_k, k)
        assert [e for e in ev if e[0] < k - 1] == [e for e in ev_k if e[0] < k - 1]
        # every fill happens strictly after its signal bar
        for t in ta + tb:
            assert t["entry_i"] > t["signal_i"] or t["kind"] == "re"
            assert t["exit_i"] >= t["entry_i"]
