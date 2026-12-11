"""Report metrics (PF before costs, PF ex top 3, worst trade, years won) and gate logic."""
import numpy as np
import pandas as pd

import config as C
from export_report import evaluate_gates
from strategy_common import CostModel, extended_metrics, full_calendar_years, make_trade


def _t(ret_pct, exit_i, costs=CostModel(0, 0)):
    exit_raw = 100 * (1 + ret_pct / 100)
    return make_trade("orig", 1, 0, 1, exit_i, 100.0, exit_raw, 90, 130, 10, "x", costs)


def test_extended_metrics():
    idx = pd.date_range("2022-01-01", "2024-12-31 23:00", freq="1h", tz="UTC")
    y = lambda year: int(np.searchsorted(idx, pd.Timestamp(f"{year}-06-01", tz="UTC")))  # noqa: E731
    trades = [_t(10, y(2022)), _t(-5, y(2022)), _t(30, y(2023)), _t(-4, y(2024)), _t(2, y(2024)),
              _t(20, y(2023))]
    x = extended_metrics(trades, idx)
    assert full_calendar_years(idx) == [2022, 2023, 2024]
    assert x["full_years"] == 3 and x["years_won"] == 2          # 2024: 0.96 * 1.02 < 1
    assert np.isclose(x["worst_trade"], -5)
    # ex top 3 removes +30, +20, +10 -> gains 2 vs losses 9
    assert np.isclose(x["pf_ex_top3"], 2 / 9)
    # costs lower net PF but not the before-costs PF
    costly = [_t(r, 0, CostModel(10, 10)) for r in (10, -5, 30)]
    xc = extended_metrics(costly, idx)
    assert np.isclose(xc["pf_gross"], 40 / 5)


def _row(**kw):
    base = dict(Sample_Flag="OK", Total_Trades=50, Profit_Factor=2.0, **{"Win_Rate_%": 55.0},
                PF_Gross=2.2, PF_ex_Top3=1.5, **{"Max_Drawdown_%": 10.0, "Worst_Trade_%": -3.0},
                Years_Won=3, Full_Years=4)
    base.update(kw)
    return pd.Series(base)


def test_gates():
    assert evaluate_gates(_row())[:2] == (True, True)
    s, b, f = evaluate_gates(_row(Total_Trades=12))
    assert (s, b) == (False, True) and f == ["Trades 12 < 30"]
    s, b, f = evaluate_gates(_row(PF_ex_Top3=0.9, Years_Won=1, **{"Max_Drawdown_%": 45.0}))
    assert not s and b and len(f) == 3
    s, b, f = evaluate_gates(_row(**{"Win_Rate_%": 30.0}))
    assert (s, b) == (False, False)
    s, b, f = evaluate_gates(_row(Sample_Flag="INVALID_SCALE", Total_Trades=0))
    assert (s, b) == (False, False) and f[0].startswith("Invalid scale")
    assert C.STRICT_GATES["min_trades"] == 30
