"""Locked setups: the snapshot runner reproduces the screener exactly (needs cached data)."""
import numpy as np
import pytest

import config as C
from resample import load_bars, load_daily
from run_locked import LOCKED_SETUPS, freeze, run_setup
from run_screener import evaluate_pair


def test_strategy_a_abandoned():
    assert C.STRATEGIES == ["B_v4"]


@pytest.mark.parametrize("setup", LOCKED_SETUPS, ids=[s["id"] for s in LOCKED_SETUPS])
def test_locked_runner_matches_screener(setup):
    asset = C.ASSETS[setup["asset"]]
    bars = load_bars(asset, setup["timeframe"])
    if len(bars) < 10:
        pytest.skip("data not cached")
    frozen = {"strategy_params": dict(C.STRATEGY_PARAMS),
              "sessions_b": {k: list(v) for k, v in C.SESSIONS_B.items()}, "costs": C.COSTS}
    m, log, _ = run_setup(setup, frozen)
    rows = evaluate_pair(bars, load_daily(asset), asset, setup["timeframe"],
                         session_modes=[setup["session_mode"]], risk_modes=[setup["risk_mode"]])
    r = next(x for x in rows if x["Strategy"] == "B_v4")
    assert m["trades"] == r["Total_Trades"] == len(log)
    assert np.isclose(m["pf"], r["Profit_Factor"]) and np.isclose(m["net_return"], r["Net_Return_%"])
    assert (log["Entry Time (UTC)"] > log["Order Placed (UTC)"]).all()


def test_snapshot_guard_enforces_user_rules():
    import copy
    import json
    from run_locked import LOCK_FILE, validate_frozen
    if not LOCK_FILE.exists():
        pytest.skip("no snapshot")
    frozen = json.loads(LOCK_FILE.read_text())
    validate_frozen(frozen)                                     # current snapshot is valid
    assert frozen["sessions_b"]["skip"][2] is False             # 09:00-10:00 trades allowed
    assert frozen["sessions_b"]["london"][2] is True
    for mutate in (lambda f: f["sessions_b"]["skip"].__setitem__(2, True),
                   lambda f: f["sessions_b"]["london"].__setitem__(2, False),
                   lambda f: f.__setitem__("strategy", "B_v4 combined"),
                   lambda f: f["setups"].pop()):
        bad = copy.deepcopy(frozen)
        mutate(bad)
        with pytest.raises(SystemExit):
            validate_frozen(bad)


def test_binance_uses_geo_safe_mirrors():
    """api.binance.com returns HTTP 451 on GitHub's US runners; only the public mirrors are allowed."""
    import pathlib
    import providers.binance_provider as bp
    assert bp.VISION.startswith("https://data.binance.vision/")
    assert bp.REST.startswith("https://data-api.binance.vision/")
    for f in pathlib.Path(".").glob("**/*.py"):
        if ".venv" in f.parts or f.name == "test_locked.py":
            continue
        assert "api.binance.com" not in f.read_text(), f
