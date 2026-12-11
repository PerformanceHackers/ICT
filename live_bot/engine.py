"""Deterministic replay of Strategy B on completed bars -> status + alertable events."""
from __future__ import annotations

import pandas as pd

import config as C
from run_locked import simulate


def _ts(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dir(d: int) -> str:
    return "LONG" if d == 1 else "SHORT"


def evaluate(setup: dict, frozen: dict, bars: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Replay the setup and describe it.

    Returns {"last_bar", "status", "events"}; events are sorted chronologically, each with a
    stable "key" and "bar" (bar open time, ISO UTC) of the bar on whose close it became known.
    Original trades are tracked (status) but never alerted.
    """
    if len(bars) < 50:
        raise RuntimeError(f"{setup['id']}: only {len(bars)} completed bars")
    idx = bars.index
    tf_min = C.TF_MINUTES[setup["timeframe"]]
    detail: dict = {}
    trades, _ = simulate(setup, frozen, bars, daily, detail)
    sid = setup["id"]
    events = []
    for a in detail["armed"]:
        events.append({"type": "ARMED", "bar": _ts(idx[a["bar"]]), "dir": _dir(a["dir"]),
                       "level": a["level"], "tp": a["tp"], "sl": a["sl"],
                       "after": "original" if a["from_orig"] else "re-entry",
                       "key": f"{sid}|ARMED|{_ts(idx[a['bar']])}|{a['dir']}"})
    for t in trades:
        if t["kind"] != "re":
            continue
        ent = _ts(idx[t["entry_i"]])
        events.append({"type": "FILLED", "bar": ent, "dir": _dir(t["dir"]), "entry": t["entry"],
                       "sl": t["sl"], "tp": t["tp"], "risk": t["risk"],
                       "key": f"{sid}|FILLED|{ent}|{t['dir']}"})
        if t["reason"] in ("TP", "SL"):
            ex = _ts(idx[t["exit_i"]])
            events.append({"type": "EXIT", "bar": ex, "dir": _dir(t["dir"]), "reason": t["reason"],
                           "entry": t["entry"], "exit": t["exit"], "pnl": t["pnl"], "r": t["r"],
                           "ret_pct": 100 * t["ret"], "entered": ent,
                           "key": f"{sid}|EXIT|{ent}|{t['dir']}"})
    order = {"ARMED": 0, "FILLED": 1, "EXIT": 2}
    events.sort(key=lambda e: (e["bar"], order[e["type"]]))

    open_t = [t for t in trades if t["reason"] == "EOD"]
    fin = detail["final"]
    if open_t and open_t[-1]["kind"] == "re":
        t = open_t[-1]
        status = {"state": "OPEN RE-ENTRY", "dir": _dir(t["dir"]), "entry": t["entry"], "sl": t["sl"],
                  "tp": t["tp"], "since": _ts(idx[t["entry_i"]])}
    elif fin["state"] == "armed":
        status = {"state": "ARMED", "dir": _dir(fin["dir"]), "level": fin["level"], "sl": fin["sl"],
                  "tp": fin["tp"], "order": fin["order"], "since": _ts(idx[fin["arm_bar"]])}
    else:
        status = {"state": "FLAT"}
        if open_t:      # original trade running (re-entry arms only if it stops out)
            t = open_t[-1]
            status["original"] = {"dir": _dir(t["dir"]), "entry": t["entry"], "sl": t["sl"],
                                  "tp": t["tp"], "since": _ts(idx[t["entry_i"]])}
    last = idx[-1]
    return {"last_bar": _ts(last), "last_close": _ts(last + pd.Timedelta(minutes=tf_min)),
            "status": status, "events": events}
