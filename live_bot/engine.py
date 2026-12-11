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
    Original trades alert as SIGNAL (on the signal bar's close: enter at the next bar's open)
    and ORIG_EXIT; re-entries as ARMED / FILLED / EXIT.
    """
    if len(bars) < 50:
        raise RuntimeError(f"{setup['id']}: only {len(bars)} completed bars")
    idx = bars.index
    tf_min = C.TF_MINUTES[setup["timeframe"]]
    detail: dict = {}
    trades, _ = simulate(setup, frozen, bars, daily, detail)
    sid = setup["id"]
    events = []
    # A signal on the newest closed bar only becomes a trade once the next bar exists, so
    # replay once more with a flat placeholder bar appended and keep just that signal.
    last_sig = _signal_on_last_bar(setup, frozen, bars, daily, tf_min)
    for t, sig_close in [(t, bars["close"].iloc[t["signal_i"]]) for t in trades if t["kind"] == "orig"] + \
            ([last_sig] if last_sig else []):
        sb = _ts(idx[t["signal_i"]])
        events.append({"type": "SIGNAL", "bar": sb, "dir": _dir(t["dir"]), "close": float(sig_close),
                       "sl": t["sl"], "tp": t["tp"], "key": f"{sid}|SIGNAL|{sb}|{t['dir']}"})
        if t.get("reason") in ("TP", "SL") and t["exit_i"] < len(idx):
            ent, ex = _ts(idx[t["entry_i"]]), _ts(idx[t["exit_i"]])
            events.append({"type": "ORIG_EXIT", "bar": ex, "dir": _dir(t["dir"]), "reason": t["reason"],
                           "entry": t["entry"], "exit": t["exit"], "pnl": t["pnl"],
                           "ret_pct": 100 * t["ret"], "entered": ent,
                           "key": f"{sid}|ORIG_EXIT|{ent}|{t['dir']}"})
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
    order = {"ORIG_EXIT": 0, "ARMED": 1, "FILLED": 2, "EXIT": 3, "SIGNAL": 4}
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
    elif open_t:        # original trade running (re-entry arms only if it stops out)
        t = open_t[-1]
        status = {"state": "OPEN ORIGINAL", "dir": _dir(t["dir"]), "entry": t["entry"], "sl": t["sl"],
                  "tp": t["tp"], "since": _ts(idx[t["entry_i"]])}
    elif last_sig:
        t = last_sig[0]
        status = {"state": "SIGNAL", "dir": _dir(t["dir"]), "sl": t["sl"], "tp": t["tp"],
                  "since": _ts(idx[t["signal_i"]])}
    else:
        status = {"state": "FLAT"}
    last = idx[-1]
    return {"last_bar": _ts(last), "last_close": _ts(last + pd.Timedelta(minutes=tf_min)),
            "status": status, "events": events}


def _signal_on_last_bar(setup: dict, frozen: dict, bars: pd.DataFrame, daily: pd.DataFrame,
                        tf_min: int):
    """(original trade, signal close) if the newest closed bar fires a new original trade."""
    n = len(bars)
    last = bars.iloc[-1]
    flat = {k: last["close"] for k in ("open", "high", "low", "close")}
    pad = pd.DataFrame([flat | {c: 0 for c in bars.columns if c not in flat}],
                       index=[bars.index[-1] + pd.Timedelta(minutes=tf_min)])
    trades, _ = simulate(setup, frozen, pd.concat([bars, pad[bars.columns]]), daily)
    hit = [t for t in trades if t["kind"] == "orig" and t["signal_i"] == n - 1]
    return (hit[0], float(last["close"])) if hit else None
