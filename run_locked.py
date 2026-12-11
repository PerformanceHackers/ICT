"""Locked Strategy B (v4) setups, scored on ORIGINAL + RE-ENTRY trades.

    python run_locked.py --freeze    # snapshot setups + every parameter + baseline -> locked/locked_setups.json
    python run_locked.py             # rerun the locked setups FROM THE SNAPSHOT, compare to baseline,
                                     # write results/locked_report.xlsx (summary + trade log per setup)

After freezing, normal runs read only the JSON snapshot, so later edits to config.py do not
change the locked setups. Re-freeze deliberately to change them.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

import config as C
from ict_structure import compute_features, entry_signals, session_arrays
from resample import load_bars, load_daily
from strategy_b import run_strategy_b
from strategy_common import CostModel, compute_metrics, extended_metrics, risk_distances

LOCK_FILE = C.ROOT / "locked" / "locked_setups.json"

# Setups chosen by the user on 2026-12-11 from the combined (original + re-entry) full scan.
# GALA 1h and 2Z 30m dropped (their original trades lose money); XAU 15m all_sessions not added
# because it is the same market/timeframe as GOLD_15M (pine_strict, better on every metric).
LOCKED_SETUPS = [
    {"id": "USTECH100_2H", "asset": "USATECH.IDX/USD", "timeframe": "2h",
     "risk_mode": "atr_scaled", "session_mode": "all_sessions"},
    {"id": "JUP_1H", "asset": "JUPUSDT", "timeframe": "1h",
     "risk_mode": "atr_scaled", "session_mode": "pine_strict"},
    {"id": "GOLD_5M", "asset": "XAU/USD", "timeframe": "5m",
     "risk_mode": "fixed_points", "session_mode": "pine_strict"},
    {"id": "SILVER_15M", "asset": "XAG/USD", "timeframe": "15m",
     "risk_mode": "atr_scaled", "session_mode": "pine_strict"},
    {"id": "GOLD_15M", "asset": "XAU/USD", "timeframe": "15m",
     "risk_mode": "fixed_points", "session_mode": "pine_strict"},
]
SCOPE_LABEL = "ORIGINAL + RE-ENTRY trades"
METRIC_KEYS = ["trades", "win_rate", "pf", "pf_gross", "pf_ex_top3", "net_return", "net_points",
               "max_dd", "worst_trade", "expectancy_r", "years_won", "full_years"]


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else ("inf" if np.isinf(x) else float(x))
    if isinstance(x, np.integer):
        return int(x)
    return x


def simulate(setup: dict, frozen: dict, bars: pd.DataFrame, daily: pd.DataFrame,
             detail: dict | None = None) -> tuple[list[dict], dict]:
    """Strategy B on the given bars with the frozen parameters only -> (all trades, funnel).
    Shared by the locked backtest and the live alert bot (live_bot/)."""
    asset = C.ASSETS[setup["asset"]]
    tf, rm, sm = setup["timeframe"], setup["risk_mode"], setup["session_mode"]
    params = frozen["strategy_params"]
    sessions = {k: tuple(v) for k, v in frozen["sessions_b"].items()}
    costs = CostModel(**frozen["costs"][asset["cls"]])
    f = compute_features(bars, daily, asset, C.TF_MINUTES[tf], params)
    sa = session_arrays(bars.index, C.TF_MINUTES[tf], sessions)
    L, S = entry_signals(f, sm, allowed_strict=sa["allowed_strict"])
    sl_d, tp_d = risk_distances(rm, f.c, f.atr, params)
    re_tp_d = np.full(len(f.c), params["re_tp_points"]) if rm == "fixed_points" else tp_d
    mr = params.get("re_min_risk_atr", 0.0)
    min_risk_arr = f.atr * mr if (rm != "fixed_points" and mr > 0) else None
    trades, funnel, _ = run_strategy_b(f.o, f.h, f.l, f.c, L, S, sl_d, tp_d, re_tp_d, sa["sess_id"],
                                       sa["sess_last"], sa["in_skip"], costs, params,
                                       sm == "pine_strict", re_min_risk_arr=min_risk_arr,
                                       detail=detail)
    return trades, funnel


def run_setup(setup: dict, frozen: dict) -> tuple[dict, pd.DataFrame, dict]:
    """Run one locked setup using only the frozen parameters. Returns (metrics, trade_log, info)."""
    asset = C.ASSETS[setup["asset"]]
    tf = setup["timeframe"]
    costs = CostModel(**frozen["costs"][asset["cls"]])
    bars = load_bars(asset, tf)
    if len(bars) < 10:
        raise RuntimeError(f"No cached data for {setup['asset']} {tf}; run fetch_data.py first")
    trades, funnel = simulate(setup, frozen, bars, load_daily(asset))
    m = compute_metrics(trades) | extended_metrics(trades, bars.index)
    m = {k: m[k] for k in METRIC_KEYS} | {f"funnel_{k}": v for k, v in funnel.items()}
    for kind, tag in (("orig", "orig"), ("re", "re")):
        mk = compute_metrics([t for t in trades if t["kind"] == kind])
        m |= {f"{tag}_trades": mk["trades"], f"{tag}_win_rate": mk["win_rate"], f"{tag}_pf": mk["pf"]}
    idx = bars.index
    log = pd.DataFrame([{
        "#": i + 1,
        "Type": "ORIGINAL" if t["kind"] == "orig" else "RE-ENTRY",
        "Direction": "LONG" if t["dir"] == 1 else "SHORT",
        "Order Placed (UTC)": idx[t["signal_i"]],
        "Entry Time (UTC)": idx[t["entry_i"]],
        "Exit Time (UTC)": idx[t["exit_i"]],
        "Entry": t["entry"], "Exit": t["exit"], "Stop Loss": t["sl"], "Take Profit": t["tp"],
        "Risk (pts)": t["risk"], "Exit Reason": t["reason"],
        "PnL (pts)": t["pnl"], "Return %": 100 * t["ret"], "R": t["r"],
    } for i, t in enumerate(trades)])
    for c in ("Order Placed (UTC)", "Entry Time (UTC)", "Exit Time (UTC)"):
        if c in log:
            log[c] = pd.to_datetime(log[c]).dt.tz_localize(None)
    info = {"bars": len(bars), "start": str(idx[0]), "end": str(idx[-1]),
            "cost_per_side_pct": (costs.commission_bps + costs.slippage_bps) / 100}
    return m, log, info


def freeze() -> dict:
    frozen = {
        "locked_on": str(date.today()),
        "strategy": f"B_v4 (ICT LT BoS Reversal v4) — {SCOPE_LABEL}",
        "setups": LOCKED_SETUPS,
        "strategy_params": dict(C.STRATEGY_PARAMS),
        "sessions_b": {k: list(v) for k, v in C.SESSIONS_B.items()},
        "session_tz": C.SESSION_TZ,
        "costs": C.COSTS,
        "data_window": {"fx_crypto_start": C.FX_CRYPTO_START, "end_date": C.END_DATE},
    }
    for s in LOCKED_SETUPS:
        m, _, info = run_setup(s, frozen)
        s["baseline"] = m | info
    LOCK_FILE.parent.mkdir(exist_ok=True)
    LOCK_FILE.write_text(json.dumps(_jsonable(frozen), indent=2))
    return frozen


def load_frozen() -> dict:
    if not LOCK_FILE.exists():
        raise SystemExit(f"{LOCK_FILE} not found — run `python run_locked.py --freeze` first")
    return json.loads(LOCK_FILE.read_text())


def _base(v):
    return np.inf if v == "inf" else (np.nan if v is None else v)


# The user's Strategy B rules; a run fails if the snapshot ever deviates from them.
REQUIRED_SESSIONS_B = {"asia": [1200, 1440, True], "london": [120, 300, True],
                       "ny": [480, 660, True], "skip": [540, 600, False]}
REQUIRED_SETUP_IDS = [s["id"] for s in LOCKED_SETUPS]


def validate_frozen(frozen: dict) -> None:
    """Guard rails: original + re-entry scoring, screenshot sessions, Skip Window 09:00-10:00 OFF."""
    errors = []
    if SCOPE_LABEL not in frozen.get("strategy", ""):
        errors.append(f"snapshot is not scored on {SCOPE_LABEL}")
    if frozen.get("sessions_b") != REQUIRED_SESSIONS_B:
        errors.append(f"sessions differ from the screenshot settings: {frozen.get('sessions_b')}")
    if frozen.get("session_tz") != "America/New_York":
        errors.append(f"session timezone is {frozen.get('session_tz')}, expected America/New_York")
    ids = [s["id"] for s in frozen.get("setups", [])]
    if ids != REQUIRED_SETUP_IDS:
        errors.append(f"locked setups are {ids}, expected {REQUIRED_SETUP_IDS}")
    if errors:
        raise SystemExit("Locked snapshot failed validation:\n  - " + "\n  - ".join(errors))


def run_all(out: Path) -> pd.DataFrame:
    frozen = load_frozen()
    validate_frozen(frozen)
    locked_end = frozen.get("data_window", {}).get("end_date")
    same_window = locked_end == C.END_DATE
    summary, logs = [], {}
    for s in frozen["setups"]:
        m, log, info = run_setup(s, frozen)
        b = s.get("baseline", {})
        drift = [k for k in ("trades", "pf", "net_return") if not np.isclose(
            float(m[k]) if m[k] is not None else np.nan, float(_base(b.get(k))), equal_nan=True)]
        summary.append({
            "Setup": s["id"], "Coin": C.ASSET_NAMES.get(s["asset"], s["asset"]), "Ticker": s["asset"],
            "Timeframe": s["timeframe"], "Risk Mode": s["risk_mode"], "Session Mode": s["session_mode"],
            "Trades": m["trades"], "Original Trades": m["orig_trades"], "Original PF": m["orig_pf"],
            "Re-entry Trades": m["re_trades"], "Re-entry PF": m["re_pf"], "Profitable Trade %": m["win_rate"], "Profit Factor": m["pf"],
            "PF before costs": m["pf_gross"], "PF ex Top 3": m["pf_ex_top3"],
            "Net Return %": m["net_return"], "Net Points": m["net_points"], "Max Drawdown %": m["max_dd"],
            "Worst Trade %": m["worst_trade"], "Expectancy R": m["expectancy_r"],
            "Full Years Won": f"{m['years_won']}/{m['full_years']}",
            "Armed": m["funnel_armed"], "Filled": m["funnel_filled"],
            "Cx Session": m["funnel_cx_session"], "Cx Signal": m["funnel_cx_signal"],
            "Cost per Side %": info["cost_per_side_pct"], "Bars": info["bars"],
            "Analysis Timeline": f"{info['start'][:10]} → {info['end'][:10]}",
            "Baseline PF": _base(b.get("pf")), "Baseline Trades": b.get("trades"),
            "Matches Baseline": ("YES" if not drift else "NO: " + ", ".join(drift)) if same_window
                                else f"N/A (end {C.END_DATE} vs locked {locked_end})",
        })
        logs[s["id"]] = log
    df = pd.DataFrame(summary)
    _write_xlsx(out, df, logs, frozen)
    return df


def _write_xlsx(path: Path, summary: pd.DataFrame, logs: dict, frozen: dict) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    p = frozen["strategy_params"]
    sess = frozen["sessions_b"]
    fmt = lambda v: f"{v[0] // 60:02d}:{v[0] % 60:02d}-{v[1] // 60 % 24:02d}:{v[1] % 60:02d} {'ON' if v[2] else 'OFF'}"  # noqa: E731
    settings = pd.DataFrame([
        ("Locked on", frozen["locked_on"]), ("Strategy", frozen["strategy"]),
        ("Session timezone", frozen["session_tz"]),
        ("Asia", fmt(sess["asia"])), ("London", fmt(sess["london"])), ("New York", fmt(sess["ny"])),
        ("Skip Window", fmt(sess["skip"])),
        ("Daily EMA trend filter", f"EMA{p['ema_len']} of previous completed day"),
        ("fixed_points: SL / TP", f"{p['sl_buffer']:g} / {p['tp_points']:g} points from signal close"),
        ("atr_scaled: SL / TP", f"{p['atr_sl_mult']:g} x ATR{p['atr_len']} / {p['atr_tp_mult']:g} x ATR{p['atr_len']}"),
        ("Re-entry level", p["re_level_mode"]), ("Re-entry TP mode", p["re_tp_mode"]),
        ("Re-entry TP points (fixed)", p["re_tp_points"]), ("Re-entry SL buffer", p["re_sl_buffer"]),
        ("Swing confirmation bars", p["re_confirm"]), ("Max re-entries per setup", p["max_re"]),
        ("Re-entry only in same session", p["re_same_sess"] and "Yes (pine_strict)"),
        ("Min re-entry SL (fixed_points)", f"{p['re_min_risk']:g} points"),
        ("Min re-entry SL (atr_scaled)", f"{p.get('re_min_risk_atr', 0):g} x ATR{p['atr_len']}"),
        ("Re-entry expiry / max risk", f"{p['re_expiry']} bars / {p['re_max_risk']:g} (0 = off)"),
        ("Costs (per side)", "; ".join(f"{k}: {v['commission_bps']:g}+{v['slippage_bps']:g} bps"
                                       for k, v in frozen["costs"].items())),
        ("Data window (FX/crypto)", f"{frozen['data_window']['fx_crypto_start']} → {frozen['data_window']['end_date']}"),
        ("Scope", f"Metrics and trade logs are {SCOPE_LABEL} (Type column)"),
    ], columns=["Setting", "Value"])
    sheets = {"Locked Summary": summary, "Locked Settings": settings} | \
             {f"Trades {k}"[:31]: v for k, v in logs.items()}
    hdr = PatternFill("solid", fgColor="1F3864")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d = d.replace([np.inf, -np.inf], 999.0) if len(d) else d
            d.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = hdr
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.freeze_panes = "A2"
            for i, col in enumerate(d.columns, 1):
                letter = get_column_letter(i)
                width = max([len(str(col))] + [len(str(v)) for v in d[col].head(200).tolist()])
                ws.column_dimensions[letter].width = min(max(10, width + 2), 60)
                if d[col].dtype.kind == "f":
                    for cell in ws[letter][1:]:
                        cell.number_format = "0.00"
                elif d[col].dtype.kind == "M":
                    for cell in ws[letter][1:]:
                        cell.number_format = "yyyy-mm-dd hh:mm"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true", help="(re)create the locked snapshot")
    ap.add_argument("--fail-on-drift", action="store_true",
                    help="exit 1 if results differ from the snapshot on the locked window (CI)")
    args = ap.parse_args(argv)
    if args.freeze:
        validate_frozen(json.loads(json.dumps(_jsonable(freeze()))))
        print(f"Locked {len(LOCKED_SETUPS)} setups -> {LOCK_FILE}")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)   # absent on a fresh checkout / CI runner
    out = C.RESULTS_DIR / "locked_report.xlsx"
    df = run_all(out)
    cols = ["Setup", "Timeframe", "Risk Mode", "Session Mode", "Trades", "Original PF", "Re-entry PF",
            "Profitable Trade %",
            "Profit Factor", "PF ex Top 3", "Net Return %", "Max Drawdown %", "Full Years Won",
            "Matches Baseline"]
    table = tabulate(df[cols], headers="keys", tablefmt="github", showindex=False, floatfmt=".2f")
    print(table)
    md = C.RESULTS_DIR / "locked_summary.md"
    md.write_text(f"## ICT — Strategy B (v4) locked setups — original + re-entry trades\n\n"
                  f"Data end (exclusive): `{C.END_DATE}`. Sessions: Asia 20-00, London 02-05, "
                  f"NY 08-11 (America/New_York); Skip Window 09-10 OFF.\n\n{table}\n")
    print(f"-> {out}")
    if args.fail_on_drift and df["Matches Baseline"].str.startswith("NO").any():
        raise SystemExit("Results drifted from the locked baseline")


if __name__ == "__main__":
    main()
