"""Sweep Strategy B's minimum re-entry SL distance (Pine `reMinRisk`), re-entry trades only.

fixed_points mode: reMinRisk in price points (Pine semantics).
atr_scaled mode:   reMinRisk = k * ATR(14) at the bar the order would be placed.

    python sweep_reminrisk.py                    # full universe -> results/reminrisk_sweep*.csv
    python sweep_reminrisk.py --symbols SOLUSDT,XAU/USD
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from tabulate import tabulate

import config as C
from ict_structure import compute_features, entry_signals, session_arrays
from resample import load_bars, load_daily
from strategy_b import run_strategy_b
from strategy_common import CostModel, compute_metrics, fixed_points_invalid, risk_distances

FIXED_POINTS_GRID = [0.0, 1.0, 2.0, 4.0, 8.0]      # points
ATR_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]         # x ATR(14)


def _pool_stats(trades: list[dict]) -> dict:
    ret = np.array([t["ret"] for t in trades]) if trades else np.array([])
    r = np.array([t["r"] for t in trades]) if trades else np.array([])
    return {"gp": float(ret[ret > 0].sum()), "gl": float(-ret[ret < 0].sum()),
            "wins": int((np.array([t["pnl"] for t in trades]) > 0).sum()) if trades else 0,
            "sum_r": float(np.nansum(r)), "tiny_risk": int(np.sum(
                np.array([t["risk"] / t["entry"] for t in trades]) < 0.001)) if trades else 0}


def sweep_pair(task):
    symbol, tf = task
    asset = C.ASSETS[symbol]
    p = C.STRATEGY_PARAMS
    rows = []
    try:
        bars = load_bars(asset, tf)
        if len(bars) < 10:
            return rows
        f = compute_features(bars, load_daily(asset), asset, C.TF_MINUTES[tf], p)
    except Exception as exc:  # noqa: BLE001
        return [{"Asset": symbol, "Timeframe": tf, "Error": str(exc)}]
    costs = CostModel.for_class(asset["cls"])
    median_price = float(np.nanmedian(f.c))
    days = (bars.index[-1] - bars.index[0]).total_seconds() / 86400
    sa_b = session_arrays(bars.index, C.TF_MINUTES[tf], C.SESSIONS_BY_STRATEGY["B_v4"])
    for sm in C.SESSION_MODES:
        L, S = entry_signals(f, sm, allowed_strict=sa_b["allowed_strict"])
        in_skip = sa_b["in_skip"]
        strict = sm == "pine_strict"
        for rm in C.RISK_MODES:
            if rm == "fixed_points" and fixed_points_invalid(median_price, p):
                continue
            sl_d, tp_d = risk_distances(rm, f.c, f.atr, p)
            re_tp_d = np.full(len(f.c), p["re_tp_points"]) if rm == "fixed_points" else tp_d
            grid = FIXED_POINTS_GRID if rm == "fixed_points" else ATR_GRID
            for g in grid:
                if rm == "fixed_points":
                    params, arr, label = dict(p, re_min_risk=g), None, f"{g:g} pts"
                else:
                    params, arr, label = p, f.atr * g, f"{g:g} x ATR"
                tb, fn, _ = run_strategy_b(f.o, f.h, f.l, f.c, L, S, sl_d, tp_d, re_tp_d, sa_b["sess_id"],
                                           sa_b["sess_last"], in_skip, costs, params, strict,
                                           re_min_risk_arr=arr)
                re = [t for t in tb if t["kind"] == "re"]
                m = compute_metrics(re)
                mc = compute_metrics(tb)
                rows.append({"Risk_Mode": rm, "Session_Mode": sm, "Asset": symbol, "Class": asset["cls"],
                             "Timeframe": tf, "Min_Risk": label, "Min_Risk_Value": g,
                             "History_Days": round(days, 1),
                             "Re_Trades": m["trades"], "Re_Win_%": m["win_rate"], "Re_PF": m["pf"],
                             "Re_Net_Return_%": m["net_return"], "Re_Max_DD_%": m["max_dd"],
                             "Re_Expectancy_R": m["expectancy_r"], "Re_Armed": fn["armed"],
                             "Re_Filled": fn["filled"], "Comb_Trades": mc["trades"], "Comb_PF": mc["pf"],
                             "Comb_Net_Return_%": mc["net_return"], **_pool_stats(re)})
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (rm, sm, lab, val), g in df.groupby(["Risk_Mode", "Session_Mode", "Min_Risk", "Min_Risk_Value"]):
        n = g.Re_Trades.sum()
        robust = g[g.Re_Trades >= C.LOW_SAMPLE_TRADES]
        mid = g[g.Re_Trades >= C.VERY_LOW_SAMPLE_TRADES]
        out.append({
            "Risk_Mode": rm, "Session_Mode": sm, "Min_Risk": lab, "_v": val,
            "Re_Trades": int(n), "Fill_Rate_%": 100 * g.Re_Filled.sum() / max(1, g.Re_Armed.sum()),
            "Pooled_Win_%": 100 * g.wins.sum() / n if n else np.nan,
            "Pooled_PF": g.gp.sum() / g.gl.sum() if g.gl.sum() > 0 else np.nan,
            "Pooled_Exp_R": g.sum_r.sum() / n if n else np.nan,
            "Tiny_Risk_Trades_%": 100 * g.tiny_risk.sum() / n if n else np.nan,
            "Median_PF(>=10tr)": mid.Re_PF.replace(np.inf, np.nan).median(),
            "Runs_Net>0_%(>=10tr)": 100 * (mid["Re_Net_Return_%"] > 0).mean() if len(mid) else np.nan,
            "Runs>=30tr": len(robust),
            "PF>1.5(>=30tr)": int((robust.Re_PF > C.PASS_MIN_PF).sum()),
            "Pass(>=30tr)": int(((robust.Re_PF > C.PASS_MIN_PF) &
                                 (robust["Re_Win_%"] > C.PASS_MIN_WIN_RATE)).sum()),
            "Pass(>=10tr)": int(((mid.Re_PF > C.PASS_MIN_PF) &
                                 (mid["Re_Win_%"] > C.PASS_MIN_WIN_RATE)).sum()),
        })
    s = pd.DataFrame(out).sort_values(["Risk_Mode", "Session_Mode", "_v"]).drop(columns="_v")
    return s


def main(argv=None):
    from fetch_data import select_assets
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols")
    ap.add_argument("--only-class")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    assets = select_assets(args.symbols, args.only_class)
    tasks = [(a["symbol"], tf) for a in assets for tf in C.TIMEFRAMES]
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(sweep_pair, tasks):
            rows.extend(r)
    df = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS_DIR / "reminrisk_sweep_runs.csv", index=False)
    s = summarize(df)
    s.to_csv(C.RESULTS_DIR / "reminrisk_sweep_summary.csv", index=False)
    print(f"{len(tasks)} pairs, {len(df)} runs in {time.time() - t0:.0f}s\n")
    print(tabulate(s, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))


if __name__ == "__main__":
    main()
