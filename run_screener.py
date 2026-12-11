"""Batch screener: every (strategy, risk mode, session mode, asset, timeframe).

    python run_screener.py                       # full universe
    python run_screener.py --smoke               # XAU/USD, SOLUSDT, MAZDOCK.NS -> results/smoke/
    python run_screener.py --symbols INTC,SOLUSDT --timeframes 5m,1h
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from tabulate import tabulate

import config as C
from ict_structure import compute_features, entry_signals, session_arrays
from resample import load_bars, load_daily
from strategy_a import run_strategy_a
from strategy_b import FUNNEL_KEYS, run_strategy_b
from strategy_common import (CostModel, compute_metrics, extended_metrics, fixed_points_invalid,
                             risk_distances)

BASE_COLS = ["Strategy", "Risk_Mode", "Session_Mode", "Asset", "Class", "Timeframe", "Start_Date",
             "End_Date", "Total_Trades", "Win_Rate_%", "Profit_Factor", "Net_Return_%", "Net_Points",
             "Max_Drawdown_%", "Expectancy_R", "Sample_Flag"]
# For B_v4 the headline columns (Total_Trades ... Expectancy_R, Sample_Flag, Pass) describe
# RE-ENTRY trades only (config.B_METRIC_SCOPE). Original and combined stats are reference columns.
B_COLS = ["B_Metric_Scope", "Orig_Trades", "Orig_Win_%", "Orig_PF", "Orig_Net_Return_%",
          "Comb_Trades", "Comb_Win_%", "Comb_PF", "Comb_Net_Return_%",
          "Re_Trades", "Re_Win_%", "Re_PF", "Re_Armed",
          "Re_Filled", "Re_Cx_Session", "Re_Cx_Signal", "Re_Cx_Expiry", "Re_Cx_Wide",
          "Re_Cx_Invalid", "Re_Pending_End"]
EXTRA_COLS = ["PF_Gross", "PF_ex_Top3", "Worst_Trade_%", "Years_Won", "Full_Years",
              "Cost_per_Side_%", "Bars", "History_Days", "Median_Price", "Pass", "Runtime_s"]
ALL_COLS = BASE_COLS + B_COLS + EXTRA_COLS


def _flags(n_trades: int, asset: dict, days: float, invalid: bool, no_data: bool) -> str:
    f = []
    if no_data:
        f.append("NO_DATA")
    if invalid:
        f.append("INVALID_SCALE")
    if not no_data and not invalid:
        if n_trades < C.VERY_LOW_SAMPLE_TRADES:
            f.append("VERY_LOW_SAMPLE")
        elif n_trades < C.LOW_SAMPLE_TRADES:
            f.append("LOW_SAMPLE")
    if asset.get("equity") and days < C.SHORT_HISTORY_DAYS and not no_data:
        f.append("SHORT_HISTORY")
    return "|".join(f) if f else "OK"


def _ext_cols(trades: list[dict], index) -> dict:
    x = extended_metrics(trades, index)
    return {"PF_Gross": x["pf_gross"], "PF_ex_Top3": x["pf_ex_top3"], "Worst_Trade_%": x["worst_trade"],
            "Years_Won": x["years_won"], "Full_Years": x["full_years"]}


def _metric_cols(m: dict) -> dict:
    return {"Total_Trades": m["trades"], "Win_Rate_%": m["win_rate"], "Profit_Factor": m["pf"],
            "Net_Return_%": m["net_return"], "Net_Points": m["net_points"],
            "Max_Drawdown_%": m["max_dd"], "Expectancy_R": m["expectancy_r"]}


def evaluate_pair(bars: pd.DataFrame, daily: pd.DataFrame, asset: dict, tf: str,
                  params: dict | None = None, session_modes=None, risk_modes=None) -> list[dict]:
    """All strategy/mode rows for one (asset, timeframe) given in-memory data."""
    params = params or C.STRATEGY_PARAMS
    session_modes = session_modes or C.SESSION_MODES
    risk_modes = risk_modes or C.RISK_MODES
    t0 = time.time()
    base = {"Asset": asset["symbol"], "Class": asset["cls"], "Timeframe": tf}
    rows = []
    if bars is None or len(bars) < 10:
        for strat in C.STRATEGIES:
            for sm in session_modes:
                for rm in risk_modes:
                    rows.append(base | {"Strategy": strat, "Risk_Mode": rm, "Session_Mode": sm,
                                        "Total_Trades": 0, "Bars": 0 if bars is None else len(bars),
                                        "Sample_Flag": _flags(0, asset, 0, False, True), "Pass": False})
        return rows
    f = compute_features(bars, daily, asset, C.TF_MINUTES[tf], params)
    costs = CostModel.for_class(asset["cls"])
    median_price = float(np.nanmedian(f.c))
    days = (bars.index[-1] - bars.index[0]).total_seconds() / 86400.0
    base |= {"Start_Date": str(bars.index[0].date()), "End_Date": str(bars.index[-1].date()),
             "Bars": len(bars), "History_Days": round(days, 1), "Median_Price": median_price,
             "Cost_per_Side_%": (costs.commission_bps + costs.slippage_bps) / 100.0}
    for sm in session_modes:
        strict = sm == "pine_strict"
        skip_a = C.SKIP_WINDOW_ENABLED.get("A_v2", True)
        sa_b = session_arrays(bars.index, C.TF_MINUTES[tf], C.SESSIONS_BY_STRATEGY["B_v4"])
        sig_long, sig_short = entry_signals(f, sm, use_skip=skip_a)
        # Strategy B: its own session settings (Asia + London + NY, skip window per SESSIONS_B)
        sig_long_b, sig_short_b = entry_signals(f, sm, allowed_strict=sa_b["allowed_strict"])
        in_skip_b = sa_b["in_skip"]
        for rm in risk_modes:
            invalid = rm == "fixed_points" and fixed_points_invalid(median_price, params)
            if invalid:
                for strat in C.STRATEGIES:
                    rows.append(base | {"Strategy": strat, "Risk_Mode": rm, "Session_Mode": sm,
                                        "Total_Trades": 0, "Pass": False,
                                        "Sample_Flag": _flags(0, asset, days, True, False)})
                continue
            sl_d, tp_d = risk_distances(rm, f.c, f.atr, params)
            if "A_v2" in C.STRATEGIES:
                ta0 = time.time()
                ta = run_strategy_a(f.o, f.h, f.l, f.c, sig_long, sig_short, sl_d, tp_d, costs)
                ma = compute_metrics(ta)
                rows.append(base | {"Strategy": "A_v2", "Risk_Mode": rm, "Session_Mode": sm}
                            | _metric_cols(ma) | _ext_cols(ta, bars.index)
                            | {"Runtime_s": round(time.time() - ta0, 2)})
            tb0 = time.time()
            # Pine reTpPoints is its own input (30); ATR/pct modes reuse the scaled TP distance.
            re_tp_d = np.full(len(f.c), params["re_tp_points"]) if rm == "fixed_points" else tp_d
            mr_atr = params.get("re_min_risk_atr", 0.0)
            min_risk_arr = f.atr * mr_atr if (rm != "fixed_points" and mr_atr > 0) else None
            tb, funnel, _ = run_strategy_b(f.o, f.h, f.l, f.c, sig_long_b, sig_short_b, sl_d, tp_d,
                                           re_tp_d, sa_b["sess_id"], sa_b["sess_last"], in_skip_b, costs, params,
                                           strict, re_min_risk_arr=min_risk_arr)
            mc = compute_metrics(tb)
            mo = compute_metrics([t for t in tb if t["kind"] == "orig"])
            mr = compute_metrics([t for t in tb if t["kind"] == "re"])
            mb = mr if C.B_METRIC_SCOPE == "reentry_only" else mc
            rows.append(base | {"Strategy": "B_v4", "Risk_Mode": rm, "Session_Mode": sm}
                        | _metric_cols(mb)
                        | _ext_cols([t for t in tb if t["kind"] == "re"]
                                    if C.B_METRIC_SCOPE == "reentry_only" else tb, bars.index)
                        | {"B_Metric_Scope": C.B_METRIC_SCOPE,
                           "Orig_Trades": mo["trades"], "Orig_Win_%": mo["win_rate"], "Orig_PF": mo["pf"],
                           "Orig_Net_Return_%": mo["net_return"],
                           "Comb_Trades": mc["trades"], "Comb_Win_%": mc["win_rate"], "Comb_PF": mc["pf"],
                           "Comb_Net_Return_%": mc["net_return"],
                           "Re_Trades": mr["trades"], "Re_Win_%": mr["win_rate"], "Re_PF": mr["pf"],
                           "Re_Armed": funnel["armed"], "Re_Filled": funnel["filled"],
                           "Re_Cx_Session": funnel["cx_session"], "Re_Cx_Signal": funnel["cx_signal"],
                           "Re_Cx_Expiry": funnel["cx_expiry"], "Re_Cx_Wide": funnel["cx_wide"],
                           "Re_Cx_Invalid": funnel["cx_invalid"], "Re_Pending_End": funnel["pending_end"],
                           "Runtime_s": round(time.time() - tb0, 2)})
    for r in rows:
        if "Sample_Flag" not in r:
            r["Sample_Flag"] = _flags(r["Total_Trades"], asset, days, False, False)
        pf, wr = r.get("Profit_Factor", np.nan), r.get("Win_Rate_%", np.nan)
        r["Pass"] = bool(r["Total_Trades"] > 0 and "INVALID_SCALE" not in r["Sample_Flag"]
                         and pf is not None and pf > C.PASS_MIN_PF
                         and wr is not None and wr > C.PASS_MIN_WIN_RATE)
    return rows


def run_pair(task: tuple[str, str]) -> tuple[list[dict], dict, float]:
    symbol, tf = task
    t0 = time.time()
    asset = C.ASSETS[symbol]
    try:
        bars = load_bars(asset, tf)
        daily = load_daily(asset)
        rows = evaluate_pair(bars, daily, asset, tf)
        cov = {"Asset": symbol, "Class": asset["cls"], "Timeframe": tf, "Bars": len(bars),
               "Start": str(bars.index[0]) if len(bars) else None,
               "End": str(bars.index[-1]) if len(bars) else None,
               "Daily_Bars": len(daily),
               "Daily_Start": str(daily.index[0].date()) if len(daily) else None}
    except Exception as exc:  # noqa: BLE001
        rows = [{"Asset": symbol, "Class": asset["cls"], "Timeframe": tf, "Strategy": s,
                 "Sample_Flag": f"ERROR:{type(exc).__name__}:{exc}", "Total_Trades": 0, "Pass": False}
                for s in C.STRATEGIES]
        cov = {"Asset": symbol, "Timeframe": tf, "Error": str(exc)}
    return rows, cov, time.time() - t0


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["Risk_Mode", "Session_Mode", "Asset", "Class", "Timeframe"]
    m = ["Total_Trades", "Win_Rate_%", "Profit_Factor", "Net_Return_%", "Max_Drawdown_%",
         "Expectancy_R", "Sample_Flag"]
    a = df[df.Strategy == "A_v2"][keys + m].rename(columns={c: f"A_{c}" for c in m})
    # B_* headline = B's re-entry trades only (B_METRIC_SCOPE); combined kept for reference.
    b = df[df.Strategy == "B_v4"][keys + m + ["Re_Armed", "Re_Filled", "Orig_Trades", "Comb_Trades",
                                             "Comb_Win_%", "Comb_PF", "Comb_Net_Return_%"]]
    b = b.rename(columns={c: f"B_{c}" for c in m})
    out = a.merge(b, on=keys, how="outer")
    for c in ["Total_Trades", "Win_Rate_%", "Profit_Factor", "Net_Return_%", "Max_Drawdown_%", "Expectancy_R"]:
        out[f"Delta_{c}"] = out[f"B_{c}"] - out[f"A_{c}"]

    def verdict(r):
        if "INVALID_SCALE" in str(r["A_Sample_Flag"]):
            return "INVALID_SCALE"
        if "NO_DATA" in str(r["A_Sample_Flag"]) or "ERROR" in str(r["A_Sample_Flag"]):
            return "NO_DATA"
        if (r["A_Total_Trades"] or 0) == 0 and (r["B_Total_Trades"] or 0) == 0:
            return "NO_TRADES"
        if (r["B_Total_Trades"] or 0) == 0:
            return "NO_REENTRIES"
        dn = r["Delta_Net_Return_%"]
        dpf = r["Delta_Profit_Factor"]
        if dn > 0 and (pd.isna(dpf) or dpf >= 0):
            return "B_RE_BETTER"
        if dn < 0 and (pd.isna(dpf) or dpf <= 0):
            return "B_RE_WORSE"
        return "MIXED"
    out["Verdict"] = out.apply(verdict, axis=1)
    return out.sort_values(["Verdict", "Delta_Net_Return_%"], ascending=[True, False])


def coverage_table(cov_rows: list[dict]) -> pd.DataFrame:
    tf = pd.DataFrame(cov_rows)
    tf.insert(0, "Level", "timeframe")
    fetch_rows = []
    for a in C.ASSETS.values():
        mf = C.DATA_DIR / a["key"] / "meta.json"
        if not mf.exists():
            fetch_rows.append({"Level": "fetch", "Asset": a["symbol"], "Class": a["cls"],
                               "Error": "not fetched"})
            continue
        meta = json.loads(mf.read_text())
        for iv, info in meta.get("intervals", {}).items():
            fetch_rows.append({"Level": "fetch", "Asset": a["symbol"], "Class": a["cls"],
                               "Timeframe": f"base:{iv}", "Bars": info.get("bars"),
                               "Start": info.get("start"), "End": info.get("end"),
                               "Provider": meta.get("provider"), "Instrument": meta.get("instrument"),
                               "N_Gaps": info.get("n_gaps"), "Max_Gap_Hours": info.get("max_gap_hours"),
                               "Note": info.get("note")})
        if meta.get("errors"):
            fetch_rows.append({"Level": "fetch", "Asset": a["symbol"], "Class": a["cls"],
                               "Error": "; ".join(meta["errors"])})
    return pd.concat([pd.DataFrame(fetch_rows), tf], ignore_index=True)


def write_excel(path, sheets: dict[str, pd.DataFrame]) -> None:
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            d = df.replace([np.inf, -np.inf], 999.0)
            d.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            hdr_fill = PatternFill("solid", fgColor="1F3864")
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = hdr_fill
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.freeze_panes = "A2"
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(d.columns, 1):
                letter = get_column_letter(i)
                width = max(len(str(col)), *(len(str(v)) for v in d[col].head(300).tolist())) if len(d) else len(col)
                ws.column_dimensions[letter].width = min(max(9, width + 2), 45)
                if d[col].dtype.kind == "f":
                    for cell in ws[letter][1:]:
                        cell.number_format = "0.00"
            last = get_column_letter(ws.max_column)
            rng = f"A2:{last}{max(2, ws.max_row)}"
            green = PatternFill("solid", fgColor="E2EFDA")
            red = PatternFill("solid", fgColor="FCE4D6")
            cols = list(d.columns)
            if "Pass" in cols:
                pc = get_column_letter(cols.index("Pass") + 1)
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f"${pc}2=TRUE"], fill=green))
            if "Verdict" in cols:
                vc = get_column_letter(cols.index("Verdict") + 1)
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f'${vc}2="B_RE_BETTER"'], fill=green))
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f'${vc}2="B_RE_WORSE"'], fill=red))


def print_summary(passed: pd.DataFrame, top: int = 15) -> None:
    cols = ["Risk_Mode", "Session_Mode", "Asset", "Timeframe", "Total_Trades", "Win_Rate_%",
            "Profit_Factor", "Net_Return_%", "Max_Drawdown_%", "Expectancy_R", "Sample_Flag"]
    for strat in C.STRATEGIES:
        sub = passed[(passed.Strategy == strat) & ~passed.Sample_Flag.str.contains("VERY_LOW_SAMPLE")]
        label = f"{strat} [re-entry trades only]" if strat == "B_v4" and C.B_METRIC_SCOPE == "reentry_only" else strat
        print(f"\n=== Top passing setups — {label} (PF > {C.PASS_MIN_PF}, WR > {C.PASS_MIN_WIN_RATE}%, "
              f">= {C.VERY_LOW_SAMPLE_TRADES} trades) — {len(sub)} rows ===")
        if len(sub) == 0:
            print("  (none)")
            continue
        print(tabulate(sub[cols].head(top), headers="keys", tablefmt="github", showindex=False,
                       floatfmt=".2f"))


def main(argv=None):
    from fetch_data import select_assets
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols")
    ap.add_argument("--only-class")
    ap.add_argument("--timeframes", default=",".join(C.TIMEFRAMES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    if args.smoke:
        args.symbols = ",".join(C.SMOKE_ASSETS)
    assets = select_assets(args.symbols, args.only_class)
    tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    out_dir = (C.RESULTS_DIR / "smoke") if args.smoke and not args.out else \
        (C.RESULTS_DIR if not args.out else C.ROOT / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Heaviest tasks (long 1m histories) first for better load balancing.
    weight = {"1m": 7, "5m": 6, "15m": 5, "30m": 4, "1h": 3, "2h": 2, "4h": 1}
    tasks = sorted([(a["symbol"], tf) for a in assets for tf in tfs],
                   key=lambda t: (-(0 if C.ASSETS[t[0]].get("equity") else 10) - weight[t[1]], t[0]))
    print(f"Screening {len(assets)} assets x {len(tfs)} timeframes = {len(tasks)} pairs "
          f"x {len(C.STRATEGIES)} strategies x {len(C.RISK_MODES)} risk x {len(C.SESSION_MODES)} "
          f"session modes = {len(tasks) * len(C.STRATEGIES) * len(C.RISK_MODES) * len(C.SESSION_MODES)} runs  (workers={args.workers})")
    t0 = time.time()
    rows, cov = [], []
    ctx = get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for k, (r, c, dt) in enumerate(pool.imap_unordered(run_pair, tasks), 1):
            rows.extend(r)
            cov.append(c | {"Runtime_s": round(dt, 1)})
            print(f"  [{k:4d}/{len(tasks)}] {c['Asset']:16s} {c['Timeframe']:>3s} "
                  f"bars={c.get('Bars', 0):>8}  {dt:6.1f}s  elapsed {time.time() - t0:7.0f}s", flush=True)

    df = pd.DataFrame(rows).reindex(columns=ALL_COLS)
    df = df.sort_values(["Strategy", "Risk_Mode", "Session_Mode", "Class", "Asset", "Timeframe"])
    df.to_csv(out_dir / "all_results.csv", index=False)

    passed = df[df.Pass.fillna(False).astype(bool) & ~df.Sample_Flag.astype(str).str.contains("INVALID_SCALE")]
    passed = passed.sort_values(["Profit_Factor", "Expectancy_R"], ascending=False)
    passed.to_csv(out_dir / "passed_results.csv", index=False)

    covdf = coverage_table(cov)
    sheets = {"Passed_Summary": passed}
    comp = None
    if {"A_v2", "B_v4"} <= set(C.STRATEGIES):
        comp = comparison_table(df)
        comp.to_csv(out_dir / "strategy_a_vs_b_comparison.csv", index=False)
        sheets["A_vs_B_Comparison"] = comp
    else:   # Strategy A abandoned: drop the stale A-vs-B file from earlier runs
        (out_dir / "strategy_a_vs_b_comparison.csv").unlink(missing_ok=True)
    write_excel(out_dir / "screener_report.xlsx", sheets | {"All_Results": df, "Data_Coverage_Log": covdf})

    from export_report import write_report
    write_report(df, out_dir / "strategy_report.xlsx")
    print(f"\nDone in {time.time() - t0:.0f}s. {len(df)} rows, {len(passed)} passed. Outputs in {out_dir}/")
    if comp is not None:
        print("Verdicts (B re-entry trades vs A):", comp.Verdict.value_counts().to_dict())
    print_summary(passed)


if __name__ == "__main__":
    main()
