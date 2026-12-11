"""Export the per-strategy XLSX report (one tab for Strategy A, one for Strategy B).

    python export_report.py                       # results/all_results.csv -> results/strategy_report.xlsx
    python export_report.py --results results/smoke

Strategy B rows describe its RE-ENTRY trades only (config.B_METRIC_SCOPE).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

COLUMNS = ["Coin", "Ticker", "Timeframe", "Risk Mode", "Session Mode", "Strict Gates", "Basic Screen",
           "Total Trades", "Profitable Trade %", "Profit Factor", "PF before costs", "PF ex Top 3",
           "Net Return %", "Max Drawdown %", "Worst Trade %", "Full Years Won", "Cost per Side %",
           "Bars", "Analysis Timeline", "Failed Gates"]
TF_ORDER = {tf: i for i, tf in enumerate(C.TIMEFRAMES)}


def _int(x) -> int:
    try:
        return 0 if x is None or pd.isna(x) else int(x)
    except (TypeError, ValueError):
        return 0


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return "∞" if x == np.inf else f"{x:.{nd}f}"


def evaluate_gates(r: pd.Series) -> tuple[bool, bool, list[str]]:
    """(strict_pass, basic_pass, failed_gate_descriptions)."""
    g = C.STRICT_GATES
    flag = str(r.get("Sample_Flag", ""))
    if "NO_DATA" in flag or "ERROR" in flag:
        return False, False, ["No data"]
    if "INVALID_SCALE" in flag:
        return False, False, [f"Invalid scale (fixed {C.STRATEGY_PARAMS['sl_buffer']:g}-pt SL "
                              f">= 50% of median price)"]
    n = _int(r.get("Total_Trades"))
    pf, wr = r.get("Profit_Factor"), r.get("Win_Rate_%")
    pfg, pfx = r.get("PF_Gross"), r.get("PF_ex_Top3")
    dd, worst = r.get("Max_Drawdown_%"), r.get("Worst_Trade_%")
    won, fy = _int(r.get("Years_Won")), _int(r.get("Full_Years"))
    gt = lambda v, t: v is not None and not pd.isna(v) and v > t  # noqa: E731

    basic = n > 0 and gt(pf, g["min_pf"]) and gt(wr, g["min_win_rate"])
    failed = []
    if n < g["min_trades"]:
        failed.append(f"Trades {n} < {g['min_trades']}")
    if not gt(pf, g["min_pf"]):
        failed.append(f"PF {_fmt(pf)} <= {g['min_pf']}")
    if not gt(wr, g["min_win_rate"]):
        failed.append(f"Win% {_fmt(wr, 1)} <= {g['min_win_rate']:g}")
    if not gt(pfg, g["min_pf_gross"]):
        failed.append(f"PF before costs {_fmt(pfg)} <= {g['min_pf_gross']}")
    if not gt(pfx, g["min_pf_ex_top3"]):
        failed.append(f"PF ex Top 3 {_fmt(pfx)} <= {g['min_pf_ex_top3']}")
    if n > 0 and dd is not None and not pd.isna(dd) and dd > g["max_drawdown"]:
        failed.append(f"Max DD {dd:.1f}% > {g['max_drawdown']:g}%")
    if n > 0 and worst is not None and not pd.isna(worst) and worst < g["min_worst_trade"]:
        failed.append(f"Worst trade {worst:.1f}% < {g['min_worst_trade']:g}%")
    if fy < g["min_full_years"]:
        failed.append(f"Full years {fy} < {g['min_full_years']}")
    elif won / fy < g["min_years_won_frac"]:
        failed.append(f"Years won {won}/{fy} < {g['min_years_won_frac']:.0%}")
    return len(failed) == 0, basic, failed


def build_tab(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    rows = []
    for _, r in df[df.Strategy == strategy].iterrows():
        strict, basic, failed = evaluate_gates(r)
        start, end, days = r.get("Start_Date"), r.get("End_Date"), r.get("History_Days")
        timeline = f"{start} → {end} ({days:.0f} d)" if isinstance(start, str) and not pd.isna(days) else "n/a"
        n = _int(r.get("Total_Trades"))
        pf = r.get("Profit_Factor")
        rows.append({
            "Coin": C.ASSET_NAMES.get(r["Asset"], r["Asset"]),
            "Ticker": r["Asset"],
            "Timeframe": r["Timeframe"],
            "Risk Mode": r["Risk_Mode"],
            "Session Mode": r["Session_Mode"],
            "Strict Gates": "PASS" if strict else "FAIL",
            "Basic Screen": "PASS" if basic else "FAIL",
            "Total Trades": n,
            "Profitable Trade %": _num(r.get("Win_Rate_%")),
            "Profit Factor": "∞" if pf == np.inf else _num(pf),
            "PF before costs": "∞" if r.get("PF_Gross") == np.inf else _num(r.get("PF_Gross")),
            "PF ex Top 3": "∞" if r.get("PF_ex_Top3") == np.inf else _num(r.get("PF_ex_Top3")),
            "Net Return %": _num(r.get("Net_Return_%")) if n else None,
            "Max Drawdown %": _num(r.get("Max_Drawdown_%")) if n else None,
            "Worst Trade %": _num(r.get("Worst_Trade_%")),
            "Full Years Won": f"{_int(r.get('Years_Won'))}/{_int(r.get('Full_Years'))}",
            "Cost per Side %": _num(r.get("Cost_per_Side_%")),
            "Bars": int(r["Bars"]) if not pd.isna(r.get("Bars")) else None,
            "Analysis Timeline": timeline,
            "Failed Gates": "; ".join(failed) if failed else "—",
            # strict passes, then basic passes, then larger samples first, then PF
            "_s": (not strict, not basic, -n,
                   -(pf if isinstance(pf, float) and np.isfinite(pf) else (99 if pf == np.inf else -1)),
                   r["Asset"], TF_ORDER.get(r["Timeframe"], 9)),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("_s", key=lambda s: s.map(lambda t: t)).drop(columns="_s")
    return out.reindex(columns=COLUMNS)


def gate_definitions() -> pd.DataFrame:
    g = C.STRICT_GATES
    return pd.DataFrame([
        ("Basic Screen", f"Profit Factor > {g['min_pf']} AND Profitable Trade % > {g['min_win_rate']:g}% "
                         "(original screening criteria; invalid-scale runs always fail)"),
        ("Strict Gates", "PASS only if every gate below passes"),
        ("Gate: trades", f"Total Trades >= {g['min_trades']}"),
        ("Gate: profit factor", f"Profit Factor > {g['min_pf']}"),
        ("Gate: win rate", f"Profitable Trade % > {g['min_win_rate']:g}%"),
        ("Gate: PF before costs", f"PF before costs > {g['min_pf_gross']}"),
        ("Gate: PF ex Top 3", f"PF with the 3 best trades removed > {g['min_pf_ex_top3']} (not carried by outliers)"),
        ("Gate: drawdown", f"Max Drawdown % <= {g['max_drawdown']:g}%"),
        ("Gate: worst trade", f"Worst Trade % >= {g['min_worst_trade']:g}%"),
        ("Gate: years", f"At least {g['min_full_years']} full calendar years of data and won "
                        f">= {g['min_years_won_frac']:.0%} of them (compounded return > 0)"),
        ("Strategy B scope", "Strategy B rows use RE-ENTRY trades only; original v4 trades only arm re-entries"),
        ("Strategy B min stop", f"Re-entry SL >= {C.STRATEGY_PARAMS.get('re_min_risk_atr', 0):g} x ATR(14) in "
                                "atr_scaled mode; fixed_points uses Pine reMinRisk = "
                                f"{C.STRATEGY_PARAMS['re_min_risk']:g} pts"),
        ("Profit Factor", "Gross profit / gross loss of per-trade % returns, after costs"),
        ("PF before costs", "Same, with no commission or slippage"),
        ("Net Return %", "Compounded, 1x notional per trade, after costs"),
        ("Max Drawdown %", "Peak-to-trough on closed-trade equity"),
        ("Full Years Won", "Calendar years won / full calendar years covered by the data"),
        ("Cost per Side %", "Commission + slippage per side, as % of price"),
        ("Analysis Timeline", "First bar → last bar (calendar days) for this timeframe"),
        ("∞", "No losing trades"),
    ], columns=["Item", "Definition"])


def write_report(df: pd.DataFrame, path: Path) -> dict:
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    tabs = {}
    if "A_v2" in C.STRATEGIES:
        tabs["Strategy A (v2)"] = build_tab(df, "A_v2")
    if "B_v4" in C.STRATEGIES:
        tabs["Strategy B (v4 Re-entry)"] = build_tab(df, "B_v4")
    tabs["Gate Definitions"] = gate_definitions()
    hdr = PatternFill("solid", fgColor="1F3864")
    green = PatternFill("solid", fgColor="C6EFCE")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    two_dp = {"Profitable Trade %", "Profit Factor", "PF before costs", "PF ex Top 3", "Net Return %",
              "Max Drawdown %", "Worst Trade %", "Cost per Side %"}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, t in tabs.items():
            t.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = hdr
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.row_dimensions[1].height = 32
            ws.freeze_panes = "C2" if name != "Gate Definitions" else "A2"
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            cols = list(t.columns)
            for i, col in enumerate(cols, 1):
                letter = get_column_letter(i)
                sample = [len(str(v)) for v in t[col].head(400).tolist()] or [0]
                cap = 90 if col in ("Failed Gates", "Definition") else 34
                ws.column_dimensions[letter].width = min(max(10, len(col) + 2, max(sample) + 2), cap)
                if col in two_dp:
                    for cell in ws[letter][1:]:
                        cell.number_format = "0.00"
                elif col in ("Total Trades", "Bars"):
                    for cell in ws[letter][1:]:
                        cell.number_format = "#,##0"
            if "Strict Gates" in cols and ws.max_row > 1:
                rng = f"A2:{get_column_letter(ws.max_column)}{ws.max_row}"
                sc = get_column_letter(cols.index("Strict Gates") + 1)
                bc = get_column_letter(cols.index("Basic Screen") + 1)
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f'${sc}2="PASS"'], fill=green,
                                                               stopIfTrue=True))
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f'${bc}2="PASS"'], fill=yellow))
    return {k: v for k, v in tabs.items() if k != "Gate Definitions"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(C.RESULTS_DIR))
    args = ap.parse_args(argv)
    rdir = Path(args.results)
    df = pd.read_csv(rdir / "all_results.csv")
    df = df.replace({"inf": np.inf})
    for c in ("Profit_Factor", "PF_Gross", "PF_ex_Top3"):
        df[c] = pd.to_numeric(df[c], errors="coerce").where(~df[c].astype(str).eq("inf"), np.inf)
    out = rdir / "strategy_report.xlsx"
    tabs = write_report(df, out)
    for name, t in tabs.items():
        print(f"{name:26s} rows={len(t):5d}  strict PASS={int((t['Strict Gates'] == 'PASS').sum()):3d}  "
              f"basic PASS={int((t['Basic Screen'] == 'PASS').sum()):3d}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
