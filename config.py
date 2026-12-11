"""Central configuration: asset universe, data windows, costs, strategy params, modes."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

# ---------------------------------------------------------------------------
# Data windows
# ---------------------------------------------------------------------------
# All data is cut so that the last *session date* is strictly before END_DATE
# (exchange-local date for equities, UTC date for FX/metals/crypto). That keeps
# only fully completed sessions/days.
LOCKED_END_DATE = "2026-12-10"      # window the locked setups were frozen on
# Override with env BACKTEST_END_DATE=YYYY-MM-DD (exclusive) for a rolling run, e.g. in CI.
END_DATE = os.environ.get("BACKTEST_END_DATE", "").strip() or LOCKED_END_DATE
if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", END_DATE):
    raise ValueError(f"BACKTEST_END_DATE must be YYYY-MM-DD, got {END_DATE!r}")
FX_CRYPTO_START = "2021-12-10"          # 5y window for Dukascopy + Binance 1m
DAILY_WARMUP_START = "2021-06-01"       # >=100 days pre-history for Daily EMA50

TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "2h", "4h"]
TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}

# Which cached base interval each timeframe is built from.
EQUITY_TF_SOURCE = {"1m": "1m", "5m": "5m", "15m": "5m", "30m": "5m",
                    "1h": "1h", "2h": "1h", "4h": "1h"}
UTC_TF_SOURCE = {tf: "1m" for tf in TIMEFRAMES}

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------
US_STOCKS = ["MUFG", "SONY", "TSM", "INTC", "FLNC", "SYM", "PANW", "PLTR", "RKLB", "NIO"]
# SPCX verified valid on yfinance on 2026-12-10 (daily history from 2026-06-12).
# Anthropic is private and therefore excluded.
INCLUDE_SPCX = True

NSE_STOCKS = ["OLAELEC.NS", "SUZLON.NS", "TATAELXSI.NS", "HAL.NS", "MAZDOCK.NS", "ONGC.NS",
              "TATAPOWER.NS", "DIVISLAB.NS", "MARUTI.NS", "FORTIS.NS", "APOLLOHOSP.NS"]

# display symbol -> (asset class, candidate dukascopy_python.instruments attribute names,
#                    yfinance fallback ticker or None)
DUKASCOPY_ASSETS = {
    "EUR/GBP": ("FOREX", ["I_EUR_GBP"], None),
    "XAU/USD": ("METAL", ["I_XAU_USD"], None),
    "XAG/USD": ("METAL", ["I_XAG_USD"], None),
    "DOLLAR.IDX/USD": ("INDEX_CFD", ["I_DOLLAR_IDX_USD"], None),
    # Dukascopy's actual name is USATECH.IDX/USD; USA.TECH variant kept as a candidate.
    "USATECH.IDX/USD": ("INDEX_CFD", ["I_USATECH_IDX_USD", "I_USA_TECH_IDX_USD"], "NQ=F"),
}

CRYPTO = ["SOLUSDT", "BNBUSDT", "XRPUSDT", "LINKUSDT", "2ZUSDT", "ILVUSDT", "NEIROUSDT", "DGBUSDT",
          "PEPEUSDT", "BONKUSDT", "APEUSDT", "ONEUSDT", "ATOMUSDT", "ETHFIUSDT", "DOTUSDT",
          "FLOKIUSDT", "LUNCUSDT", "DOGSUSDT", "1000SATSUSDT", "XECUSDT", "JUPUSDT", "ENJUSDT",
          "BOMEUSDT", "GRTUSDT", "SHIBUSDT", "GALAUSDT", "DOGEUSDT", "SANDUSDT", "WOOUSDT"]


def sym_key(symbol: str) -> str:
    """Filesystem-safe key for a symbol (XAU/USD -> XAU_USD, HAL.NS -> HAL_NS)."""
    return symbol.replace("/", "_").replace(".", "_").replace("=", "_")


def _build_assets() -> dict[str, dict]:
    assets: dict[str, dict] = {}
    us = US_STOCKS + (["SPCX"] if INCLUDE_SPCX else [])
    for s in us:
        assets[s] = dict(symbol=s, cls="US_STOCK", provider="yfinance", provider_symbol=s,
                         tz="America/New_York", session_open="09:30", session_close="16:00",
                         base_intervals=["1m", "5m", "1h"], equity=True)
    for s in NSE_STOCKS:
        assets[s] = dict(symbol=s, cls="NSE_STOCK", provider="yfinance", provider_symbol=s,
                         tz="Asia/Kolkata", session_open="09:15", session_close="15:30",
                         base_intervals=["1m", "5m", "1h"], equity=True)
    for s, (cls, cands, fb) in DUKASCOPY_ASSETS.items():
        assets[s] = dict(symbol=s, cls=cls, provider="dukascopy", provider_symbol=cands,
                         fallback_yf=fb, tz="UTC", session_open=None, session_close=None,
                         base_intervals=["1m"], equity=False)
    for s in CRYPTO:
        assets[s] = dict(symbol=s, cls="CRYPTO", provider="binance", provider_symbol=s,
                         tz="UTC", session_open=None, session_close=None,
                         base_intervals=["1m"], equity=False)
    for a in assets.values():
        a["key"] = sym_key(a["symbol"])
    return assets


ASSETS = _build_assets()

CLASS_ALIASES = {
    "us": ["US_STOCK"], "nse": ["NSE_STOCK"], "stocks": ["US_STOCK", "NSE_STOCK"],
    "forex": ["FOREX"], "fx": ["FOREX", "METAL", "INDEX_CFD"], "metal": ["METAL"],
    "index": ["INDEX_CFD"], "crypto": ["CRYPTO"],
}

# ---------------------------------------------------------------------------
# Trading costs (per side). Slippage/half-spread is applied adversely to every
# fill price; commission is charged on notional at entry and exit.
# ---------------------------------------------------------------------------
COSTS = {
    "US_STOCK":  dict(commission_bps=0.5, slippage_bps=2.0),
    "NSE_STOCK": dict(commission_bps=3.0, slippage_bps=3.0),   # brokerage+STT+charges approx
    "FOREX":     dict(commission_bps=0.3, slippage_bps=0.8),   # ~1 pip round trip on EURGBP
    "METAL":     dict(commission_bps=0.3, slippage_bps=1.5),
    "INDEX_CFD": dict(commission_bps=0.0, slippage_bps=1.0),
    "CRYPTO":    dict(commission_bps=10.0, slippage_bps=3.0),  # Binance spot 0.1% taker
}

# ---------------------------------------------------------------------------
# Strategy parameters (Pine defaults)
# ---------------------------------------------------------------------------
STRATEGY_PARAMS = dict(
    ema_len=50,
    # fixed_points mode (Pine defaults, slMode = 'Fixed Points from Entry')
    sl_buffer=8.0,
    tp_points=30.0,
    # atr_scaled mode: keeps the 30/8 = 3.75 reward:risk
    atr_len=14,
    atr_sl_mult=1.0,
    atr_tp_mult=3.75,
    # pct mode (optional): SL = pct_sl * close, TP = 3.75 * SL
    pct_sl=0.005,
    rr=30.0 / 8.0,
    # Strategy B (v4) re-entry
    max_re=1,
    re_level_mode="Original SL Level",   # or "Original Entry Price" (1st trade's fill)
    # "Auto": SL-level re-entry -> reLevel -/+ reTpDistance; entry-price re-entry -> 1st trade TP
    # "Same TP as 1st Trade" | "Fixed Points from Re-entry Level"
    re_tp_mode="Auto",
    re_tp_points=30.0,   # Pine reTpPoints (fixed_points mode)
    re_sl_buffer=0.0,
    re_confirm=1,
    re_same_sess=True,
    re_expiry=0,        # bars since arming; 0 = disabled
    re_max_risk=0.0,    # price units; 0 = disabled
    re_min_risk=0.0,       # points (Pine reMinRisk); used in fixed_points mode
    # Minimum re-entry SL distance as a multiple of ATR(14), used in atr_scaled/pct modes.
    # 1.0 chosen from sweep_reminrisk.py (best robust pass count). Set 0.0 for Pine behaviour.
    re_min_risk_atr=1.0,
)

# Session windows in America/New_York minutes-of-day: (start, end, enabled)
SESSIONS = dict(
    asia=(20 * 60, 24 * 60, True),
    london=(2 * 60, 5 * 60, False),
    ny=(8 * 60, 11 * 60, True),
    skip=(9 * 60, 10 * 60, True),
)
SESSION_TZ = "America/New_York"

# Skip Window (09:00-10:00 NY) per strategy, applied in pine_strict mode. v2 (A) has it ON
# by default; the v4 reversal re-entry strategy (B) has it OFF by default — for both its
# original entries and its re-entry order placement.
# Strategy B (v4) session settings, from the user's TradingView settings screenshot:
# Asia 20:00-00:00 ON, London 02:00-05:00 ON, New York 08:00-11:00 ON, Skip Window 09:00-10:00 OFF.
SESSIONS_B = dict(
    asia=(20 * 60, 24 * 60, True),
    london=(2 * 60, 5 * 60, True),
    ny=(8 * 60, 11 * 60, True),
    skip=(9 * 60, 10 * 60, False),
)
SESSIONS_BY_STRATEGY = {"A_v2": SESSIONS, "B_v4": SESSIONS_B}
SKIP_WINDOW_ENABLED = {k: v["skip"][2] for k, v in SESSIONS_BY_STRATEGY.items()}

SESSION_MODES = ["pine_strict", "all_sessions"]
RISK_MODES = ["fixed_points", "atr_scaled"]   # add "pct" to also screen percent stops
# Strategy A (v2) abandoned on 2026-12-11: only Strategy B (v4) is screened and reported.
# strategy_a.py stays because B's original entries share its logic. Add "A_v2" to re-enable.
STRATEGIES = ["B_v4"]
# Strategy B (v4) is scored on ORIGINAL + RE-ENTRY trades combined (user decision 2026-12-11).
# Orig_* / Re_* columns keep the split. ICT_B_METRIC_SCOPE=reentry_only restores the old scoring.
B_METRIC_SCOPE = os.environ.get("ICT_B_METRIC_SCOPE", "combined")   # or "reentry_only"

# ---------------------------------------------------------------------------
# Screening criteria
# ---------------------------------------------------------------------------
PASS_MIN_PF = 1.5
PASS_MIN_WIN_RATE = 50.0
LOW_SAMPLE_TRADES = 30
VERY_LOW_SAMPLE_TRADES = 10
SHORT_HISTORY_DAYS = 90
FIXED_POINTS_MAX_SL_FRACTION = 0.5    # skip if sl_buffer >= 0.5 * median price

SMOKE_ASSETS = ["XAU/USD", "SOLUSDT", "MAZDOCK.NS"]

# ---------------------------------------------------------------------------
# Report gates (export_report.py)
# Basic Screen = the original pass criteria (PF > 1.5 and win rate > 50%, valid scale).
# Strict Gates = Basic Screen plus robustness checks below. "Failed Gates" lists every miss.
# ---------------------------------------------------------------------------
STRICT_GATES = dict(
    min_trades=30,             # Total Trades >= 30
    min_pf=1.5,                # Profit Factor > 1.5
    min_win_rate=50.0,         # Profitable Trade % > 50
    min_pf_gross=1.5,          # PF before costs > 1.5
    min_pf_ex_top3=1.2,        # PF with the 3 best trades removed > 1.2
    max_drawdown=30.0,         # Max Drawdown % <= 30
    min_worst_trade=-10.0,     # Worst Trade % >= -10
    min_years_won_frac=0.6,    # won >= 60% of full calendar years ...
    min_full_years=2,          # ... with at least 2 full years of data
)

# Readable names for the report's "Coin" column (Ticker = symbol used for data).
ASSET_NAMES = {
    "MUFG": "Mitsubishi UFJ Financial", "SONY": "Sony Group", "TSM": "Taiwan Semiconductor",
    "INTC": "Intel", "FLNC": "Fluence Energy", "SYM": "Symbotic", "PANW": "Palo Alto Networks",
    "PLTR": "Palantir", "RKLB": "Rocket Lab", "NIO": "NIO", "SPCX": "SPCX",
    "OLAELEC.NS": "Ola Electric", "SUZLON.NS": "Suzlon Energy", "TATAELXSI.NS": "Tata Elxsi",
    "HAL.NS": "Hindustan Aeronautics", "MAZDOCK.NS": "Mazagon Dock", "ONGC.NS": "ONGC",
    "TATAPOWER.NS": "Tata Power", "DIVISLAB.NS": "Divi's Laboratories", "MARUTI.NS": "Maruti Suzuki",
    "FORTIS.NS": "Fortis Healthcare", "APOLLOHOSP.NS": "Apollo Hospitals",
    "EUR/GBP": "Euro / British Pound", "XAU/USD": "Gold", "XAG/USD": "Silver",
    "DOLLAR.IDX/USD": "US Dollar Index", "USATECH.IDX/USD": "US Tech 100",
    "SOLUSDT": "Solana", "BNBUSDT": "BNB", "XRPUSDT": "XRP", "LINKUSDT": "Chainlink",
    "2ZUSDT": "DoubleZero", "ILVUSDT": "Illuvium", "NEIROUSDT": "Neiro", "DGBUSDT": "DigiByte",
    "PEPEUSDT": "Pepe", "BONKUSDT": "Bonk", "APEUSDT": "ApeCoin", "ONEUSDT": "Harmony",
    "ATOMUSDT": "Cosmos", "ETHFIUSDT": "ether.fi", "DOTUSDT": "Polkadot", "FLOKIUSDT": "Floki",
    "LUNCUSDT": "Terra Classic", "DOGSUSDT": "Dogs", "1000SATSUSDT": "SATS (Ordinals) x1000",
    "XECUSDT": "eCash", "JUPUSDT": "Jupiter", "ENJUSDT": "Enjin Coin", "BOMEUSDT": "Book of Meme",
    "GRTUSDT": "The Graph", "SHIBUSDT": "Shiba Inu", "GALAUSDT": "Gala", "DOGEUSDT": "Dogecoin",
    "SANDUSDT": "The Sandbox", "WOOUSDT": "WOO",
}
