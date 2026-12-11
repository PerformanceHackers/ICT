# ICT — Strategy B (ICT LT BoS Reversal v4, re-entry after SL)

**Strategy B only.** Locked setups (original + re-entry trades; sessions America/New_York: Asia 20-00,
London 02-05, NY 08-11 ON; Skip Window 09-10 OFF): `USTECH100_2H`, `JUP_1H`, `GOLD_5M`,
`SILVER_15M`, `GOLD_15M` — see `locked/locked_setups.json` and `python run_locked.py`.
Strategy A (v2) is abandoned and not run; `strategy_a.py` remains only because B's original
entries reuse its `open_trade()`.

Everything runs inside `.venv` (Python 3.12 via `uv`; system `python3` is 3.9.6).

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest                       # unit tests (run first)
.venv/bin/python fetch_data.py                   # cache data/{KEY}/{1m,5m,1h,1d}.parquet
.venv/bin/python run_screener.py --smoke         # XAU/USD, SOLUSDT, MAZDOCK.NS -> results/smoke/
.venv/bin/python run_screener.py                 # full universe -> results/
```

Flags: `fetch_data.py --only-class crypto|fx|us|nse|... --symbols A,B --refresh`;
`run_screener.py --symbols ... --only-class ... --timeframes 5m,1h --workers N`.

## Layout
| file | role |
|---|---|
| `config.py` | universe (55 + optional SPCX), timezones/session opens, costs, Pine params, mode toggles, pass criteria |
| `providers/` | `yfinance_provider`, `dukascopy_provider`, `binance_provider` + `alpaca`/`angelone` stubs behind one `DataProvider` interface |
| `fetch_data.py` | download once, checkpoint monthly chunks (Dukascopy/Binance), trim to completed sessions, write `meta.json` coverage |
| `resample.py` | equity buckets anchored to 09:30 NY / 09:15 IST (wall clock, DST-safe, never cross days); FX/crypto UTC epoch-aligned |
| `ict_structure.py` | ST→IT→LT swings, LT BoS, Daily EMA50 (prev completed day), Pine ATR, NY session masks |
| `strategy_a.py` / `strategy_b.py` | v2 engine / v4 engine with re-entry state machine + funnel |
| `run_screener.py` | multiprocessing batch, CSV + Excel reports, terminal summary |

## Implementation notes / deviations
* **dukascopy-python 7.0** removed `fetch`/`INTERVAL_MIN_1`/`OFFER_SIDE_BID`; the provider uses
  `fetch_candles(..., TimeUnit.MINUTE, OfferSide.BID, ...)`. The Tech 100 constant is
  `USATECH.IDX/USD` (resolved dynamically; `NQ=F` yfinance fallback kept in code).
* yfinance 1m is fetched in 7-day chunks back ~29 days (Yahoo's real 1m limit), 5m 59d, 1h 729d, 1d max.
* Data ends at the last completed session before 2026-12-10 (today's partial session dropped).
* Daily EMA day boundary: exchange-local date for equities; UTC date for FX/crypto.
* Sessions are evaluated on bar **open** time in America/New_York. "Last bar of session" is
  clock-based (`open + tf >= session end`), not data look-ahead.
* `all_sessions` removes the session *and* skip-window restrictions (EMA filter kept).
* Costs: per-side slippage applied adversely to every fill (including TP limits — conservative),
  commission on notional both sides. Edit `COSTS` in `config.py`.
* Returns compound 1× notional per trade; drawdown is on closed-trade equity.
* If an LT high and LT low break on the same bar, the short takes priority.
* B re-entry: reTP fixed at arming; an unfilled order is re-placed each bar while confirmed;
  `cx_invalid` counts reTP on the wrong side of reLevel. A fresh *filtered* entry signal is what
  cancels a pending re-entry (`cx_signal`).
* **Skip Window per strategy** (`SKIP_WINDOW_ENABLED` in `config.py`): ON for A (v2), **OFF by
  default for B (v4 reversal re-entry)** — B's original entries may fire 09:00–10:00 NY and
  re-entry orders are not blocked there. Applies to `pine_strict`; `all_sessions` never skips.
* **Strategy B is scored on RE-ENTRY trades only** (`B_METRIC_SCOPE = "reentry_only"`). Original
  v4 trades still run (they arm the re-entries) and are reported in `Orig_*`; `Comb_*` is
  original + re-entry (Pine's "Total" row). The pass filter, sample flags and the A-vs-B
  comparison (`B_RE_BETTER` / `B_RE_WORSE` / `NO_REENTRIES`) use the re-entry-only numbers.
* Aligned with the v4 Pine source: reLevel/reTP are set only when an *original* trade stops out
  (a re-arm after a re-entry stop keeps them); `Original Entry Price` = the 1st trade's fill;
  reTpMode `Auto` / `Same TP as 1st Trade` / `Fixed Points from Re-entry Level`; separate
  `re_tp_points` (30); cancel order session → expiry → wide → invalid TP.
* Deliberate deviation from the pasted Pine: its `enableSkip` default is `true`, but per your
  instruction the Skip Window is OFF by default for v4 (`SKIP_WINDOW_ENABLED["B_v4"] = False`).
* `sweep_reminrisk.py` sweeps B's minimum re-entry SL distance (Pine `reMinRisk`): points grid in
  `fixed_points`, k × ATR(14) grid in `atr_scaled` → `results/reminrisk_sweep_{runs,summary}.csv`.
  The main screener uses `re_min_risk_atr = 1.0` (min re-entry SL = 1 × ATR) in `atr_scaled`/`pct`
  modes; `fixed_points` keeps Pine's `re_min_risk = 0` points. Set `re_min_risk_atr = 0.0` for pure Pine.
* **Strategy B sessions** (`SESSIONS_B`, from the user's TradingView settings): Asia 20:00–00:00 ON,
  London 02:00–05:00 ON, NY 08:00–11:00 ON, Skip Window 09:00–10:00 OFF (America/New_York).
  Strategy A keeps v2 defaults (London OFF, Skip ON). Applies in `pine_strict`; `all_sessions` ignores sessions.
* **Strategy A abandoned (2026-12-11):** `STRATEGIES = ["B_v4"]`; reports contain Strategy B only.
* **Scoring (2026-12-11):** Strategy B is scored on original + re-entry trades combined
  (`B_METRIC_SCOPE = "combined"`; `ICT_B_METRIC_SCOPE=reentry_only` restores the old scoring).
* **Locked setups** (`run_locked.py`, snapshot in `locked/locked_setups.json`): US Tech 100 2h
  (atr_scaled/all_sessions), JUP 1h and Silver 15m (atr_scaled/pine_strict), Gold 5m and Gold 15m
  (fixed_points/pine_strict). Trade logs have a `Type` column (ORIGINAL / RE-ENTRY).
  `python run_locked.py` reruns them from the snapshot and writes `results/locked_report.xlsx`
  (summary, frozen settings, trade log per setup); `--freeze` re-snapshots deliberately.

## GitHub (`ICT`)
Upload this folder as a repository named `ICT` (everything except what `.gitignore` excludes;
**`locked/locked_setups.json` must be committed**). The workflow `ICT` (`.github/workflows/ict.yml`):

| trigger | data end | behaviour |
|---|---|---|
| push to `main` / pull request | locked window (2026-12-10) | tests + locked run; **fails if results drift** from the snapshot |
| schedule (Mondays 01:30 UTC) | today (UTC) | rolling run with fresh data |
| manual "Run workflow" | `end_date` input (empty = locked) | as above |

Each run fetches only the locked symbols (cached between runs), runs `pytest`, runs
`run_locked.py`, writes a summary table to the job page and uploads `locked_report.xlsx` as an
artifact. Locally the same rolling run is `BACKTEST_END_DATE=2027-01-01 python run_locked.py`.
Strategy B rules are enforced by `validate_frozen()` in `run_locked.py`: original + re-entry trades,
Asia 20-00 / London 02-05 / NY 08-11 ON, Skip Window 09-10 OFF, setups
USTECH100_2H, JUP_1H, GOLD_5M, SILVER_15M, GOLD_15M.

## Live Telegram alerts (`live_bot/`, workflow `ICT alerts`)
`python -m live_bot` fetches the latest **completed** candles for the 5 locked setups
(Binance via `data-api.binance.vision`; Dukascopy native 5m/1h candles, identical to the
backtest's 1m resample), replays Strategy B with the parameters in `locked/locked_setups.json`
(180 days intraday + 600 days daily; 90 days already reproduces the full backtest exactly) and
compares the result with `live_bot/state.json`. 

Alerts (all prefixed `ICT:`): original **NEW TRADE SIGNAL** (on the signal bar's close; enter
at market on the next bar open, with SL/TP) and **TRADE EXIT** (TP/SL hit); re-entry **ARMED** (direction, trigger level, swing SL, TP),
**FILLED** (entry, SL, TP), **EXIT** (TP/SL hit, net points, R). The first run (no
`state.json`) sends one `ICT: Bot initialized — current status summary` with each setup's
FLAT / SIGNAL / OPEN ORIGINAL / ARMED / OPEN RE-ENTRY status and marks history as seen, so restarts never replay old
alerts. A failed Telegram send is retried on the next run without duplicates.

    TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=... python -m live_bot
    python -m live_bot --dry-run          # print only; no Telegram, no state write
    python -m live_bot --test-telegram    # send "ICT: Telegram test ping"

GitHub: add repository secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, then
Actions → **ICT alerts** → Run workflow (inputs `dry_run`, `test_telegram`). Runs on
`ubuntu-slim`, installs only `requirements-live.txt` (cached), and commits
`live_bot/state.json` to `main` with `[skip ci]`. A `schedule:` block is included commented out;
alerts only arrive when the workflow runs. The backtest workflow `ICT` is manual-only.

## Pine Script (`pine/ICT_Strategy_B.pine`)
Note: this multi-preset script predates the 2026-12-11 switch to original + re-entry setups
(it still has the old 4 presets and trades re-entries only).
Final TradingView strategy (Pine v5) for Strategy B as locked: re-entry trades only, Asia
20-00 / London 02-05 / NY 08-11 ON, Skip Window 09-10 OFF, presets for USTECH100_2H, GALA_1H,
DOUBLEZERO_30M (ATR, all sessions) and GOLD_5M (fixed points, sessions only), auto-detected
from the chart. Original LT BoS trades run as virtual trades that arm the re-entry; only
re-entries are real orders, so the Strategy Tester reports re-entries only. The on-chart table
uses the locked engine and costs. `pine/barwise_reference.py` mirrors the script's bar-by-bar
engine and `tests/test_pine_reference.py` proves it matches the backtest trade for trade.
Alerts: one TradingView alert on "alert() function calls only" sends the same `ICT:` messages
as the Telegram bot.

Lean single-setup build for GOLD_5M (XAU/USD 5m): `pine/ICT_Strategy_B_XAU_5m.pine` — same engine, no per-bar string
parsing or ST drawings, so it stays within TradingView calculation-time limits.
