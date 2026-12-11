"""Download once and cache clean UTC Parquet files under data/{KEY}/.

    python fetch_data.py                         # everything (skips cached files)
    python fetch_data.py --only-class crypto     # us | nse | stocks | fx | forex | metal | index | crypto
    python fetch_data.py --symbols XAU/USD,SOLUSDT,MAZDOCK.NS
    python fetch_data.py --refresh               # re-download even if cached
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import config as C
from providers import get_provider
from providers.base import normalize_ohlcv

log = logging.getLogger("fetch")


def setup_logging(name: str) -> None:
    C.LOG_DIR.mkdir(exist_ok=True)
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(C.LOG_DIR / f"{name}.log")])
    for noisy in ("yfinance", "urllib3", "peewee", "dukascopy"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def select_assets(symbols: str | None, only_class: str | None) -> list[dict]:
    assets = list(C.ASSETS.values())
    if only_class:
        classes = set()
        for part in only_class.split(","):
            part = part.strip()
            classes.update(C.CLASS_ALIASES.get(part.lower(), [part.upper()]))
        assets = [a for a in assets if a["cls"] in classes]
    if symbols:
        wanted = [s.strip() for s in symbols.split(",") if s.strip()]
        by_key = {C.sym_key(a["symbol"]).upper(): a for a in C.ASSETS.values()}
        sel = []
        for w in wanted:
            a = C.ASSETS.get(w) or by_key.get(C.sym_key(w).upper()) or \
                by_key.get(C.sym_key(w).upper().replace("_", ""))
            if a is None:
                # allow EURGBP-style aliases
                a = next((x for x in C.ASSETS.values()
                          if x["key"].replace("_", "").upper() == w.replace("/", "").upper()), None)
            if a is None:
                raise SystemExit(f"Unknown symbol {w!r}")
            sel.append(a)
        assets = [a for a in assets if a in sel] if only_class else sel
    return assets


def session_dates(index: pd.DatetimeIndex, asset: dict) -> np.ndarray:
    """Exchange-local session date (equities) or UTC date, as datetime64[D]."""
    tz = asset["tz"] if asset.get("equity") else "UTC"
    return index.tz_convert(tz).tz_localize(None).normalize().values.astype("datetime64[D]")


def trim_end(df: pd.DataFrame, asset: dict, daily: bool = False) -> pd.DataFrame:
    if len(df) == 0:
        return df
    end = np.datetime64(C.END_DATE, "D")
    if daily:
        d = df.index.tz_localize(None).normalize().values.astype("datetime64[D]")
    else:
        d = session_dates(df.index, asset)
    return df[d < end]


def gap_stats(df: pd.DataFrame, asset: dict, interval: str) -> dict:
    if len(df) < 2 or asset.get("equity") or interval == "1d":
        return {"n_gaps": None, "max_gap_hours": None}
    dt = np.diff(df.index.values).astype("timedelta64[m]").astype(np.int64)
    if asset["cls"] == "CRYPTO":
        mask = dt > 1
    else:   # FX/CFD: ignore the weekend close; flag intraday holes > 60 min
        start_wd = df.index[:-1].day_of_week
        mask = (dt > 60) & ~((start_wd >= 4) & (dt <= 3 * 24 * 60))
    return {"n_gaps": int(mask.sum()),
            "max_gap_hours": round(float(dt[mask].max()) / 60, 2) if mask.any() else 0.0}


def describe(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"bars": 0, "start": None, "end": None}
    return {"bars": int(len(df)), "start": str(df.index[0]), "end": str(df.index[-1])}


def fetch_asset(asset: dict, refresh: bool) -> dict:
    key = asset["key"]
    adir = C.DATA_DIR / key
    adir.mkdir(parents=True, exist_ok=True)
    meta_file = adir / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() and not refresh else {}
    meta.update(symbol=asset["symbol"], cls=asset["cls"], provider=asset["provider"])
    meta.setdefault("intervals", {})
    meta["errors"] = []
    provider = get_provider(asset["provider"])
    intervals = list(asset["base_intervals"])

    if asset["provider"] == "dukascopy":
        inst = provider.instrument(asset)
        meta["instrument"] = inst
        if inst is None:
            if asset.get("fallback_yf"):
                log.warning("%s: Dukascopy constant unavailable -> yfinance fallback %s",
                            asset["symbol"], asset["fallback_yf"])
                provider = get_provider("yfinance")
                asset = dict(asset, provider_symbol=asset["fallback_yf"])
                intervals = ["1m", "5m", "1h"]
                meta["fallback"] = asset["fallback_yf"]
            else:
                meta["errors"].append("no Dukascopy instrument constant")
                meta_file.write_text(json.dumps(meta, indent=1))
                return meta
        else:
            log.info("%s -> Dukascopy instrument %s", asset["symbol"], inst)
    meta["base_intervals"] = intervals

    start = pd.Timestamp(C.FX_CRYPTO_START, tz="UTC")
    end = pd.Timestamp(C.END_DATE, tz="UTC")
    for interval in intervals + ["1d"]:
        path = adir / f"{interval}.parquet"
        same_window = meta.get("end_date") == C.END_DATE
        if path.exists() and not refresh and same_window:
            log.info("%s %s cached (%s)", asset["symbol"], interval, meta["intervals"].get(interval, {}).get("bars"))
            continue
        t0 = time.time()
        try:
            if interval == "1d":
                df = provider.fetch_daily(asset, pd.Timestamp(C.DAILY_WARMUP_START, tz="UTC"),
                                          end, adir, refresh)
                df = trim_end(normalize_ohlcv(df), asset, daily=True)
            else:
                df = provider.fetch_intraday(asset, interval, start, end, adir, refresh)
                df = trim_end(normalize_ohlcv(df), asset)
        except Exception as exc:  # noqa: BLE001
            msg = f"{interval}: {type(exc).__name__}: {exc}"
            log.error("%s %s", asset["symbol"], msg)
            meta["errors"].append(msg)
            continue
        if len(df) == 0:
            meta["errors"].append(f"{interval}: no data returned")
            log.error("%s %s: no data", asset["symbol"], interval)
            continue
        df.to_parquet(path)
        info = describe(df) | gap_stats(df, asset, interval)
        if asset["provider"] == "binance" and interval == "1m":
            info["listing_or_first_bar"] = info["start"]
            if df.index[0] > start + pd.Timedelta(days=1):
                info["note"] = f"listed after {C.FX_CRYPTO_START}; first 1m bar {df.index[0]:%Y-%m-%d}"
        meta["intervals"][interval] = info
        log.info("%s %-3s %8d bars  %s -> %s  gaps=%s  (%.0fs)", asset["symbol"], interval,
                 info["bars"], info["start"], info["end"], info.get("n_gaps"), time.time() - t0)
    meta["end_date"] = C.END_DATE
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols")
    ap.add_argument("--only-class")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="parallel assets for dukascopy/binance")
    args = ap.parse_args(argv)
    setup_logging("fetch")
    assets = select_assets(args.symbols, args.only_class)
    log.info("Fetching %d assets (refresh=%s)", len(assets), args.refresh)

    # yfinance sequentially (rate limits); dukascopy/binance in a thread pool.
    yf_assets = [a for a in assets if a["provider"] == "yfinance"]
    other = [a for a in assets if a["provider"] != "yfinance"]
    results = {}
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = {ex.submit(fetch_asset, a, args.refresh): a for a in other}
        for a in yf_assets:
            results[a["symbol"]] = fetch_asset(a, args.refresh)
        for f in as_completed(futs):
            a = futs[f]
            try:
                results[a["symbol"]] = f.result()
            except Exception as exc:  # noqa: BLE001
                log.exception("%s failed: %s", a["symbol"], exc)
    bad = {s: m.get("errors") for s, m in results.items() if m.get("errors")}
    log.info("Done. %d assets, %d with errors", len(results), len(bad))
    for s, e in bad.items():
        log.warning("  %s: %s", s, e)


if __name__ == "__main__":
    main()
