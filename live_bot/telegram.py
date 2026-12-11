"""Telegram formatting + sending. Credentials only from env TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID."""
from __future__ import annotations

import os

import requests

import config as C

PREFIX = "ICT: "
TEST_PING = "ICT: Telegram test ping"
API = "https://api.telegram.org/bot{token}/sendMessage"


def credentials() -> tuple[str, str]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        raise SystemExit("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set (GitHub Secrets / env)")
    return token, chat


def build_payload(chat_id: str, text: str) -> dict:
    return {"chat_id": chat_id, "text": text[:4096], "disable_web_page_preview": True}


def send(text: str, token: str, chat_id: str, session=None) -> None:
    s = session or requests
    r = s.post(API.format(token=token), json=build_payload(chat_id, text), timeout=20)
    if r.status_code != 200 or not r.json().get("ok"):
        # never echo the token
        raise RuntimeError(f"Telegram sendMessage failed: HTTP {r.status_code} {r.text[:200]}")


def px(v: float) -> str:
    if v is None:
        return "-"
    a = abs(v)
    return f"{v:,.2f}" if a >= 100 else (f"{v:.4f}" if a >= 1 else f"{v:.6g}")


def _hdr(setup: dict) -> str:
    return f"{setup['id']} ({setup['asset']} {setup['timeframe']})"


def _when(bar: str, setup: dict) -> str:
    import pandas as pd
    close = pd.Timestamp(bar) + pd.Timedelta(minutes=C.TF_MINUTES[setup["timeframe"]])
    return f"{close:%Y-%m-%d %H:%M} UTC (bar close)"


def fmt_event(setup: dict, e: dict, status: dict | None = None) -> str:
    if e["type"] == "SIGNAL":
        return (f"{PREFIX}NEW TRADE SIGNAL — {_hdr(setup)}\n"
                f"Direction: {e['dir']} — enter at market on the next bar open\n"
                f"Signal close: {px(e['close'])}\nSL: {px(e['sl'])}\nTP: {px(e['tp'])}\n"
                f"Time: {_when(e['bar'], setup)}")
    if e["type"] == "ORIG_EXIT":
        hit = "TP hit" if e["reason"] == "TP" else "SL hit"
        tail = "\nRe-entry may arm at the SL level (separate alert)." if e["reason"] == "SL" else ""
        return (f"{PREFIX}TRADE EXIT ({hit}) — {_hdr(setup)}\n"
                f"Direction: {e['dir']}\nEntry: {px(e['entry'])} → Exit: {px(e['exit'])}\n"
                f"Net: {e['pnl']:+.6g} pts | {e['ret_pct']:+.2f}% (after costs)\n"
                f"Exit bar: {_when(e['bar'], setup)}{tail}")
    if e["type"] == "ARMED":
        sl = e["sl"]
        order = ""
        if status and status.get("state") == "ARMED" and status.get("since") == e["bar"]:
            sl = status["sl"]
            order = {"limit": "\nOrder: LIMIT resting", "stop": "\nOrder: STOP resting"}.get(
                status.get("order"), "\nOrder: waiting for swing confirmation")
        return (f"{PREFIX}RE-ENTRY ARMED — {_hdr(setup)}\n"
                f"Direction: {e['dir']} (after {e['after']} stop-out)\n"
                f"Trigger level: {px(e['level'])}\nSwing SL: {px(sl)}\nTP: {px(e['tp'])}{order}\n"
                f"Time: {_when(e['bar'], setup)}")
    if e["type"] == "FILLED":
        return (f"{PREFIX}RE-ENTRY FILLED — {_hdr(setup)}\n"
                f"Direction: {e['dir']}\nEntry: {px(e['entry'])}\nSL: {px(e['sl'])}\nTP: {px(e['tp'])}\n"
                f"Fill bar: {_when(e['bar'], setup)}\n(prices include modelled slippage)")
    if e["type"] == "EXIT":
        hit = "TP hit" if e["reason"] == "TP" else "SL hit"
        return (f"{PREFIX}RE-ENTRY EXIT ({hit}) — {_hdr(setup)}\n"
                f"Direction: {e['dir']}\nEntry: {px(e['entry'])} → Exit: {px(e['exit'])}\n"
                f"Net: {e['pnl']:+.6g} pts | {e['r']:+.2f}R | {e['ret_pct']:+.2f}% (after costs)\n"
                f"Exit bar: {_when(e['bar'], setup)}\n(prices include modelled slippage)")
    raise ValueError(e["type"])


def fmt_status_line(setup: dict, snap: dict) -> str:
    st = snap["status"]
    head = f"• {_hdr(setup)}: {st['state']}"
    if st["state"] == "ARMED":
        o = {"limit": "limit resting", "stop": "stop resting"}.get(st.get("order"), "awaiting confirmation")
        head += (f" {st['dir']} — trigger {px(st['level'])}, SL {px(st['sl'])}, TP {px(st['tp'])} ({o})")
    elif st["state"] == "OPEN RE-ENTRY":
        head += f" {st['dir']} — entry {px(st['entry'])}, SL {px(st['sl'])}, TP {px(st['tp'])}"
    elif st["state"] == "OPEN ORIGINAL":
        head += (f" {st['dir']} — entry {px(st['entry'])}, SL {px(st['sl'])}, TP {px(st['tp'])}"
                 f" (re-entry arms if stopped)")
    elif st["state"] == "SIGNAL":
        head += f" {st['dir']} — enter next bar open, SL {px(st['sl'])}, TP {px(st['tp'])}"
    return head + f"\n   last closed bar: {snap['last_close'][:16].replace('T', ' ')} UTC"


def fmt_summary(title: str, setups: list[dict], snaps: dict, errors: dict) -> str:
    lines = [f"{PREFIX}{title}", "Strategy B (v4) — original + re-entry trades", ""]
    for s in setups:
        if s["id"] in snaps:
            lines.append(fmt_status_line(s, snaps[s["id"]]))
        else:
            lines.append(f"• {_hdr(s)}: DATA ERROR — {errors.get(s['id'], 'unknown')}"[:300])
    return "\n".join(lines)
