"""ICT live alert run: fetch -> replay -> diff against state.json -> Telegram."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from live_bot import state as st
from live_bot import telegram as tg
from live_bot.engine import evaluate

log = logging.getLogger("live_bot")
INIT_TITLE = "Bot initialized — current status summary"
ADDED_TITLE = "New setup(s) added — current status"


def load_lock() -> dict:
    from run_locked import load_frozen, validate_frozen
    frozen = load_frozen()
    validate_frozen(frozen)
    return frozen


def _record(snap: dict, sent: list[str]) -> dict:
    return {"last_bar": snap["last_bar"], "last_close": snap["last_close"], "status": snap["status"],
            "sent": sent[-st.MAX_SENT:]}


def run(frozen: dict, now: pd.Timestamp, fetch, send, state_path: Path = st.STATE_FILE,
        dry_run: bool = False) -> tuple[list[str], dict, int]:
    """One bot cycle. `fetch(setup, now) -> (bars, daily)`, `send(text)` raises on failure.
    Returns (messages sent/printed, new state, exit code)."""
    setups = frozen["setups"]
    old = st.load(state_path)
    init = old is None
    new = copy.deepcopy(old) if old else {"version": 1, "setups": {}}
    snaps, errors = {}, {}
    for s in setups:
        try:
            bars, daily = fetch(s, now)
            snaps[s["id"]] = evaluate(s, frozen, bars, daily)
        except Exception as exc:  # noqa: BLE001 - one bad feed must not stop the others
            log.exception("%s failed", s["id"])
            errors[s["id"]] = f"{type(exc).__name__}: {exc}"
    out: list[str] = []
    failed = bool(errors)

    if init:
        text = tg.fmt_summary(INIT_TITLE, setups, snaps, errors)
        try:
            send(text)
        except Exception as exc:  # noqa: BLE001
            log.error("startup summary not sent (%s); state not created, will retry", exc)
            return out, new, 1
        out.append(text)
        for sid, snap in snaps.items():          # history is marked as already seen
            new["setups"][sid] = _record(snap, [e["key"] for e in snap["events"]])
    else:
        added = [s for s in setups if s["id"] in snaps and s["id"] not in new["setups"]]
        if added:
            text = tg.fmt_summary(ADDED_TITLE, added, snaps, {})
            try:
                send(text)
                out.append(text)
                for s in added:
                    snap = snaps[s["id"]]
                    new["setups"][s["id"]] = _record(snap, [e["key"] for e in snap["events"]])
            except Exception as exc:  # noqa: BLE001
                log.error("added-setups summary not sent: %s", exc)
                failed = True
        for s in setups:
            sid = s["id"]
            prev = (old or {}).get("setups", {}).get(sid)
            if sid not in snaps or prev is None:
                continue
            snap = snaps[sid]
            if snap["last_bar"] < prev["last_bar"]:
                log.warning("%s: data ends %s, before saved %s; skipped", sid, snap["last_bar"], prev["last_bar"])
                continue
            sent = list(prev.get("sent", []))
            fresh = [e for e in snap["events"] if e["bar"] > prev["last_bar"] and e["key"] not in sent]
            ok = True
            for e in fresh:
                text = tg.fmt_event(s, e, snap["status"])
                try:
                    send(text)
                except Exception as exc:  # noqa: BLE001
                    log.error("%s: alert not sent (%s); will retry next run", sid, exc)
                    ok, failed = False, True
                    break
                out.append(text)
                sent.append(e["key"])
            if ok:
                new["setups"][sid] = _record(snap, sent)
            else:                                   # keep last_bar; remember what did go out
                new["setups"][sid] = dict(prev, sent=sent[-st.MAX_SENT:])

    new["locked_on"] = frozen.get("locked_on")
    new["updated_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    new["errors"] = errors
    if not dry_run:
        st.save(new, state_path)
    return out, new, 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ICT live Telegram alerts (Strategy B locked setups)")
    ap.add_argument("--dry-run", action="store_true", help="print alerts; no Telegram, no state write")
    ap.add_argument("--test-telegram", action="store_true", help='send "ICT: Telegram test ping" and exit')
    ap.add_argument("--now", help="override current UTC time (debugging), e.g. 2026-12-11T12:00")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for noisy in ("providers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.dry_run:
        def send(text):
            print("----- [dry-run] would send -----\n" + text, flush=True)
    else:
        token, chat = tg.credentials()

        def send(text):
            tg.send(text, token, chat)

    if args.test_telegram:
        send(tg.TEST_PING)
        print("Telegram test ping " + ("printed (dry-run)" if args.dry_run else "sent"))
        return 0

    from live_bot.data import fetch_setup_data
    frozen = load_lock()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    providers: dict = {}

    def fetch(setup, now_):
        from providers import get_provider
        import config as C
        name = C.ASSETS[setup["asset"]]["provider"]
        providers.setdefault(name, get_provider(name))
        return fetch_setup_data(setup, now_, providers)

    msgs, new, code = run(frozen, now, fetch, send, dry_run=args.dry_run)
    print(json.dumps({sid: v["status"] | {"last_close": v["last_close"]}
                      for sid, v in new["setups"].items()}, indent=1))
    print(f"{len(msgs)} message(s) {'printed' if args.dry_run else 'sent'}; errors: {new['errors'] or 'none'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
