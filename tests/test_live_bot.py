"""ICT live alert bot: state, startup summary, re-entry alerts, Telegram payloads."""
import json

import pandas as pd
import pytest

import config as C
import live_bot.bot as bot
from live_bot import state as st
from live_bot import telegram as tg

SETUPS = [{"id": "GOLD_5M", "asset": "XAU/USD", "timeframe": "5m", "risk_mode": "fixed_points",
           "session_mode": "pine_strict"},
          {"id": "GALA_1H", "asset": "GALAUSDT", "timeframe": "1h", "risk_mode": "atr_scaled",
           "session_mode": "all_sessions"}]
FROZEN = {"setups": SETUPS, "locked_on": "2026-12-11"}
NOW = pd.Timestamp("2026-12-11T12:00", tz="UTC")


def ev(sid, typ, bar, **kw):
    base = {"type": typ, "bar": bar, "dir": "LONG", "key": f"{sid}|{typ}|{bar}|1"}
    extra = {"ARMED": dict(level=100.0, tp=130.0, sl=92.0, after="original"),
             "FILLED": dict(entry=100.1, sl=92.0, tp=130.0, risk=8.0),
             "EXIT": dict(reason="TP", entry=100.1, exit=129.9, pnl=29.8, r=3.7, ret_pct=0.3,
                          entered=bar)}[typ]
    return base | extra | kw


def snap(last_bar, events, status=None):
    return {"last_bar": last_bar, "last_close": last_bar, "events": events,
            "status": status or {"state": "FLAT"}}


class Feed:
    """Fake market: evaluate() returns whatever snapshots the test sets."""
    def __init__(self, monkeypatch):
        self.snaps = {}
        monkeypatch.setattr(bot, "evaluate", lambda s, fr, b, d: self.snaps[s["id"]]
                            if not isinstance(self.snaps[s["id"]], Exception)
                            else (_ for _ in ()).throw(self.snaps[s["id"]]))

    def fetch(self, s, now):
        return None, None


@pytest.fixture
def feed(monkeypatch):
    return Feed(monkeypatch)


def cycle(feed, path, sent=None, dry=False, fail_on=None):
    sent = [] if sent is None else sent

    def send(text):
        if fail_on and fail_on in text:
            raise RuntimeError("telegram down")
        sent.append(text)
    msgs, new, code = bot.run(FROZEN, NOW, feed.fetch, send, state_path=path, dry_run=dry)
    return sent, new, code


# ---------------------------------------------------------------- startup / no spam
def test_first_run_sends_one_summary_without_history(feed, tmp_path):
    p = tmp_path / "state.json"
    old = [ev("GOLD_5M", "ARMED", "2026-12-01T10:00:00Z"), ev("GOLD_5M", "FILLED", "2026-12-01T10:30:00Z")]
    feed.snaps = {"GOLD_5M": snap("2026-12-11T11:50:00Z", old,
                                  {"state": "ARMED", "dir": "SHORT", "level": 1.0, "sl": 2.0, "tp": 0.5,
                                   "order": "stop", "since": "2026-12-11T11:00:00Z"}),
                  "GALA_1H": snap("2026-12-11T11:00:00Z", [])}
    sent, new, code = cycle(feed, p)
    assert code == 0 and len(sent) == 1
    msg = sent[0]
    assert msg.startswith("ICT: Bot initialized — current status summary")
    assert "GOLD_5M" in msg and "ARMED" in msg and "GALA_1H" in msg and "FLAT" in msg
    assert "RE-ENTRY FILLED" not in msg                      # no historical alert replay
    saved = json.loads(p.read_text())
    assert set(saved["setups"]) == {"GOLD_5M", "GALA_1H"}
    assert set(saved["setups"]["GOLD_5M"]["sent"]) == {e["key"] for e in old}
    # restart with the same market: nothing is sent
    sent2, _, _ = cycle(feed, p)
    assert sent2 == []


def test_summary_lists_open_reentry_and_original(feed, tmp_path):
    feed.snaps = {"GOLD_5M": snap("2026-12-11T11:50:00Z", [],
                                  {"state": "OPEN RE-ENTRY", "dir": "LONG", "entry": 3000.0, "sl": 2990.0,
                                   "tp": 3030.0, "since": "x"}),
                  "GALA_1H": snap("2026-12-11T11:00:00Z", [],
                                  {"state": "OPEN ORIGINAL", "dir": "SHORT", "entry": 0.02, "sl": 0.021,
                                       "tp": 0.017, "since": "x"})}
    sent, _, _ = cycle(feed, tmp_path / "s.json")
    assert "OPEN RE-ENTRY LONG" in sent[0] and "OPEN ORIGINAL SHORT" in sent[0]


def test_init_send_failure_creates_no_state(feed, tmp_path):
    p = tmp_path / "state.json"
    feed.snaps = {s["id"]: snap("2026-12-11T11:00:00Z", []) for s in SETUPS}
    sent, _, code = cycle(feed, p, fail_on="initialized")
    assert code == 1 and not p.exists()                   # next run retries the summary


# ---------------------------------------------------------------- re-entry alerts
def test_reentry_alert_triggers_in_order_and_once(feed, tmp_path):
    p = tmp_path / "state.json"
    feed.snaps = {s["id"]: snap("2026-12-11T10:00:00Z", []) for s in SETUPS}
    cycle(feed, p)                                                   # init
    arm = ev("GOLD_5M", "ARMED", "2026-12-11T10:30:00Z")
    fill = ev("GOLD_5M", "FILLED", "2026-12-11T10:45:00Z")
    feed.snaps["GOLD_5M"] = snap("2026-12-11T11:00:00Z", [arm, fill])
    sent, _, code = cycle(feed, p)
    assert code == 0 and [m.split(" — ")[0] for m in sent] == ["ICT: RE-ENTRY ARMED", "ICT: RE-ENTRY FILLED"]
    assert "GOLD_5M (XAU/USD 5m)" in sent[0] and "Trigger level: 100.00" in sent[0]
    assert "Swing SL: 92.00" in sent[0] and "TP: 130.00" in sent[0] and "Direction: LONG" in sent[0]
    assert "Entry: 100.10" in sent[1] and "SL: 92.00" in sent[1]
    assert cycle(feed, p)[0] == []                                   # same data -> no repeat
    ex = ev("GOLD_5M", "EXIT", "2026-12-11T11:30:00Z", key="GOLD_5M|EXIT|2026-12-11T10:45:00Z|1")
    feed.snaps["GOLD_5M"] = snap("2026-12-11T11:35:00Z", [arm, fill, ex])
    sent, new, _ = cycle(feed, p)
    assert len(sent) == 1 and sent[0].startswith("ICT: RE-ENTRY EXIT (TP hit)")
    assert "+29.8 pts" in sent[0] and "+3.70R" in sent[0]
    assert new["setups"]["GOLD_5M"]["last_bar"] == "2026-12-11T11:35:00Z"


def test_events_at_or_before_saved_bar_are_ignored(feed, tmp_path):
    p = tmp_path / "state.json"
    feed.snaps = {s["id"]: snap("2026-12-11T10:00:00Z", []) for s in SETUPS}
    cycle(feed, p)
    late = ev("GOLD_5M", "FILLED", "2026-12-11T09:55:00Z")    # appeared only due to window shift
    feed.snaps["GOLD_5M"] = snap("2026-12-11T10:05:00Z", [late])
    assert cycle(feed, p)[0] == []


def test_failed_alert_is_retried_without_duplicates(feed, tmp_path):
    p = tmp_path / "state.json"
    feed.snaps = {s["id"]: snap("2026-12-11T10:00:00Z", []) for s in SETUPS}
    cycle(feed, p)
    arm = ev("GOLD_5M", "ARMED", "2026-12-11T10:30:00Z")
    fill = ev("GOLD_5M", "FILLED", "2026-12-11T10:45:00Z")
    feed.snaps["GOLD_5M"] = snap("2026-12-11T11:00:00Z", [arm, fill])
    sent, new, code = cycle(feed, p, fail_on="FILLED")
    assert code == 1 and len(sent) == 1                       # ARMED went out, FILLED failed
    assert new["setups"]["GOLD_5M"]["last_bar"] == "2026-12-11T10:00:00Z"
    sent, _, code = cycle(feed, p)
    assert code == 0 and len(sent) == 1 and "FILLED" in sent[0]


def test_one_feed_error_does_not_block_others(feed, tmp_path):
    p = tmp_path / "state.json"
    feed.snaps = {s["id"]: snap("2026-12-11T10:00:00Z", []) for s in SETUPS}
    cycle(feed, p)
    feed.snaps["GALA_1H"] = RuntimeError("binance down")
    feed.snaps["GOLD_5M"] = snap("2026-12-11T11:00:00Z", [ev("GOLD_5M", "ARMED", "2026-12-11T10:30:00Z")])
    sent, new, code = cycle(feed, p)
    assert code == 1 and len(sent) == 1 and "GALA_1H" in new["errors"]
    assert new["setups"]["GALA_1H"]["last_bar"] == "2026-12-11T10:00:00Z"


# ---------------------------------------------------------------- state persistence
def test_state_roundtrip_and_dry_run_writes_nothing(feed, tmp_path):
    p = tmp_path / "state.json"
    st.save({"version": 1, "setups": {"X": {"last_bar": "a", "sent": ["k"]}}}, p)
    assert st.load(p)["setups"]["X"]["sent"] == ["k"] and not list(tmp_path.glob("*.tmp"))
    assert st.load(tmp_path / "missing.json") is None
    q = tmp_path / "dry.json"
    feed.snaps = {s["id"]: snap("2026-12-11T10:00:00Z", []) for s in SETUPS}
    sent, _, _ = cycle(feed, q, dry=True)
    assert len(sent) == 1 and not q.exists()


def test_sent_keys_are_bounded(feed, tmp_path):
    p = tmp_path / "state.json"
    many = [ev("GOLD_5M", "ARMED", f"2026-01-01T00:{i % 60:02d}:{i // 60:02d}Z") for i in range(500)]
    feed.snaps = {"GOLD_5M": snap("2026-12-11T10:00:00Z", many), "GALA_1H": snap("2026-12-11T10:00:00Z", [])}
    _, new, _ = cycle(feed, p)
    assert len(new["setups"]["GOLD_5M"]["sent"]) == st.MAX_SENT


# ---------------------------------------------------------------- Telegram
def test_test_ping_payload():
    assert tg.TEST_PING == "ICT: Telegram test ping"
    assert tg.build_payload("12345", tg.TEST_PING) == {
        "chat_id": "12345", "text": "ICT: Telegram test ping", "disable_web_page_preview": True}
    assert len(tg.build_payload("1", "x" * 5000)["text"]) == 4096


def test_test_telegram_cli_sends_ping(monkeypatch, capsys):
    calls = []

    class R:
        status_code = 200

        def json(self):
            return {"ok": True}

    monkeypatch.setattr(tg.requests, "post", lambda url, json, timeout: calls.append((url, json)) or R())
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-100777")
    assert bot.main(["--test-telegram"]) == 0
    assert calls == [("https://api.telegram.org/bot123:SECRET/sendMessage",
                      {"chat_id": "-100777", "text": "ICT: Telegram test ping",
                       "disable_web_page_preview": True})]
    assert "SECRET" not in capsys.readouterr().out


def test_test_telegram_dry_run_needs_no_credentials(monkeypatch, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert bot.main(["--test-telegram", "--dry-run"]) == 0
    assert "ICT: Telegram test ping" in capsys.readouterr().out


def test_missing_credentials_fail_clearly(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        bot.main([])


def test_send_error_hides_token(monkeypatch):
    class R:
        status_code = 401
        text = "Unauthorized"

        def json(self):
            return {"ok": False}
    monkeypatch.setattr(tg.requests, "post", lambda *a, **k: R())
    with pytest.raises(RuntimeError) as e:
        tg.send("hi", "123:SECRET", "1")
    assert "SECRET" not in str(e.value)


def test_no_hardcoded_credentials_in_repo():
    import pathlib
    import re
    for f in list(pathlib.Path("live_bot").glob("*.py")) + list(pathlib.Path(".github").rglob("*.yml")):
        assert not re.search(r"\d{8,10}:[A-Za-z0-9_-]{30,}", f.read_text()), f


# ---------------------------------------------------------------- real replay (cached data)
def test_walk_forward_matches_backtest(tmp_path):
    """Stepping the bot through history alerts exactly the backtest's re-entries, once each."""
    from resample import load_bars, load_daily
    from live_bot.data import completed
    from run_locked import load_frozen, simulate
    fr = load_frozen()
    s = next(x for x in fr["setups"] if x["id"] == "GOLD_5M")
    a = C.ASSETS[s["asset"]]
    bars, daily = load_bars(a, "5m"), load_daily(a)
    if len(bars) < 1000:
        pytest.skip("data not cached")
    end = pd.Timestamp(C.LOCKED_END_DATE, tz="UTC")

    def fetch(_s, now):
        b = completed(bars[bars.index >= now - pd.Timedelta(days=180)], 5, now)
        return b, daily[(daily.index >= now - pd.Timedelta(days=600)) & (daily.index <= now)]
    full, _ = simulate(s, fr, *fetch(s, end))
    b_end = fetch(s, end)[0].index
    re = [t for t in full if t["kind"] == "re"]
    start = b_end[re[-3]["entry_i"]] - pd.Timedelta(days=2)
    expected = sum(1 for t in re if b_end[t["entry_i"]] > start)
    sent = []
    t = start
    while t <= end:
        bot.run(dict(fr, setups=[s]), t, fetch, sent.append, state_path=tmp_path / "s.json")
        t += pd.Timedelta(hours=1)
    fills = [m for m in sent if m.startswith("ICT: RE-ENTRY FILLED")]
    assert len(fills) == expected >= 3
    # every original trade is alerted once, on its signal bar (before the entry bar opens)
    orig = [t for t in full if t["kind"] == "orig" and b_end[t["signal_i"]] + pd.Timedelta(minutes=5) > start]
    signals = [m for m in sent if m.startswith("ICT: NEW TRADE SIGNAL")]
    assert len(signals) == len(orig) > 0
    assert len([m for m in sent if m.startswith("ICT: TRADE EXIT")]) >= len(orig) - 1
    assert len(sent) == len(set(sent))
    assert sent[0].startswith("ICT: Bot initialized")
