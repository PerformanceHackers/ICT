"""live_bot/state.json persistence (atomic write)."""
from __future__ import annotations

import json
import os
from pathlib import Path

STATE_FILE = Path(__file__).resolve().parent / "state.json"
MAX_SENT = 300          # remembered alert keys per setup (dedupe safety net)


def load(path: Path = STATE_FILE) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save(state: dict, path: Path = STATE_FILE) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
