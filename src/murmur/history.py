"""A local, append-only log of what was dictated."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from murmur.config import DATA_DIR

HISTORY_PATH = DATA_DIR / "history.jsonl"


def record(raw: str, text: str, audio_seconds: float, path: Path = HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "audio_seconds": round(audio_seconds, 2),
        "raw": raw,
        "text": text,
    }
    with path.open("a") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    path.chmod(0o600)
