"""Start the volunteer list from zero (e.g. before the presentation, after testing with your own phones).

    python scripts/reset_volunteers.py

Stop VisionSentinel first (Ctrl+C): a running program keeps its list in memory and would write it back. Nothing is
deleted: the old list is moved to community/volunteers-<date-time>.bak.json. The phones that signed up keep their
ntfy channel, but nothing is sent to it any more; they can sign up again on /volunteer.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visionsentinel.config import load_settings  # noqa: E402


def main() -> int:
    store = ROOT / load_settings(ROOT / "configs" / "default.yaml").community.store
    if not store.exists():
        print(f"No volunteer list yet ({store.relative_to(ROOT)}): nothing to reset.")
        return 0
    try:
        n = len(json.loads(store.read_text(encoding="utf-8")).get("volunteers", []))
    except (OSError, ValueError):
        n = "?"
    backup = store.with_name(f"{store.stem}-{time.strftime('%Y%m%d-%H%M%S')}.bak.json")
    store.replace(backup)
    print(f"The volunteer list is empty now ({n} sign-ups moved to {backup.relative_to(ROOT)}).")
    print("Start VisionSentinel again: the counter on the main page starts from 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
