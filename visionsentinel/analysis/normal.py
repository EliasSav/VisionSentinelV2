"""What normal traffic looks like at one camera, learned from footage without accidents.

    python -m visionsentinel.run --camera configs/cameras/giroc_cam04.yaml --learn --web

watches normal traffic and counts, in every cell of a 16x9 grid over the image, the signals the rules raise
there (a queue at a give-way line raises "stopped" signals, a bush raises "person down", a parked car's driver
raises "people around"). The counts are saved to configs/cameras/<camera>.normal.json and every --learn run
adds to them (delete the file to start over).

In normal runs, a signal of a kind that is common in that cell in normal traffic gets a lower confidence, so it
needs more evidence before it becomes an alert. It is never silenced: the confidence keeps at least half its
value, and a real crash raises several strong signals at once.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

COLS, ROWS = 16, 9
MIN_SECONDS = 600.0  # below 10 minutes of normal traffic we know too little to change anything
HALF_RATE = 4.0  # signals per hour in a cell at which a signal there keeps half its confidence
FLOOR = 0.5  # the most a signal is ever discounted


def normal_file(camera_config: Optional[str | Path], camera_id: str, root: Path) -> Path:
    if camera_config:
        p = Path(camera_config)
        return p.with_name(p.stem + ".normal.json")
    return root / "configs" / "cameras" / f"{camera_id}.normal.json"


class NormalModel:
    def __init__(self, cols: int = COLS, rows: int = ROWS):
        self.cols, self.rows = cols, rows
        self.counts: dict[str, np.ndarray] = {}
        self.seconds = 0.0  # normal traffic observed (usable frames only)
        self.sessions = 0

    # ------------------------------------------------------------------ learning
    def _cell(self, xn: float, yn: float) -> tuple[int, int]:
        c = int(np.clip(xn * self.cols, 0, self.cols - 1))
        r = int(np.clip(yn * self.rows, 0, self.rows - 1))
        return r, c

    def observe(self, kind: str, xn: float, yn: float) -> None:
        grid = self.counts.setdefault(kind, np.zeros((self.rows, self.cols), np.float32))
        grid[self._cell(xn, yn)] += 1

    def add_time(self, dt: float) -> None:
        self.seconds += max(0.0, min(dt, 2.0))  # a stall or a reconnect is not "observed traffic"

    # ------------------------------------------------------------------ using
    @property
    def hours(self) -> float:
        return self.seconds / 3600.0

    @property
    def ready(self) -> bool:
        return self.seconds >= MIN_SECONDS

    def rate(self, kind: str, xn: float, yn: float) -> float:
        """Signals of this kind per hour of normal traffic around this point (the cell + half its neighbours)."""
        grid = self.counts.get(kind)
        if grid is None:
            return 0.0
        r, c = self._cell(xn, yn)
        win = grid[max(0, r - 1):r + 2, max(0, c - 1):c + 2]
        n = 0.5 * float(win.sum()) + 0.5 * float(grid[r, c])
        # a small prior on time, so one signal in a short session is not taken as "every 10 minutes"
        return n / (self.hours + 0.25)

    def factor(self, kind: str, xn: float, yn: float) -> float:
        """How much to trust a new signal of this kind here (1 = fully, FLOOR = it happens all the time)."""
        if not self.ready:
            return 1.0
        return max(FLOOR, 1.0 / (1.0 + self.rate(kind, xn, yn) / HALF_RATE))

    def summary(self) -> dict:
        total = int(sum(g.sum() for g in self.counts.values()))
        per_kind = {k: int(g.sum()) for k, g in sorted(self.counts.items())}
        return {"hours": round(self.hours, 2), "signals": total, "per_kind": per_kind, "ready": self.ready}

    def hot_spots(self, top: int = 5) -> list[dict]:
        """The cells where normal traffic raises the most signals (for the learning report)."""
        out = []
        for kind, g in self.counts.items():
            for r, c in zip(*np.nonzero(g)):
                out.append({"kind": kind, "x": round((c + 0.5) / self.cols, 3), "y": round((r + 0.5) / self.rows, 3),
                            "count": int(g[r, c]), "per_hour": round(float(g[r, c]) / max(self.hours, 1e-6), 1)})
        return sorted(out, key=lambda d: -d["count"])[:top]

    # ------------------------------------------------------------------ file
    def to_dict(self, camera_id: str = "") -> dict:
        return {"camera": camera_id, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "grid": [self.cols, self.rows],
                "seconds": round(self.seconds, 1), "sessions": self.sessions,
                "counts": {k: g.astype(int).tolist() for k, g in sorted(self.counts.items())}}

    @classmethod
    def from_dict(cls, d: dict) -> "NormalModel":
        cols, rows = d.get("grid", [COLS, ROWS])
        m = cls(int(cols), int(rows))
        m.seconds = float(d.get("seconds", 0.0))
        m.sessions = int(d.get("sessions", 0))
        for k, g in (d.get("counts") or {}).items():
            a = np.array(g, np.float32)
            if a.shape == (m.rows, m.cols):
                m.counts[str(k)] = a
        return m

    @classmethod
    def load(cls, path: Path) -> Optional["NormalModel"]:
        if not path.exists():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path, camera_id: str = "") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(camera_id), separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
