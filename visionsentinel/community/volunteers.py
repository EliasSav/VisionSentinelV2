"""The volunteers who signed up to be asked for help near a camera.

Each one has: an approximate location (rounded to ~100 m), a radius (how far they would go), whether they declared a
valid first-aid certificate (they alone are called to serious cases, community/safety.py), which version of the sign-up
terms they accepted and when (18+, voluntary and on their own responsibility, their own safety first, 112 first;
someone who did not accept them is never called), a language, a private ntfy topic (where their pushes go) and a secret
token (to unsubscribe). Kept in a small JSON file on the server (`community.store`), never in git, deleted when they
unsubscribe.
"""
from __future__ import annotations

import json
import math
import secrets
import threading
import time
from pathlib import Path
from typing import Optional


def distance_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in metres (haversine)."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


class VolunteerRegistry:
    MAX = 5000

    def __init__(self, path: Path, radii_m: list[int], default_radius_m: int):
        self.path = Path(path)
        self.radii_m = sorted(set(int(r) for r in radii_m)) or [1000]
        self.default_radius_m = int(default_radius_m)
        self._lock = threading.Lock()
        self.items: list[dict] = []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.items = [v for v in data.get("volunteers", []) if isinstance(v, dict) and v.get("topic")]
        except (OSError, ValueError):
            self.items = []
        # sign-ups from before the terms (18+, own responsibility) can never be called: they are dropped, so the
        # count shows only people who can actually be asked to help
        kept = [v for v in self.items if accepted_terms(v)]
        self.dropped = len(self.items) - len(kept)
        if self.dropped:
            self.items = kept
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"volunteers": self.items}, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def register(self, lat: float, lng: float, radius_m: Optional[int] = None, first_aid: bool = False,
                 lang: str = "ro", place: str = "", terms: str = "") -> dict:
        """Raises ValueError on bad input. `terms` = the version of the sign-up terms the person accepted (required)."""
        if not terms:
            raise ValueError("the sign-up terms must be accepted")
        lat, lng = float(lat), float(lng)
        if not (-90 <= lat <= 90 and -180 <= lng <= 180) or (lat == 0 and lng == 0):
            raise ValueError("the location is not valid")
        radius = int(radius_m or self.default_radius_m)
        if radius not in self.radii_m:
            radius = min(self.radii_m, key=lambda r: abs(r - radius))
        v = {
            "id": secrets.token_hex(4),
            "topic": "vs-" + secrets.token_hex(10),  # private: whoever knows it receives the pushes
            "token": secrets.token_urlsafe(16),  # to unsubscribe
            "lat": round(lat, 3), "lng": round(lng, 3),  # ~100 m: enough to know "near", not the house
            "radius_m": radius, "first_aid": bool(first_aid), "lang": "en" if lang == "en" else "ro",
            "place": str(place)[:80], "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "alerts": [],
            "terms": str(terms)[:40], "terms_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with self._lock:
            if len(self.items) >= self.MAX:
                raise ValueError("too many volunteers registered on this server")
            self.items.append(v)
            self._save()
        return dict(v)

    def remove(self, token: str) -> bool:
        with self._lock:
            n = len(self.items)
            self.items = [v for v in self.items if not secrets.compare_digest(str(v.get("token", "")), str(token))]
            if len(self.items) == n:
                return False
            self._save()
            return True

    def by_token(self, token: str) -> Optional[dict]:
        with self._lock:
            return next((dict(v) for v in self.items if secrets.compare_digest(str(v.get("token", "")), str(token))),
                        None)

    def near(self, lat: float, lng: float) -> list[tuple[dict, float]]:
        """The volunteers whose radius covers this point, nearest first."""
        with self._lock:
            out = [(dict(v), distance_m(v["lat"], v["lng"], lat, lng)) for v in self.items]
        return sorted([(v, d) for v, d in out if d <= v["radius_m"]], key=lambda x: x[1])

    def everyone(self) -> list[tuple[dict, Optional[float]]]:
        with self._lock:
            return [(dict(v), None) for v in self.items]

    def note_alert(self, vid: str, max_per_10min: int) -> bool:
        """True if this volunteer may get one more alert now (and counts it)."""
        now = time.time()
        with self._lock:
            v = next((x for x in self.items if x["id"] == vid), None)
            if v is None:
                return False
            recent = [t for t in v.get("alerts", []) if now - t < 600]
            if len(recent) >= max_per_10min:
                v["alerts"] = recent
                return False
            v["alerts"] = recent + [now]
            self._save()
            return True

    def count(self) -> int:
        with self._lock:
            return len(self.items)


def accepted_terms(v: dict) -> bool:
    """Signed up with the terms (18+, own responsibility, own safety first). Older sign-ups without them are not called."""
    return bool(v.get("terms"))
