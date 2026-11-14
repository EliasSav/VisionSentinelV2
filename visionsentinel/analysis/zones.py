"""Per-camera zones, drawn once in the dashboard's zone editor (/zones) and saved next to the camera config.

- roadway (ROI): where traffic happens. Anything outside it (pavements, gardens, car parks) is ignored by
  the event engine, so people walking on the pavement never become "contact" with a car.
- stop zones: places where stopping is normal (give-way lines, parking strips, a bus stop). A vehicle that
  stops there does not raise "stopped after an abrupt stop", and people around a car parked there are normal.
  Hard braking and swerving still count there (a rear-end at a give-way line is a real accident).
- no-people zones (kind "island"): a traffic island or any place where the detector sees "people" in signs,
  bushes or statues. People detected there are ignored; vehicles there still count (a car on the island is news).

File format (configs/cameras/<camera>.zones.json), coordinates normalized to 0..1:
  {"camera": "giroc_cam04", "roi": [[x, y], ...],
   "stop_zones": [{"name": "give way, south", "kind": "give_way", "points": [[x, y], ...]}, ...]}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

KINDS = ("give_way", "parking", "bus_stop", "other", "island")
STOP_KINDS = ("give_way", "parking", "bus_stop", "other")


def zones_file(camera_config: Optional[str | Path], camera_id: str, root: Path) -> Path:
    if camera_config:
        p = Path(camera_config)
        return p.with_name(p.stem + ".zones.json")
    return root / "configs" / "cameras" / f"{camera_id}.zones.json"


def _points(raw) -> list[tuple[float, float]]:
    pts = []
    for p in raw or []:
        x, y = float(p[0]), float(p[1])
        pts.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    return pts


def clean(data: dict) -> dict:
    """Validates zones coming from the browser or a file (bad input raises ValueError)."""
    if not isinstance(data, dict):
        raise ValueError("zones must be an object")
    roi = _points(data.get("roi"))
    if roi and len(roi) < 3:
        raise ValueError("the roadway needs at least 3 points")
    stops = []
    for i, z in enumerate(data.get("stop_zones") or []):
        if isinstance(z, list):  # plain list of points (YAML style)
            z = {"points": z}
        pts = _points(z.get("points"))
        if len(pts) < 3:
            raise ValueError(f"stop zone {i + 1} needs at least 3 points")
        kind = z.get("kind", "other")
        stops.append({"name": str(z.get("name") or f"stop zone {i + 1}")[:60],
                      "kind": kind if kind in KINDS else "other", "points": [list(p) for p in pts]})
    return {"roi": [list(p) for p in roi], "stop_zones": stops}


def load(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return clean(json.loads(path.read_text(encoding="utf-8")))


def save(path: Path, camera_id: str, zones: dict) -> dict:
    z = clean(zones)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"camera": camera_id, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **z},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return z


def from_camera(cam) -> dict:
    """The zones currently in a CameraConfig, in file format."""
    stops = [{"name": f"stop zone {i + 1}", "kind": "other", "points": [list(p) for p in z]}
             for i, z in enumerate(cam.stop_zones)]
    stops += [{"name": f"no people {i + 1}", "kind": "island", "points": [list(p) for p in z]}
              for i, z in enumerate(getattr(cam, "no_people_zones", []))]
    return {"roi": [list(p) for p in cam.roi], "stop_zones": stops}


def split(zones: dict) -> tuple[list, list, list]:
    """(roadway, stop-zone polygons, no-people polygons) as lists of (x, y) tuples, for the event engine."""
    roi = [tuple(p) for p in zones.get("roi") or []]
    stops = [[tuple(p) for p in z["points"]] for z in zones.get("stop_zones") or [] if z.get("kind") in STOP_KINDS]
    no_people = [[tuple(p) for p in z["points"]] for z in zones.get("stop_zones") or [] if z.get("kind") == "island"]
    return roi, stops, no_people
