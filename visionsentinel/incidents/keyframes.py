"""Choosing the key frames for verification and the report.

For each target moment (before the impact, impact, after, confirmation) we pick the CLEAREST frame
around it: high visibility, little occlusion, out-of-focus images excluded, with the involved vehicles
visible. If a bird flew right in front of the camera at the impact, we take the frame just before or
after it. Plus a zoomed crop of the incident area (small objects become visible).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..ingest.buffer import BufferedFrame


@dataclass
class Keyframe:
    label: str  # "reference" | "before" | "impact" | "after" | "confirmation" | "detail"
    rel_t: float  # seconds relative to the impact
    ts: float
    image: np.ndarray
    visibility: float
    is_crop: bool = False
    region: Optional[tuple[int, int, int, int]] = None  # region of interest (xyxy) in the full frame
    zoom: float = 1.0  # how much a close-up was magnified (a 4x crop is blurry: no reading damage from blur)

    @property
    def caption(self) -> str:
        return f"{self.label} ({self.rel_t:+.1f} s)"


def primary_tracks(incident: dict, window_s: float = 3.0) -> set[int]:
    """The primary road users: those in the signals around the impact (not the vehicles that stopped
    nearby later and were merged into the incident)."""
    t0 = incident["impact_ts"]
    ids = {t for s in incident.get("signals", []) if s.get("event_ts", s["ts"]) <= t0 + window_s
           for t in s["tracks"]}
    return ids or set(incident.get("tracks", []))


def frame_score(f: BufferedFrame, track_ids: set[int]) -> float:
    s = 0.6 * f.visibility + 0.4 * min(f.sharpness, 1.2) / 1.2 - 1.0 * f.occluded
    if not f.usable:
        s -= 1.0
    if track_ids:
        s += 0.25 * len(track_ids & set(f.boxes)) / len(track_ids)
    return s


def incident_region(frames: list[BufferedFrame], track_ids: set[int], location: tuple[float, float],
                    size: tuple[int, int], pad: float = 0.6, min_side: int = 160,
                    max_frac: float = 0.55) -> tuple[int, int, int, int]:
    """Union of the involved vehicles' boxes (around the impact), enlarged; otherwise a square around the location.
    Never more than `max_frac` of the picture: a close-up of the whole picture shows the AI nothing new."""
    W, H = size
    boxes = [f.boxes[t] for f in frames for t in track_ids if t in f.boxes]
    if boxes:
        b = np.array(boxes)
        x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    else:
        x1 = x2 = location[0]
        y1 = y2 = location[1]
    w, h = max(x2 - x1, min_side), max(y2 - y1, min_side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = w * (1 + pad), h * (1 + pad)
    if w > max_frac * W:
        w, cx = max_frac * W, location[0]
    if h > max_frac * H:
        h = max_frac * H
        cy = location[1] - 0.2 * h  # the location is where the vehicles touch the road: show what is above it
    side_w, side_h = min(w, W), min(h, H)
    x1 = int(np.clip(cx - side_w / 2, 0, W - side_w))
    y1 = int(np.clip(cy - side_h / 2, 0, H - side_h))
    return x1, y1, int(x1 + side_w), int(y1 + side_h)


def select_keyframes(frames: list[BufferedFrame], impact_ts: float, confirmed_ts: Optional[float],
                     track_ids: set[int], location: tuple[float, float], size: tuple[int, int],
                     search_s: float = 0.5) -> list[Keyframe]:
    if not frames:
        return []
    targets = [("before", -2.0), ("before", -0.7), ("impact", 0.0), ("after", 0.8), ("after", 2.5)]
    if confirmed_ts is not None and confirmed_ts - impact_ts > 3.5:
        targets.append(("confirmation", confirmed_ts - impact_ts))
    chosen: list[Keyframe] = []
    used: set[float] = set()
    for label, rel in targets:
        t = impact_ts + rel
        cands = [f for f in frames if abs(f.ts - t) <= search_s and f.ts not in used]
        if not cands:
            continue
        # for "before" we do not want to jump past the impact, and vice versa
        if label == "before":
            cands = [f for f in cands if f.ts < impact_ts] or cands
        elif label in ("after", "confirmation"):
            cands = [f for f in cands if f.ts > impact_ts] or cands
        best = max(cands, key=lambda f: frame_score(f, track_ids) - 0.15 * abs(f.ts - t))
        used.add(best.ts)
        chosen.append(Keyframe(label=label, rel_t=best.ts - impact_ts, ts=best.ts, image=best.image(),
                               visibility=best.visibility))
    # a reference: the same view ~15 s earlier, before anything happened. It shows the AI which vehicles were
    # already parked or waiting there (a stopped car that was already there is not an accident)
    early = [f for f in frames if impact_ts - 20.0 <= f.ts <= impact_ts - 8.0]
    if early:
        ref = max(early, key=lambda f: frame_score(f, set()) - 0.05 * abs(f.ts - (impact_ts - 15.0)))
        chosen.append(Keyframe(label="reference", rel_t=ref.ts - impact_ts, ts=ref.ts, image=ref.image(),
                               visibility=ref.visibility))
    chosen.sort(key=lambda k: k.ts)

    # region of interest + zoomed crops (impact and after)
    # where the involved road users are AT the impact (over a longer window they drive across half the picture)
    around = [f for f in frames if impact_ts - 0.5 <= f.ts <= impact_ts + 1.0]
    region = incident_region(around, track_ids, location, size)
    for k in chosen:
        k.region = region
    for label in ("impact", "after"):
        src = next((k for k in chosen if k.label == label), None)
        if src is None:
            continue
        x1, y1, x2, y2 = region
        crop = src.image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        scale = 512 / max(crop.shape[:2])
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        chosen.append(Keyframe(label="detail", rel_t=src.rel_t, ts=src.ts, image=crop, visibility=src.visibility,
                               is_crop=True, region=region, zoom=max(1.0, scale)))
    return chosen


def annotate_region(img: np.ndarray, region: Optional[tuple[int, int, int, int]], color=(0, 220, 255)) -> np.ndarray:
    """Outline of the region of interest over the full frame (shows the model where to look)."""
    if region is None:
        return img
    out = img.copy()
    t = max(2, int(round(max(img.shape[:2]) / 400)))
    cv2.rectangle(out, region[:2], region[2:], color, t)
    return out
