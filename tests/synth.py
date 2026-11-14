"""Synthetic scenarios: generated detections (no video, no YOLO) to test the logic exactly."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from visionsentinel.analysis.events import EventEngine
from visionsentinel.config import CameraConfig, EventConfig, TrackerConfig
from visionsentinel.perception.quality import QualityReport
from visionsentinel.perception.tracker import OcclusionAwareTracker, Track
from visionsentinel.structs import Detection

W, H = 1280, 720
FPS = 25.0


def box(cx: float, cy: float, w: float = 90, h: float = 45) -> np.ndarray:
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def feat(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = rng.random(72).astype(np.float32)
    return f / f.sum()


def quality(ts: float, vis_fn: Optional[Callable[[np.ndarray], float]] = None,
            occluded_frac: float = 0.0) -> QualityReport:
    rows, cols = 9, 16
    vis = np.ones((rows, cols), np.float32)
    q = QualityReport(ts=ts, visibility=vis, occluded=np.zeros((rows, cols), bool), global_visibility=1.0,
                      sharpness_ratio=1.0, contrast_ratio=1.0, luma=120.0, shift=(0.0, 0.0),
                      frame_size=(W, H), occluded_fraction=occluded_frac)
    if vis_fn is not None:
        q.visibility_at = vis_fn  # type: ignore[method-assign]
        q.occluded_at = lambda b: 1.0 - vis_fn(b)  # type: ignore[method-assign]
    return q


class Scene:
    """Runs the tracker + event engine on a function ts -> list of detections."""

    def __init__(self, tracker_cfg: Optional[TrackerConfig] = None, event_cfg: Optional[EventConfig] = None,
                 camera: Optional[CameraConfig] = None):
        Track._next_id = 1
        self.tracker = OcclusionAwareTracker(tracker_cfg or TrackerConfig())
        self.engine = EventEngine(event_cfg or EventConfig(), camera or CameraConfig())
        self.events: list[dict] = []

    def run(self, dets_at: Callable[[float], list[Detection]], duration: float,
            vis_at: Optional[Callable[[float, np.ndarray], float]] = None) -> "Scene":
        n = int(duration * FPS)
        for i in range(n):
            ts = i / FPS
            vf = (lambda b, ts=ts: vis_at(ts, b)) if vis_at else None
            self.tracker.update(dets_at(ts), ts, vf, frame_size=(W, H))
            self.events += self.engine.update(ts, self.tracker, quality(ts, vf))
        return self

    def signals(self, kind: Optional[str] = None) -> list[dict]:
        return [e for e in self.events if e["type"] == "signal" and (kind is None or e["kind"] == kind)]

    def confirmed(self) -> list:
        return [i for i in self.engine.incidents if i.state == "confirmed"]


def car(cx: float, cy: float, seed: int = 1, conf: float = 0.85, w: float = 90, h: float = 45,
        label: str = "car") -> Detection:
    return Detection(xyxy=box(cx, cy, w, h), conf=conf, label=label, feat=feat(seed))
