"""The full per-frame pipeline: detection -> image quality -> tracking -> events."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .analysis.events import EventEngine
from .config import Settings
from .perception.detector import Detector, appearance_feature, create_detector
from .perception.quality import FrameQualityAnalyzer, QualityReport
from .perception.tracker import OcclusionAwareTracker, Track
from .structs import OCCLUDER_LABELS, ROAD_USERS, Detection


@dataclass
class FrameResult:
    ts: float
    index: int
    detections: list[Detection]
    tracks: list[Track]
    quality: QualityReport
    events: list[dict]
    timings_ms: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, settings: Settings, detector: Optional[Detector] = None):
        self.settings = settings
        self.detector = detector or create_detector(settings.detector)
        self.tracker = OcclusionAwareTracker(settings.tracker)
        self.quality = FrameQualityAnalyzer(settings.quality)
        self.events = EventEngine(settings.events, settings.camera)
        self.events.patch_provider = self.quality.patch  # "what was in this area a few seconds ago?"

    def process(self, frame: np.ndarray, ts: float, index: int = 0) -> FrameResult:
        t0 = time.perf_counter()
        set_key = getattr(self.detector, "set_key", None)
        if set_key is not None:
            set_key(index)  # a detection cache replays the detections of this exact frame
        dets = self.detector(frame)
        t1 = time.perf_counter()

        occluders = [d.xyxy for d in dets if d.label in OCCLUDER_LABELS]
        road = [d for d in dets if d.label in ROAD_USERS]
        hc = self.settings.tracker.high_conf
        for d in road:
            if d.conf >= hc * 0.8:
                d.feat = appearance_feature(frame, d.xyxy)
        explained = [d.xyxy for d in road if d.conf >= 0.3]
        q = self.quality.analyze(frame, ts, explained, occluders)
        if q.scene_cut:
            self.tracker.reset()
            self.events.reset_tracks()
        t2 = time.perf_counter()

        tracks = self.tracker.update(road, ts, q.visibility_at, frame_size=(frame.shape[1], frame.shape[0]))
        t3 = time.perf_counter()
        evs = self.events.update(ts, self.tracker, q)
        t4 = time.perf_counter()
        return FrameResult(ts=ts, index=index, detections=dets, tracks=list(tracks), quality=q, events=evs,
                           timings_ms={"detect": (t1 - t0) * 1e3, "quality": (t2 - t1) * 1e3,
                                       "track": (t3 - t2) * 1e3, "events": (t4 - t3) * 1e3})
