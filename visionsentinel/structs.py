"""Shared data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# COCO classes we care about -> internal name.
# COCO 'train' usually catches trams (Timișoara has trams).
COCO_TO_LABEL = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "tram",
    7: "truck",
    14: "bird",
}

VEHICLE = {"car", "truck", "bus", "tram"}
TWO_WHEELER = {"bicycle", "motorcycle"}
ROAD_USERS = VEHICLE | TWO_WHEELER | {"person"}
OCCLUDER_LABELS = {"bird"}


def label_group(label: str) -> str:
    if label in VEHICLE:
        return "vehicle"
    if label in TWO_WHEELER:
        return "two_wheeler"
    return label


@dataclass
class Detection:
    xyxy: np.ndarray  # (4,) float32, pixel coordinates in the original frame
    conf: float
    label: str
    feat: Optional[np.ndarray] = None  # appearance descriptor (HSV histogram)

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float32)


@dataclass
class FramePacket:
    image: np.ndarray
    ts: float  # seconds since the start of the source
    index: int


@dataclass
class Signal:
    """One observed clue (hard braking, contact, fallen person...)."""

    kind: str
    ts: float
    tracks: tuple[int, ...]
    confidence: float
    visibility: float
    location: tuple[float, float]  # point in the image (px)
    description: str
    phase: str = "impact"  # impact | aftermath
    inferred: bool = False  # inferred through an occlusion, not seen directly
    data: dict = field(default_factory=dict)
    event_ts: Optional[float] = None  # when it actually happened (e.g. the stop, not when we confirmed it)

    @property
    def when(self) -> float:
        return self.event_ts if self.event_ts is not None else self.ts

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "ts": round(self.ts, 3),
            "event_ts": round(self.when, 3),
            "tracks": list(self.tracks),
            "confidence": round(self.confidence, 3),
            "visibility": round(self.visibility, 3),
            "location": [round(self.location[0], 1), round(self.location[1], 1)],
            "description": self.description,
            "phase": self.phase,
            "inferred": self.inferred,
            "data": self.data,
        }
