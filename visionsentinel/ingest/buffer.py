"""Ring buffer with the last N seconds of video, kept compressed (JPEG) in memory.

30 s of 720p at 30 fps is ~2.5 GB uncompressed; as JPEG (q=85) it is ~100 MB.
The incident clip (the seconds before + after) and the key frames come from here.
Each frame also keeps metadata: how visible the scene was and where the vehicles were.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class BufferedFrame:
    ts: float
    jpeg: bytes
    visibility: float = 1.0  # overall visibility (0..1)
    occluded: float = 0.0  # fraction of the image that is occluded
    sharpness: float = 1.0  # sharpness relative to normal (~1 = normal)
    usable: bool = True
    boxes: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)  # track id -> xyxy

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


class FrameRingBuffer:
    def __init__(self, seconds: float = 30.0, jpeg_quality: int = 85):
        self.seconds = seconds
        self.jpeg_quality = jpeg_quality
        self._items: deque[BufferedFrame] = deque()
        self._lock = threading.Lock()
        self.size: tuple[int, int] = (0, 0)

    def push(self, ts: float, frame: np.ndarray, visibility: float = 1.0, occluded: float = 0.0,
             sharpness: float = 1.0, usable: bool = True,
             boxes: Optional[dict[int, tuple[float, float, float, float]]] = None) -> Optional[bytes]:
        """Stores the frame; returns its JPEG (reused by the live dashboard, so it is encoded only once)."""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return None
        self.size = (frame.shape[1], frame.shape[0])
        item = BufferedFrame(ts=ts, jpeg=buf.tobytes(), visibility=visibility, occluded=occluded,
                             sharpness=sharpness, usable=usable, boxes=dict(boxes or {}))
        with self._lock:
            self._items.append(item)
            while self._items and ts - self._items[0].ts > self.seconds:
                self._items.popleft()
        return item.jpeg

    def window(self, t0: float, t1: float) -> list[BufferedFrame]:
        with self._lock:
            return [f for f in self._items if t0 <= f.ts <= t1]

    def nearest(self, ts: float) -> Optional[BufferedFrame]:
        with self._lock:
            if not self._items:
                return None
            return min(self._items, key=lambda f: abs(f.ts - ts))

    @property
    def last_ts(self) -> float:
        with self._lock:
            return self._items[-1].ts if self._items else 0.0

    def __len__(self) -> int:
        return len(self._items)
