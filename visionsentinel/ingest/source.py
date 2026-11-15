"""Video sources: file, RTSP, HLS (m3u8), webcam, or a public camera page (see resolve.py).

- For files, time comes from the frame number (deterministic, reproducible in tests).
- For live streams, a thread reads continuously and keeps only the latest frame (no growing delay
  if processing is slower), with automatic reconnection.
- HLS arrives in chunks: the player downloads a whole 8-10 s segment and FFmpeg can decode it in a
  fraction of a second. Without pacing, the system would see 250 frames in a burst and then nothing
  for 9 s (a "frozen" camera, broken tracks). So live frames are released at the pace of their own
  timestamps, and `ts` is the stream's media time: steady, even when the network stalls.
- Signed links expire (the Giroc one after ~4 h): a `resolver` gives a fresh link on every
  reconnect and shortly before the old one expires.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Callable, Iterator, Optional

import cv2

from ..structs import FramePacket

RTSP_OPTIONS = "rtsp_transport;tcp"
HLS_OPTIONS = "live_start_index;-2"  # start 2 segments from the live edge (~15-20 s behind, no stalls)


def is_live_source(src: str | int) -> bool:
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return True
    s = str(src).lower()
    return s.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://", "rtmp://"))


class VideoSource:
    def __init__(self, src: str | int, target_fps: float = 0.0, realtime: bool = False,
                 reconnect_s: float = 2.0, max_width: int = 0,
                 resolver: Optional[Callable[[], str]] = None):
        self.resolver = resolver
        self.src = int(src) if isinstance(src, str) and src.isdigit() else src
        self.live = is_live_source(self.src)
        self.target_fps = target_fps
        self.realtime = realtime
        self.reconnect_s = reconnect_s
        self.max_width = max_width
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 0.0
        self.frame_count = 0
        self.size = (0, 0)
        self.native_size = (0, 0)
        self.reconnects = 0
        self.last_error = ""
        # real-time playback of a file: frames more than this late are skipped, like a live camera does when
        # the computer is slower than the video (otherwise the "live" view falls further and further behind)
        self.max_lag_s = 0.3
        self.dropped = 0
        self._open()

        # state for live mode
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.monotonic()
        self._live_index = 0
        self.down_since: Optional[float] = None  # a live stream is reconnecting since (monotonic)

    # ------------------------------------------------------------------ helpers
    def _open(self) -> None:
        if isinstance(self.src, str) and self.live:
            s = self.src.lower()
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                HLS_OPTIONS if ".m3u8" in s else RTSP_OPTIONS if s.startswith("rtsp") else "")
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            shown = self.src if not (isinstance(self.src, str) and "token" in self.src) else "the stream"
            raise RuntimeError(f"Cannot open the video source: {shown}")
        if self.live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 < fps < 121 else 25.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.native_size = (w, h)
        self.size = self._scaled_size(w, h)

    def _scaled_size(self, w: int, h: int) -> tuple[int, int]:
        if self.max_width and w > self.max_width:
            return self.max_width, int(round(h * self.max_width / w))
        return w, h

    def _fit(self, frame):
        """Downscales big frames (e.g. the 2688x1520 Giroc camera) to `max_width`: detection runs at
        1280 anyway, and every later step (quality map, JPEG buffer, dashboard) gets cheaper."""
        h, w = frame.shape[:2]
        if self.max_width and w > self.max_width:
            nw, nh = self._scaled_size(w, h)
            frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        return frame

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if (self.frame_count and not self.live) else 0.0

    # ------------------------------------------------------------------ files
    def _iter_file(self) -> Iterator[FramePacket]:
        step = 1
        if self.target_fps and self.target_fps < self.fps:
            step = max(1, round(self.fps / self.target_fps))
        idx = -1
        wall0 = time.monotonic()
        while True:
            ok = self.cap.grab()
            if not ok:
                break
            idx += 1
            if idx % step:
                continue
            ts = idx / self.fps
            if self.realtime and ts - (time.monotonic() - wall0) < -self.max_lag_s:
                self.dropped += 1  # too late: skip it (cheap, not decoded to an image)
                continue
            ok, frame = self.cap.retrieve()
            if not ok or frame is None:
                continue
            if self.realtime:
                delay = ts - (time.monotonic() - wall0)
                if delay > 0:
                    time.sleep(delay)
            yield FramePacket(image=self._fit(frame), ts=ts, index=idx)

    # ------------------------------------------------------------------ live
    def stalled_for(self) -> float:
        """Seconds since a live stream stopped delivering (0 while it plays): run.py tells the dashboard."""
        return 0.0 if self.down_since is None else time.monotonic() - self.down_since

    def _reconnect(self) -> None:
        if self.down_since is None:
            self.down_since = time.monotonic()
        try:
            self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        while self._running:
            time.sleep(self.reconnect_s)
            try:
                if self.resolver is not None:
                    self.src = self.resolver()  # a fresh signed link
                self._open()
                self.reconnects += 1
                self.down_since = None
                return
            except Exception as e:  # noqa: BLE001 - keep trying: the camera or the network will come back
                self.last_error = f"{type(e).__name__}: {e}"[:200]
                # the page answers but offers no public stream: ask it again every 2 min, not every 30 s (the
                # operator's page may be limiting how often one address asks for a link)
                cap = 120.0 if "no public stream" in self.last_error else 30.0
                self.reconnect_s = min(max(self.reconnect_s * 1.5, 30.0 if cap > 30 else 0.0), cap)

    def _refresh_due(self) -> bool:
        """True shortly before a signed link expires (checked against the resolver, at most once a minute)."""
        exp = getattr(self.resolver, "expires_in", None)
        if not callable(exp) or time.time() - getattr(self.resolver, "resolved_at", 0.0) < 60.0:
            return False
        left = exp()
        return left is not None and left < 90.0

    def _reader(self) -> None:
        pace = isinstance(self.src, str)  # network streams; a webcam already delivers in real time
        ts_base = 0.0  # media time at the start of the current connection
        pts0: Optional[float] = None
        rel = 0.0  # media time since the start of the current connection
        n_conn = 0  # frames read on the current connection
        last_ts = -1.0
        last_wall = time.monotonic()
        wall_anchor = last_wall
        while self._running:
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if not ok or frame is None or self._refresh_due():
                self._reconnect()
                # media time keeps running across the outage, so tracks see a real gap, not a jump back
                ts_base = max(last_ts, 0.0) + (time.monotonic() - last_wall)
                pts0, n_conn = None, 0
                self.reconnect_s = 2.0
                continue
            # media time of this frame: the stream's own timestamps (frame count / fps if they are missing)
            pts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if pace else 0.0
            if pts0 is None:
                pts0, wall_anchor, rel = pts, time.monotonic(), 0.0
            elif pace and pts > 0:
                cand = pts - pts0
                if cand <= rel or cand - rel > 2.0:
                    # stuck, backwards or a big jump (a stream discontinuity): continue smoothly from here
                    cand = rel + 1.0 / self.fps
                    pts0 = pts - cand
                rel = cand
            else:
                rel = n_conn / self.fps
            n_conn += 1
            ts = ts_base + rel
            if ts <= last_ts:
                ts = last_ts + 1.0 / self.fps
            if pace:
                ahead = (wall_anchor + rel) - time.monotonic()
                if ahead > 0:
                    time.sleep(min(ahead, 1.0))
                elif ahead < -3.0:
                    wall_anchor -= ahead  # fell behind (slow network/decoder): resync instead of racing
            last_ts, last_wall = ts, time.monotonic()
            pkt = FramePacket(image=self._fit(frame), ts=ts, index=self._live_index)
            self._live_index += 1
            with self._lock:
                self._latest = pkt

    def _iter_live(self) -> Iterator[FramePacket]:
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        last_index = -1
        min_dt = 1.0 / self.target_fps if self.target_fps else 0.0
        last_ts = -1e9
        while self._running:
            with self._lock:
                pkt = self._latest
            if pkt is None or pkt.index == last_index or (pkt.ts - last_ts) < min_dt:
                time.sleep(0.003)
                continue
            last_index, last_ts = pkt.index, pkt.ts
            yield pkt

    def __iter__(self) -> Iterator[FramePacket]:
        return self._iter_live() if self.live else self._iter_file()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()
