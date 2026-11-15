"""Live state shared between the video loop and the web server (dashboard).

The video loop publishes: the clean frame + a vector description of what the system sees (drawn by
the browser, sharp at any screen size), the rendered frame for the MJPEG fallback, the events and
the statistics. The server hands them to browsers. Everything is in memory: no database, no internet.
"""
from __future__ import annotations

import json
import queue
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class LiveHub:
    def __init__(self, camera: dict, max_events: int = 400, stream_width: int = 1280, stream_fps: float = 15.0,
                 raw_fps: float = 25.0, raw_max_width: int = 1920, raw_quality: int = 88,
                 remote_max_width: int = 0, remote_quality: int = 0, remote_fps: float = 0.0):
        self.camera = camera
        self.lock = threading.Lock()
        # MJPEG fallback: the frame with the overlay baked in
        self.frame_cond = threading.Condition()
        self.frame_jpeg: Optional[bytes] = None
        self.frame_id = 0
        self.viewers = 0
        self.stream_width = stream_width
        self.min_dt = 1.0 / stream_fps
        self._last_frame_t = 0.0
        # crisp stream: the clean frame + the overlay description, drawn by the browser
        self.raw_cond = threading.Condition()
        self.raw_id = 0
        self._raw: Optional[tuple[int, dict, Optional[bytes], Optional[np.ndarray]]] = None
        self._raw_encoded: tuple[int, bytes] = (-1, b"")
        self._raw_encode_lock = threading.Lock()
        self.raw_min_dt = 1.0 / raw_fps
        self.raw_max_width = raw_max_width
        self.raw_quality = raw_quality
        self._raw_last_t = 0.0
        self._raw_seen = 0.0  # last time a browser asked for a crisp frame
        # browsers that come through the public proxy (the cloud server, X-Forwarded-For): a lighter picture at a
        # lower rate, so a laptop behind an ssh tunnel does not push full frames up its own internet line.
        # 0 = the same as local viewers.
        self.remote_max_width = remote_max_width
        self.remote_quality = remote_quality
        self.remote_min_dt = 1.0 / remote_fps if remote_fps > 0 else 0.0
        self._raw_times: dict[int, float] = {}  # frame id -> when it was published (the remote rate limit)
        self._remote_encoded: tuple[int, bytes] = (-1, b"")
        self._remote_encode_lock = threading.Lock()
        # events and state
        self.events: deque[dict] = deque(maxlen=max_events)
        self.subscribers: list[queue.Queue] = []
        self.stats: dict = {}
        self.series: deque[dict] = deque(maxlen=900)  # ~the last minutes: visibility, objects, fps
        self.incidents: dict[int, dict] = {}
        self.folders: dict[int, Path] = {}
        self.started = time.time()
        self.finished = False
        self.community = None  # community.alerts.CommunityAlerter (volunteers), set by run.py
        self.start_event = threading.Event()  # --wait-start: the presenter pressed Start
        self.zones_callback = None  # (zones dict) -> zones dict as saved, set by run.py

    # ------------------------------------------------------------------ publishing (video loop)
    def wants_raw(self) -> bool:
        return time.time() - self._raw_seen < 3.0

    def publish_raw(self, overlay: dict, jpeg: Optional[bytes] = None, image: Optional[np.ndarray] = None) -> None:
        """The clean frame (already-encoded JPEG, or an image the server encodes on demand) + its overlay."""
        now = time.perf_counter()
        if not self.wants_raw() or now - self._raw_last_t < self.raw_min_dt or (jpeg is None and image is None):
            return
        self._raw_last_t = now
        with self.raw_cond:
            self.raw_id += 1
            self._raw = (self.raw_id, {**overlay, "id": self.raw_id}, jpeg, image)
            self._raw_times[self.raw_id] = now
            if len(self._raw_times) > 300:
                for k in sorted(self._raw_times)[:-200]:
                    del self._raw_times[k]
            self.raw_cond.notify_all()

    def publish_frame(self, img: np.ndarray) -> None:
        now = time.perf_counter()
        if self.viewers <= 0 or now - self._last_frame_t < self.min_dt:
            return  # no JPEG encoding when nobody is watching
        self._last_frame_t = now
        h, w = img.shape[:2]
        if w > self.stream_width:
            s = self.stream_width / w
            img = cv2.resize(img, (self.stream_width, int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self.frame_cond:
            self.frame_jpeg = buf.tobytes()
            self.frame_id += 1
            self.frame_cond.notify_all()

    def publish_stats(self, stats: dict) -> None:
        with self.lock:
            self.stats = stats
            last = self.series[-1]["ts"] if self.series else -1e9
            if stats.get("ts", 0) - last >= 0.2 or stats.get("ts", 0) < last:
                self.series.append({k: stats.get(k) for k in ("ts", "visibility", "tracks", "fps")})

    def publish_event(self, e: dict) -> None:
        e = dict(e)
        e.setdefault("wall", time.time())
        with self.lock:
            self._apply(e)
            self.events.append(e)
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait(e)
            except queue.Full:
                pass

    def _apply(self, e: dict) -> None:
        t = e["type"]
        if t == "stream.down":  # a live camera stopped delivering: the page says so instead of a frozen picture
            self.camera["stream_down"] = {"reason": e.get("reason", ""), "wall": e.get("wall")}
        elif t == "stream.reconnected":
            self.camera.pop("stream_down", None)
        if t in ("incident.created", "incident.confirmed", "incident.expired"):
            inc = dict(e["incident"])
            prev = self.incidents.get(inc["id"], {})
            for k in ("verification_detail", "folder", "files", "community"):
                if k in prev:
                    inc[k] = prev[k]
            self.incidents[inc["id"]] = inc
        elif t == "incident.updated" and e.get("incident_id") in self.incidents:
            self.incidents[e["incident_id"]].update({"score": e["score"], "state": e["state"]})
        elif t == "incident.reported" and e.get("incident_id") in self.incidents:
            # the dossier exists (the AI may still be checking): its files can be opened already
            self._set_folder(self.incidents[e["incident_id"]], e)
        elif t == "incident.verified" and e.get("incident_id") in self.incidents:
            inc = self.incidents[e["incident_id"]]
            inc["verification"] = e["status"]
            inc["verification_detail"] = {k: e.get(k) for k in ("status", "status_text", "model", "latency_s",
                                                                 "description", "error", "result", "opinions",
                                                                 "decided_by")}
            self._set_folder(inc, e)
        elif t.startswith("community.") and e.get("incident_id") in self.incidents:
            c = self.incidents[e["incident_id"]].setdefault("community", {})
            c["counts"] = e.get("counts") or c.get("counts")
            for k in ("demo", "source", "first_aid", "level", "safety"):
                if k in e:
                    c[k] = e[k]
            if t == "community.stopped":
                c["stopped"] = e.get("reasons_text") or "a new danger"
            elif t == "community.enough":
                c["enough"] = True

    def history(self) -> dict:
        """The long-term history (Tiger Data), when the run keeps one (run.py sets history_provider)."""
        provider = getattr(self, "history_provider", None)
        if provider is None:
            return {"error": "no history database is configured (TIGER_DATABASE_URL)"}
        return provider()

    def _set_folder(self, inc: dict, e: dict) -> None:
        if not e.get("folder"):
            return
        folder = Path(e["folder"])
        self.folders[e["incident_id"]] = folder
        inc["folder"] = folder.name
        inc["files"] = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

    # ------------------------------------------------------------------ reading (server)
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "camera": self.camera,
                "stats": dict(self.stats),
                "series": list(self.series),
                "incidents": sorted(self.incidents.values(), key=lambda i: i["id"], reverse=True),
                "events": list(self.events)[-120:],
                "started": self.started,
                "finished": self.finished,
            }

    def wait_frame(self, last_id: int, timeout: float = 2.0) -> tuple[int, Optional[bytes]]:
        with self.frame_cond:
            if self.frame_id == last_id:
                self.frame_cond.wait(timeout=timeout)
            return self.frame_id, self.frame_jpeg

    def wait_raw(self, after: int, timeout: float = 2.0, remote: bool = False) -> Optional[bytes]:
        """Waits for a crisp frame newer than `after`. Returns the packet
        [4-byte big-endian JSON length][overlay JSON][JPEG], or None on timeout.
        `remote` (a browser behind the public proxy): at most remote_fps frames a second, encoded lighter."""
        self._raw_seen = time.time()
        if remote and self.remote_min_dt > 0 and after > 0:
            sent = self._raw_times.get(after)  # the browser asks again right after it got frame `after`
            if sent is not None:
                gap = self.remote_min_dt - (time.perf_counter() - sent)
                if gap > 0:
                    time.sleep(min(gap, timeout))
        with self.raw_cond:
            if self._raw is None or self._raw[0] <= after:
                self.raw_cond.wait(timeout=timeout)
            item = self._raw
        if item is None or item[0] <= after:
            return None
        rid, overlay, jpeg, image = item
        if remote and (self.remote_max_width or self.remote_quality):
            jpeg = self._encode_remote(rid, image, jpeg)
        elif jpeg is None:
            jpeg = self._encode(rid, image)
        if jpeg is None:
            return None
        head = json.dumps(overlay, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return struct.pack(">I", len(head)) + head + jpeg

    def _encode(self, rid: int, image: np.ndarray) -> Optional[bytes]:
        """Encodes on demand, in the server thread (not in the video loop); once per frame for all viewers."""
        with self._raw_encode_lock:
            if self._raw_encoded[0] == rid:
                return self._raw_encoded[1]
            h, w = image.shape[:2]
            if w > self.raw_max_width:
                s = self.raw_max_width / w
                image = cv2.resize(image, (self.raw_max_width, int(round(h * s))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.raw_quality])
            if not ok:
                return None
            self._raw_encoded = (rid, buf.tobytes())
            return self._raw_encoded[1]

    def _encode_remote(self, rid: int, image: Optional[np.ndarray], jpeg: Optional[bytes]) -> Optional[bytes]:
        """The lighter picture for browsers behind the public proxy; once per frame for all of them."""
        with self._remote_encode_lock:
            if self._remote_encoded[0] == rid:
                return self._remote_encoded[1]
            if image is None and jpeg is not None:
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            h, w = image.shape[:2]
            width = self.remote_max_width or self.raw_max_width
            if w > width:
                image = cv2.resize(image, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.remote_quality or self.raw_quality])
            if not ok:
                return None
            self._remote_encoded = (rid, buf.tobytes())
            return self._remote_encoded[1]

    def start_run(self) -> bool:
        """Start pressed on the main page or the dashboard. True if a run was waiting for it (--wait-start)."""
        waiting = bool(self.camera.get("waiting"))
        self.start_event.set()
        return waiting

    def update_zones(self, zones: dict) -> dict:
        """From the zone editor: validate, save and apply (raises ValueError on bad input)."""
        from ..analysis import zones as zmod

        z = zmod.clean(zones)
        if self.zones_callback is not None:
            z = self.zones_callback(z)
        with self.lock:
            self.camera["zones"] = z
        self.publish_event({"type": "zones.updated", "ts": self.stats.get("ts", 0.0), "zones": z})
        return z
