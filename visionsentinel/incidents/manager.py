"""What happens after an incident is confirmed locally.

1. wait a few seconds after confirmation (so the clip also contains the aftermath);
2. pick the key frames from the ring buffer;
3. write the dossier right away (clip, frames, JSON, PDF, CAP, hashes) with the AI check marked "pending",
   so the report exists even on a slow graphics card;
4. verify with the AI model (Qwen3-VL) in a second thread, then put its verdict into the dossier;
5. put the alert in the send queue once the AI has answered (unless it rejected it), or after
   `dispatch.wait_for_ai_s` seconds without an answer, marked as unverified.

Video processing never waits for any of this. Results return to the main loop as events through `poll()`:
"incident.reported" (the dossier exists), then "incident.verified" (the AI's verdict is in it).
6. when volunteers were called (run.py sets `recheck_s`), look at the scene again that many seconds after the verdict
   with the newest frames: "incident.rechecked" carries what the AI sees now (a car that caught fire meanwhile ->
   community/alerts.py sends a STOP).
"""
from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from ..analysis.events import EventEngine
from ..config import Settings
from ..dispatch.outbox import Outbox, build_message
from ..ingest.buffer import FrameRingBuffer
from ..verify.vlm import OllamaVerifier, Verification
from .dossier import DossierWriter
from .keyframes import primary_tracks, select_keyframes

RESULT_KEYS = ("accident", "confidence", "incident_type", "incident_type_text", "severity", "severity_text",
               "indicators", "indicators_text", "vehicles_involved", "people_on_road", "injured_person_visible",
               "fire_or_smoke", "lanes_blocked", "hazards")


class IncidentManager:
    def __init__(self, settings: Settings, engine: EventEngine, buffer: FrameRingBuffer, root: Path, live: bool,
                 wall_t0: Optional[float] = None, verifier: Optional[OllamaVerifier] = None,
                 outbox: Optional[Outbox] = None):
        self.s = settings
        self.engine = engine
        self.buffer = buffer
        self.writer = DossierWriter(root, settings.camera, live)
        self.wall_t0 = wall_t0
        self.verifier = verifier
        self.outbox = outbox
        self.jobs: dict[int, float] = {}
        self.launched: set[int] = set()
        self.futures: list[Future] = []  # dossiers being written
        self.ai_futures: dict[int, Future] = {}  # AI checks, by incident id
        self.results: "queue.Queue[dict]" = queue.Queue()
        # two lanes: the dossier (CPU: clip encoding, PDF) never waits behind the AI check (GPU)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dossier")
        self.ai_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-check")  # one model on the GPU
        self.folders: dict[int, Path] = {}
        self.waiting: dict[int, float] = {}  # incident id -> wall time its report was written, AI not back yet
        self.alerted: set[int] = set()  # incidents whose alert is already in the send queue
        self.last_ts = 0.0
        self._lock = threading.Lock()
        self.recheck_s: list[float] = []  # set by run.py when volunteers can be called (community.recheck_s)
        self.rechecks: dict[int, list[float]] = {}  # incident id -> media times of the next looks
        self.look_futures: list[Future] = []

    # ------------------------------------------------------------------ main loop
    def on_events(self, events: list[dict], ts: float) -> None:
        for e in events:
            if e["type"] == "incident.confirmed":
                iid = e["incident"]["id"]
                if iid not in self.jobs and iid not in self.launched:
                    self.jobs[iid] = ts + self.s.dossier.post_s

    def tick(self, ts: float) -> None:
        self.last_ts = ts
        for iid, due in list(self.jobs.items()):
            if ts >= due:
                self._launch(iid, ts)
        with self._lock:
            due_looks = [iid for iid, times in self.rechecks.items() if times and ts >= times[0]]
            for iid in due_looks:
                self.rechecks[iid].pop(0)
        for iid in due_looks:
            if self.verifier is not None:
                self.look_futures.append(self.ai_pool.submit(self._recheck, iid, ts))
        self._alert_overdue(time.time())

    def poll(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.results.get_nowait())
            except queue.Empty:
                return out

    def busy(self) -> bool:
        return bool(self.jobs) or any(not f.done() for f in [*self.futures, *self.ai_futures.values(),
                                                                *self.look_futures])

    def finish(self, ts: float, timeout_s: float = 180.0, wait_ai: bool = True) -> list[dict]:
        """At the end of the source: write the remaining dossiers right away, then give the AI up to `timeout_s`.
        Every confirmed incident leaves with a report; an AI check that did not run in time is marked so.
        wait_ai=False (the dashboard stays open): only the reports are waited for; the AI keeps going and its
        verdicts arrive through poll()/tick() as usual."""
        self.last_ts = ts
        for iid in list(self.jobs):
            self._launch(iid, ts)
        end = time.time() + timeout_s
        for f in list(self.futures):  # the reports themselves: no GPU model involved, quick
            try:
                f.result(timeout=max(60.0, end - time.time()))
            except Exception:  # noqa: BLE001 - _write reports its own errors
                pass
        if not wait_ai:
            return self.poll()
        for f in list(self.ai_futures.values()):
            try:
                f.result(timeout=max(0.1, end - time.time()))
            except Exception:  # noqa: BLE001
                pass
        for iid, f in list(self.ai_futures.items()):
            if not f.done() and f.cancel():  # its turn never came: the dossier says so
                self._skipped(iid, ts, f"the AI check did not start before the end of the video ({timeout_s:.0f} s)")
        for f in self.look_futures:  # second looks that never started: the video has ended, nothing new to see
            f.cancel()
        self.rechecks.clear()
        self._alert_overdue(float("inf"))  # whatever is still waiting for the AI is sent now
        self.pool.shutdown(wait=False)
        self.ai_pool.shutdown(wait=False)
        return self.poll()

    # ------------------------------------------------------------------ background work
    def _launch(self, iid: int, ts: float) -> None:
        self.jobs.pop(iid, None)
        self.launched.add(iid)
        inc = next((i for i in self.engine.incidents if i.id == iid), None)
        if inc is None:
            return
        snapshot = inc.to_dict()
        frames = self.buffer.window(snapshot["impact_ts"] - self.s.dossier.pre_s, ts)
        self.futures.append(self.pool.submit(self._write, snapshot, frames, ts))

    def _write(self, inc: dict, frames, ts: float) -> None:
        """Lane 1: the dossier, immediately. The AI check is queued behind it."""
        t0 = time.perf_counter()
        iid = inc["id"]
        try:
            kfs = select_keyframes(frames, inc["impact_ts"], inc.get("confirmed_ts"), primary_tracks(inc),
                                   tuple(inc["location"]), self.buffer.size)
            if self.verifier is not None:
                ver = Verification(status="pending")
            else:
                ver = Verification(status="unverified", error="AI verification is disabled")
            folder = self.writer.write(inc, frames, kfs, ver, self.wall_t0, self.s.dossier.pre_s)
            self.folders[iid] = folder
            self._set_status(iid, ver.status)
            self.results.put({"type": "incident.reported", "ts": ts, "incident_id": iid, "folder": str(folder),
                              "status": ver.status, "status_text": ver.status_text,
                              "total_s": round(time.perf_counter() - t0, 2)})
            if self.verifier is None:
                queued = self._claim(iid) and self._alert(iid)
                self.results.put(self._verified_event(iid, ver, folder, ts, queued, t0))
                return
            with self._lock:
                self.waiting[iid] = time.time()
            self.ai_futures[iid] = self.ai_pool.submit(self._verify, inc, kfs, folder, ts)
        except Exception as e:  # noqa: BLE001
            self.results.put({"type": "incident.error", "ts": ts, "incident_id": iid,
                              "error": f"{type(e).__name__}: {e}"[:300]})

    def _verify(self, inc: dict, kfs, folder: Path, ts: float) -> None:
        """Lane 2: the AI check, then its verdict goes into the dossier and the alert is queued."""
        t0 = time.perf_counter()
        iid = inc["id"]
        try:
            ver = self.verifier.verify(kfs, inc)
        except Exception as e:  # noqa: BLE001 - a crashed check leaves the alert unverified, never lost
            ver = Verification(status="unverified", error=f"{type(e).__name__}: {e}"[:300])
        try:
            self.writer.update_verification(folder, ver)
            self._set_status(iid, ver.status)
            early = not self._claim(iid)
            # sent early (the AI was slow)? Then only a real change is worth a second message
            if early:
                queued = ver.status != "unverified" and self._alert(iid, follow_up=True)
            else:
                queued = self._alert(iid)
            self.results.put(self._verified_event(iid, ver, folder, ts, queued, t0, early=early))
            if ver.status == "verified" and self.recheck_s:
                with self._lock:
                    self.rechecks[iid] = sorted(self.last_ts + float(s) for s in self.recheck_s)
        except Exception as e:  # noqa: BLE001
            self.results.put({"type": "incident.error", "ts": ts, "incident_id": iid,
                              "error": f"{type(e).__name__}: {e}"[:300]})

    def _recheck(self, iid: int, ts: float) -> None:
        """A second look at the scene with the newest frames: only what is visible NOW matters (fire, smoke...)."""
        inc = next((i for i in self.engine.incidents if i.id == iid), None)
        frames = self.buffer.window(ts - 4.5, ts)
        if inc is None or not frames:
            return
        snap = {**inc.to_dict(), "impact_ts": ts - 2.0, "recheck": True}  # the "impact" frame = 2 s ago
        try:
            kfs = select_keyframes(frames, snap["impact_ts"], None, primary_tracks(snap), tuple(snap["location"]),
                                   self.buffer.size)
            ver = self.verifier.verify(kfs, snap)
        except Exception as e:  # noqa: BLE001 - a failed second look changes nothing
            self.results.put({"type": "incident.error", "ts": ts, "incident_id": iid,
                              "error": f"second look: {type(e).__name__}: {e}"[:300]})
            return
        if ver.status == "unverified" or not ver.result:
            return  # the AI did not answer: nothing new to act on
        self.results.put({"type": "incident.rechecked", "ts": ts, "incident_id": iid, "status": ver.status,
                          "model": ver.model, "result": {k: ver.result.get(k) for k in RESULT_KEYS}})

    def _skipped(self, iid: int, ts: float, why: str) -> None:
        folder = self.folders.get(iid)
        ver = Verification(status="unverified", error=why)
        try:
            if folder is not None:
                self.writer.update_verification(folder, ver)
            self._set_status(iid, ver.status)
            early = not self._claim(iid)
            queued = not early and self._alert(iid)
            self.results.put(self._verified_event(iid, ver, folder, ts, queued, time.perf_counter(), early=early))
        except Exception as e:  # noqa: BLE001
            self.results.put({"type": "incident.error", "ts": ts, "incident_id": iid,
                              "error": f"{type(e).__name__}: {e}"[:300]})

    # ------------------------------------------------------------------ alerts
    def _alert_overdue(self, now: float) -> None:
        """Alerts whose AI check is taking longer than `dispatch.wait_for_ai_s` go out without it."""
        if self.outbox is None or not self.waiting:
            return
        with self._lock:
            due = []
            for iid, t in list(self.waiting.items()):
                if now - t >= self.s.dispatch.wait_for_ai_s:
                    self.waiting.pop(iid)
                    if iid not in self.alerted:
                        self.alerted.add(iid)
                        due.append(iid)
        for iid in due:
            try:
                if self._alert(iid):
                    self.results.put({"type": "incident.alerted", "ts": self.last_ts, "incident_id": iid,
                                      "reason": f"the AI check took longer than {self.s.dispatch.wait_for_ai_s:.0f} s, "
                                                "so the alert went out without it"})
            except Exception as e:  # noqa: BLE001
                self.results.put({"type": "incident.error", "ts": self.last_ts, "incident_id": iid,
                                  "error": f"{type(e).__name__}: {e}"[:300]})

    def _claim(self, iid: int) -> bool:
        """True for the first caller only: one alert per incident (plus at most one AI follow-up)."""
        with self._lock:
            self.waiting.pop(iid, None)
            if iid in self.alerted:
                return False
            self.alerted.add(iid)
            return True

    def _alert(self, iid: int, follow_up: bool = False) -> bool:
        """Queues the alert from the dossier as it is now. False if there is nothing to send."""
        folder = self.folders.get(iid)
        if self.outbox is None or folder is None:
            return False
        record = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
        if (record.get("verification") or {}).get("status") == "rejected":
            return False
        msg = build_message(record, folder)
        if follow_up:
            msg.update({"id": folder.name + "_ai", "title": "Update: " + msg["title"]})
        return bool(self.outbox.enqueue(msg, folder))

    # ------------------------------------------------------------------ helpers
    def _set_status(self, iid: int, status: str) -> None:
        # the verification status also goes to the engine's incident (UI / dashboard)
        for i in self.engine.incidents:
            if i.id == iid:
                i.verification = status

    @staticmethod
    def _verified_event(iid: int, ver: Verification, folder: Optional[Path], ts: float, queued: bool, t0: float,
                        early: bool = False) -> dict:
        return {
            "type": "incident.verified", "ts": ts, "incident_id": iid, "status": ver.status,
            "status_text": ver.status_text, "model": ver.model, "latency_s": round(ver.latency_s, 2),
            "description": (ver.result or {}).get("description", ""), "error": ver.error,
            "attempts": list(ver.attempts or []),
            "result": {k: (ver.result or {}).get(k) for k in RESULT_KEYS},
            "opinions": list(ver.opinions or []), "decided_by": ver.decided_by,
            "folder": str(folder) if folder else None, "queued": bool(queued), "alerted_early": early,
            "total_s": round(time.perf_counter() - t0, 2),
        }
