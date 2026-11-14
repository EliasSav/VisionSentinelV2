"""The report is written as soon as an incident is confirmed; the AI check (slow on a weak graphics card) follows.

These guard the fix for "no report on my colleague's laptop": nothing about the dossier or the alert may depend on
how fast the AI model answers.
"""
import copy
import json
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from visionsentinel.config import ChannelConfig, DispatchConfig, Settings
from visionsentinel.dispatch.outbox import Outbox, build_message
from visionsentinel.incidents.dossier import sha256_file
from visionsentinel.incidents.manager import IncidentManager
from visionsentinel.ingest.buffer import FrameRingBuffer
from visionsentinel.ingest.source import VideoSource
from visionsentinel.verify.vlm import Verification

from fakes import FakeWebhook
from synth import FPS, W, H, Scene, quality
from test_events import crash_scene
from test_stage2 import render


class GatedVerifier:
    """An AI check that answers only when the test opens the gate (a slow graphics card)."""

    def __init__(self):
        self.gate = threading.Event()
        self.started = threading.Event()
        self.calls = 0

    def verify(self, kfs, inc):
        self.calls += 1
        self.started.set()
        self.gate.wait(20)
        return Verification(status="verified", model="fake-vl", latency_s=12.0, images=len(kfs),
                            result={"accident": "yes", "description": "Two cars collided in the intersection."})


def make(tmp_path, verifier, wait_for_ai_s=45.0, hook=None):
    s = Settings()
    s.dossier.post_s = 2.0
    s.dispatch = DispatchConfig(channels=[ChannelConfig(type="webhook", url=hook.url)] if hook else [],
                                wait_for_ai_s=wait_for_ai_s)
    sc = Scene()
    buf = FrameRingBuffer(30)
    outbox = Outbox(tmp_path / "outbox", s.dispatch, start=False) if hook else None
    mgr = IncidentManager(s, sc.engine, buf, tmp_path / "incidents", live=False, verifier=verifier, outbox=outbox)
    return mgr, sc, buf, outbox


def run_scene(mgr, sc, buf, seconds=9.0, extra=None):
    dets_at, _ = crash_scene()
    events = []
    for i in range(int(seconds * FPS)):
        ts = i / FPS
        dets = dets_at(ts)
        sc.tracker.update(dets, ts, None, frame_size=(W, H))
        evs = sc.engine.update(ts, sc.tracker, quality(ts))
        boxes = {t.id: tuple(map(float, t.last_xyxy)) for t in sc.tracker.confirmed() if t.last_seen == ts}
        buf.push(ts, render(dets), boxes=boxes)
        if extra:
            evs = evs + extra(evs)
        mgr.on_events(evs, ts)
        mgr.tick(ts)
        events += mgr.poll()
    return events


def wait_for(mgr, events, kind, n=1, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        mgr.tick(mgr.last_ts)
        events += mgr.poll()
        if sum(e["type"] == kind for e in events) >= n:
            return [e for e in events if e["type"] == kind]
        time.sleep(0.05)
    raise AssertionError(f"no {kind} event within {timeout} s: {[e['type'] for e in events]}")


def payload(raw: bytes) -> dict:
    """The JSON message inside the webhook's multipart form (the key frame travels next to it)."""
    m = re.search(rb'name="payload"\r\n\r\n(.*?)\r\n--', raw, re.S)
    return json.loads((m.group(1) if m else raw).decode("utf-8"))


def manifest_ok(folder: Path) -> bool:
    for line in (folder / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(folder / name) != digest:
            return False
    return True


def test_report_exists_while_the_ai_is_still_checking(tmp_path):
    ai = GatedVerifier()
    mgr, sc, buf, _ = make(tmp_path, ai)
    events = run_scene(mgr, sc, buf)
    rep = wait_for(mgr, events, "incident.reported")[0]
    folder = Path(rep["folder"])
    assert rep["status"] == "pending"
    assert (folder / "report.pdf").exists() and (folder / "clip.mp4").exists()
    rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
    assert rec["verification"]["status"] == "pending" and rec["verification"]["status_text"] == "AI check in progress"
    assert manifest_ok(folder)
    assert ai.started.wait(10) and not [e for e in events if e["type"] == "incident.verified"]
    assert sc.engine.incidents[0].verification == "pending"

    ai.gate.set()  # the AI answers: its verdict goes into the same dossier
    ver = wait_for(mgr, events, "incident.verified")[0]
    assert ver["status"] == "verified" and ver["folder"] == str(folder)
    rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
    assert rec["verification"]["status"] == "verified" and rec["verified_at"]
    assert manifest_ok(folder)  # the hashes cover the rewritten JSON and PDF
    assert sc.engine.incidents[0].verification == "verified"
    mgr.finish(9.0)


def test_alert_does_not_wait_for_a_slow_ai(tmp_path):
    hook = FakeWebhook()
    ai = GatedVerifier()
    try:
        mgr, sc, buf, outbox = make(tmp_path, ai, wait_for_ai_s=0.0, hook=hook)
        events = run_scene(mgr, sc, buf)
        alerted = wait_for(mgr, events, "incident.alerted")[0]
        assert "longer than 0 s" in alerted["reason"]
        assert outbox.flush_once() == 1
        first = payload(hook.received[0])
        assert first["status"] == "unverified" and "did not wait" in first["text"]

        ai.gate.set()  # the AI agrees later: one update follows the early alert
        ver = wait_for(mgr, events, "incident.verified")[0]
        assert ver["status"] == "verified" and ver["alerted_early"] and ver["queued"]
        assert outbox.flush_once() == 1
        second = payload(hook.received[1])
        assert second["status"] == "verified" and second["title"].startswith("Update: ACCIDENT")
        mgr.finish(9.0)
        assert outbox.flush_once() == 0 and len(hook.received) == 2  # nothing sent twice
    finally:
        ai.gate.set()
        hook.close()


def test_alert_waits_for_a_quick_ai(tmp_path):
    hook = FakeWebhook()
    ai = GatedVerifier()
    ai.gate.set()
    try:
        mgr, sc, buf, outbox = make(tmp_path, ai, wait_for_ai_s=45.0, hook=hook)
        events = run_scene(mgr, sc, buf)
        events += mgr.finish(9.0)
        assert [e["type"] for e in events if e["type"].startswith("incident.") and e["type"] in (
            "incident.reported", "incident.verified", "incident.alerted")] == ["incident.reported", "incident.verified"]
        assert outbox.flush_once() == 1 and len(hook.received) == 1
        assert payload(hook.received[0])["status"] == "verified"
    finally:
        hook.close()


def test_end_of_video_leaves_a_report_for_every_incident(tmp_path):
    """A second incident queued behind a stuck AI check: at the end it still has its report, marked as such."""
    hook = FakeWebhook()
    ai = GatedVerifier()
    try:
        mgr, sc, buf, outbox = make(tmp_path, ai, hook=hook)

        def twin(evs):  # a copy of the confirmed incident under another id = a second accident
            out = []
            for e in evs:
                if e["type"] == "incident.confirmed":
                    other = copy.deepcopy(next(i for i in sc.engine.incidents if i.id == e["incident"]["id"]))
                    other.id = 99
                    sc.engine.incidents.append(other)
                    out.append({"type": "incident.confirmed", "incident": {"id": 99}})
            return out

        events = run_scene(mgr, sc, buf, extra=twin)
        assert ai.started.wait(10)
        events += mgr.finish(9.0, timeout_s=0.5)
        reported = {e["incident_id"] for e in events if e["type"] == "incident.reported"}
        assert len(reported) == 2 and 99 in reported
        skipped = [e for e in events if e["type"] == "incident.verified"]
        assert len(skipped) == 1 and skipped[0]["status"] == "unverified" and "did not start" in skipped[0]["error"]
        rec = json.loads((mgr.folders[99] / "incident.json").read_text(encoding="utf-8"))
        assert rec["verification"]["status"] == "unverified"
        # both alerts went out: the stuck one without the AI, the skipped one as unverified
        assert outbox.flush_once() == 2
    finally:
        ai.gate.set()
        hook.close()


def test_no_ai_configured_still_reports_and_alerts(tmp_path):
    hook = FakeWebhook()
    try:
        mgr, sc, buf, outbox = make(tmp_path, None, hook=hook)
        events = run_scene(mgr, sc, buf)
        events += mgr.finish(9.0)
        ver = [e for e in events if e["type"] == "incident.verified"]
        assert len(ver) == 1 and ver[0]["status"] == "unverified" and ver[0]["queued"]
        assert outbox.flush_once() == 1
    finally:
        hook.close()


def test_pending_message_is_sent_as_unverified():
    rec = {"camera": {"id": "c", "name": "CAM"}, "geo": None, "impact_time": None,
           "incident": {"id": 1, "score": 0.91, "impact_ts": 3.0},
           "verification": {"status": "pending", "status_text": "AI check in progress"},
           "media": {"keyframes": []}}
    msg = build_message(rec, Path("x"))
    assert msg["status"] == "unverified" and msg["title"].startswith("Possible accident")
    assert "AI check is still running" in msg["text"]


def test_realtime_playback_skips_late_frames(tmp_path):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 90))
    for i in range(50):
        vw.write(np.full((90, 160, 3), i * 5 % 255, np.uint8))
    vw.release()
    src = VideoSource(str(path), realtime=True)
    seen = []
    for pkt in src:
        seen.append(pkt.ts)
        time.sleep(0.12)  # a computer 3x slower than the video
    src.close()
    assert src.dropped > 20 and len(seen) + src.dropped == 50
    assert seen == sorted(seen) and seen[-1] > 1.5  # it reached the end of the clip, in order


def test_dashboard_mode_does_not_wait_for_the_ai_at_the_end(tmp_path):
    """--web: the clip ends, the report is there, the AI's verdict still arrives while the dashboard stays open."""
    ai = GatedVerifier()
    mgr, sc, buf, _ = make(tmp_path, ai)
    events = run_scene(mgr, sc, buf, seconds=7.5)  # ends before the dossier is due: finish() writes it
    t0 = time.time()
    events += mgr.finish(7.5, wait_ai=False)
    assert time.time() - t0 < 30 and [e for e in events if e["type"] == "incident.reported"]
    assert not [e for e in events if e["type"] == "incident.verified"] and mgr.busy()
    ai.gate.set()
    ver = wait_for(mgr, events, "incident.verified")[0]
    assert ver["status"] == "verified" and not mgr.busy()
