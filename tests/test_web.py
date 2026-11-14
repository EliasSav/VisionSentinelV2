"""The local dashboard: API, live events (SSE), the crisp frame stream, MJPEG, dossier files, the zone lock."""
import json
import struct
import threading
import time
import urllib.request

import numpy as np

from visionsentinel.server.hub import LiveHub
from visionsentinel.server.web import LiveServer


def _get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_dashboard_endpoints(tmp_path):
    hub = LiveHub({"id": "t", "name": "Test"})
    srv = LiveServer(hub, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{srv.port}"
    try:
        code, ctype, body = _get(base + "/")  # the main page (presentation), with the way into the detection
        assert code == 200 and "text/html" in ctype and b"VisionSentinel" in body and b'href="/dashboard"' in body
        code, ctype, body = _get(base + "/dashboard")
        assert code == 200 and b"/static/app.js" in body
        assert _get(base + "/static/app.js")[0] == 200

        inc = {"id": 1, "state": "confirmed", "score": 0.9, "impact_ts": 3.0, "confirmed_ts": 6.0, "signals": [],
               "tracks": [1, 2], "inferred": False, "location": [10, 10]}
        hub.publish_event({"type": "incident.confirmed", "ts": 6.0, "incident": inc})
        folder = tmp_path / "inc1"
        (folder / "keyframes").mkdir(parents=True)
        (folder / "report.pdf").write_bytes(b"%PDF-1.4 test")
        # the report first (the AI still checking): its files can already be opened
        hub.publish_event({"type": "incident.reported", "ts": 8.0, "incident_id": 1, "status": "pending",
                           "folder": str(folder)})
        st = json.loads(_get(base + "/api/state")[2])
        assert "report.pdf" in st["incidents"][0]["files"] and not st["incidents"][0].get("verification_detail")
        assert _get(base + "/files/1/report.pdf")[2].startswith(b"%PDF")
        hub.publish_event({"type": "incident.verified", "ts": 9.0, "incident_id": 1, "status": "verified",
                           "status_text": "Verified by AI", "description": "Two cars collided.",
                           "folder": str(folder), "result": {}})
        st = json.loads(_get(base + "/api/state")[2])
        assert st["incidents"][0]["verification"] == "verified" and "report.pdf" in st["incidents"][0]["files"]
        assert st["incidents"][0]["verification_detail"]["description"] == "Two cars collided."
        assert _get(base + "/files/1/report.pdf")[2].startswith(b"%PDF")

        # SSE: the first message is the full state
        with urllib.request.urlopen(base + "/events", timeout=3) as r:
            first = r.readline().decode()
            data = r.readline().decode()
        assert first.startswith("event: state") and '"verification_detail"' in data

        # crisp stream: the clean frame + the overlay description, in one packet
        def feed_raw():
            for _ in range(40):
                hub.publish_raw({"ts": 1.0, "w": 160, "h": 90, "tracks": [{"id": 3, "box": [1, 2, 30, 40]}]},
                                image=np.full((90, 160, 3), 90, np.uint8))
                time.sleep(0.07)
        _get(base + "/api/frame?after=999999", timeout=5)  # registers the viewer (times out with 204)
        threading.Thread(target=feed_raw, daemon=True).start()
        code, ctype, body = _get(base + "/api/frame?after=-1", timeout=5)
        assert code == 200 and ctype == "application/octet-stream"
        n = struct.unpack(">I", body[:4])[0]
        meta = json.loads(body[4:4 + n])
        assert meta["id"] >= 1 and meta["tracks"][0]["id"] == 3 and body[4 + n:4 + n + 2] == b"\xff\xd8"

        # MJPEG fallback: a connected client receives frames
        def feed():
            for _ in range(40):
                hub.publish_frame(np.full((90, 160, 3), 128, np.uint8))
                time.sleep(0.07)
        threading.Thread(target=feed, daemon=True).start()
        with urllib.request.urlopen(base + "/stream.mjpg", timeout=5) as r:
            assert r.headers.get("Content-Type").startswith("multipart/x-mixed-replace")
            chunk = r.read(400)
        assert b"--frame" in chunk and b"image/jpeg" in chunk
    finally:
        srv.stop()


def test_operator_password_locks_only_the_zone_editor(tmp_path):
    """On a public server anyone may watch; only the operator may change the zones. The AI alone decides about
    incidents: there is no confirm / dismiss route any more."""
    import urllib.error

    hub = LiveHub({"id": "t", "name": "Test"})
    srv = LiveServer(hub, "127.0.0.1", 0, operator_password="s3cret").start()
    base = f"http://127.0.0.1:{srv.port}"

    def post(path, password=None, body=b'{"roi": []}'):
        headers = {"Content-Type": "application/json"}
        if password is not None:
            headers["X-Operator-Password"] = password
        req = urllib.request.Request(base + path, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert _get(base + "/api/state")[0] == 200  # watching: open
        code, body = post("/api/zones")
        assert code == 401 and body["locked"]
        assert post("/api/zones", "wrong")[0] == 401
        code, body = post("/api/zones", "s3cret")
        assert code == 200 and body["ok"]
        assert post("/api/incidents/1/review", "s3cret", b'{"decision": "confirm"}')[0] == 404  # removed 13 Nov
        # Start (a clip waiting for the presenter): operator only, like the zones
        assert post("/api/start", body=b"{}")[0] == 401 and not hub.start_event.is_set()
        hub.camera["waiting"] = True
        code, body = post("/api/start", "s3cret", b"{}")
        assert code == 200 and body["was_waiting"] and hub.start_event.is_set()
    finally:
        srv.stop()


def test_a_second_dashboard_on_the_same_port_fails():
    """A forgotten run must not keep answering on the port the new one asked for (13 Nov, Windows)."""
    import pytest

    first = LiveServer(LiveHub({"id": "a", "name": "A"}), "127.0.0.1", 0).start()
    try:
        with pytest.raises(OSError):
            LiveServer(LiveHub({"id": "b", "name": "B"}), "127.0.0.1", first.port)
    finally:
        first.stop()
