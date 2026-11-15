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
        assert code == 200 and b'src="static/app.js"' in body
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


def test_a_lighter_stream_for_a_remote_browser():
    """--stream-width / --stream-quality (a cloud server): the browser gets a smaller JPEG, the overlay keeps the
    source size so the boxes still land on the right spots."""
    import cv2

    rng = np.random.default_rng(0)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8), (5, 5), 0)
    sizes = {}
    for name, kw in (("full", {}), ("light", {"raw_max_width": 640, "raw_quality": 60})):
        hub = LiveHub({"id": "t", "name": "t"}, **kw)
        hub._raw_seen = 1e18  # a browser is watching
        hub.publish_raw({"ts": 0.0, "w": 1280, "h": 720}, jpeg=None, image=frame)
        pkt = hub.wait_raw(0, timeout=0.5)
        n = struct.unpack(">I", pkt[:4])[0]
        head = json.loads(pkt[4:4 + n])
        img = cv2.imdecode(np.frombuffer(pkt[4 + n:], np.uint8), cv2.IMREAD_COLOR)
        assert head["w"] == 1280 and head["h"] == 720
        sizes[name] = (img.shape[1], len(pkt) - 4 - n)
    assert sizes["full"][0] == 1280 and sizes["light"][0] == 640
    assert sizes["light"][1] < sizes["full"][1] / 2


def test_browsers_behind_the_public_proxy_get_a_lighter_slower_picture():
    """A laptop behind the cloud server (ssh tunnel): browsers that come through Caddy (X-Forwarded-For) get a smaller
    JPEG at most remote_fps times a second; a browser on the laptop itself keeps the full picture."""
    import cv2

    rng = np.random.default_rng(1)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8), (5, 5), 0)
    ok, full = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    hub = LiveHub({"id": "t", "name": "t"}, remote_max_width=640, remote_quality=60, remote_fps=5)
    srv = LiveServer(hub, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{srv.port}"

    def fetch(after, proxied):
        req = urllib.request.Request(f"{base}/api/frame?after={after}",
                                     headers={"X-Forwarded-For": "203.0.113.7"} if proxied else {})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read()
        n = struct.unpack(">I", body[:4])[0]
        img = cv2.imdecode(np.frombuffer(body[4 + n:], np.uint8), cv2.IMREAD_COLOR)
        return json.loads(body[4:4 + n])["id"], img.shape[1], time.perf_counter() - t0

    stop = threading.Event()

    def feed():
        while not stop.is_set():
            hub.publish_raw({"ts": 0.0, "w": 1280, "h": 720}, jpeg=full.tobytes(), image=frame)
            time.sleep(0.04)
    try:
        hub._raw_seen = time.time()
        threading.Thread(target=feed, daemon=True).start()
        rid, width, _ = fetch(-1, proxied=False)
        assert width == 1280  # the laptop's own browser: the full frame
        rid, width, _ = fetch(-1, proxied=True)
        assert width == 640  # through the proxy: the lighter one
        _, width, took = fetch(rid, proxied=True)
        assert width == 640 and took >= 0.15  # at most 5 a second (frames are published every ~0.04 s)
        _, _, took_local = fetch(rid, proxied=False)
        assert took_local < 0.15  # local browsers are not slowed down
    finally:
        stop.set()
        srv.stop()


def test_the_dashboard_also_works_under_a_path_prefix():
    """One site, two analyses (14 Nov): the server's live Giroc camera is the same dashboard at /live/ (Caddy strips the
    prefix). So the dashboard and the zone editor only use relative links; "/" (the main page) stays absolute."""
    import re
    from pathlib import Path
    static = Path(__file__).resolve().parents[1] / "visionsentinel" / "server" / "static"
    absolute = re.compile(r"""["'`]/(api/|events\b|files/|stream\.mjpg|snapshot\.jpg|static/|zones\b|dashboard\b)""")
    for f in ("app.js", "zones.js", "index.html", "zones.html"):
        assert not absolute.findall((static / f).read_text(encoding="utf-8")), f
    hub = LiveHub({"id": "t", "name": "Test", "links": {"live": "https://x.example/live/dashboard"}})
    srv = LiveServer(hub, "127.0.0.1", 0).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.port}/dashboard/")
        opener = urllib.request.build_opener(type("NoRedirect", (urllib.request.HTTPRedirectHandler,),
                                                  {"redirect_request": lambda *a, **k: None}))
        try:
            opener.open(req, timeout=3)
            raise AssertionError("expected a redirect")
        except urllib.error.HTTPError as e:  # /dashboard/ would break the relative links: back to ../dashboard
            assert e.code == 302 and e.headers["Location"] == "../dashboard"
        st = json.loads(_get(f"http://127.0.0.1:{srv.port}/api/state")[2])
        assert st["camera"]["links"] == {"live": "https://x.example/live/dashboard"}
    finally:
        srv.stop()
