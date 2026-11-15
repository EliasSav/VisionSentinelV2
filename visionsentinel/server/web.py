"""The dashboard's local web server. Python standard library only (no extra packages).

  GET  /                          the main page (presentation: what it does, live status, volunteer QR code)
  GET  /dashboard                 the detection dashboard
  GET  /static/<file>             CSS / JS (all local, no CDN: works without internet)
  GET  /api/frame?after=<id>      the next clean frame + the overlay description (drawn sharp by the browser)
  GET  /stream.mjpg               live video with the overlay baked in (MJPEG fallback)
  GET  /snapshot.jpg              the latest rendered frame
  GET  /events                    real-time events (Server-Sent Events)
  GET  /api/state                 the full state (JSON)
  GET  /files/<id>/<path>         files from the incident dossier (report.pdf, clip.mp4, keyframes/...)
  GET  /zones                     the zone editor (roadway, give-way lines, parking...)
  GET  /api/zones   POST /api/zones   the camera's zones (normalized polygons)
  POST /api/start                 start a clip that waits for the presenter (--wait-start / --community-demo)
  GET  /api/history               the last 24 h of traffic, signals and incidents (Tiger Data), when configured
  GET  /volunteer                 sign up as a volunteer near this camera (community alerts)
  GET  /join                      the sign-up QR code full screen, with a live count (a projector, a poster)
  GET  /help/<token>              the help page a volunteer opens from the push
  GET  /qr/volunteer.png          a QR code of the sign-up page (for a poster or a slide)
  GET  /api/community   GET /api/help/<token>
  POST /api/volunteers  /api/volunteers/test  /api/volunteers/unsubscribe  /api/help/<token>/respond   (public)

The AI alone decides about an incident: the dashboard only shows it (no confirm / dismiss buttons).
On a public server, `VS_OPERATOR_PASSWORD` (environment or .env) locks the zone editor: anyone with the link can
watch, only someone with the password can change the zones or start a waiting clip (header X-Operator-Password).
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

from .hub import LiveHub

STATIC = Path(__file__).resolve().parent / "static"
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("video/mp4", ".mp4")


class _Handler(BaseHTTPRequestHandler):
    server_version = "VisionSentinel/2"
    protocol_version = "HTTP/1.1"

    @property
    def hub(self) -> LiveHub:
        return self.server.hub  # type: ignore[attr-defined]

    def log_message(self, *args):  # the terminal is kept for the system's own events
        pass

    # ------------------------------------------------------------------ helpers
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._json({"error": "file not found"}, 404)
            return
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        size = path.stat().st_size
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):  # browsers request byte ranges of videos (seeking)
            a, _, b = rng[6:].partition("-")
            start = int(a or 0)
            end = min(int(b) if b else size - 1, size - 1)
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)
            return
        self._send(200, path.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

    # ------------------------------------------------------------------ routes
    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path in ("/", "/home", "/home.html"):
                self._file(STATIC / "home.html")
            elif path in ("/dashboard", "/index.html"):
                self._file(STATIC / "index.html")
            elif path == "/dashboard/":  # the page's links are relative (it also runs under /live/ on the server)
                self._send(302, b"", "text/plain", {"Location": "../dashboard"})
            elif path.startswith("/static/"):
                p = (STATIC / unquote(path[len("/static/"):])).resolve()
                if STATIC not in p.parents:
                    self._json({"error": "forbidden"}, 403)
                else:
                    self._file(p)
            elif path == "/api/state":
                self._json(self.hub.snapshot())
            elif path == "/api/frame":
                self._frame()
            elif path == "/api/history":
                self._json(self.hub.history())
            elif path in ("/volunteer", "/volunteer.html"):
                self._file(STATIC / "volunteer.html")
            elif path in ("/join", "/join.html"):
                self._file(STATIC / "join.html")
            elif path.startswith("/help/"):
                self._file(STATIC / "help.html")
            elif path == "/api/community":
                c = getattr(self.hub, "community", None)
                self._json(c.status() if c is not None else {"enabled": False})
            elif path.startswith("/api/help/"):
                c = getattr(self.hub, "community", None)
                q = parse_qs(urlparse(self.path).query)
                info = (c.help_info(unquote(path[len("/api/help/"):]), q.get("lang", ["ro"])[0], q.get("v", [""])[0][:40])
                        if c is not None else None)
                self._json(info if info is not None else {"error": "unknown or expired link"}, 200 if info else 404)
            elif path == "/qr/volunteer.png":
                c = getattr(self.hub, "community", None)
                png = qr_png(c.status()["volunteer_url"]) if c is not None else None
                if png is None:
                    self._json({"error": "no QR code"}, 404)
                else:
                    self._send(200, png, "image/png")
            elif path == "/api/zones":
                self._json(self.hub.camera.get("zones") or {"roi": [], "stop_zones": []})
            elif path in ("/zones", "/zones.html"):
                self._file(STATIC / "zones.html")
            elif path == "/stream.mjpg":
                self._mjpeg()
            elif path == "/snapshot.jpg":
                _, jpg = self.hub.frame_id, self.hub.frame_jpeg
                if jpg is None:
                    self._json({"error": "no frames yet"}, 503)
                else:
                    self._send(200, jpg, "image/jpeg")
            elif path == "/events":
                self._sse()
            elif path.startswith("/files/"):
                parts = unquote(path[len("/files/"):]).split("/", 1)
                folder = self.hub.folders.get(int(parts[0])) if parts[0].isdigit() else None
                if folder is None or len(parts) < 2:
                    self._json({"error": "the dossier does not exist (yet)"}, 404)
                    return
                p = (folder / parts[1]).resolve()
                if folder.resolve() not in p.parents:
                    self._json({"error": "forbidden"}, 403)
                else:
                    self._file(p)
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _operator_ok(self) -> bool:
        password = getattr(self.server, "operator_password", "")
        if not password:
            return True
        given = self.headers.get("X-Operator-Password", "")
        return hmac.compare_digest(given.encode("utf-8"), password.encode("utf-8"))

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/volunteers") or (path.startswith("/api/help/") and path.endswith("/respond")):
            self._community_post(path)  # public: volunteers have no operator password
            return
        if not self._operator_ok():
            self.rfile.read(min(int(self.headers.get("Content-Length", 0) or 0), 1 << 20))
            time.sleep(0.5)  # slows down guessing
            self._json({"ok": False, "error": "operator password required", "locked": True}, 401)
            return
        if path == "/api/start":
            self.rfile.read(min(int(self.headers.get("Content-Length", 0) or 0), 1 << 16))
            self._json({"ok": True, "was_waiting": self.hub.start_run()})
        elif path == "/api/zones":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._json({"ok": True, "zones": self.hub.update_zones(body)})
            except (ValueError, json.JSONDecodeError) as e:
                self._json({"ok": False, "error": str(e)}, 400)
        else:
            self._json({"error": "not found"}, 404)

    def _community_post(self, path: str) -> None:
        c = getattr(self.hub, "community", None)
        n = int(self.headers.get("Content-Length", 0) or 0)
        if c is None or n > 10_000:
            self.rfile.read(min(n, 1 << 20))
            self._json({"ok": False, "error": "community alerts are off" if c is None else "too large"},
                       404 if c is None else 413)
            return
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            if path == "/api/volunteers":
                self._json({"ok": True, **c.register(body)})
            elif path == "/api/volunteers/test":
                ok = c.test(str(body.get("token", "")))
                self._json({"ok": ok}, 200 if ok else 404)
            elif path == "/api/volunteers/unsubscribe":
                ok = c.unregister(str(body.get("token", "")))
                self._json({"ok": ok}, 200 if ok else 404)
            else:  # /api/help/<token>/respond
                token = unquote(path[len("/api/help/"):-len("/respond")])
                counts = c.respond(token, str(body.get("status", "")), str(body.get("who", "")))
                self._json({"ok": counts is not None, "counts": counts}, 200 if counts is not None else 400)
        except (ValueError, TypeError) as e:
            self._json({"ok": False, "error": str(e)[:200]}, 400)
        except Exception as e:  # noqa: BLE001 - e.g. ntfy unreachable for a test push
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}, 502)

    # ------------------------------------------------------------------ streams
    def _frame(self) -> None:
        q = parse_qs(urlparse(self.path).query)
        try:
            after = int(q.get("after", ["-1"])[0])
        except ValueError:
            after = -1
        # through the public proxy (Caddy on the cloud server adds X-Forwarded-For): the lighter, slower picture
        remote = bool(self.headers.get("X-Forwarded-For"))
        packet = self.hub.wait_raw(after, timeout=2.0, remote=remote)
        if packet is None:
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send(200, packet, "application/octet-stream")

    def _mjpeg(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.hub.viewers += 1
        last = -1
        try:
            while True:
                last, jpg = self.hub.wait_frame(last, timeout=2.0)
                if jpg is None:
                    if self.hub.finished:
                        break
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.hub.viewers -= 1
            self.close_connection = True

    def _sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        q = self.hub.subscribe()
        try:
            self._sse_send("state", self.hub.snapshot())
            n = 0
            while True:
                try:
                    e = q.get(timeout=0.5)
                    self._sse_send("event", e)
                except queue.Empty:
                    pass
                n += 1
                if n % 2 == 0:  # statistics ~2 times per second
                    self._sse_send("stats", self.hub.stats)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.hub.unsubscribe(q)
            self.close_connection = True

    def _sse_send(self, kind: str, data) -> None:
        payload = json.dumps(data, ensure_ascii=False, default=str)
        self.wfile.write(f"event: {kind}\ndata: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()


def qr_png(text: str, scale: int = 10) -> Optional[bytes]:
    """A QR code as PNG (OpenCV's encoder: no extra package). None if OpenCV cannot make one."""
    try:
        import cv2

        img = cv2.QRCodeEncoder.create().encode(text)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        img = cv2.copyMakeBorder(img, 4 * scale, 4 * scale, 4 * scale, 4 * scale, cv2.BORDER_CONSTANT, value=255)
        ok, buf = cv2.imencode(".png", img)
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001
        return None


class _DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, SO_REUSEADDR lets a second program listen on a port that is already in use, and the browser then
    # talks to whichever started first (13 Nov: a forgotten live run kept answering instead of the new clip).
    # Exclusive use makes a second dashboard on the same port fail with a clear message instead.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class LiveServer:
    def __init__(self, hub: LiveHub, host: str = "0.0.0.0", port: int = 8080, operator_password: str = ""):
        self.httpd = _DashboardServer((host, port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.hub = hub  # type: ignore[attr-defined]
        self.httpd.operator_password = operator_password  # type: ignore[attr-defined]
        self.port = self.httpd.server_address[1]
        self.host = host
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "LiveServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def urls(self) -> list[str]:
        out = [f"http://localhost:{self.port}"]
        if self.host in ("0.0.0.0", ""):
            for ip in local_ips():
                out.append(f"http://{ip}:{self.port}")
        return out


def local_ips() -> list[str]:
    """Addresses on the local network (e.g. the laptop's hotspot), so the dashboard also opens on a phone."""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # sends nothing; only picks the interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))
