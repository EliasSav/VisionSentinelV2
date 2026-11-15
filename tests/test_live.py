"""Live cameras: finding the signed stream behind a public camera page, and reading HLS in real time."""
import shutil
import subprocess
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from visionsentinel.ingest.resolve import PageResolver, expires_at, find_streams
from visionsentinel.ingest.source import VideoSource

# shaped like the real camvia.io player: a JSON config with JavaScript-escaped "&" and a private LAN link
PLAYER = ('<script>var CONFIG = {"src":"https://edigrup-stream.b-cdn.net/bcdn_token=HS256-abc\\u0026token_path='
          '%2Fcam1snd%2F\\u0026expires=1893456000/cam1snd/index.m3u8","logos":["giroc.png"]};\n'
          'var FALLBACK = "http://100.116.5.97:8888/cam1/index.m3u8";</script>')


def test_find_streams_prefers_the_public_signed_link():
    links = find_streams(PLAYER)
    assert links[0] == ("https://edigrup-stream.b-cdn.net/bcdn_token=HS256-abc&token_path=%2Fcam1snd%2F"
                        "&expires=1893456000/cam1snd/index.m3u8")
    assert links[-1].startswith("http://100.116.5.97")  # a private address: last resort only
    assert expires_at(links[0]) == 1893456000


# 14 Nov, from the cloud server, after 2 h of Giroc: the player came without the public link, only the LAN one
PLAYER_PRIVATE_ONLY = '<script>var CONFIG = {"src":""};\nvar FALLBACK = "http://100.116.5.97:8888/cam1/index.m3u8";</script>'


class _Pages(BaseHTTPRequestHandler):
    private_only = False

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/camera-live-giroc":
            # like giroc.ro: a weather widget comes before the camera player; plus an old, broken player (404)
            body = ('<h1>Camera live</h1><iframe src="/widget/widget_frame?id=677160&amp;w=200"></iframe>'
                    '<iframe src="/old-player/offline"></iframe>'
                    '<iframe src="/player/embed.php?cam=cam1&amp;k=key" title="cam"></iframe>')
        elif self.path == "/player/embed.php?cam=cam1&k=key":
            # like many players: the stream link is only handed out when embedded in the right page
            ok = (self.headers.get("Referer") or "").endswith("/camera-live-giroc")
            body = (PLAYER if not _Pages.private_only else PLAYER_PRIVATE_ONLY) if ok else "<p>forbidden</p>"
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_page_resolver_follows_the_player_iframe():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Pages)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = PageResolver(f"http://127.0.0.1:{srv.server_address[1]}/camera-live-giroc")
        url = r()
        assert url.startswith("https://edigrup-stream.b-cdn.net/") and "&expires=1893456000/" in url
        assert r.expires == 1893456000 and r.expires_in() > 0
    finally:
        srv.shutdown()


def test_a_private_network_link_is_never_dialled_from_outside(monkeypatch):
    """The server kept dialling 100.116.5.97:8888 (the town hall's own network) for good while the public stream played
    in a browser. Only the public stream counts; the error says so, and the page is asked again on every reconnect."""
    from visionsentinel.ingest.resolve import StreamNotFound, make_resolver
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Pages)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    page = f"http://127.0.0.1:{srv.server_address[1]}/camera-live-giroc"
    try:
        _Pages.private_only = True
        r = PageResolver(page)
        with pytest.raises(StreamNotFound, match="no public stream"):
            r()
        assert [u for _, u in r.found] == ["http://100.116.5.97:8888/cam1/index.m3u8"]  # shown by check_stream.py
        monkeypatch.setenv("VS_ALLOW_PRIVATE_STREAMS", "1")  # a computer inside the operator's own network
        assert make_resolver("page:" + page)() == "http://100.116.5.97:8888/cam1/index.m3u8"
        _Pages.private_only = False  # the public link is back: the next reconnect finds it
        assert r().startswith("https://edigrup-stream.b-cdn.net/")
    finally:
        _Pages.private_only = False
        srv.shutdown()


def test_a_stalled_live_stream_is_shown_on_the_dashboard():
    from visionsentinel.server.hub import LiveHub
    hub = LiveHub({"id": "giroc", "name": "Giroc"})
    hub.publish_event({"type": "stream.down", "ts": 10.0, "reason": "the camera's page offers no public stream right now"})
    assert hub.snapshot()["camera"]["stream_down"]["reason"].startswith("the camera's page")
    hub.publish_event({"type": "stream.reconnected", "ts": 70.0, "count": 3})
    assert "stream_down" not in hub.snapshot()["camera"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_hls_is_read_at_real_time(tmp_path):
    """HLS comes in whole segments that decode in a burst; the source must still deliver ~25 frames/s with
    steady timestamps (otherwise the camera looks frozen between segments and tracks break)."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25", "-t", "8",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "50", "-f", "hls", "-hls_time", "4",
                    "-hls_playlist_type", "vod", str(tmp_path / "index.m3u8")], check=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietFiles, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    src = VideoSource(f"http://127.0.0.1:{srv.server_address[1]}/index.m3u8", max_width=320)
    try:
        assert src.live and src.size == (320, 180)
        t0, stamps = time.monotonic(), []
        for pkt in src:
            stamps.append(pkt.ts)
            assert pkt.image.shape[1] == 320
            if time.monotonic() - t0 > 3.0:
                break
        elapsed = time.monotonic() - t0
        # paced: about as much media time as wall time (unpaced, 8 s of video would arrive in ~0.3 s)
        assert abs((stamps[-1] - stamps[0]) - elapsed) < 0.8, (stamps[-1] - stamps[0], elapsed)
        steps = [b - a for a, b in zip(stamps, stamps[1:])]
        assert min(steps) > 0 and max(steps) < 0.5
    finally:
        src.close()
        srv.shutdown()


class _QuietFiles(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass
