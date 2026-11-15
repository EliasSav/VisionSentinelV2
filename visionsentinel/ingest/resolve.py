"""Finding the real stream behind a public camera page.

Public cameras are usually published as a web page with a player, not as a stream URL. The player
gets a *signed* HLS link that expires after a few hours (the Giroc camera: giroc.ro -> an iframe on
camvia.io -> a BunnyCDN link valid ~4 h). So instead of pasting a link that stops working, the camera
config names the page:

    source: "page:https://www.giroc.ro/camera-live-giroc"

and `PageResolver` opens the page, follows the player iframes (sending the parent page as Referer,
like a browser does), and pulls out the .m3u8 link. The video source calls it again whenever the
stream drops or the link is about to expire. Private addresses (10.x, 192.168.x, 100.64-127.x...)
found in the player code work only inside the operator's own network: they are never used unless
VS_ALLOW_PRIVATE_STREAMS=1 (a computer on that network). 14 Nov, the cloud server: after 2 h of
Giroc, the page it got offered only the private 100.116.x link, and the run kept dialling it for good
while the public stream played in a browser; now that counts as "no public stream right now" and the
page is asked again on every reconnect.

YouTube live streams are not supported: YouTube pages no longer carry a plain stream link, and getting one
means imitating YouTube's own apps, which works around YouTube's access rules. Use cameras whose operator
publishes the stream itself (a town hall, a road agency), like Giroc.
"""
from __future__ import annotations

import html as _html
import ipaddress
import os
import re
import time
from typing import Optional
from urllib.parse import parse_qs, urljoin, urlparse

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")
STREAM_RE = re.compile(r"""(?:https?|rtsps?)://[^\s"'<>]+?\.m3u8[^\s"'<>]*|rtsps?://[^\s"'<>]+""", re.I)
IFRAME_RE = re.compile(r"""<iframe[^>]+?src\s*=\s*["']([^"']+)["']""", re.I)
# iframes that look like a video player are tried first (a page may also embed weather, maps, social widgets)
PLAYER_HINT = re.compile(r"player|embed|cam|live|stream|video|hls|m3u8|rtsp", re.I)
def make_resolver(src: str) -> Optional["PageResolver"]:
    """A resolver for a `page:URL` source; None for direct streams and files."""
    s = str(src)
    allow = os.environ.get("VS_ALLOW_PRIVATE_STREAMS", "").strip().lower() in ("1", "true", "yes")
    return PageResolver(s[5:], allow_private=allow) if s.startswith("page:") else None


def _unescape(text: str) -> str:
    """Links inside JavaScript/JSON are escaped (\\u0026 for &, \\/ for /, &amp; in HTML attributes)."""
    text = text.replace("\\u0026", "&").replace("\\u002F", "/").replace("\\u002f", "/").replace("\\/", "/")
    return _html.unescape(text)


def _is_private(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host in ("localhost",) or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10")


def find_streams(page: str, base: str = "") -> list[str]:
    """All stream links in a page, best first: public before private addresses, https before http, HLS first."""
    found = []
    for m in STREAM_RE.findall(_unescape(page)):
        url = urljoin(base, m.rstrip("\\;,)"))
        if url not in found:
            found.append(url)
    return sorted(found, key=lambda u: (_is_private(u), not u.lower().startswith("https"), ".m3u8" not in u.lower()))


def expires_at(url: str) -> Optional[float]:
    """Expiry of a signed link (unix time), from an `expires=` field in the query or the path."""
    q = parse_qs(urlparse(url).query)
    for key in ("expires", "Expires", "exp", "e"):
        if key in q and q[key][0].isdigit():
            return float(q[key][0])
    m = re.search(r"[?&/]expires=(\d{9,11})", url)
    return float(m.group(1)) if m else None


class StreamNotFound(RuntimeError):
    pass


class PageResolver:
    """Callable: returns a fresh stream URL for the page. `expires` holds the link's expiry (or None)."""

    def __init__(self, page_url: str, max_depth: int = 3, timeout_s: float = 10.0, allow_private: bool = False):
        self.page_url = page_url
        self.max_depth = max_depth
        self.timeout_s = timeout_s
        self.allow_private = allow_private
        self.expires: Optional[float] = None
        self.url: Optional[str] = None
        self.resolved_at = 0.0
        self.found: list[tuple[str, str]] = []  # (page, link) of every stream link seen in the last search

    def __call__(self) -> str:
        self.found = []
        url = self._resolve(self.page_url, referer=None, depth=0, seen=set())
        private = [u for _, u in self.found if _is_private(u)]
        if url is None and private and self.allow_private:
            url = private[0]
        if url is None:
            if private:
                raise StreamNotFound("the camera page offers no public stream right now (only a link inside the "
                                     "operator's own network)")
            raise StreamNotFound(f"No video stream found on {self.page_url} (or in the players it embeds). "
                                 f"Open the page in a browser to check the camera is online.")
        self.url, self.expires, self.resolved_at = url, expires_at(url), time.time()
        return url

    def expires_in(self) -> Optional[float]:
        return None if self.expires is None else self.expires - time.time()

    def _resolve(self, url: str, referer: Optional[str], depth: int, seen: set) -> Optional[str]:
        if url in seen or depth > self.max_depth:
            return None
        seen.add(url)
        headers = {"User-Agent": UA, "Accept": "text/html,*/*"}
        if referer:
            headers["Referer"] = referer
        r = requests.get(url, headers=headers, timeout=self.timeout_s)
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "")
        if "mpegurl" in ctype.lower() or r.text.lstrip().startswith("#EXTM3U"):
            return url  # the page itself is a playlist
        streams = find_streams(r.text, base=url)
        self.found += [(url, s_) for s_ in streams]
        public = [s_ for s_ in streams if not _is_private(s_)]
        if public:
            return public[0]
        children = [urljoin(url, _html.unescape(src)) for src in IFRAME_RE.findall(r.text)]
        children = [c for c in children if c.startswith(("http://", "https://"))]
        children.sort(key=lambda c: not PLAYER_HINT.search(c))
        for child in children:
            try:
                found = self._resolve(child, referer=url, depth=depth + 1, seen=seen)
            except requests.RequestException:
                continue  # a broken widget (weather, ads...) must not stop the search for the player
            if found:
                return found
        return None
