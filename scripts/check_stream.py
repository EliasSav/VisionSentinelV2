"""Checks a live camera on its own (no detection): finds the stream, reads it for a few seconds, reports.

  python scripts\\check_stream.py configs\\cameras\\giroc_cam04.yaml
  python scripts\\check_stream.py "page:https://www.giroc.ro/camera-live-giroc" --seconds 20

Shows: the link it found (token hidden) and how long it is valid, resolution, frames per second actually
received, and the longest pause between frames. Saves one frame as runs/stream_check.jpg.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from visionsentinel.config import load_settings, resolve_source  # noqa: E402
from visionsentinel.ingest.resolve import make_resolver  # noqa: E402
from visionsentinel.ingest.source import VideoSource  # noqa: E402


def hide(url: str) -> str:
    return re.sub(r"(token=|bcdn_token=)[^&/]+", r"\1<hidden>", url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("camera", help="a camera YAML, or a source (page:..., rtsp://..., https://...m3u8)")
    ap.add_argument("--seconds", type=float, default=12.0)
    args = ap.parse_args()
    if args.camera.endswith((".yaml", ".yml")):
        s = load_settings(ROOT / "configs" / "default.yaml", args.camera)
        src_cfg, max_width = s.camera.source, s.processing.max_width
    else:
        src_cfg, max_width = args.camera, 1920
    src = resolve_source(src_cfg)
    resolver = None
    resolver = make_resolver(src)
    if resolver is not None:
        print(f"page:   {resolver.page_url}")
        t0 = time.perf_counter()
        try:
            src = resolver()
        except Exception as e:  # noqa: BLE001
            print(f"FAILED to find the stream: {type(e).__name__}: {e}")
            src = None
        from visionsentinel.ingest.resolve import _is_private  # noqa: E402
        for page, link in resolver.found:  # every link seen: a private one only works inside the operator's network
            print(f"  found on {page.split('?')[0][:60]}: {hide(link)[:110]}"
                  + ("   <- PRIVATE network, not usable from here" if _is_private(link) else ""))
        if not resolver.found:
            print("  no stream link at all in the page or the players it embeds")
        if src is None:
            return 1
        left = resolver.expires_in()
        print(f"stream: {hide(src)}  (found in {time.perf_counter() - t0:.1f} s"
              + (f", valid for {left / 3600:.1f} h)" if left else ")"))
    t0 = time.perf_counter()
    try:
        vs = VideoSource(src, max_width=max_width, resolver=resolver)
    except RuntimeError as e:
        print(f"FAILED to open: {e}")
        return 1
    print(f"opened in {time.perf_counter() - t0:.1f} s: {vs.native_size[0]}x{vs.native_size[1]} @ {vs.fps:.0f} fps"
          + (f" -> processed at {vs.size[0]}x{vs.size[1]}" if vs.size != vs.native_size else ""))
    n, first, gaps, last, frame = 0, None, [], None, None
    t_start = time.monotonic()
    for pkt in vs:
        now = time.monotonic()
        if first is None:
            first = pkt.ts
            print(f"first frame after {now - t_start:.1f} s")
        if last is not None:
            gaps.append(now - last)
        last, n, frame = now, n + 1, pkt.image
        if now - t_start > args.seconds:
            break
    vs.close()
    span = time.monotonic() - t_start
    print(f"received {n} frames in {span:.1f} s = {n / span:.1f} fps; longest pause {max(gaps or [0]):.2f} s; "
          f"reconnects: {vs.reconnects}")
    if frame is not None:
        out = ROOT / "runs" / "stream_check.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), frame)
        print(f"one frame saved: {out}")
    ok = n > 0 and max(gaps or [0]) < 2.0
    print("OK - the stream is ready for VisionSentinel" if ok else "WARNING: no frames or long pauses (slow network?)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
