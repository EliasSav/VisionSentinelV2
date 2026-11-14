"""Records a live camera to a video file (the clean image, no overlay), to test the system offline.

  python scripts\\record_stream.py configs\\cameras\\giroc_cam04.yaml --minutes 15
  python scripts\\record_stream.py configs\\cameras\\giroc_cam04.yaml --minutes 60 --out data\\videos\\giroc_evening.mp4

Real footage of normal traffic is the best test there is: every alarm the system raises on it is a false
alarm, so it shows exactly what to fix, and it gives the "false alarms per hour" figure for the benchmark.
Uses ffmpeg when available (exact timing, low CPU), otherwise OpenCV. Frames are scaled to 1920 px wide.

Public camera servers hiccup (HTTP 5xx, a dropped connection). The recorder does not give up: it fetches a fresh
link and tries again (every 10-60 s, for up to --give-up minutes), and if the stream drops in the middle it carries
on into a new part (<name>_part2.mp4, ...) until the requested time is recorded. Ctrl+C stops cleanly and keeps
what was recorded. Stream links (they carry an access token) are never printed.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from visionsentinel.config import load_settings, resolve_source  # noqa: E402
from visionsentinel.ingest.resolve import make_resolver  # noqa: E402

URL = re.compile(r"(?:https?|rtsps?)://\S+", re.I)
TIME = re.compile(rb"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
MIN_PART_S = 5.0  # a part shorter than this is a failed attempt, not footage


def redact(text: str) -> str:
    return URL.sub("<the stream link>", text)


def plain(err: str) -> str:
    """ffmpeg's error in words (-138 is "timed out" on Windows, -110 on Linux)."""
    e = err.lower()
    if "5xx" in e or re.search(r"\b50[0-9]\b", e):
        return "its server answers with an error (HTTP 5xx): the stream is down on their side"
    if "-138" in e or "-110" in e or "timed out" in e or "timeout" in e:
        return "no answer from its server (timed out): the stream is down on their side"
    if "403" in e or "401" in e:
        return "access refused (HTTP 403): the link may have expired"
    return err or "unknown error"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", help="a camera YAML, or a source (page:..., rtsp://..., https://...m3u8)")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--out", help="output file (default data/videos/<camera>_<date-time>.mp4)")
    ap.add_argument("--width", type=int, default=1920, help="scale down to this width (0 = keep)")
    ap.add_argument("--give-up", type=float, default=30.0,
                    help="stop trying after this many minutes in a row without a picture (default 30)")
    args = ap.parse_args()

    if args.camera.endswith((".yaml", ".yml")):
        s = load_settings(ROOT / "configs" / "default.yaml", args.camera)
        src_cfg, cam_id = s.camera.source, s.camera.id
    else:
        src_cfg, cam_id = args.camera, "camera"
    src_cfg = resolve_source(src_cfg)
    resolver = make_resolver(src_cfg)
    out = Path(args.out) if args.out else ROOT / "data" / "videos" / f"{cam_id}_{time.strftime('%Y%m%d-%H%M')}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    total = args.minutes * 60.0
    if resolver is not None:
        print(f"looking for the stream on {resolver.page_url} ...")
    print(f"recording {args.minutes:g} min to {out}  (Ctrl+C stops early and keeps what was recorded)")

    ffmpeg = shutil.which("ffmpeg")
    rec = Recorder(ffmpeg, args.width) if ffmpeg else None
    parts: list[tuple[Path, float]] = []
    done = 0.0
    failing_since: float | None = None
    wait = 10.0
    try:
        while done < total - 1.0:
            part = out if not parts else out.with_name(f"{out.stem}_part{len(parts) + 1}{out.suffix}")
            try:
                src = resolver() if resolver is not None else src_cfg
            except Exception as e:  # noqa: BLE001 - the page itself is down or changed
                got, err = 0.0, f"cannot find the stream on the page ({type(e).__name__}: {redact(str(e))[:160]})"
            else:
                if rec is not None:
                    got, err = rec.record(src, total - done, part)
                else:
                    got, err = record_opencv(src, total - done, part, args.width)
            if got >= MIN_PART_S:
                parts.append((part, got))
                done += got
                failing_since, wait = None, 10.0
                if done < total - 1.0:
                    print(f"\nthe stream stopped after {got / 60:.1f} min ({err or 'it ended'}); "
                          f"{(total - done) / 60:.1f} min to go, continuing in a new part ...")
                continue
            if part.exists():
                part.unlink()  # a failed attempt leaves an empty or tiny file
            now = time.monotonic()
            failing_since = failing_since or now
            if now - failing_since > args.give_up * 60:
                print(f"\nno picture for {args.give_up:g} minutes; giving up ({plain(err)}). Check the camera's page in "
                      f"a browser; to wait longer next time: --give-up 300")
                break
            waited = (now - failing_since) / 60
            print(f"no picture yet - {plain(err)}\n  trying again in {wait:.0f} s (a fresh link each time; "
                  f"{waited:.0f} of {args.give_up:g} min of waiting; Ctrl+C to stop)")
            time.sleep(wait)
            wait = min(wait * 1.5, 60.0)
    except _Stopped as e:  # Ctrl+C while ffmpeg was recording: it closed the file properly
        print("\nstopped.")
        if e.got >= 1.0 and e.out.exists():
            parts.append((e.out, e.got))
    except KeyboardInterrupt:
        print("\nstopped.")
    return _done(parts)


class Recorder:
    """ffmpeg -> H.264 file. Its error messages are shown with the stream link hidden; progress stays live."""

    def __init__(self, ffmpeg: str, width: int):
        self.ffmpeg, self.width = ffmpeg, width
        # HLS: give up on a stalled live playlist after ~1 minute instead of re-polling it for hours
        # (only the options this ffmpeg version knows; an unknown one would stop it)
        self.hls_opts: list[str] = []
        try:
            h = subprocess.run([ffmpeg, "-hide_banner", "-h", "demuxer=hls"], capture_output=True, text=True,
                               timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            h = ""
        for opt, val in (("m3u8_hold_counters", "6"), ("max_reload", "5")):
            if re.search(rf"^\s*-{opt}\b", h, re.M):
                self.hls_opts += [f"-{opt}", val]

    def record(self, src: str, seconds: float, out: Path) -> tuple[float, str]:
        scale = ["-vf", f"scale='min({self.width},iw)':-2"] if self.width else []
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-stats", "-y", "-rw_timeout", "20000000"]
        if ".m3u8" in src.lower():
            cmd += ["-live_start_index", "-1", *self.hls_opts]
        elif src.lower().startswith("rtsp"):
            cmd += ["-rtsp_transport", "tcp"]
        cmd += ["-i", src, "-t", f"{seconds:.1f}", "-an", *scale, "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        got = [0.0]
        errors: list[str] = []
        reader = threading.Thread(target=self._pump, args=(proc, got, errors), daemon=True)
        reader.start()
        try:
            proc.wait()
        except KeyboardInterrupt:
            self._stop(proc)  # let ffmpeg finish the file (a killed ffmpeg leaves an unplayable .mp4)
            reader.join(timeout=2)
            raise _Stopped(got[0], out)
        reader.join(timeout=2)
        err = errors[-1] if errors else ("" if proc.returncode == 0 else f"ffmpeg exit code {proc.returncode}")
        return (got[0] if out.exists() else 0.0), err

    @staticmethod
    def _pump(proc, got: list, errors: list) -> None:
        """Copies ffmpeg's progress/errors to the console with links hidden, and notes the recorded time."""
        buf = b""
        while True:
            ch = proc.stderr.read(1)
            if not ch:
                break
            if ch not in (b"\r", b"\n"):
                buf += ch
                continue
            m = TIME.search(buf)
            if m:
                got[0] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            line = redact(buf.decode("utf-8", "replace")).strip()
            buf = b""
            if not line:
                continue
            if line.startswith(("frame=", "size=")):  # live progress, on one line
                sys.stdout.write(line + "\r")
            else:
                errors.append(re.sub(r"^\[[^]]*\]\s*", "", line))
                if got[0] > 0:  # a hiccup while recording (ffmpeg usually recovers); before that we retry anyway
                    sys.stdout.write(f"\n  stream hiccup: {errors[-1][:150]}\n")
            sys.stdout.flush()

    @staticmethod
    def _stop(proc) -> None:
        try:
            proc.stdin.write(b"q")  # ffmpeg's own "quit": it closes the file properly
            proc.stdin.flush()
        except OSError:
            pass  # it already got the Ctrl+C itself
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


class _Stopped(KeyboardInterrupt):
    def __init__(self, got: float, out: Path):
        super().__init__()
        self.got, self.out = got, out


def record_opencv(src: str, seconds: float, out: Path, width: int) -> tuple[float, str]:
    """Without ffmpeg: a paced live source; frames are repeated if one was skipped, so the timing stays real."""
    from visionsentinel.ingest.source import VideoSource
    from visionsentinel.media import VideoWriter

    try:
        vs = VideoSource(src, max_width=width)
    except RuntimeError as e:
        return 0.0, redact(str(e))
    writer = VideoWriter(out, vs.fps, vs.size, crf=24)
    written, last, t_print, ts = 0, None, time.monotonic(), 0.0
    try:
        for pkt in vs:
            ts = pkt.ts
            target = int(round(pkt.ts * vs.fps)) + 1
            while written < target:
                writer.write(pkt.image if written == target - 1 or last is None else last)
                written += 1
            last = pkt.image
            if time.monotonic() - t_print > 30:
                t_print = time.monotonic()
                print(f"  {pkt.ts / 60:.1f} of {seconds / 60:.1f} min recorded")
            if pkt.ts >= seconds:
                break
    finally:
        vs.close()
        writer.close()
    return ts, ""


def _done(parts: list[tuple[Path, float]]) -> int:
    parts = [(p, s) for p, s in parts if p.exists()]
    if not parts:
        print("nothing was recorded")
        return 1
    print()
    for p, s in parts:
        dur = f"{s / 60:.1f} min, " if s else ""
        print(f"saved: {p}  ({dur}{p.stat().st_size / 1e6:.0f} MB)")
    if len(parts) > 1:
        print("the stream dropped in between, so the recording is in several parts; use each part like any clip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
