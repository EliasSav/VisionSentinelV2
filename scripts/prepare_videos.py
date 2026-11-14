"""Converts the test clips to H.264 (OpenCV can't always read AV1/HEVC).

  python scripts/prepare_videos.py data/videos            # converts in place whatever is not H.264
  python scripts/prepare_videos.py "C:/path/clips" --out data/videos

Needs ffmpeg on the PATH (Windows: `winget install Gyan.FFmpeg`).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def codec(path: Path) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                        "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return r.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", help="destination folder (default: in place)")
    args = ap.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("ffmpeg is missing. Windows: winget install Gyan.FFmpeg  (then reopen the terminal)")
        return 1
    src = Path(args.src)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXT)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        c = codec(f)
        dst = (out_dir / (f.stem + ".mp4")) if out_dir else f.with_suffix(".mp4")
        if c == "h264" and f.suffix.lower() == ".mp4":
            if out_dir and not dst.exists():
                shutil.copy2(f, dst)
            print(f"  {f.name}: already H.264")
            continue
        tmp = dst.with_name(dst.stem + "_h264tmp.mp4")
        print(f"  {f.name}: {c} -> H.264 ...", flush=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), "-an", "-c:v", "libx264", "-preset",
                        "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(tmp)], check=True)
        tmp.replace(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
