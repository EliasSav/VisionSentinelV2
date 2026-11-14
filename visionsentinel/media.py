"""Video writing: H.264 through ffmpeg (plays in any browser), otherwise mp4v through OpenCV."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


class VideoWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int], crf: int = 23):
        self.path = Path(path)
        self.proc: Optional[subprocess.Popen] = None
        self.cv: Optional[cv2.VideoWriter] = None
        w, h = size
        w2, h2 = w - (w % 2), h - (h % 2)
        self.size = (w2, h2)
        self.codec = "h264"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}",
                   "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.codec = "mp4v"
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))

    def write(self, img: np.ndarray) -> None:
        if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
            img = img[: self.size[1], : self.size[0]]
            if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
                img = cv2.resize(img, self.size)
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        elif self.cv is not None:
            self.cv.write(img)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        if self.cv is not None:
            self.cv.release()


def write_clip(frames: Iterable[np.ndarray], path: Path, fps: float) -> str:
    writer: Optional[VideoWriter] = None
    for f in frames:
        if writer is None:
            writer = VideoWriter(path, fps, (f.shape[1], f.shape[0]))
        writer.write(f)
    if writer is None:
        return ""
    writer.close()
    return writer.codec
