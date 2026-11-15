"""Kinematics of a track: speed, heading, acceleration, estimated robustly from its history.

We use the ground contact point (bottom middle of the box) and a linear regression over a
time window (not the difference between two frames, which is very noisy). Speed is normalized
by the object size (L = sqrt(w*h)) => "lengths per second", comparable near and far.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..perception.tracker import Track


# Shown to people as an APPROXIMATE km/h (the rules keep L/s, which needs no calibration): L = sqrt(w*h) of the box, so
# a typical road user of each kind measures about this many metres (a car seen from a CCTV mast: box ~4 x 1.6 m;
# a pedestrian 0.5 x 1.7 m). Off by up to a third depending on the angle; a calibrated camera (homography) would be
# exact. Same table in server/static/app.js (SIZE_M).
TYPICAL_SIZE_M = {"car": 2.5, "truck": 4.5, "bus": 5.0, "tram": 5.0, "motorcycle": 1.5, "bicycle": 1.4,
                  "person": 0.9}


def approx_kmh(label: str, speed_ls: float) -> Optional[float]:
    size = TYPICAL_SIZE_M.get(label)
    return None if size is None else speed_ls * size * 3.6


@dataclass
class Motion:
    speed: float  # L/s
    vx: float  # px/s
    vy: float  # px/s
    heading: float  # degrees (0 = right, 90 = down in the image)
    size: float  # L in px
    n: int
    span: float
    visibility: float
    noise: float = 0.0  # deviation of the positions from uniform motion, in L (small = clean trajectory)

    @property
    def valid(self) -> bool:
        return self.n >= 3 and self.span >= 0.12


def motion_between(track: Track, t0: float, t1: float, min_vis: float = 0.0) -> Optional[Motion]:
    obs = [o for o in track.history if t0 <= o.ts <= t1 and o.visibility >= min_vis]
    if len(obs) < 2:
        return None
    ts = np.array([o.ts for o in obs])
    xs = np.array([(o.xyxy[0] + o.xyxy[2]) / 2 for o in obs])
    ys = np.array([o.xyxy[3] for o in obs])
    sizes = np.array([math.sqrt(max((o.xyxy[2] - o.xyxy[0]) * (o.xyxy[3] - o.xyxy[1]), 1.0)) for o in obs])
    span = float(ts[-1] - ts[0])
    if span <= 1e-6:
        return None
    tc = ts - ts.mean()
    denom = float((tc ** 2).sum())
    vx = float((tc * (xs - xs.mean())).sum() / denom)
    vy = float((tc * (ys - ys.mean())).sum() / denom)
    size = float(np.median(sizes))
    speed = math.hypot(vx, vy) / max(size, 1.0)
    heading = math.degrees(math.atan2(vy, vx))
    vis = float(np.mean([o.visibility for o in obs]))
    rx = xs - (xs.mean() + vx * tc)
    ry = ys - (ys.mean() + vy * tc)
    noise = float(np.sqrt(np.mean(rx ** 2 + ry ** 2))) / max(size, 1.0)
    return Motion(speed=speed, vx=vx, vy=vy, heading=heading, size=size, n=len(obs), span=span, visibility=vis,
                  noise=noise)


def angle_diff(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def max_speed_in(track: Track, t0: float, t1: float, win: float = 0.6) -> float:
    """Maximum speed (L/s) estimated over sliding windows in [t0, t1]."""
    best = 0.0
    t = t0
    while t + win <= t1 + 1e-6:
        m = motion_between(track, t, t + win)
        if m is not None and m.valid:
            best = max(best, m.speed)
        t += win / 2
    return best
