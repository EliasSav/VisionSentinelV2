"""Artificial perturbations for the robustness tests.

We apply them over real accident clips to measure whether the system still catches them:
a bird flying in front of the lens exactly at the impact, rain, fog, night, shaking,
frozen frames. Every perturbation has a time interval.

Command-line syntax:  kind@start:duration[:param=val,...]
    bird@11.2:0.6            a bird in front of the camera at 11.2 s, for 0.6 s
  bird@11.2:0.6:y=0.4,size=0.45
    blot@4.6:1.2:x=0.33,y=0.64,r=0.3   an opaque blot (a bird sitting on the camera, a leaf, a hand) over an area
  rain@0:999:intensity=0.7
  fog@0:999:strength=0.5
  night@0:999
  shake@5:3:px=6
  freeze@10:1.5
    drop@10:1.0              missing frames (a stuttering stream)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class Perturbation:
    kind: str
    start: float
    duration: float
    params: dict = field(default_factory=dict)

    def active(self, ts: float) -> bool:
        return self.start <= ts <= self.start + self.duration

    def progress(self, ts: float) -> float:
        return (ts - self.start) / max(self.duration, 1e-6)


def parse_spec(spec: str) -> Perturbation:
    kind, rest = spec.split("@", 1)
    parts = rest.split(":")
    start = float(parts[0])
    duration = float(parts[1]) if len(parts) > 1 else 1.0
    params = {}
    if len(parts) > 2:
        for kv in parts[2].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                params[k.strip()] = float(v)
    return Perturbation(kind=kind.strip().lower(), start=start, duration=duration, params=params)


class Perturber:
    def __init__(self, specs: list[str], seed: int = 7):
        self.items = [parse_spec(s) for s in specs]
        self.rng = np.random.default_rng(seed)
        self._frozen: Optional[np.ndarray] = None
        self._drops: dict = {}
        self._lens_drops: Optional[list] = None

    def __bool__(self) -> bool:
        return bool(self.items)

    def should_drop(self, ts: float) -> bool:
        return any(p.kind == "drop" and p.active(ts) for p in self.items)

    def apply(self, frame: np.ndarray, ts: float) -> np.ndarray:
        img = frame
        any_freeze = False
        for p in self.items:
            if not p.active(ts):
                continue
            if p.kind == "bird":
                img = self._bird(img, p, ts)
            elif p.kind == "blot":
                img = self._blot(img, p, ts)
            elif p.kind == "rain":
                img = self._rain(img, p)
            elif p.kind == "fog":
                s = p.params.get("strength", 0.5)
                img = cv2.addWeighted(img, 1 - s, np.full_like(img, 190), s, 0)
            elif p.kind == "night":
                g = p.params.get("gamma", 2.4)
                lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], np.uint8)
                img = cv2.LUT(img, lut)
                noise = self.rng.normal(0, p.params.get("noise", 6), img.shape)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            elif p.kind == "shake":
                px = p.params.get("px", 6)
                dx, dy = self.rng.uniform(-px, px, 2)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
            elif p.kind == "freeze":
                any_freeze = True
                if self._frozen is None:
                    self._frozen = img.copy()
                img = self._frozen
        if not any_freeze:
            self._frozen = None
        return img

    # ------------------------------------------------------------------ bird
    def _bird(self, img: np.ndarray, p: Perturbation, ts: float) -> np.ndarray:
        """A bird very close to the lens: a large, dark, very blurry silhouette that crosses quickly."""
        H, W = img.shape[:2]
        size = p.params.get("size", 0.40) * min(W, H)
        yc = p.params.get("y", 0.45) * H
        x0 = p.params.get("x0", -0.25) * W
        x1 = p.params.get("x1", 1.25) * W
        t = p.progress(ts)
        cx = x0 + (x1 - x0) * t
        cy = yc + 0.08 * H * np.sin(t * np.pi)
        flap = np.sin(ts * 28.0)
        mask = np.zeros((H, W), np.float32)
        body_ax = (int(size * 0.45), int(size * 0.16))
        cv2.ellipse(mask, (int(cx), int(cy)), body_ax, -8, 0, 360, 1.0, -1)
        wing_span = size * 0.95
        wing_y = cy - flap * size * 0.45
        for sgn in (-1, 1):
            pts = np.array([[cx - sgn * size * 0.05, cy], [cx + sgn * wing_span * 0.55, wing_y],
                            [cx + sgn * wing_span * 0.25, cy + size * 0.12]], np.int32)
            cv2.fillPoly(mask, [pts], 1.0)
        k = int(size * p.params.get("blur", 0.12)) | 1  # defocus: it is a few cm from the lens
        mask = np.clip(cv2.GaussianBlur(mask, (k, k), 0) * 1.3, 0, 1) * p.params.get("alpha", 1.0)
        color = np.array([28, 30, 34], np.float32)
        out = img.astype(np.float32) * (1 - mask[..., None]) + color * mask[..., None]
        return out.astype(np.uint8)

    def _blot(self, img: np.ndarray, p: Perturbation, ts: float) -> np.ndarray:
        """An opaque, blurry obstacle close to the lens that fully covers an area (hides the impact)."""
        H, W = img.shape[:2]
        cx, cy = p.params.get("x", 0.5) * W, p.params.get("y", 0.5) * H
        r = p.params.get("r", 0.3) * min(W, H)
        wob = 0.03 * r * np.sin(ts * 9.0)
        mask = np.zeros((H, W), np.float32)
        cv2.ellipse(mask, (int(cx + wob), int(cy)), (int(r * 1.25), int(r)), 10, 0, 360, 1.0, -1)
        k = int(r * 0.25) | 1
        mask = np.clip(cv2.GaussianBlur(mask, (k, k), 0) * 1.25, 0, 1)
        color = np.array(p.params.get("color", [40, 45, 50]) if isinstance(p.params.get("color"), list)
                         else [40, 45, 50], np.float32)
        out = img.astype(np.float32) * (1 - mask[..., None]) + color * mask[..., None]
        return out.astype(np.uint8)

    # ------------------------------------------------------------------ ploaie
    def _rain(self, img: np.ndarray, p: Perturbation) -> np.ndarray:
        H, W = img.shape[:2]
        inten = p.params.get("intensity", 0.6)
        out = cv2.addWeighted(img, 1 - 0.25 * inten, np.full_like(img, 150), 0.25 * inten, 0)
        out = cv2.GaussianBlur(out, (3, 3), 0)
        streaks = np.zeros((H, W), np.uint8)
        n = int(1500 * inten * (W * H) / (1280 * 720))
        xs = self.rng.integers(0, W, n)
        ys = self.rng.integers(0, H, n)
        L = int(18 * max(W, H) / 1280)
        for x, y in zip(xs, ys):
            cv2.line(streaks, (int(x), int(y)), (int(x + L * 0.25), int(y + L)), 200, 1)
        streaks = cv2.blur(streaks, (2, 2))
        out = cv2.add(out, cv2.cvtColor((streaks * 0.5 * inten).astype(np.uint8), cv2.COLOR_GRAY2BGR))
        # drops on the lens (static, blurry)
        if self._lens_drops is None:
            m = int(25 * inten)
            self._lens_drops = [(int(self.rng.integers(0, W)), int(self.rng.integers(0, H)),
                                 int(self.rng.integers(10, 35) * max(W, H) / 1280)) for _ in range(m)]
        for (x, y, r) in self._lens_drops:
            x1, y1, x2, y2 = max(0, x - r), max(0, y - r), min(W, x + r), min(H, y + r)
            roi = out[y1:y2, x1:x2]
            if roi.size:
                out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (0, 0), r / 3 + 1)
        return out
