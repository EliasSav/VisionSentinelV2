"""Image quality and the visibility map ("we know what we can NOT see").

Works on a small grey version of the frame (320 px wide by default) split into a grid.
For each cell we learn over time how sharp it usually is (the baseline sharpness) and what
the background looks like. A cell becomes **occluded** when it is suddenly much blurrier than usual
AND has changed a lot from the background, without the change being explained by a detected vehicle.
That is the signature of an object close to the lens: a bird, a leaf, rain drops, a hand.

Indicatori globali:
- `frozen`: the image no longer changes (stuck stream);
- `scene_cut`: the image changed completely from one frame to the next (another camera / an edit);
- `camera_moving`: the whole image keeps shifting (the camera is not fixed: wind, dashcam);
- `shake`: momentary shaking;
- `low_light`, `low_contrast`, `blur`: night / fog / rain / dirty lens.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..config import QualityConfig


@dataclass
class QualityReport:
    ts: float
    visibility: np.ndarray  # (rows, cols) in [0, 1]
    occluded: np.ndarray  # (rows, cols) bool
    global_visibility: float
    sharpness_ratio: float
    contrast_ratio: float
    luma: float
    shift: tuple[float, float]  # global shift since the previous frame (px at the analysis resolution)
    frozen: bool = False
    scene_cut: bool = False
    camera_moving: bool = False
    shake: bool = False
    low_light: bool = False
    low_contrast: bool = False
    blur: bool = False
    occluded_fraction: float = 0.0
    frame_size: tuple[int, int] = (0, 0)  # (w, h) of the original frame
    flags: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """A frame we are allowed to draw new conclusions from."""
        return not (self.frozen or self.scene_cut or self.camera_moving)

    def visibility_at(self, xyxy: np.ndarray) -> float:
        """Mean visibility of the cells covered by the box (coordinates in the original frame)."""
        W, H = self.frame_size
        if W == 0:
            return 1.0
        rows, cols = self.visibility.shape
        x1, y1, x2, y2 = xyxy
        c1 = int(np.clip(x1 / W * cols, 0, cols - 1))
        c2 = int(np.clip(x2 / W * cols, 0, cols - 1))
        r1 = int(np.clip(y1 / H * rows, 0, rows - 1))
        r2 = int(np.clip(y2 / H * rows, 0, rows - 1))
        v = self.visibility[r1:r2 + 1, c1:c2 + 1]
        return float(v.mean()) if v.size else 1.0

    def occluded_at(self, xyxy: np.ndarray) -> float:
        """Fraction of occluded cells (an obstacle in front of the camera) covered by the box."""
        W, H = self.frame_size
        if W == 0:
            return 0.0
        rows, cols = self.occluded.shape
        x1, y1, x2, y2 = xyxy
        c1, c2 = int(np.clip(x1 / W * cols, 0, cols - 1)), int(np.clip(x2 / W * cols, 0, cols - 1))
        r1, r2 = int(np.clip(y1 / H * rows, 0, rows - 1)), int(np.clip(y2 / H * rows, 0, rows - 1))
        v = self.occluded[r1:r2 + 1, c1:c2 + 1]
        return float(v.mean()) if v.size else 0.0

    def to_dict(self) -> dict:
        return {
            "ts": round(self.ts, 3),
            "global_visibility": round(self.global_visibility, 3),
            "occluded_fraction": round(self.occluded_fraction, 3),
            "sharpness_ratio": round(self.sharpness_ratio, 3),
            "contrast_ratio": round(self.contrast_ratio, 3),
            "luma": round(self.luma, 1),
            "flags": self.flags,
        }


class FrameQualityAnalyzer:
    def __init__(self, cfg: QualityConfig):
        self.cfg = cfg
        self.cols, self.rows = cfg.grid
        self.bg: Optional[np.ndarray] = None
        self.sharp_base: Optional[np.ndarray] = None
        self.contrast_base: Optional[float] = None
        self.prev: Optional[np.ndarray] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.prev_ts: Optional[float] = None
        self.frozen_since: Optional[float] = None
        self.motion: deque[tuple[float, float, float]] = deque()  # (ts, dx, dy)
        self.warm_frames = 0
        self.occ_persist = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.prev_masked: Optional[np.ndarray] = None
        self.history: deque[tuple[float, np.ndarray]] = deque()  # (ts, small grey uint8 image), every ~0.1 s
        self.frame_size: tuple[int, int] = (0, 0)
        self._occ_flag = False  # the "obstacle in front of the camera" flag (with hysteresis)
        self._occ_since: Optional[float] = None
        self._clear_since: Optional[float] = None

    def reset(self) -> None:
        self.__init__(self.cfg)

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        cw = self.cfg.width // self.cols * self.cols
        ch = int(round(cw * h / w / self.rows)) * self.rows
        ch = max(ch, self.rows * 4)
        g = cv2.cvtColor(cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return g.astype(np.float32)

    def _cells(self, img: np.ndarray, fn) -> np.ndarray:
        h, w = img.shape
        r = img.reshape(self.rows, h // self.rows, self.cols, w // self.cols)
        return fn(r, axis=(1, 3))

    def patch(self, ts: float, box_px: np.ndarray, max_dt: float = 0.35) -> Optional[np.ndarray]:
        """Region `box_px` (original-frame coordinates) of the stored small image closest to `ts`."""
        if not self.history or self.frame_size[0] == 0:
            return None
        t, img = min(self.history, key=lambda it: abs(it[0] - ts))
        if abs(t - ts) > max_dt:
            return None
        h, w = img.shape
        W, H = self.frame_size
        x1, y1 = max(0, int(box_px[0] * w / W)), max(0, int(box_px[1] * h / H))
        x2, y2 = min(w, int(np.ceil(box_px[2] * w / W))), min(h, int(np.ceil(box_px[3] * h / H)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        return img[y1:y2, x1:x2].astype(np.float32)

    def _unexplained_blobs(self, g: np.ndarray, boxes: list[np.ndarray], W: int, H: int) -> np.ndarray:
        h, w = g.shape
        # something new in front of the scene is usually darker than what it hides (a bird, a hand, a leaf);
        # a patch that only got brighter is mostly light: headlight beams on the road, lamps coming on at dusk
        d = g - self.bg
        fg = ((d < -self.cfg.blob_diff) | (d > 2.5 * self.cfg.blob_diff)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        out = np.zeros((self.rows, self.cols), dtype=bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return out
        expl = np.zeros((h, w), np.uint8)
        sx, sy = w / W, h / H
        for b in boxes:
            cv2.rectangle(expl, (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy)), 1, -1)
        min_area = self.cfg.blob_min_area * h * w
        ch, cw = h // self.rows, w // self.cols
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = labels == i
            if (comp & (expl > 0)).sum() / stats[i, cv2.CC_STAT_AREA] > 0.5:
                continue
            # mark only the part of the blob NOT covered by detections (the vehicles under it are visible)
            cover = (comp & (expl == 0)).reshape(self.rows, ch, self.cols, cw).mean(axis=(1, 3))
            out |= cover >= 0.25
        return out

    def analyze(self, frame: np.ndarray, ts: float, explained_boxes: Optional[list[np.ndarray]] = None,
                occluder_boxes: Optional[list[np.ndarray]] = None) -> QualityReport:
        """`explained_boxes`: vehicle/person boxes (changes inside them are normal).
        `occluder_boxes`: boxes of objects covering the scene (e.g. a 'bird' detected by YOLO)."""
        cfg = self.cfg
        H, W = frame.shape[:2]
        g = self._small_gray(frame)
        h, w = g.shape
        dt = (ts - self.prev_ts) if self.prev_ts is not None else 1 / 25
        dt = float(np.clip(dt, 1e-3, 1.0))

        lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        sharp = self._cells(lap, np.mean) + 1e-3
        luma = float(g.mean())
        contrast = float(g.std())

        flags: list[str] = []
        scene_cut = False
        hist = cv2.calcHist([g.astype(np.uint8)], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        if self.prev_hist is not None:
            corr = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL)
            if corr < cfg.scene_cut_corr:
                scene_cut = True
        if self.prev is not None and not scene_cut:
            # edit cut / another camera: almost the whole image changes from one frame to the next
            changed = float((np.abs(g - self.prev) > 40).mean())
            if changed > 0.45:
                scene_cut = True
        self.prev_hist = hist

        # global shift (phase correlation)
        dx = dy = 0.0
        # for the global shift we hide the detected vehicles (replaced by the background): a large bus
        # driving through the frame must not look like camera motion
        gm = g.copy()
        if self.bg is not None and explained_boxes:
            sx, sy = w / W, h / H
            for b in explained_boxes:
                x1, y1 = max(0, int(b[0] * sx)), max(0, int(b[1] * sy))
                x2, y2 = min(w, int(b[2] * sx) + 1), min(h, int(b[3] * sy) + 1)
                gm[y1:y2, x1:x2] = self.bg[y1:y2, x1:x2]
        if self.prev is not None and not scene_cut:
            win = cv2.createHanningWindow((w, h), cv2.CV_32F)
            prev_m = self.prev_masked if self.prev_masked is not None else self.prev
            # copies: in OpenCV 5.0 phaseCorrelate modifies (applies the window to) its input images
            (dx, dy), _resp = cv2.phaseCorrelate(prev_m.astype(np.float32), gm.astype(np.float32), win)
        self.motion.append((ts, dx, dy))
        while self.motion and ts - self.motion[0][0] > 1.0:
            self.motion.popleft()
        span = max(self.motion[-1][0] - self.motion[0][0], 1e-3) if len(self.motion) > 1 else 1.0
        cum_dx = sum(m[1] for m in self.motion)
        cum_dy = sum(m[2] for m in self.motion)
        mean_abs = sum(np.hypot(m[1], m[2]) for m in self.motion) / span
        camera_moving = len(self.motion) > 5 and (np.hypot(cum_dx, cum_dy) / span > cfg.moving_camera_px_s * 0.6
                                                  or mean_abs > cfg.moving_camera_px_s * 1.5)
        shake = (not camera_moving) and np.hypot(dx, dy) > 1.5

        # frozen frame
        frozen = False
        if self.prev is not None and not scene_cut:
            # frozen = no pixel changed (not "small mean change": a single cyclist on an empty road
            # at night changes few pixels, but the image is NOT frozen)
            if float(np.max(np.abs(g - self.prev))) < 2.5:
                self.frozen_since = self.frozen_since if self.frozen_since is not None else ts
                frozen = ts - self.frozen_since >= cfg.frozen_after_s
            else:
                self.frozen_since = None

        # "explained" mask (where detected objects are, changes are normal)
        explained = np.zeros((self.rows, self.cols), dtype=bool)
        for b in explained_boxes or []:
            c1, c2 = int(b[0] / W * self.cols), int(min(b[2] / W * self.cols, self.cols - 1))
            r1, r2 = int(b[1] / H * self.rows), int(min(b[3] / H * self.rows, self.rows - 1))
            explained[max(r1, 0):r2 + 1, max(c1, 0):c2 + 1] = True

        if scene_cut or self.bg is None:
            # (re)learn from scratch
            self.bg = g.copy()
            self.sharp_base = sharp.copy()
            self.contrast_base = contrast
            self.warm_frames = 0
            self.occ_persist[:] = 0
        diff = self._cells(np.abs(g - self.bg), np.mean)
        ratio = sharp / np.maximum(self.sharp_base, 1e-3)
        warm = self.warm_frames > 10

        occluded = np.zeros_like(explained)
        if warm and not camera_moving:
            occluded = (ratio < cfg.occluded_sharpness_ratio) & (diff > cfg.occluded_diff) & ~explained
            # also over a detected vehicle: a flat, very different blob is not the vehicle (vehicles have texture)
            occluded |= explained & (ratio < cfg.occluded_sharpness_ratio * 0.6) & (diff > cfg.occluded_diff * 2)
            # an isolated cell is usually noise; require at least one occluded neighbour
            if occluded.any():
                k = np.ones((3, 3), np.uint8)
                neigh = cv2.filter2D(occluded.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
                occluded &= neigh >= 2
            # large new blobs that are not detected vehicles/persons: something between the camera and the scene
            occluded |= self._unexplained_blobs(g, explained_boxes or [], W, H)
        for b in occluder_boxes or []:
            c1, c2 = int(b[0] / W * self.cols), int(min(b[2] / W * self.cols, self.cols - 1))
            r1, r2 = int(b[1] / H * self.rows), int(min(b[3] / H * self.rows, self.rows - 1))
            occluded[max(r1, 0):r2 + 1, max(c1, 0):c2 + 1] = True

        # short persistence: after the obstacle passes, we do not fully trust the cell for ~0.3 s
        decay = np.exp(-dt / 0.3)
        self.occ_persist = np.maximum(self.occ_persist * decay, occluded.astype(np.float32))

        # per-cell visibility
        vis = np.clip(ratio, 0.0, 1.0) ** 0.5
        vis = np.where(explained, np.maximum(vis, 0.8), vis)  # on detected vehicles we can see, by definition
        vis = vis * (1.0 - self.occ_persist)

        # factori globali
        sharp_ratio_g = float(np.median(ratio))
        contrast_ratio = contrast / max(self.contrast_base or contrast, 1e-3)
        low_light = luma < cfg.low_light_luma
        low_contrast = warm and contrast_ratio < 0.6
        blur = warm and sharp_ratio_g < 0.55
        gfac = 1.0
        if low_light:
            gfac *= 0.75
        if low_contrast:
            gfac *= 0.8
        if blur:
            gfac *= 0.8
        if frozen:
            gfac = 0.0
        vis = np.clip(vis * gfac, 0.0, 1.0)

        # slow learning: the background and the baseline sharpness do NOT learn from occluded cells
        a_bg = 1 - np.exp(-dt / cfg.background_tau_s)
        a_sh = 1 - np.exp(-dt / (cfg.baseline_tau_s if warm else 0.5))
        learn = ~(occluded | (self.occ_persist > 0.1))
        if camera_moving:
            self.bg = g.copy()
        else:
            self.bg = np.where(np.kron(learn, np.ones((h // self.rows, w // self.cols), bool)),
                               (1 - a_bg) * self.bg + a_bg * g, self.bg)
        self.sharp_base = np.where(learn & ~explained, (1 - a_sh) * self.sharp_base + a_sh * sharp, self.sharp_base)
        self.contrast_base = (1 - a_sh) * (self.contrast_base or contrast) + a_sh * contrast
        self.warm_frames += 1
        self.prev = g
        self.prev_masked = gm
        self.prev_ts = ts
        self.frame_size = (W, H)
        if not self.history or ts - self.history[-1][0] >= 0.1 or ts < self.history[-1][0]:
            if self.history and ts < self.history[-1][0]:
                self.history.clear()
            self.history.append((ts, np.clip(g, 0, 255).astype(np.uint8)))
            while self.history and ts - self.history[0][0] > 10.0:
                self.history.popleft()

        occ_frac = float(occluded.mean())
        # the "obstacle in front of the camera" flag with hysteresis: on after 0.5 s above 4% of the image, off after
        # 2 s below 3% (a busy scene hovering around the threshold must not flip the status every second)
        if occ_frac > 0.04:
            self._occ_since = ts if self._occ_since is None else self._occ_since
            self._clear_since = None
            if ts - self._occ_since >= 0.5:
                self._occ_flag = True
        elif occ_frac < 0.03:
            self._clear_since = ts if self._clear_since is None else self._clear_since
            self._occ_since = None
            if ts - self._clear_since >= 2.0:
                self._occ_flag = False
        for name, on in (("frozen", frozen), ("scene_cut", scene_cut), ("camera_moving", camera_moving),
                         ("shake", shake), ("low_light", low_light), ("low_contrast", low_contrast),
                         ("blur", blur), ("occluded", self._occ_flag)):
            if on:
                flags.append(name)
        return QualityReport(
            ts=ts, visibility=vis.astype(np.float32), occluded=occluded, global_visibility=float(vis.mean()),
            sharpness_ratio=sharp_ratio_g, contrast_ratio=float(contrast_ratio), luma=luma, shift=(float(dx), float(dy)),
            frozen=frozen, scene_cut=scene_cut, camera_moving=bool(camera_moving), shake=bool(shake),
            low_light=low_light, low_contrast=bool(low_contrast), blur=bool(blur), occluded_fraction=occ_frac,
            frame_size=(W, H), flags=flags,
        )
