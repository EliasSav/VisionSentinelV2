"""A tracker that remembers objects even while they are not visible (occlusion-aware).

Based on the ByteTrack idea (two-stage association: confident detections, then weak detections
so partially covered objects are not lost), with three additions for occlusions:

1. **Adaptive memory**: a lost track is kept for `max_lost_s` normally, but much longer
      if the area where it disappeared is occluded (a bird, drops on the lens) or if the vehicle
      was standing still (e.g. a wrecked car temporarily hidden by a bus).
2. **Re-linking**: when an object reappears far from its predicted position, we try to link it
      to a lost track by class, size, distance (the tolerance grows with the occlusion length) and colour.
3. **Gap records**: every re-link produces a `Gap` (the state before vs. after),
      which the event engine uses to infer what happened while the object was out of sight.

Everything is time-based (seconds), not frame-count based.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import TrackerConfig
from ..structs import Detection, label_group
from .detector import appearance_similarity


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, w, h). dt in seconds."""

    STD_POS = 1.0 / 20
    STD_VEL = 1.0 / 160
    REF_DT = 1.0 / 30

    def __init__(self, xywh: np.ndarray):
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = xywh
        h = max(xywh[3], 1.0)
        std = np.array([2 * self.STD_POS * h, 2 * self.STD_POS * h, 2 * self.STD_POS * h, 2 * self.STD_POS * h,
                        10 * self.STD_VEL * h / self.REF_DT, 10 * self.STD_VEL * h / self.REF_DT,
                        10 * self.STD_VEL * h / self.REF_DT, 10 * self.STD_VEL * h / self.REF_DT])
        self.P = np.diag(std ** 2)

    def predict(self, dt: float, damping: float = 1.0) -> None:
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        self.x = F @ self.x
        self.x[4:] *= damping
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        h = self.x[3]
        k = max(dt / self.REF_DT, 1e-3)
        q_pos = (self.STD_POS * h) ** 2 * k
        q_vel = (self.STD_VEL * h / self.REF_DT) ** 2 * k
        Q = np.diag([q_pos, q_pos, q_pos, q_pos, q_vel, q_vel, q_vel, q_vel])
        self.P = F @ self.P @ F.T + Q

    def update(self, xywh: np.ndarray) -> None:
        H = np.zeros((4, 8))
        H[:, :4] = np.eye(4)
        h = max(self.x[3], 1.0)
        R = np.diag([(self.STD_POS * h) ** 2] * 4)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (xywh - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P

    @property
    def xywh(self) -> np.ndarray:
        return self.x[:4].copy()


@dataclass
class Observation:
    ts: float
    xyxy: np.ndarray
    conf: float
    visibility: float


@dataclass
class Gap:
    """A period when a track was not seen, after which it was found again."""

    track_id: int
    t_lost: float
    t_found: float
    occluded: bool  # the area was occluded (vs. just a missed detection)
    relinked: bool  # found again by re-linking (not by normal IoU)
    pos_before: tuple[float, float]
    pos_after: tuple[float, float]
    evaluated: bool = False

    @property
    def duration(self) -> float:
        return self.t_found - self.t_lost


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    cx, cy, w, h = b
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


class Track:
    _next_id = 1

    def __init__(self, det: Detection, ts: float, visibility: float, history_s: float):
        self.id = Track._next_id
        Track._next_id += 1
        self.kf = KalmanBox(det.xywh.astype(np.float64))
        self.state = TrackState.TENTATIVE
        self.labels: Counter[str] = Counter({det.label: det.conf})
        self.hits = 1
        self.first_ts = ts
        self.last_seen = ts
        self.last_predict_ts = ts
        self.conf = det.conf
        self.feat = det.feat
        self.history: deque[Observation] = deque()
        self.history_s = history_s
        self.gaps: list[Gap] = []
        self.lost_since: Optional[float] = None
        self.lost_occluded = False
        self.lost_stationary = False
        self.exited = False
        self._add_obs(det, ts, visibility)

    # ------------------------------------------------------------------ properties
    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0]

    @property
    def group(self) -> str:
        return label_group(self.label)

    @property
    def kind(self) -> str:
        """The kind used for kinematics. A track with mixed person + bicycle/motorcycle labels
        is a cyclist/motorcyclist (YOLO sometimes detects the person, sometimes the vehicle)."""
        total = sum(self.labels.values()) or 1.0
        tw = sum(v for k, v in self.labels.items() if label_group(k) == "two_wheeler")
        if tw >= 0.2 * total:
            return "two_wheeler"
        return self.group

    @property
    def xyxy(self) -> np.ndarray:
        return xywh_to_xyxy(self.kf.xywh)

    @property
    def last_xyxy(self) -> np.ndarray:
        return self.history[-1].xyxy

    @property
    def size(self) -> float:
        b = self.last_xyxy
        return float(np.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 1.0)))

    @property
    def footprint(self) -> tuple[float, float]:
        """The ground contact point (bottom middle of the box) - more stable than the centre."""
        b = self.last_xyxy
        return float((b[0] + b[2]) / 2), float(b[3])

    @property
    def age(self) -> float:
        return self.last_seen - self.first_ts

    @property
    def is_active(self) -> bool:
        return self.state in (TrackState.CONFIRMED, TrackState.TENTATIVE)

    # ------------------------------------------------------------------ actualizare
    def _add_obs(self, det: Detection, ts: float, visibility: float) -> None:
        self.history.append(Observation(ts=ts, xyxy=det.xyxy.copy(), conf=det.conf, visibility=visibility))
        while self.history and ts - self.history[0].ts > self.history_s:
            self.history.popleft()

    def predict(self, ts: float) -> None:
        dt = max(ts - self.last_predict_ts, 0.0)
        if dt > 0:
            # while lost, slow the prediction down gradually (an unseen vehicle does not "fly" forever)
            damping = 1.0
            if self.state == TrackState.LOST and self.lost_since is not None:
                damping = 0.85 ** (dt / KalmanBox.REF_DT / 4)
            self.kf.predict(dt, damping)
            self.last_predict_ts = ts

    def update(self, det: Detection, ts: float, visibility: float) -> None:
        self.kf.update(det.xywh.astype(np.float64))
        self.labels[det.label] += det.conf
        self.hits += 1
        self.conf = det.conf
        if det.feat is not None:
            self.feat = det.feat if self.feat is None else (0.85 * self.feat + 0.15 * det.feat)
        self.last_seen = ts
        self._add_obs(det, ts, visibility)

    def speed_recent(self, window_s: float = 1.0) -> float:
        """Approximate speed (L/s) from the latest observations - used for the memory decision."""
        obs = [o for o in self.history if self.last_seen - o.ts <= window_s]
        if len(obs) < 2 or obs[-1].ts - obs[0].ts < 0.1:
            return 0.0
        a, b = obs[0].xyxy, obs[-1].xyxy
        d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3])
        return float(d / max(self.size, 1.0) / (obs[-1].ts - obs[0].ts))


class OcclusionAwareTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.removed_recent: deque[Track] = deque(maxlen=200)
        self.new_gaps: list[Gap] = []
        self.frame_size: Optional[tuple[int, int]] = None

    def reset(self) -> None:
        self.removed_recent.extend(self.tracks)
        self.tracks = []

    # ------------------------------------------------------------------ cost
    @staticmethod
    def _compatible(track: Track, det: Detection) -> bool:
        tg, dg = track.group, label_group(det.label)
        if tg == dg:
            return True
        # a person on a bicycle/motorcycle may be detected as a person or as a two-wheeler
        return {tg, dg} == {"person", "two_wheeler"}

    def _cost_matrix(self, tracks: list[Track], dets: list[Detection], use_appearance: bool) -> np.ndarray:
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        tb = np.array([t.xyxy if t.state != TrackState.LOST else self._lost_box(t) for t in tracks])
        db = np.array([d.xyxy for d in dets])
        iou = iou_matrix(tb, db)
        tc = np.stack([(tb[:, 0] + tb[:, 2]) / 2, (tb[:, 1] + tb[:, 3]) / 2], 1)
        dc = np.stack([(db[:, 0] + db[:, 2]) / 2, (db[:, 1] + db[:, 3]) / 2], 1)
        tsz = np.sqrt(np.clip((tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]), 1, None))
        dist = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=2) / tsz[:, None]
        prox = np.exp(-(dist ** 2) / (2 * 0.6 ** 2))  # size-normalized proximity (helps small/fast objects)
        sim = np.maximum(iou, 0.85 * prox)
        cost = 1.0 - sim
        dsz = np.sqrt(np.clip((db[:, 2] - db[:, 0]) * (db[:, 3] - db[:, 1]), 1, None))
        ratio = dsz[None, :] / tsz[:, None]
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                if not self._compatible(t, d) or not (0.5 <= ratio[i, j] <= 2.0):
                    cost[i, j] = 1.0
                elif (use_appearance and cost[i, j] <= self.cfg.match_cost
                      and t.feat is not None and d.feat is not None):
                    # appearance only breaks ties between spatially plausible candidates; it cannot "pull in" a match
                    app = appearance_similarity(t.feat, d.feat)
                    cost[i, j] = 0.8 * cost[i, j] + 0.2 * (1.0 - app)
        return cost

    @staticmethod
    def _lost_box(t: Track) -> np.ndarray:
        """For a lost track: the Kalman-predicted centre, but the size of the last observation
        (the predicted size can "degenerate" during an occlusion)."""
        cx, cy = t.kf.xywh[:2]
        b = t.last_xyxy
        w, h = b[2] - b[0], b[3] - b[1]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    @staticmethod
    def _assign(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        if cost.size == 0:
            return [], set(range(cost.shape[0])), set(range(cost.shape[1]))
        r, c = linear_sum_assignment(cost)
        matches = [(i, j) for i, j in zip(r, c) if cost[i, j] <= max_cost]
        mi = {i for i, _ in matches}
        mj = {j for _, j in matches}
        return matches, set(range(cost.shape[0])) - mi, set(range(cost.shape[1])) - mj

    # ------------------------------------------------------------------ pas principal
    def update(self, dets: list[Detection], ts: float,
               visibility_at: Optional[Callable[[np.ndarray], float]] = None,
               frame_size: Optional[tuple[int, int]] = None) -> list[Track]:
        cfg = self.cfg
        if frame_size is not None:
            self.frame_size = frame_size
        vis_fn = visibility_at or (lambda _b: 1.0)
        self.new_gaps = []
        for t in self.tracks:
            t.predict(ts)

        high = [d for d in dets if d.conf >= cfg.high_conf]
        low = [d for d in dets if d.conf < cfg.high_conf]

        confirmed = [t for t in self.tracks if t.state == TrackState.CONFIRMED]
        lost = [t for t in self.tracks if t.state == TrackState.LOST]
        tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]

        # 1) confident detections <-> confirmed + lost tracks (recently lost ones can be found directly)
        pool = confirmed + lost
        cost = self._cost_matrix(pool, high, use_appearance=True)
        m1, un_t1, un_d1 = self._assign(cost, cfg.match_cost)
        for i, j in m1:
            self._apply_match(pool[i], high[j], ts, vis_fn, relinked=False)

        # 2) weak detections <-> remaining confirmed tracks (partially covered objects)
        rem_tracks = [pool[i] for i in sorted(un_t1) if pool[i].state == TrackState.CONFIRMED]
        cost = self._cost_matrix(rem_tracks, low, use_appearance=False)
        m2, un_t2, _ = self._assign(cost, cfg.low_match_cost)
        for i, j in m2:
            self._apply_match(rem_tracks[i], low[j], ts, vis_fn, relinked=False)
        still_unmatched_conf = [rem_tracks[i] for i in un_t2]

        # 3) re-link: remaining confident detections <-> lost tracks (after longer occlusions).
        #    Before the tentative tracks: a vehicle tracked for whole seconds has priority
        #    over a new, one-frame track.
        rem_high = [high[j] for j in sorted(un_d1)]
        lost_now = [t for t in self.tracks if t.state == TrackState.LOST]
        rem_high = self._relink(lost_now, rem_high, ts, vis_fn)

        # 4) tentative tracks <-> remaining confident detections
        cost = self._cost_matrix(tentative, rem_high, use_appearance=False)
        m3, un_tent, un_d3 = self._assign(cost, cfg.match_cost)
        for i, j in m3:
            self._apply_match(tentative[i], rem_high[j], ts, vis_fn, relinked=False)
        rem_high = [rem_high[j] for j in sorted(un_d3)]

        # 5) unmatched confirmed tracks -> LOST (or exited the frame)
        for t in still_unmatched_conf:
            t.state = TrackState.LOST
            t.lost_since = ts
            t.lost_occluded = vis_fn(t.last_xyxy) < 0.5
            t.lost_stationary = t.speed_recent(1.5) < 0.25 and t.age > 1.5
            t.exited = self._exiting(t)
        for t in [t for t in self.tracks if t.state == TrackState.LOST and t.lost_since is not None]:
            # if the area becomes occluded while the track is lost, extend its memory
            if not t.lost_occluded and vis_fn(t.xyxy) < 0.5:
                t.lost_occluded = True

        # 6) unmatched tentative tracks -> removed if too old
        for i in un_tent:
            t = tentative[i]
            if ts - t.first_ts > cfg.tentative_max_s:
                t.state = TrackState.REMOVED

        # 7) track-uri noi
        for d in rem_high:
            if d.conf >= cfg.new_track_conf:
                self.tracks.append(Track(d, ts, vis_fn(d.xyxy), cfg.history_s))

        # 8) cleanup: the memory length depends on context
        for t in self.tracks:
            if t.state == TrackState.LOST and t.lost_since is not None:
                limit = cfg.max_lost_s
                if getattr(t, "exited", False):
                    limit = 0.3  # it left the image: stop looking for it
                if t.lost_occluded:
                    limit = max(limit, cfg.max_lost_occluded_s)
                if t.lost_stationary:
                    limit = max(limit, cfg.max_lost_stationary_s)
                if ts - t.lost_since > limit:
                    t.state = TrackState.REMOVED
        for t in self.tracks:
            if t.state == TrackState.REMOVED:
                self.removed_recent.append(t)
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]
        return self.tracks

    def _exiting(self, t: Track) -> bool:
        """A track lost at the image border, moving outwards => it left the frame."""
        if self.frame_size is None:
            return False
        W, H = self.frame_size
        b = t.last_xyxy
        mx, my = 0.02 * W, 0.02 * H
        vx, vy = t.kf.x[4], t.kf.x[5]
        return bool((b[0] <= mx and vx < 0) or (b[2] >= W - mx and vx > 0)
                    or (b[1] <= my and vy < 0) or (b[3] >= H - my and vy > 0))

    def _apply_match(self, t: Track, d: Detection, ts: float, vis_fn, relinked: bool) -> None:
        if t.state == TrackState.LOST and t.lost_since is not None:
            gap = Gap(track_id=t.id, t_lost=t.last_seen, t_found=ts, occluded=t.lost_occluded,
                      relinked=relinked, pos_before=t.footprint,
                      pos_after=(float((d.xyxy[0] + d.xyxy[2]) / 2), float(d.xyxy[3])))
            if gap.duration >= 0.1:
                t.gaps.append(gap)
                self.new_gaps.append(gap)
            if relinked:
                # after a long occlusion the Kalman prediction is unreliable: re-initialize the position
                t.kf = KalmanBox(d.xywh.astype(np.float64))
            t.state = TrackState.CONFIRMED
            t.lost_since = None
            t.lost_occluded = False
            t.lost_stationary = False
            t.exited = False
        t.update(d, ts, vis_fn(d.xyxy))
        if t.state == TrackState.TENTATIVE and t.hits >= self.cfg.min_hits:
            t.state = TrackState.CONFIRMED

    def _relink(self, lost: list[Track], dets: list[Detection], ts: float, vis_fn) -> list[Detection]:
        if not lost or not dets:
            return dets
        cfg = self.cfg
        cost = np.ones((len(lost), len(dets)))
        for i, t in enumerate(lost):
            gap_s = ts - t.last_seen
            ref = t.last_xyxy
            rc = np.array([(ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2])
            pc = t.kf.xywh[:2]
            size = t.size
            for j, d in enumerate(dets):
                if not self._compatible(t, d):
                    continue
                dsz = float(np.sqrt(max((d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]), 1)))
                ratio = dsz / max(size, 1.0)
                if not 0.5 <= ratio <= 2.0:
                    continue
                dc = np.array([(d.xyxy[0] + d.xyxy[2]) / 2, (d.xyxy[1] + d.xyxy[3]) / 2])
                # An unseen vehicle is somewhere on the path between its last position and the predicted one
                # (if it stopped/crashed during the occlusion, it stays short of the predicted end).
                # We measure the distance to this segment: along it any point is plausible,
                # sideways the tolerance is small (so we do not link it to a car in another lane).
                seg = pc - rc
                L2 = float(seg @ seg)
                u = float(np.clip((dc - rc) @ seg / L2, 0.0, 1.0)) if L2 > 1e-6 else 0.0
                closest = rc + u * seg
                lateral = float(np.linalg.norm(dc - closest)) / size
                max_lat = 0.6 + 1.0 * gap_s
                if lateral > max_lat:
                    continue
                along_excess = 0.0
                if L2 > 1e-6:
                    proj = float((dc - rc) @ seg / np.sqrt(L2))
                    along_excess = max(0.0, proj - np.sqrt(L2), -proj) / size  # outside the segment
                max_dist = 0.8 + cfg.relink_max_dist * gap_s
                dist = lateral + along_excess
                if dist > max_dist:
                    continue
                app = appearance_similarity(t.feat, d.feat)
                if app < cfg.relink_min_appearance:
                    continue
                cost[i, j] = 0.5 * (dist / max_dist) + 0.5 * (1.0 - app)
        matches, _, un_d = self._assign(cost, 0.75)
        for i, j in matches:
            self._apply_match(lost[i], dets[j], ts, vis_fn, relinked=True)
        return [dets[j] for j in sorted(un_d)]

    # ------------------------------------------------------------------ acces
    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.state == TrackState.CONFIRMED]

    def get(self, track_id: int) -> Optional[Track]:
        for t in self.tracks:
            if t.id == track_id:
                return t
        for t in self.removed_recent:
            if t.id == track_id:
                return t
        return None
