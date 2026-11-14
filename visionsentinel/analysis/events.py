"""The event engine: trajectories -> signals -> incidents.

**Impact** signals (what happens at the moment of the accident):
- HARD_BRAKE        sudden braking/stop (deceleration far above a normal brake)
- ABRUPT_TURN       sudden change of direction (swerve, spin)
- COLLISION         an impact signal + another road user in contact at the same moment
- OCCLUDED_ANOMALY  inferred: the vehicle entered an unseen area at speed and came out
                                        stopped / deflected / far too short - impossible with normal driving
- VANISHED_IN_ROAD  a moving road user "vanished" in the middle of the road, in plain view
                                        (usually: it fell - a fallen person/bicycle is hard to recognise)

**Aftermath** signals (traces that remain and confirm):
- STOPPED_ABRUPT    vehicle stopped on the road after an abrupt stop (not in a stop zone)
- PERSON_DOWN       a person lying on the road
- PEOPLE_AROUND     new people appearing next to the involved vehicles
- OBJECT_ON_ROAD    where a cyclist/pedestrian "vanished", something motionless remained on the road
                                        (the detector no longer recognises a fallen person, but the image shows something new there)
- LEFT_AT_SCENE     a vehicle that was moving and touched another road user now stands at the impact spot (a crash
                                        leaves the cars where they hit; the stop itself may be gradual or badly measured)

Fusion: signals close in time and space (or sharing vehicles) form an incident.
The score combines the signals (noisy-OR over types). An incident becomes CONFIRMED when the score
passes the threshold AND there is at least one aftermath trace (or the score is very high). So a sudden
brake alone raises no alarm, but a sudden brake + contact + a vehicle left standing does.

Every signal is weighted by visibility: what was seen through rain counts less, and what
happened in an occluded area is explicitly treated as inferred (OCCLUDED_ANOMALY).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..config import CameraConfig, EventConfig
from ..perception.quality import QualityReport
from ..perception.tracker import Gap, OcclusionAwareTracker, Track, TrackState, iou_matrix
from ..structs import ROAD_USERS, Signal, TWO_WHEELER, VEHICLE
from .geometry import GeoCalibration, Zone
from .kinematics import angle_diff, max_speed_in, motion_between

BASE_CONF = {
    "HARD_BRAKE": 0.45,
    "ABRUPT_TURN": 0.40,
    "COLLISION": 0.65,
    "OCCLUDED_ANOMALY": 0.50,
    "STOPPED_ABRUPT": 0.35,
    "PERSON_DOWN": 0.55,
    "PEOPLE_AROUND": 0.30,
    "VANISHED_IN_ROAD": 0.30,
    "OBJECT_ON_ROAD": 0.60,
    "LEFT_AT_SCENE": 0.30,
}
AFTERMATH = {"STOPPED_ABRUPT", "PERSON_DOWN", "PEOPLE_AROUND", "OBJECT_ON_ROAD", "LEFT_AT_SCENE"}
# kinds measured from a vehicle's motion: less reliable on small (distant) vehicles
SIZE_SENSITIVE = {"HARD_BRAKE", "ABRUPT_TURN", "STOPPED_ABRUPT", "OCCLUDED_ANOMALY", "COLLISION"}
# an incident is only confirmed with at least one of these: stops and people around alone are everyday traffic
IMPACT = {"HARD_BRAKE", "ABRUPT_TURN", "COLLISION", "OCCLUDED_ANOMALY", "VANISHED_IN_ROAD", "PERSON_DOWN"}

LABEL_TEXT = {"car": "car", "truck": "truck", "bus": "bus", "tram": "tram",
                          "motorcycle": "motorcycle", "bicycle": "bicycle", "person": "person"}


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection area of two boxes (pixels^2)."""
    return float(max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def _name(label: str) -> str:
    return LABEL_TEXT.get(label, label)


@dataclass
class Incident:
    id: int
    created_ts: float
    last_signal_ts: float
    location: tuple[float, float]
    signals: list[Signal] = field(default_factory=list)
    tracks: set[int] = field(default_factory=set)
    state: str = "candidate"  # candidate | confirmed | expired | closed
    score: float = 0.0
    confirmed_ts: Optional[float] = None
    geo: Optional[tuple[float, float]] = None
    verification: Optional[str] = None  # verified | unverified | needs_review | rejected (after the AI check)

    @property
    def impact_ts(self) -> float:
        """Estimated moment of impact: the earliest event (stops included, dated at the moment of stopping)."""
        imp = [s.when for s in self.signals if s.phase == "impact" or s.kind == "STOPPED_ABRUPT"]
        return min(imp) if imp else min(s.when for s in self.signals)

    @property
    def kinds(self) -> set[str]:
        return {s.kind for s in self.signals}

    @property
    def has_aftermath(self) -> bool:
        return bool(self.kinds & AFTERMATH)

    @property
    def has_impact(self) -> bool:
        return bool(self.kinds & IMPACT)

    @property
    def inferred(self) -> bool:
        """The impact was inferred (not seen directly): all impact signals are inferred."""
        imp = [s for s in self.signals if s.phase == "impact"]
        return bool(imp) and all(s.inferred for s in imp)

    def compute_score(self) -> float:
        by_kind: dict[str, list[float]] = {}
        for s in self.signals:
            by_kind.setdefault(s.kind, []).append(s.confidence)
        p_none = 1.0
        for confs in by_kind.values():
            confs.sort(reverse=True)
            c = confs[0]
            if len(confs) > 1:  # a second road user with the same signal adds, but less
                c = c + (1 - c) * 0.5 * confs[1]
            p_none *= (1 - min(c, 0.99))
        self.score = 1.0 - p_none
        return self.score

    def summary(self) -> str:
        parts = []
        for s in sorted(self.signals, key=lambda s: s.ts):
            parts.append(f"[{s.ts:6.2f}s] {s.description}")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "state": self.state,
            "score": round(self.score, 3),
            "created_ts": round(self.created_ts, 3),
            "impact_ts": round(self.impact_ts, 3),
            "confirmed_ts": round(self.confirmed_ts, 3) if self.confirmed_ts is not None else None,
            "location": [round(self.location[0], 1), round(self.location[1], 1)],
            "geo": list(self.geo) if self.geo else None,
            "verification": self.verification,
            "tracks": sorted(self.tracks),
            "inferred": self.inferred,
            "kinds": sorted(self.kinds),
            "signals": [s.to_dict() for s in self.signals],
            "summary": self.summary(),
        }


class EventEngine:
    def __init__(self, cfg: EventConfig, camera: CameraConfig):
        self.cfg = cfg
        self.camera = camera
        self.roi = Zone(camera.roi) if camera.roi else None
        self.stop_zones = [Zone(z) for z in camera.stop_zones]
        self.no_people = [Zone(z) for z in camera.no_people_zones]
        self.calib = GeoCalibration.maybe(camera.calib_image, camera.calib_geo)
        self.frame_size = (0, 0)
        self.incidents: list[Incident] = []
        self._next_incident = 1
        self._cooldown: dict[tuple[int, str], float] = {}
        self._stationary_since: dict[int, float] = {}
        # where vehicles stood still for a while (parked cars, the head of a queue): {(track id, since): spot}
        self._spots: dict[tuple[int, float], dict] = {}
        self._down_since: dict[int, float] = {}
        self._upright_seen: dict[int, float] = {}
        self._near_since: dict[tuple[int, int], float] = {}  # (person, vehicle) -> since when they are close
        self._pending_gaps: list[Gap] = []
        self._camera_flags: set[str] = set()
        self.recent_signals: list[Signal] = []
        self._tracker: Optional[OcclusionAwareTracker] = None
        # what normal traffic looks like here (analysis/normal.py), learned with --learn; None = not used
        self.normal = None
        self._vanish_checks: list[dict] = []
        self._active: list[Track] = []  # confirmed road users seen in the current frame
        # (ts, box_px) -> small grey patch of the image at time ts (set by the Pipeline; None in tests)
        self.patch_provider: Optional[Callable[[float, np.ndarray], Optional[np.ndarray]]] = None

    def set_zones(self, roi: list, stop_zones: list, no_people: Optional[list] = None) -> None:
        """New zones from the zone editor, applied while running (normalized polygons)."""
        self.camera.roi = [tuple(p) for p in roi]
        self.camera.stop_zones = [[tuple(p) for p in z] for z in stop_zones]
        self.camera.no_people_zones = [[tuple(p) for p in z] for z in no_people or []]
        self.roi = Zone(self.camera.roi) if self.camera.roi else None
        self.stop_zones = [Zone(z) for z in self.camera.stop_zones]
        self.no_people = [Zone(z) for z in self.camera.no_people_zones]

    def reset_tracks(self) -> None:
        self._vanish_checks.clear()
        self._stationary_since.clear()
        self._spots.clear()
        self._down_since.clear()
        self._upright_seen.clear()
        self._near_since.clear()
        self._pending_gaps.clear()

    # ------------------------------------------------------------------ utilitare
    def _in_roi(self, x: float, y: float) -> bool:
        """Inside the drawn roadway (everything counts when no roadway is drawn)."""
        W, H = self.frame_size
        return self.roi is None or self.roi.contains(x, y, W, H)

    def _in_stop_zone(self, x: float, y: float) -> bool:
        W, H = self.frame_size
        return any(z.contains(x, y, W, H) for z in self.stop_zones)

    def _in_road(self, x: float, y: float) -> bool:
        """On the roadway and not where stopping is normal."""
        return self._in_roi(x, y) and not self._in_stop_zone(x, y)

    def _person_ok(self, x: float, y: float) -> bool:
        """A detected person worth reasoning about: on the roadway and not on a traffic island (signs, bushes)."""
        W, H = self.frame_size
        return self._in_roi(x, y) and not any(z.contains(x, y, W, H) for z in self.no_people)

    def _scale(self, tids: set[int]) -> float:
        """The size (px) of the biggest of these road users: how far "near" reaches at that depth."""
        sizes = [t.size for t in (self._tracker.get(i) for i in tids) if t is not None] if self._tracker else []
        return max(sizes) if sizes else float("inf")

    def _had_impact(self, tid: int, ts: float, window_s: float, extra: list[Signal] = ()) -> bool:
        return any(tid in sg.tracks and sg.kind in ("HARD_BRAKE", "ABRUPT_TURN", "COLLISION")
                   and ts - window_s <= sg.ts <= ts for sg in list(self.recent_signals) + list(extra))

    def _remember_spot(self, t: Track, since: float, ts: float) -> None:
        fx, fy = t.footprint
        self._spots[(t.id, since)] = {"pos": (fx, fy), "size": t.size, "since": since, "last": ts}
        if len(self._spots) > 400 or int(ts * 10) % 50 == 0:  # forget spots not used for a minute
            for k in [k for k, v in self._spots.items() if ts - v["last"] > 60.0]:
                del self._spots[k]

    @staticmethod
    def _twin_carried_on(t: Track, active: list[Track], v_moving: float) -> bool:
        """Another cyclist/pedestrian track that was riding along with this one when it vanished and rode on: the
        detector saw one cyclist twice, or the rider (person) and the bicycle, and one of the two boxes ended.
        After a fall the other box stops too (the rider next to the fallen bicycle), so only a twin that keeps
        moving counts."""
        m = motion_between(t, t.last_seen - 1.0, t.last_seen)
        if m is None or not m.valid:
            return False
        b = t.last_xyxy
        cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        for a in active:
            if a.id == t.id or a.kind not in ("two_wheeler", "person") or a.speed_recent(1.0) < v_moving:
                continue
            near = [o for o in a.history if abs(o.ts - t.last_seen) <= 0.15]
            ma = motion_between(a, t.last_seen - 1.0, t.last_seen)
            if not near or ma is None or not ma.valid:
                continue
            o = near[-1].xyxy
            co = ((o[0] + o[2]) / 2, (o[1] + o[3]) / 2)
            size = max(t.size, math.sqrt(max((o[2] - o[0]) * (o[3] - o[1]), 1.0)))
            together = math.dist(cb, co) < 1.0 * size
            same_way = math.hypot(m.vx - ma.vx, m.vy - ma.vy) < 0.5 * max(math.hypot(m.vx, m.vy), 1.0)
            if together and same_way:
                return True
        return False

    def _on_parked_car(self, t: Track, ts: float) -> bool:
        """It "braked" onto the very spot where a car stood still a moment ago: another car's (a parked car whose
        detection flickered took over this box) or its own (a parked car's box briefly jumped to a passing car
        and came back). A real car that stops hard does not land exactly where a car was just standing."""
        fx, fy = t.footprint
        for (tid, _), sp in self._spots.items():
            recent = sp["last"] >= ts - 5.0 if tid != t.id else ts - 8.0 <= sp["last"] <= ts - 0.8
            if recent and math.dist((fx, fy), sp["pos"]) <= max(6.0, 0.6 * max(t.size, sp["size"])):
                return True
        return False

    def _known_spot(self, t: Track, since: float) -> bool:
        """Did a vehicle stand still right here shortly before this stop began (or is one still standing here:
        two track ids on one parked car)? This vehicle's own earlier stops count too (creeping in a queue)."""
        fx, fy = t.footprint
        for (tid, sp_since), sp in self._spots.items():
            if tid == t.id and sp_since >= since - 0.3:
                continue  # this very stop
            if sp["last"] < since - 30.0 or sp_since > since + 1.0:
                continue
            if math.dist((fx, fy), sp["pos"]) <= max(6.0, 0.6 * max(t.size, sp["size"])):
                return True
        return False

    def _had_impact_any(self, tids: tuple[int, ...], ts: float, window_s: float) -> bool:
        kinds = ("HARD_BRAKE", "ABRUPT_TURN", "COLLISION", "STOPPED_ABRUPT", "VANISHED_IN_ROAD", "OCCLUDED_ANOMALY")
        return any(set(tids) & set(sg.tracks) and sg.kind in kinds and ts - window_s <= sg.ts <= ts
                   for sg in self.recent_signals)

    @staticmethod
    def _ridden(p: Track, active: list[Track]) -> Optional[Track]:
        """The two-wheeler this person is sitting on (their boxes overlap a lot), if any."""
        b = p.last_xyxy
        area = max(float((b[2] - b[0]) * (b[3] - b[1])), 1.0)
        best, best_ov = None, 0.25 * area
        for v in active:
            if v.kind == "two_wheeler":
                ov = _overlap(b, v.last_xyxy)
                if ov > best_ov:
                    best, best_ov = v, ov
        return best

    def _recently_in_roi(self, t: Track, ts: float, window_s: float = 3.0) -> bool:
        """A vehicle that was on the roadway a moment ago (it may be leaving it: a crash off the road)."""
        if self.roi is None:
            return True
        return any(self._in_roi((o.xyxy[0] + o.xyxy[2]) / 2, o.xyxy[3])
                   for o in t.history if ts - window_s <= o.ts <= ts)

    def _cool(self, tid: int, kind: str, ts: float) -> bool:
        last = self._cooldown.get((tid, kind))
        if last is not None and ts - last < self.cfg.signal_cooldown_s:
            return False
        self._cooldown[(tid, kind)] = ts
        return True

    @staticmethod
    def _vis_factor(v: float) -> float:
        return 0.6 + 0.4 * float(np.clip(v, 0, 1))

    def _signal(self, kind: str, ts: float, tracks: tuple[int, ...], vis: float, loc, desc: str,
                conf_scale: float = 1.0, inferred: bool = False, data: Optional[dict] = None) -> Signal:
        conf = BASE_CONF[kind] * conf_scale
        if not inferred:
            conf *= self._vis_factor(vis)
        data = data or {}
        W, H = self.frame_size
        if kind in SIZE_SENSITIVE and W and self._tracker is not None:
            # far from the camera a car is a few dozen pixels: speeds and contacts measured on it are rough, so
            # what we infer from them counts for less (down to half below ~3% of the image diagonal)
            sizes = [t.size for t in (self._tracker.get(i) for i in tracks) if t is not None and t.kind == "vehicle"]
            if sizes:
                f = float(np.clip(min(sizes) / (0.03 * math.hypot(W, H)), 0.5, 1.0))
                if f < 0.99:
                    conf *= f
                    data = {**data, "size_factor": round(f, 2)}
        if kind in ("HARD_BRAKE", "COLLISION") and W and self._in_stop_zone(loc[0], loc[1]):
            # braking and bumper-to-bumper boxes are everyday in a queue / a parking strip: still counted (a
            # rear-end there is real), but it takes more evidence
            conf *= 0.7
            data = {**data, "stop_zone_factor": 0.7}
        if self.normal is not None and W:
            f = self.normal.factor(kind, loc[0] / W, loc[1] / H)
            if f < 0.99:  # this kind of signal is common here in normal traffic: it counts for less
                conf *= f
                data = {**data, "normal_factor": round(f, 2)}
                desc += f" · often seen here in normal traffic, counts {f:.0%}"
        event_ts = ts
        if "stopped_for" in data:
            event_ts = ts - data["stopped_for"]
        elif "t_lost" in data:
            event_ts = data["t_lost"]
        elif kind in ("HARD_BRAKE", "ABRUPT_TURN"):
            event_ts = ts - 0.5
        return Signal(kind=kind, ts=ts, tracks=tracks, confidence=float(np.clip(conf, 0.05, 0.95)), visibility=vis,
                      location=(float(loc[0]), float(loc[1])), description=desc,
                      phase="aftermath" if kind in AFTERMATH else "impact", inferred=inferred, data=data,
                      event_ts=event_ts)

    # ------------------------------------------------------------------ pas principal
    def update(self, ts: float, tracker: OcclusionAwareTracker, quality: QualityReport) -> list[dict]:
        self.frame_size = quality.frame_size
        self._tracker = tracker
        events: list[dict] = []

        # camera state (shown in the log/UI)
        flags = set(f for f in quality.flags if f in ("frozen", "scene_cut", "camera_moving", "low_light",
                                                       "low_contrast", "blur", "occluded"))
        if flags != self._camera_flags:
            events.append({"type": "camera.status", "ts": ts, "flags": sorted(flags),
                           "visibility": round(quality.global_visibility, 3)})
            self._camera_flags = flags

        new_signals: list[Signal] = []
        self._pending_gaps.extend(tracker.new_gaps)
        if quality.usable:
            tracks = [t for t in tracker.tracks if t.state == TrackState.CONFIRMED and t.label in ROAD_USERS]
            self._active = [t for t in tracks if t.last_seen == ts]
            for t in tracks:
                if t.last_seen != ts:
                    continue
                new_signals += self._kinematic_signals(t, ts, quality)
                if t.label == "person":
                    new_signals += self._person_signals(t, ts, tracks)
            new_signals += self._gap_signals(ts, tracker)
            new_signals += self._vanished_signals(ts, tracker, quality)
            new_signals += self._object_on_road(ts, tracker, quality)
            # contact: for each impact signal, look for a second road user
            for s in list(new_signals):
                if s.kind in ("HARD_BRAKE", "ABRUPT_TURN", "OCCLUDED_ANOMALY", "STOPPED_ABRUPT", "VANISHED_IN_ROAD"):
                    c = self._contact_signal(s, ts, tracker)
                    if c is not None:
                        new_signals.append(c)
            new_signals += self._people_around(ts, tracker)
            new_signals += self._left_at_scene(ts, quality, new_signals)
        else:
            self._pending_gaps.clear()

        for s in new_signals:
            events.append({"type": "signal", **s.to_dict()})
            events += self._fuse(s)
        self.recent_signals = [s for s in self.recent_signals + new_signals if ts - s.ts < 30]

        # expirare
        for inc in self.incidents:
            if inc.state == "candidate" and ts - inc.last_signal_ts > self.cfg.incident_expire_s:
                inc.state = "expired"
                events.append({"type": "incident.expired", "ts": ts, "incident": inc.to_dict()})
        return events

    # ------------------------------------------------------------------ signals
    def _kinematic_signals(self, t: Track, ts: float, q: QualityReport) -> list[Signal]:
        cfg = self.cfg
        out: list[Signal] = []
        kind = t.kind
        if kind not in ("vehicle", "two_wheeler", "person"):
            return out
        # a pedestrian stops and turns normally; only a fast person (a cyclist not detected as a bicycle)
        # that stops abruptly is relevant
        vf = 1.8 if kind == "person" else 1.0
        fx, fy = t.footprint
        # people: only on the roadway; vehicles: also just after leaving it (a car that runs off the road and
        # hits something stops outside the roadway). Stop zones only silence "stopped" - braking still counts.
        if kind == "person":
            relevant = self._person_ok(fx, fy) and not self._in_stop_zone(fx, fy)
            # a rider sitting on a bicycle/motorcycle: the two-wheeler's own track carries the motion. The rider's box
            # jumps between riders in dense traffic ("hard brakes" of 8 L/s); after a fall the rider is off the
            # bike, and their own signals count again
            if relevant and self._ridden(t, self._active) is not None:
                relevant = False
        else:
            relevant = self._in_roi(fx, fy) or self._recently_in_roi(t, ts)
        # cut by the edge of the picture: its box grows/shrinks as it enters or leaves, so speeds measured on it
        # are not real (a car waiting half out of the frame looks like it braked)
        bx = t.last_xyxy
        W0, H0 = self.frame_size
        if W0 and (bx[0] <= 2 or bx[2] >= W0 - 2 or bx[3] >= H0 - 2):
            relevant = False
        if not relevant:
            self._stationary_since.pop(t.id, None)
            return out
        W, H = self.frame_size
        min_size = max(16.0, 0.012 * math.hypot(W, H))
        now = motion_between(t, ts - 0.4, ts)
        before = motion_between(t, ts - 1.3, ts - 0.5)
        vis = q.visibility_at(t.last_xyxy)
        relinked_recently = any(g.relinked and ts - 1.4 <= g.t_found <= ts for g in t.gaps[-3:])
        # a person's speed "before" must cover most of its window: a person track that just started (a rider coming
        # into view, the box still growing) has no reliable speed yet ("8 L/s" for someone on a motorbike)
        reliable = (not relinked_recently and now is not None and before is not None and now.valid and before.valid
                    and (kind != "person" or before.span >= 0.5) and min(now.size, before.size) >= min_size
                    and before.noise <= (0.18 if kind == "vehicle" else 0.35))
        if reliable and kind == "vehicle":
            # for vehicles, a box that suddenly changes size is usually partially covered (false);
            # for bicycles/persons the shape change is part of the fall, so we do not filter
            reliable = 0.67 <= now.size / max(before.size, 1e-6) <= 1.5
            # a moving car's box that "brakes" exactly onto a car parked there a moment ago: the tracker handed
            # the box over to the parked car (its detection flickered), the moving car did not stop
            if reliable and self._on_parked_car(t, ts):
                reliable = False
        if reliable:
            # hard brake
            if before.speed >= cfg.v_moving * vf and now.speed <= cfg.hard_brake_ratio * before.speed:
                decel = (before.speed - now.speed) / 0.85
                if decel >= cfg.hard_decel * vf and self._cool(t.id, "HARD_BRAKE", ts):
                    scale = float(np.clip(0.85 + 0.15 * (decel / cfg.hard_decel - 1), 0.85, 1.4))
                    if kind == "two_wheeler":
                        scale *= 1.2  # a bicycle/motorcycle stopping almost instantly = usually a fall
                    out.append(self._signal("HARD_BRAKE", ts, (t.id,), vis, (fx, fy),
                                            f"Hard brake: {_name(t.label)} #{t.id} from {before.speed:.1f} to "
                                            f"{now.speed:.1f} L/s (deceleration {decel:.1f} L/s²)",
                                            conf_scale=scale, data={"decel": round(decel, 2),
                                                                    "v_before": round(before.speed, 2),
                                                                    "v_after": round(now.speed, 2)}))
            # abrupt change of direction. A bicycle/motorcycle is small (its "lengths per second" are few metres per
            # second) and weaves at walking pace all the time in dense traffic: it has to go faster for this to count
            v_turn = cfg.v_moving * (1.3 if kind == "vehicle" else 2.3)
            if (kind != "person" and before.speed >= v_turn and now.speed >= v_turn
                    and now.noise <= 0.18):
                d = angle_diff(before.heading, now.heading)
                # above ~150° it would be a U-turn in <1 s: almost certainly a tracking error
                if cfg.abrupt_turn_deg <= d <= 150 and self._cool(t.id, "ABRUPT_TURN", ts):
                    out.append(self._signal("ABRUPT_TURN", ts, (t.id,), vis, (fx, fy),
                                            f"Abrupt change of direction: {_name(t.label)} #{t.id} swerved by {d:.0f}°",
                                            data={"angle": round(d, 1)}))
        # stopped on the road after an abrupt stop. In a stop zone (parking, give-way line) stopping is normal:
        # it only counts right after this road user braked hard, swerved or touched someone (a rear-end there)
        still = motion_between(t, ts - 0.8, ts)
        if (still is not None and self._in_stop_zone(fx, fy)
                and not self._had_impact(t.id, ts, 8.0, out)):
            still = None
        if still and still.valid and still.speed <= cfg.v_stationary:
            since = self._stationary_since.setdefault(t.id, ts)
            if kind == "vehicle" and ts - since >= 2.0:
                self._remember_spot(t, since, ts)
            key = (t.id, "STOPPED_ABRUPT")
            if ts - since >= cfg.stop_dwell_s and key not in self._cooldown:
                # evaluate once per stop episode
                self._cooldown[key] = ts
                # how abruptly did it stop? the speed profile over the last 5 s before the stop
                decel, v_max, across_gap = self._stop_decel(t, since, cfg.v_moving * vf)
                need, scale = cfg.hard_decel * 0.7 * vf, 1.0
                glitch = False
                if kind == "vehicle":
                    # it just braked hard, swerved or touched someone: this stop is the end of that (a crash
                    # deforms and turns the car, so its box changes; a hit car may have been going slowly)
                    hit = self._had_impact(t.id, ts, 8.0, out)
                    if v_max < cfg.slow_stop_speed and not hit:
                        # parking or creeping forward in a queue: only a really sharp stop counts, and only a little
                        need, scale = cfg.hard_decel * 1.2, 0.55
                    # a car cannot stop faster than ~1 g; in plain view that is a box jumping to another car
                    glitch = (decel > cfg.max_vehicle_decel and not across_gap) or (
                        not hit and self._identity_jump(t, since - 2.0, since + 0.5))
                    # it stopped exactly where a vehicle stood still a moment ago: the head of a queue, a parking
                    # spot, or the tracker handing a passing car's box over to a parked one - not a crash
                    glitch = glitch or (not hit and self._known_spot(t, since))
                abrupt = decel >= need
                if v_max >= cfg.v_moving * vf and abrupt and t.size >= min_size and not glitch:
                    # a bicycle/motorcycle left standing in the middle of the road after an abrupt stop
                    # has almost certainly fallen
                    scale *= 1.45 if kind == "two_wheeler" else 1.0
                    out.append(self._signal("STOPPED_ABRUPT", ts, (t.id,), vis, (fx, fy), conf_scale=scale, desc=
                                            f"{_name(t.label).capitalize()} #{t.id} has been stopped on the road "
                                            f"{ts - since:.1f} s after an abrupt stop (it was doing {v_max:.1f} L/s, "
                                            f"deceleration {decel:.1f} L/s²)",
                                            data={"stopped_for": round(ts - since, 1), "v_before": round(v_max, 2),
                                                  "decel": round(decel, 2)}))
                # otherwise: a gradual stop (traffic light, queue) -> not a signal
        else:
            if t.id in self._stationary_since:
                self._stationary_since.pop(t.id, None)
                self._cooldown.pop((t.id, "STOPPED_ABRUPT"), None)
        return out

    @staticmethod
    def _identity_jump(t: Track, t0: float, t1: float) -> bool:
        """True if the track's box jumped between consecutive frames in a way no vehicle moves: a sudden size
        change or a position jump faster than ~12 lengths/s. That is the tracker swapping two vehicles (e.g. a
        passing car's box handed over to a parked one), which otherwise looks like an instant stop."""
        obs = [o for o in t.history if t0 <= o.ts <= t1]
        for a, b in zip(obs, obs[1:]):
            dt = b.ts - a.ts
            if dt <= 0 or dt > 0.5:
                continue  # observation gaps (occlusions) are judged elsewhere
            sa = math.sqrt(max((a.xyxy[2] - a.xyxy[0]) * (a.xyxy[3] - a.xyxy[1]), 1.0))
            sb = math.sqrt(max((b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]), 1.0))
            if not 0.69 <= sb / sa <= 1.45:
                return True
            fa = ((a.xyxy[0] + a.xyxy[2]) / 2, a.xyxy[3])
            fb = ((b.xyxy[0] + b.xyxy[2]) / 2, b.xyxy[3])
            if math.dist(fa, fb) / min(sa, sb) > max(0.5, 12.0 * dt):
                return True
        return False

    @staticmethod
    def _stop_decel(t: Track, since: float, v_moving: float) -> tuple[float, float, bool]:
        """Maximum deceleration (L/s^2) before the stop, the maximum speed reached, and whether that maximum was
        measured across an observation gap. Gaps (occlusions) are crossed: if it went in fast and came out
        stopped, the deceleration is (v - 0)/gap."""
        samples: list[tuple[float, Optional[float]]] = []
        tt = since - 5.0
        while tt <= since + 1e-6:
            m = motion_between(t, tt - 0.4, tt)
            samples.append((tt, m.speed if (m is not None and m.valid) else None))
            tt += 0.1
        known = [(ti, vi) for ti, vi in samples if vi is not None]
        v_max = max((v for _, v in known), default=0.0)
        best, best_gap = 0.0, False
        for i, (ti, vi) in enumerate(known):
            if vi < v_moving:
                continue
            for tj, vj in known[i + 1:]:
                dt = tj - ti
                gap = False
                if dt > 0.8:
                    # across an observation gap (occlusion) we accept longer intervals
                    between = [v for (tk, v) in samples if ti < tk < tj]
                    if not between or any(v is not None for v in between) or dt > 3.0:
                        break
                    gap = True
                d = (vi - vj) / max(dt, 0.3)
                if d > best:
                    best, best_gap = d, gap
        return best, v_max, best_gap

    def _person_signals(self, t: Track, ts: float, active: list[Track]) -> list[Signal]:
        cfg = self.cfg
        b = t.last_xyxy
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        aspect = w / max(h, 1.0)
        fx, fy = t.footprint
        if aspect < 0.8:
            self._upright_seen[t.id] = ts
        # a person half hidden behind a car (or bending into one) also looks "wide": only count a person who is
        # clear of vehicles, big enough to judge, and not moving
        area = max(w * h, 1.0)
        behind_vehicle = any(v.kind == "vehicle" and _overlap(b, v.last_xyxy) > 0.1 * area for v in active)
        # a rider sitting on a bicycle/scooter (waiting to give way) also looks wide and still: only a fall counts,
        # i.e. the rider or the two-wheeler just braked hard, stopped abruptly or touched someone
        bike = self._ridden(t, active)
        on_bike = bike is not None and not self._had_impact_any((t.id, bike.id), ts, 10.0)
        lying = (aspect >= cfg.person_down_aspect and self._person_ok(fx, fy) and not behind_vehicle
                 and not on_bike and t.size >= 14 and t.speed_recent(1.0) <= 0.5)
        if lying:
            since = self._down_since.setdefault(t.id, ts)
            if ts - since >= cfg.person_down_s and self._cool(t.id, "PERSON_DOWN", ts):
                return [self._signal("PERSON_DOWN", ts, (t.id,), 1.0, (fx, fy),
                                     f"Person #{t.id} appears to be lying on the road (for {ts - since:.1f} s)",
                                     data={"aspect": round(aspect, 2)})]
        else:
            self._down_since.pop(t.id, None)
        return []

    def _gap_signals(self, ts: float, tracker: OcclusionAwareTracker) -> list[Signal]:
        cfg = self.cfg
        out: list[Signal] = []
        keep: list[Gap] = []
        for g in self._pending_gaps:
            if g.duration < cfg.gap_min_s:
                continue
            if ts < g.t_found + cfg.gap_after_s:
                keep.append(g)
                continue
            t = tracker.get(g.track_id)
            if t is None or t.kind not in ("vehicle", "two_wheeler"):
                continue
            before = motion_between(t, g.t_lost - 0.9, g.t_lost)
            after = motion_between(t, g.t_found, g.t_found + cfg.gap_after_s)
            min_speed = cfg.gap_min_speed if t.kind == "vehicle" else cfg.v_moving
            if not (before and after and before.valid and after.valid):
                continue
            # how fast it was going just before it disappeared (a car braking before an impact is already slower
            # in the last second, so we also look at the second before that)
            earlier = motion_between(t, g.t_lost - 2.0, g.t_lost - 0.9)
            v_in = max(before.speed, earlier.speed if earlier and earlier.valid else 0.0)
            if v_in < min_speed:
                continue  # a slow car stopping while hidden (parking, giving way) is normal
            expected = before.speed * before.size * g.duration
            actual = math.dist(g.pos_before, g.pos_after)
            reasons = []
            if after.speed <= cfg.hard_brake_ratio * before.speed:
                reasons.append(f"it went in at {before.speed:.1f} L/s and came out at {after.speed:.1f} L/s")
            turn = angle_diff(before.heading, after.heading)
            if after.speed >= cfg.v_moving and turn > 150:
                continue  # a full U-turn during the gap = almost certainly a wrong re-link
            if after.speed >= cfg.v_moving and turn >= cfg.abrupt_turn_deg:
                reasons.append(f"its direction changed by {turn:.0f}°")
            if expected > 0 and actual < 0.35 * expected and g.duration >= 0.3:
                reasons.append(f"it covered only {actual / max(expected, 1):.0%} of the expected distance")
            if not reasons or not self._in_road(*g.pos_after):
                continue
            what = "in an occluded area" if g.occluded else "without being seen"
            out.append(self._signal(
                "OCCLUDED_ANOMALY", ts, (t.id,), 0.0, g.pos_after,
                f"Inferred: {_name(t.label)} #{t.id} was {g.duration:.1f} s {what}; " + "; ".join(reasons),
                conf_scale=1.1 if g.occluded else 0.9, inferred=True,
                data={"gap_s": round(g.duration, 2), "occluded": g.occluded, "t_lost": round(g.t_lost, 2),
                      "t_found": round(g.t_found, 2)}))
        self._pending_gaps = keep
        return out

    def _vanished_signals(self, ts: float, tracker: OcclusionAwareTracker, q: QualityReport) -> list[Signal]:
        """A moving road user that vanishes in plain view, in the middle of the road, for >= 1 s."""
        cfg = self.cfg
        out: list[Signal] = []
        W, H = self.frame_size
        active = [t for t in tracker.tracks if t.state == TrackState.CONFIRMED and t.last_seen == ts]
        for t in tracker.tracks:
            if t.state != TrackState.LOST or t.lost_since is None or ts - t.last_seen < 1.0:
                continue
            key = (t.id, "VANISHED_IN_ROAD")
            if key in self._cooldown or t.lost_occluded:
                continue
            self._cooldown[key] = ts  # evaluated only once
            kind = t.kind
            # only road users that can "fall"; a wrecked car stays visible and detectable
            if kind not in ("two_wheeler", "person") or t.size < 14:
                continue
            vf = 1.8 if kind == "person" else 1.0
            m = motion_between(t, t.last_seen - 1.0, t.last_seen)
            if not (m and m.valid and m.speed >= cfg.v_moving * vf):
                continue
            b = t.last_xyxy
            margin_x, margin_y = 0.05 * W, 0.05 * H
            if b[0] < margin_x or b[2] > W - margin_x or b[1] < margin_y or b[3] > H - margin_y:
                continue  # it left the frame, normal
            # heading out of the picture: within ~1.5 s it would reach the edge (it may also pass behind text
            # burnt into the image near the edge, like the camera's name and clock)
            ahead = b + np.array([m.vx, m.vy, m.vx, m.vy]) * 1.5
            if ahead[0] < margin_x or ahead[1] < margin_y or ahead[2] > W - margin_x or ahead[3] > H - margin_y:
                continue
            if q.visibility_at(b) < 0.7:
                continue
            # covered by another vehicle (normal occlusion in traffic)?
            if active and iou_matrix(b[None], np.array([a.last_xyxy for a in active])).max() > 0.05:
                continue
            # a second track on the same cyclist/pedestrian that carried on (the detector saw it twice)
            if self._twin_carried_on(t, active, cfg.v_moving):
                continue
            fx, fy = t.footprint
            if not self._in_road(fx, fy) or (kind == "person" and not self._person_ok(fx, fy)):
                continue
            # where it should be now (fell while moving): last position + a bit along the direction of travel
            vx, vy = m.vx, m.vy
            shift = np.array([vx, vy, vx, vy]) * 0.5
            region = np.concatenate([np.minimum(b[:2], b[:2] + shift[:2]), np.maximum(b[2:], b[2:] + shift[2:])])
            cx, cy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
            hw, hh = (region[2] - region[0]) * 0.65, (region[3] - region[1]) * 0.65
            region = np.array([max(0, cx - hw), max(0, cy - hh), min(W, cx + hw), min(H, cy + hh)], np.float32)
            self._vanish_checks.append({"tid": t.id, "label": t.label, "t_lost": t.last_seen, "region": region,
                                        "loc": (fx, fy)})
            out.append(self._signal("VANISHED_IN_ROAD", ts, (t.id,), 1.0, (fx, fy),
                                    f"{_name(t.label).capitalize()} #{t.id} was doing {m.speed:.1f} L/s and vanished "
                                    f"in plain view in the middle of the road (possible fall)", inferred=True,
                                    data={"t_lost": round(t.last_seen, 2), "v_before": round(m.speed, 2)}))
        return out

    def _object_on_road(self, ts: float, tracker: OcclusionAwareTracker, q: QualityReport) -> list[Signal]:
        """3 s after a road user vanished in the middle of the road: did something stay there?

        We compare the area with how it looked before the road user got there (2-3.5 s earlier). If it
        is now different AND stable (no longer moving), something new remained on the road: usually the
        fallen person or bicycle, which the detector no longer recognises in that pose."""
        out: list[Signal] = []
        keep: list[dict] = []
        for c in self._vanish_checks:
            if ts < c["t_lost"] + 3.0:
                keep.append(c)
                continue
            t = tracker.get(c["tid"])
            if t is not None and t.state == TrackState.CONFIRMED and t.last_seen > c["t_lost"] + 0.3:
                continue  # it reappeared: the gap analysis handles it
            region = c["region"]
            # we do not use the sharpness of the area (a fallen person does change it), only: is something in front of the camera there?
            if q.occluded_at(region) > 0.4 or q.global_visibility < 0.35:
                if ts < c["t_lost"] + 6.0:
                    keep.append(c)  # the area is occluded now; wait a bit more
                continue
            key = (c["tid"], "OBJECT_ON_ROAD")
            if key in self._cooldown:
                continue
            self._cooldown[key] = ts
            evidence, conf_scale = [], 1.0
            # 1) a new, motionless detection appeared right there (e.g. the fallen bicycle recognised as a "motorcycle")
            for o in tracker.tracks:
                if o.id == c["tid"] or o.state != TrackState.CONFIRMED or o.first_ts < c["t_lost"] - 0.5:
                    continue
                if iou_matrix(o.last_xyxy[None], region[None])[0, 0] > 0.05 and o.speed_recent(1.0) < 0.3:
                    evidence.append(f"{_name(o.label)} #{o.id} motionless at that spot")
                    break
            # 2) the area looks different than before, and stable
            if self.patch_provider is not None:
                now = self.patch_provider(ts, region)
                mid = self.patch_provider(ts - 1.0, region)
                # fraction of clearly changed pixels (> 25/255): a fallen person covers only part of the area,
                # so a mean over the whole area would "dilute" it
                changed = []
                for back in (2.0, 3.5):
                    t_ref = c["t_lost"] - back
                    if self._region_busy(tracker, region, t_ref, exclude=c["tid"]):
                        continue
                    ref = self.patch_provider(t_ref, region)
                    if ref is not None and now is not None and ref.shape == now.shape:
                        changed.append(float((np.abs(now - ref) > 25).mean()))
                if changed and now is not None and mid is not None and mid.shape == now.shape:
                    frac = min(changed)
                    moving = float((np.abs(now - mid) > 25).mean())
                    if frac >= 0.06 and moving <= 0.3 * frac:
                        evidence.append(f"{frac:.0%} of the area looks different than before and is no longer moving")
            if not evidence:
                evidence.append("it did not reappear, although the area is visible")
                conf_scale = 0.45
            out.append(self._signal(
                "OBJECT_ON_ROAD", ts, (c["tid"],), q.visibility_at(region), c["loc"],
                f"Where {_name(c['label'])} #{c['tid']} vanished: " + "; ".join(evidence)
                + " (probably lying on the road)", conf_scale=conf_scale,
                data={"t_lost": round(c["t_lost"], 2), "evidence": evidence}))
        self._vanish_checks = keep
        return out

    @staticmethod
    def _region_busy(tracker: OcclusionAwareTracker, region: np.ndarray, t_ref: float, exclude: int) -> bool:
        """Was there a vehicle in the area at the reference time? (then that image is not an "empty road")."""
        for o in list(tracker.tracks) + list(tracker.removed_recent):
            if o.id == exclude:
                continue
            for ob in o.history:
                if abs(ob.ts - t_ref) <= 0.2 and iou_matrix(ob.xyxy[None], region[None])[0, 0] > 0.02:
                    return True
        return False

    def _contact_signal(self, s: Signal, ts: float, tracker: OcclusionAwareTracker) -> Optional[Signal]:
        """Looks for a second road user in contact with the signal's vehicle around that moment."""
        cfg = self.cfg
        a = tracker.get(s.tracks[0])
        if a is None:
            return None
        t_ref = s.data.get("t_found", s.ts) if s.kind == "OCCLUDED_ANOMALY" else s.ts
        if s.kind == "STOPPED_ABRUPT":
            t_ref = s.ts - s.data.get("stopped_for", 0.0)
        if s.kind == "VANISHED_IN_ROAD":
            t_ref = s.data.get("t_lost", s.ts)
        w0, w1 = t_ref - cfg.contact_window_s, t_ref + 0.6
        a_obs = [o for o in a.history if w0 <= o.ts <= w1]
        if not a_obs:
            return None
        cands = []  # (closeness, closing, track)
        for b in list(tracker.tracks) + list(tracker.removed_recent):
            if b.id == a.id or b.label not in ROAD_USERS:
                continue
            if a.label == "person" and b.label == "person":
                continue
            if b.label == "person" and not self._person_ok(*b.footprint):
                continue  # on the pavement or a traffic island
            b_obs = [o for o in b.history if w0 <= o.ts <= w1]
            if not b_obs:
                continue
            bt = np.array([o.ts for o in b_obs])
            closeness_max, dists = 0.0, []
            for oa in a_obs:
                k = int(np.argmin(np.abs(bt - oa.ts)))
                if abs(bt[k] - oa.ts) > 0.15:
                    continue
                ob = b_obs[k]
                iou = float(iou_matrix(oa.xyxy[None], ob.xyxy[None])[0, 0])
                # distance between the boxes, normalized by the smaller object
                dx = max(0.0, max(oa.xyxy[0], ob.xyxy[0]) - min(oa.xyxy[2], ob.xyxy[2]))
                dy = max(0.0, max(oa.xyxy[1], ob.xyxy[1]) - min(oa.xyxy[3], ob.xyxy[3]))
                sa = math.sqrt(max((oa.xyxy[2] - oa.xyxy[0]) * (oa.xyxy[3] - oa.xyxy[1]), 1))
                sb = math.sqrt(max((ob.xyxy[2] - ob.xyxy[0]) * (ob.xyxy[3] - ob.xyxy[1]), 1))
                smin = min(sa, sb)
                gap = math.hypot(dx, dy) / smin
                closeness = max(iou * 3, 1.0 - gap / 0.3) if gap < 0.3 else iou * 3
                closeness_max = max(closeness_max, closeness)
                fa = ((oa.xyxy[0] + oa.xyxy[2]) / 2, oa.xyxy[3])
                fb = ((ob.xyxy[0] + ob.xyxy[2]) / 2, ob.xyxy[3])
                dists.append((oa.ts, math.dist(fa, fb) / smin))
            if closeness_max < 0.3 or len(dists) < 2:
                continue
            if self._duplicates(a, b):
                continue  # two tracks on the same object (e.g. a cyclist detected twice)
            if self._rider_and_bike(a, b, w0, w1):
                continue  # a rider and the bicycle/motorcycle they sit on are always "in contact"
            # closing speed: in a collision the two approach each other; two neighbours in adjacent lanes
            # that only overlap in perspective drive in parallel (the distance does not shrink)
            t_first, d_first = dists[0]
            t_min, d_min = min(dists, key=lambda x: x[1])
            closing = (d_first - d_min) / max(t_min - t_first, 0.2)
            cands.append((closeness_max, closing, b))
        best = None
        for closeness, closing, b in sorted(cands, key=lambda c: -(c[0] + 0.3 * c[1])):
            both = any(r.kind in ("HARD_BRAKE", "ABRUPT_TURN", "OCCLUDED_ANOMALY", "VANISHED_IN_ROAD", "PERSON_DOWN")
                       and b.id in r.tracks and abs(r.ts - s.ts) < 2.0 for r in self.recent_signals)
            if closing < 0.5 and not both:
                continue
            if not both and {a.label, b.label} & {"person"} and ({a.label, b.label} & VEHICLE):
                # a pedestrian next to a car: walking up to it, getting in, passing by. A real hit needs the car
                # to be moving and the two to close in fast (or the person to fall / vanish right after)
                veh = a if a.label in VEHICLE else b
                vm = motion_between(veh, t_ref - 1.2, t_ref)
                if closing < cfg.person_contact_closing or not (vm and vm.valid and vm.speed >= cfg.slow_stop_speed):
                    continue
            best = (closeness, closing, b.id, both)
            break
        if best is None:
            return None
        closeness, closing, best_tid, both = best
        key = (min(a.id, best_tid), max(a.id, best_tid))
        if not self._cool(hash(key), "COLLISION", ts):
            return None
        b = tracker.get(best_tid)
        scale = 1.15 if both else 0.80
        return self._signal("COLLISION", ts, (a.id, best_tid), s.visibility, s.location,
                            f"Contact between {_name(a.label)} #{a.id} and {_name(b.label) if b else 'object'} #{best_tid} "
                            f"at the moment of the \"{s.kind}\" signal (closing at {closing:.1f} L/s)"
                            + (" - both affected" if both else ""),
                            conf_scale=scale, inferred=s.inferred,
                            data={"other": best_tid, "both_affected": both, "closing": round(closing, 2)})

    @staticmethod
    def _rider_and_bike(a: Track, b: Track, t0: float, t1: float) -> bool:
        """A person and the two-wheeler they were riding over [t0, t1] (the person's box sits on the bike's box)."""
        if {a.kind, b.kind} != {"person", "two_wheeler"}:
            return False
        p, v = (a, b) if a.kind == "person" else (b, a)
        vt = np.array([o.ts for o in v.history])
        if len(vt) == 0:
            return False
        on, total = 0, 0
        for op in p.history:
            if not t0 <= op.ts <= t1:
                continue
            k = int(np.argmin(np.abs(vt - op.ts)))
            if abs(vt[k] - op.ts) > 0.06:
                continue
            total += 1
            area = max(float((op.xyxy[2] - op.xyxy[0]) * (op.xyxy[3] - op.xyxy[1])), 1.0)
            on += _overlap(op.xyxy, v.history[k].xyxy) > 0.25 * area
        return total >= 4 and on / total >= 0.7

    @staticmethod
    def _duplicates(a: Track, b: Track) -> bool:
        """Two tracks that overlapped almost the whole time they existed together = the same object."""
        bt = np.array([o.ts for o in b.history])
        if len(bt) == 0:
            return False
        same, total = 0, 0
        for oa in a.history:
            k = int(np.argmin(np.abs(bt - oa.ts)))
            if abs(bt[k] - oa.ts) > 0.06:
                continue
            total += 1
            ob = b.history[k].xyxy
            # the same box, or one box (almost) inside the other: at night a car and its headlight glare, or a
            # car detected whole and in part, give two nested boxes on one vehicle
            small = min(float((oa.xyxy[2] - oa.xyxy[0]) * (oa.xyxy[3] - oa.xyxy[1])),
                        float((ob[2] - ob[0]) * (ob[3] - ob[1])))
            if (iou_matrix(oa.xyxy[None], ob[None])[0, 0] > 0.5
                    or _overlap(oa.xyxy, ob) >= 0.8 * max(small, 1.0)):
                same += 1
        return total >= 4 and same / total >= 0.7

    def _people_around(self, ts: float, tracker: OcclusionAwareTracker) -> list[Signal]:
        out = []
        open_inc = [i for i in self.incidents if i.state in ("candidate", "confirmed") and ts - i.impact_ts < 60]
        if not open_inc:
            return out
        cfg = self.cfg
        persons = [t for t in tracker.tracks if t.label == "person" and t.state == TrackState.CONFIRMED
                   and t.last_seen == ts and t.age < 20.0]
        active = [t for t in tracker.tracks if t.state == TrackState.CONFIRMED and t.last_seen == ts]
        seen = set()
        for p in persons:
            px, py = p.footprint
            if not self._person_ok(px, py):
                continue  # on the pavement or a traffic island: not "around" the vehicle on the road
            if self._ridden(p, active) is not None:
                continue  # a rider on a bicycle/scooter is not someone coming to help
            for inc in open_inc:
                if p.id in inc.tracks:
                    continue
                for vid in inc.tracks:
                    v = tracker.get(vid)
                    if v is None or v.label == "person":
                        continue
                    vx, vy = v.footprint
                    key = (p.id, vid)
                    if math.hypot(px - vx, py - vy) >= 2.5 * v.size or not self._in_road(vx, vy):
                        continue
                    seen.add(key)
                    since = self._near_since.setdefault(key, ts)
                    # people who come to a stopped vehicle and stay there (not passers-by, not a parked car's
                    # driver walking off along the pavement)
                    if (ts - since >= cfg.people_linger_s and p.speed_recent(1.0) <= cfg.people_linger_speed
                            and v.speed_recent(1.0) <= 2 * cfg.v_stationary and p.first_ts > inc.impact_ts - 2.0
                            and self._cool(p.id, "PEOPLE_AROUND", ts)):
                        out.append(self._signal("PEOPLE_AROUND", ts, (p.id, vid), 1.0, (px, py),
                                                f"Person #{p.id} came to involved {_name(v.label)} #{vid} and stayed "
                                                f"there ({ts - since:.1f} s)"))
                        break
        for key in [k for k in self._near_since if k not in seen]:
            del self._near_since[key]
        return out

    def _left_at_scene(self, ts: float, q: QualityReport, new: list[Signal]) -> list[Signal]:
        """A few seconds after an impact: does a vehicle that was moving and in contact with another road user now
        stand right at the impact spot?

        Crashed cars usually stay where they hit (in the middle of a junction, across a lane). Their stop is often
        not seen as "abrupt": a car that was hit is pushed or spun, a slow crash ends in a gradual stop, and at night
        the box jumps between two cars stuck together. So here we look at the result instead: standing still at the
        impact spot, where no vehicle stood before the impact (not the head of a queue, not a parking spot)."""
        out: list[Signal] = []
        cfg = self.cfg
        W, H = self.frame_size
        stopped = {tid for sg in list(self.recent_signals) + list(new) if sg.kind == "STOPPED_ABRUPT"
                   for tid in sg.tracks}
        for inc in self.incidents:
            # a vehicle already measured as "stopped after an abrupt stop" is the same evidence: not twice
            if (inc.state != "candidate" or not inc.has_impact
                    or inc.kinds & {"LEFT_AT_SCENE", "STOPPED_ABRUPT"}):
                continue
            t_imp = inc.impact_ts
            # the involved cars come to rest within ~2 s of the impact; we look a few seconds later
            if not t_imp + 4.0 <= ts <= t_imp + 6.0:
                continue
            # only the road users that were in contact: a car that braked and then waits at a junction is not one
            in_contact = {tid for sg in inc.signals if sg.kind == "COLLISION" for tid in sg.tracks}
            for v in self._active:
                if v.kind != "vehicle" or v.size < 16 or v.id in stopped or v.id not in in_contact:
                    continue
                fx, fy = v.footprint
                if math.dist((fx, fy), inc.location) > 2.0 * v.size or not self._in_road(fx, fy):
                    continue
                b = v.last_xyxy
                if W and (b[0] <= 2 or b[2] >= W - 2 or b[3] >= H - 2):
                    continue  # cut by the edge of the picture: its position is not reliable
                if v.id in self._stationary_since and (v.id, "STOPPED_ABRUPT") not in self._cooldown:
                    continue  # a cleanly measured stop: "stopped after an abrupt stop" judges it first
                # standing still since 2 s after the impact
                if not self._standing(v, ts, ts - (t_imp + 2.0)):
                    continue
                # involved: it was moving around the moment of impact (not a car parked there) ...
                if max_speed_in(v, t_imp - 3.0, t_imp + 1.0) < cfg.v_moving:
                    continue
                # ... and seen without a break from just before the impact until it stood: a box re-linked after a
                # gap may be another car (a passing car lost in a flicker and "found" on one waiting in a queue)
                seen = [o.ts for o in v.history if t_imp - 0.2 <= o.ts <= t_imp + 2.0]
                if (not seen or seen[0] > t_imp + 0.1 or seen[-1] < t_imp + 1.7
                        or max((t1 - t0 for t0, t1 in zip(seen, seen[1:])), default=0.0) > 0.6):
                    continue
                # another vehicle already stood still here before the impact: a queue or a parking spot. (Not one of
                # the two in contact: a car waiting in the junction to turn and then hit is the crash itself)
                if any(sp["since"] <= t_imp - 0.5 and sp["last"] >= t_imp - 30.0 and tid not in in_contact
                       and math.dist((fx, fy), sp["pos"]) <= max(6.0, 0.6 * max(v.size, sp["size"]))
                       for (tid, _), sp in self._spots.items()):
                    continue
                out.append(self._signal("LEFT_AT_SCENE", ts, (v.id,), q.visibility_at(b), (fx, fy),
                                        f"{_name(v.label).capitalize()} #{v.id} has stood still at the impact spot "
                                        f"since {ts - t_imp - 2.0:.0f} s after the impact (it was moving then; no "
                                        f"vehicle stood there before)", data={"since_impact": round(ts - t_imp, 1)}))
                break
        return out

    @staticmethod
    def _standing(t: Track, ts: float, dur: float) -> bool:
        """Standing still over the last `dur` seconds, judged on medians so that a jittery or flickering box (night,
        glare, two cars stuck together) does not count as moving."""
        obs = [o for o in t.history if ts - dur <= o.ts <= ts]
        if len(obs) < 6 or obs[-1].ts - obs[0].ts < 0.7 * dur:
            return False
        fp = np.array([((o.xyxy[0] + o.xyxy[2]) / 2, o.xyxy[3]) for o in obs], np.float64)
        size = float(np.median([math.sqrt(max((o.xyxy[2] - o.xyxy[0]) * (o.xyxy[3] - o.xyxy[1]), 1.0)) for o in obs]))
        half = len(obs) // 2
        drift = float(np.linalg.norm(np.median(fp[:half], 0) - np.median(fp[half:], 0))) / size
        spread = float(np.percentile(np.linalg.norm(fp - np.median(fp, 0), axis=1), 75)) / size
        return drift <= 0.15 and spread <= 0.35

    # ------------------------------------------------------------------ fuziune
    def _fuse(self, s: Signal) -> list[dict]:
        cfg = self.cfg
        W, H = self.frame_size
        diag = math.hypot(W, H) or 1.0
        target = None
        # 1) a confirmed incident absorbs nearby anomalies for 2 more minutes (vehicles going around it,
        #    hard brakes, emergency crews) - we do not open new alarms for the same accident
        for inc in self.incidents:
            if (inc.state == "confirmed" and s.ts - inc.impact_ts < 120
                    and math.dist(s.location, inc.location) / diag < cfg.incident_merge_dist * 1.5):
                target = inc
                break
        for inc in ([] if target is not None else self.incidents):
            if inc.state not in ("candidate", "confirmed"):
                continue
            if s.ts - inc.last_signal_ts > cfg.incident_merge_s:
                continue
            shares = bool(set(s.tracks) & inc.tracks)
            # merge by proximity only (no shared vehicles): only close to the moment of impact,
            # so we do not "chain" unrelated events
            dist = math.dist(s.location, inc.location)
            near = (dist / diag < cfg.incident_merge_dist and s.ts - inc.impact_ts <= cfg.incident_merge_s * 0.6
                    and dist < cfg.incident_merge_sizes * self._scale(set(s.tracks) | inc.tracks))
            if shares or near:
                target = inc
                break
        events = []
        if target is None:
            target = Incident(id=self._next_incident, created_ts=s.ts, last_signal_ts=s.ts, location=s.location)
            self._next_incident += 1
            self.incidents.append(target)
            created = True
        else:
            created = False
        target.signals.append(s)
        target.tracks |= set(s.tracks)
        target.last_signal_ts = s.ts
        if s.phase == "impact":
            target.location = s.location if created else target.location
        target.compute_score()
        if self.calib is not None and self.frame_size[0]:
            target.geo = self.calib.image_to_geo(target.location[0] / W, target.location[1] / H)
        elif self.camera.lat is not None:
            target.geo = (self.camera.lat, self.camera.lng)
        if created:
            events.append({"type": "incident.created", "ts": s.ts, "incident": target.to_dict()})
        if target.state == "candidate" and target.has_impact and (
                (target.score >= cfg.confirm_score and target.has_aftermath)
                or target.score >= cfg.confirm_score_no_aftermath):
            target.state = "confirmed"
            target.confirmed_ts = s.ts
            events.append({"type": "incident.confirmed", "ts": s.ts, "incident": target.to_dict()})
        elif not created:
            events.append({"type": "incident.updated", "ts": s.ts, "incident_id": target.id,
                           "score": round(target.score, 3), "state": target.state})
        return events
