"""The event engine: accidents get confirmed, normal traffic raises no alarms."""
import numpy as np

from synth import FPS, Scene, car, feat
from visionsentinel.structs import Detection


def crash_scene(hide: tuple[float, float] | None = None):
    """Two cars on perpendicular paths collide at t=3.0 s and stay together, stopped.

    `hide`: an interval with no detections and an occluded area (the impact is not visible)."""
    t_hit = 3.0
    ax0, ay = 200.0, 400.0
    vx = 160.0  # px/s (~2.5 L/s for a 90x45 car)
    bx, by0 = 700.0, 100.0
    vy = 100.0

    def pos_a(ts):
        return (ax0 + vx * min(ts, t_hit), ay)

    def pos_b(ts):
        return (bx, by0 + vy * min(ts, t_hit) + (25 if ts >= t_hit else 0))

    def dets(ts):
        if hide and hide[0] <= ts < hide[1]:
            return []
        a = car(*pos_a(ts), seed=1)
        b = car(*pos_b(ts), seed=2, w=50, h=80)
        return [a, b]

    def vis(ts, b):
        if hide and hide[0] <= ts < hide[1] + 0.1:
            return 0.1
        return 1.0

    return dets, vis


def test_crash_is_confirmed_quickly():
    dets, _ = crash_scene()
    sc = Scene().run(dets, 8.0)
    conf = sc.confirmed()
    assert len(conf) == 1, [s["description"] for s in sc.signals()]
    inc = conf[0]
    assert {"HARD_BRAKE", "STOPPED_ABRUPT"} <= inc.kinds
    assert "COLLISION" in inc.kinds
    assert inc.confirmed_ts - 3.0 < 4.5  # alert within a few seconds of the impact
    assert not inc.inferred


def test_crash_hidden_by_occluder_is_inferred():
    # the impact is fully covered (bird/obstacle) between 2.6 s and 3.8 s
    dets, vis = crash_scene(hide=(2.6, 3.8))
    sc = Scene().run(dets, 9.0, vis)
    conf = sc.confirmed()
    assert len(conf) == 1, [s["description"] for s in sc.signals()]
    inc = conf[0]
    assert "OCCLUDED_ANOMALY" in inc.kinds
    assert inc.inferred, "the impact was not seen: it must be marked as inferred"


def test_gradual_stop_at_red_light_is_not_an_incident():
    # the car brakes smoothly over 3 s (like at a traffic light), waits 8 s, then drives off
    def x(ts):
        v0, t0, tb = 160.0, 1.0, 3.0
        if ts < t0:
            return 200 + v0 * ts
        if ts < t0 + tb:
            dt = ts - t0
            return 200 + v0 * t0 + v0 * dt - 0.5 * (v0 / tb) * dt * dt
        x_stop = 200 + v0 * t0 + 0.5 * v0 * tb
        if ts < 12.0:
            return x_stop
        return x_stop + 0.5 * 40 * (ts - 12.0) ** 2

    sc = Scene().run(lambda ts: [car(x(ts), 400)], 14.0)
    assert not sc.signals(), [s["description"] for s in sc.signals()]
    assert not sc.confirmed()


def test_cars_in_parallel_lanes_do_not_collide():
    # two cars in adjacent lanes (boxes overlapping in perspective); one brakes hard
    def dets(ts):
        xa = 200 + 170 * min(ts, 3.0)  # A brakes hard at 3 s and stays stopped
        xb = 150 + 170 * ts  # B keeps going, in parallel
        return [car(xa, 400, seed=1), car(xb, 430, seed=2)]

    sc = Scene().run(dets, 7.0)
    assert not sc.signals("COLLISION"), [s["description"] for s in sc.signals()]
    assert not sc.confirmed()


def test_constant_traffic_produces_no_signals():
    rng = np.random.default_rng(3)
    lanes = [(300, 120), (360, 140), (420, -150)]

    def dets(ts):
        out = []
        for k, (y, v) in enumerate(lanes):
            for j in range(3):
                x0 = 100 + 400 * j if v > 0 else 1180 - 400 * j
                x = (x0 + v * ts) % 1400 - 60
                if 40 < x < 1240:
                    jitter = rng.normal(0, 1.5, 2)
                    out.append(car(x + jitter[0], y + jitter[1], seed=10 * k + j))
        return out

    sc = Scene().run(dets, 20.0)
    assert not sc.confirmed()
    assert len(sc.signals()) == 0, [s["description"] for s in sc.signals()]


# ---------------------------------------------------------------------------------------------- zones
def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_crash_inside_a_stop_zone_is_still_confirmed():
    # a rear-end / side impact right at a give-way line: braking and contact still count there
    from visionsentinel.config import CameraConfig
    from synth import W, H

    dets, _ = crash_scene()
    cam = CameraConfig(stop_zones=[_rect(560 / W, 330 / H, 820 / W, 520 / H)])
    sc = Scene(camera=cam).run(dets, 9.0)
    assert len(sc.confirmed()) == 1, [s["description"] for s in sc.signals()]


def test_slow_stop_inside_a_stop_zone_is_silent():
    # a car pulls into a parking strip a bit sharply: outside a zone this can look like an abrupt stop
    from visionsentinel.config import CameraConfig
    from synth import W, H

    v0, t0, tb = 190.0, 2.0, 1.2  # ~3 L/s, then a firm stop in 1.2 s (no hard brake)

    def x(ts):
        if ts < t0:
            return 150 + v0 * ts
        dt = min(ts - t0, tb)
        return 150 + v0 * t0 + v0 * dt - 0.5 * (v0 / tb) * dt * dt

    def dets(ts):
        return [car(x(ts), 400)]

    plain = Scene().run(dets, 8.0)
    cam = CameraConfig(stop_zones=[_rect(450 / W, 330 / H, 760 / W, 470 / H)])
    zoned = Scene(camera=cam).run(dets, 8.0)
    assert plain.signals("STOPPED_ABRUPT"), "without the zone this stop counts as abrupt"
    assert not plain.signals("HARD_BRAKE")
    assert not zoned.signals(), [s["description"] for s in zoned.signals()]


def test_car_leaving_the_roadway_still_raises_signals():
    # the roadway is the upper part of the image; the car runs off it and stops dead on the pavement
    from visionsentinel.config import CameraConfig

    def y(ts):
        return 120 + 170 * min(ts, 3.0)

    cam = CameraConfig(roi=_rect(0.0, 0.0, 1.0, 0.62))
    sc = Scene(camera=cam).run(lambda ts: [car(640, y(ts), w=60, h=90)], 7.0)
    assert sc.signals("HARD_BRAKE") or sc.signals("STOPPED_ABRUPT"), [s["description"] for s in sc.signals()]


def test_people_on_a_traffic_island_are_ignored():
    # a "person" (really a sign or a bush) next to a car that brakes hard on the island's edge
    from visionsentinel.config import CameraConfig
    from synth import W, H

    dets, _ = crash_scene()

    def with_bush(ts):
        return dets(ts) + [car(705, 470, seed=9, w=70, h=34, label="person")]  # wide and still: "lying"

    island = _rect(640 / W, 440 / H, 780 / W, 500 / H)
    plain = Scene().run(with_bush, 9.0)
    zoned = Scene(camera=CameraConfig(no_people_zones=[island])).run(with_bush, 9.0)
    assert plain.signals("PERSON_DOWN"), "without the zone the bush looks like a person lying down"
    assert not zoned.signals("PERSON_DOWN")
    assert not [s for s in zoned.signals() if s["kind"] in ("COLLISION", "PEOPLE_AROUND")
                and any(t == 3 for t in s["tracks"])], [s["description"] for s in zoned.signals()]


def _rider_scene(fall: bool):
    """A scooter with its rider rolls to a give-way line. `fall`: it stops dead and the rider ends up lying
    beside it; otherwise it slows down gently and the rider just sits there, waiting (box wide-ish)."""
    def x(ts):
        if not fall:
            v0, t0, tb = 120.0, 1.0, 2.5
            if ts < t0:
                return 200 + v0 * ts
            dt = min(ts - t0, tb)
            return 200 + v0 * t0 + v0 * dt - 0.5 * (v0 / tb) * dt * dt
        return 200 + 180 * min(ts, 2.0)

    def dets(ts):
        cx = x(ts)
        bike = car(cx, 400, seed=4, w=70, h=40, label="motorcycle")
        if fall and ts >= 2.0:
            rider = car(cx + 75, 412, seed=5, w=70, h=26, label="person")  # lying next to the scooter
        else:
            rider = car(cx, 385, seed=5, w=48, h=40, label="person")  # sitting on it: about as wide as tall
        return [bike, rider]

    return Scene().run(dets, 9.0)


def test_rider_waiting_on_a_scooter_is_not_down():
    sc = _rider_scene(fall=False)
    assert not sc.signals("PERSON_DOWN"), [s["description"] for s in sc.signals()]


def test_rider_thrown_off_a_scooter_is_down():
    sc = _rider_scene(fall=True)
    assert sc.signals("PERSON_DOWN"), [s["description"] for s in sc.signals()]


def _firm_stop_x(t0: float, x0: float = 150.0, v0: float = 190.0, tb: float = 1.2):
    """x(ts) of a car that drives from x0 from t0, stops firmly in tb seconds, waits."""
    def x(ts):
        if ts < t0:
            return None
        dt = ts - t0
        t_run = 2.0
        if dt < t_run:
            return x0 + v0 * dt
        db = min(dt - t_run, tb)
        return x0 + v0 * t_run + v0 * db - 0.5 * (v0 / tb) * db * db
    return x


def test_stop_where_a_car_just_stood_is_a_queue_not_a_crash():
    # car A stops (firmly) and waits at a give-way line, then drives off; car B stops at the same place
    xa, xb = _firm_stop_x(0.0), _firm_stop_x(9.0)

    def dets(ts):
        out = []
        a = xa(ts)
        if a is not None:
            a = a if ts < 7.0 else a + 150 * (ts - 7.0)  # A leaves at 7 s
            if a < 1250:
                out.append(car(a, 400, seed=1))
        b = xb(ts)
        if b is not None:
            out.append(car(b, 400, seed=2))
        return out

    sc = Scene().run(dets, 16.0)
    stops = sc.signals("STOPPED_ABRUPT")
    assert len(stops) == 1 and stops[0]["tracks"] == [1], [s["description"] for s in sc.signals()]


def test_second_track_on_the_same_cyclist_ending_is_not_a_fall():
    # the detector sees one cyclist twice (two boxes almost on top of each other); one track ends, the other rides on
    def dets(ts):
        x = 200 + 150 * ts
        out = [car(x, 400, seed=3, w=40, h=60, label="bicycle")]
        if ts < 3.0:
            out.append(car(x + 4, 402, seed=4, w=42, h=62, label="bicycle"))
        return out

    sc = Scene().run(dets, 7.0)
    assert not sc.signals("VANISHED_IN_ROAD"), [s["description"] for s in sc.signals()]


def test_car_cut_by_the_frame_edge_raises_nothing():
    # a car waiting half out of the picture: its box grows as it creeps in, then stops growing ("brakes")
    def dets(ts):
        right = 40 + 120 * min(ts, 2.0)  # visible part grows, then stops
        return [Detection(xyxy=np.array([0, 380, right, 425], np.float32), conf=0.8, label="car", feat=feat(5))]

    sc = Scene().run(dets, 8.0)
    assert not sc.signals(), [s["description"] for s in sc.signals()]


def test_rider_box_ending_while_the_bicycle_rides_on_is_not_a_fall():
    # a cyclist detected as a person (on top) and a bicycle (below); the person box is lost, the bicycle goes on
    def dets(ts):
        x = 200 + 160 * ts
        out = [car(x, 430, seed=6, w=60, h=40, label="bicycle")]
        if ts < 3.0:
            out.append(car(x, 395, seed=7, w=34, h=60, label="person"))
        return out

    sc = Scene().run(dets, 7.0)
    assert not sc.signals("VANISHED_IN_ROAD"), [s["description"] for s in sc.signals()]


def test_scooter_stopping_hard_gives_no_rider_signals():
    # a scooter and its rider stop dead (hard brake): the scooter's own signals count; the rider sitting on it raises
    # nothing of its own and is never "in contact" with the scooter it rides
    def dets(ts):
        x = 200 + 200 * min(ts, 2.5)
        return [car(x, 400, seed=4, w=70, h=40, label="motorcycle"), car(x, 385, seed=5, w=40, h=46, label="person")]

    sc = Scene().run(dets, 7.0)
    rider = [s for s in sc.signals() if 2 in s["tracks"]]
    assert sc.signals("HARD_BRAKE"), [s["description"] for s in sc.signals()]
    assert not rider, [s["description"] for s in rider]


def _jitter(ts: float, seed: int, amp: float = 7.0) -> tuple[float, float]:
    rng = np.random.default_rng(int(round(ts * FPS)) * 31 + seed)
    return tuple(rng.uniform(-amp, amp, 2))


def test_car_pushed_to_a_slow_stop_is_left_at_scene():
    # A hits B and is lost right after (a wreck the detector no longer recognises); B, pushed, slides to a gradual
    # stop next to the impact spot. Nothing "stopped abruptly", but a car now stands where they hit
    def dets(ts):
        out = []
        if ts < 3.6:
            out.append(car(200 + 160 * min(ts, 3.0), 400, seed=1))
        dt = max(0.0, ts - 3.0)
        by = 100 + 100 * min(ts, 3.0) + 100 * min(dt, 1.6) - 31.25 * min(dt, 1.6) ** 2
        out.append(car(700, by, seed=2, w=50, h=80))
        return out

    sc = Scene().run(dets, 12.0)
    conf = sc.confirmed()
    assert not sc.signals("STOPPED_ABRUPT"), [s["description"] for s in sc.signals()]
    assert len(conf) == 1 and "LEFT_AT_SCENE" in conf[0].kinds, [s["description"] for s in sc.signals()]


def test_car_standing_where_a_car_waited_before_is_not_left_at_scene():
    # car Q waits at a give-way line and leaves; car A arrives fast, brakes hard and stands at the same spot
    def dets(ts):
        out = []
        if ts < 4.0:
            out.append(car(600, 400, seed=3))
        elif ts < 6.0:
            out.append(car(600 + 0.5 * 120 * (ts - 4.0) ** 2, 400, seed=3))
        if ts >= 7.0:
            x = 150 + 220 * min(ts - 7.0, 2.05)
            j = _jitter(ts, 4) if ts > 9.4 else (0.0, 0.0)
            out.append(car(x + j[0], 400 + j[1], seed=1))
        return out

    sc = Scene().run(dets, 18.0)
    assert sc.signals("HARD_BRAKE"), [s["description"] for s in sc.signals()]
    assert not sc.signals("LEFT_AT_SCENE"), [s["description"] for s in sc.signals()]


def test_person_coming_into_view_with_a_growing_box_is_not_a_hard_brake():
    # a rider on an undetected scooter comes into view: the person box grows fast for a moment (its bottom edge
    # "races" down), then the rider rolls on slowly - not a hard brake
    def dets(ts):
        if ts < 2.0:
            return []
        g = min((ts - 2.0) / 0.3, 1.0)  # the box grows to full size in 0.3 s
        w, h = 22 + 18 * g, 30 + 45 * g
        cx, top = 560 + 20 * (ts - 2.0), 150
        return [Detection(xyxy=np.array([cx - w / 2, top, cx + w / 2, top + h], np.float32), conf=0.8,
                          label="person", feat=feat(9))]

    sc = Scene().run(dets, 6.0)
    assert not sc.signals("HARD_BRAKE"), [s["description"] for s in sc.signals()]


def test_approximate_kmh_for_people_reading_the_labels():
    """The rules measure speed in L/s (box sizes per second, L = sqrt(w*h)); the labels show an approximate km/h from a
    typical size per road-user kind. A car at 1.2 L/s ~ 11 km/h; a pedestrian at 1.2 L/s ~ a brisk walk."""
    from visionsentinel.analysis.kinematics import approx_kmh
    assert round(approx_kmh("car", 1.2)) == 11
    assert 3 <= approx_kmh("person", 1.2) <= 5
    assert approx_kmh("traffic light", 1.0) is None  # unknown kinds keep L/s
