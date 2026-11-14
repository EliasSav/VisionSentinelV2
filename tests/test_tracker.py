"""The tracker must keep vehicle identities through occlusions, without linking the wrong objects."""
from visionsentinel.config import TrackerConfig
from visionsentinel.perception.tracker import OcclusionAwareTracker, Track, TrackState

from synth import FPS, car


def _run(dets_at, duration, vis_at=None):
    Track._next_id = 1
    tr = OcclusionAwareTracker(TrackerConfig())
    gaps = []
    ids_seen = set()
    for i in range(int(duration * FPS)):
        ts = i / FPS
        vf = (lambda b, ts=ts: vis_at(ts, b)) if vis_at else None
        tr.update(dets_at(ts), ts, vf, frame_size=(1280, 720))
        gaps += tr.new_gaps
        ids_seen |= {t.id for t in tr.tracks if t.state == TrackState.CONFIRMED}
    return tr, gaps, ids_seen


def test_same_id_through_bird_occlusion():
    # a car at constant speed; a "bird" fully covers it for 1.2 s (the area is marked occluded)
    def dets(ts):
        if 2.0 <= ts < 3.2:
            return []
        return [car(200 + 150 * ts, 400)]

    def vis(ts, b):
        return 0.1 if 2.0 <= ts < 3.3 else 1.0

    tr, gaps, ids = _run(dets, 5.0, vis)
    assert ids == {1}, f"the identity must be kept, saw {ids}"
    assert len(gaps) == 1 and gaps[0].occluded and 1.0 < gaps[0].duration < 1.4


def test_long_occlusion_needs_occluded_zone():
    # the same 3 s occlusion, but the area is NOT marked occluded: the normal memory (1.5 s) expires
    def dets(ts):
        return [] if 2.0 <= ts < 5.0 else [car(300 + 20 * ts, 400)]

    _, _, ids_plain = _run(dets, 6.5)
    _, _, ids_occ = _run(dets, 6.5, lambda ts, b: 0.1 if 2.0 <= ts < 5.1 else 1.0)
    assert len(ids_plain) == 2  # it forgot and created a new track
    assert ids_occ == {1}  # with the area occluded, it remembered


def test_stationary_vehicle_remembered_behind_bus():
    # a stopped car is covered for 8 s (e.g. by a bus), then seen again at the same spot
    def dets(ts):
        return [] if 3.0 <= ts < 11.0 else [car(600, 400)]

    _, _, ids = _run(dets, 12.0)
    assert ids == {1}


def test_no_relink_to_different_size_object():
    # a small car, stopped far away, vanishes; a large vehicle appears in the same area (another vehicle)
    def dets(ts):
        if ts < 2.0:
            return [car(600, 300, seed=1, w=40, h=22)]
        if ts >= 2.5:
            return [car(560, 330, seed=1, w=260, h=120)]
        return []

    _, gaps, ids = _run(dets, 4.0)
    assert len(ids) == 2, "a vehicle 6x larger is not the same car"
    assert not gaps
