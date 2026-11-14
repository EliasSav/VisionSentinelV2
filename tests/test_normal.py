"""Learning normal traffic: signals that are everyday at a spot count for less there, but crashes still alert."""
from visionsentinel.analysis.normal import NormalModel

from synth import H, W, Scene
from test_events import crash_scene


def learned(kinds, x, y, per_kind=8, hours=1.0) -> NormalModel:
    m = NormalModel()
    m.add_time(0)
    m.seconds = hours * 3600
    for k in kinds:
        for _ in range(per_kind):
            m.observe(k, x, y)
    return m


def test_needs_ten_minutes_before_it_changes_anything():
    m = learned(["STOPPED_ABRUPT"], 0.5, 0.5, hours=0.1)
    assert m.factor("STOPPED_ABRUPT", 0.5, 0.5) == 1.0


def test_everyday_signals_count_for_less_only_where_they_happen(tmp_path):
    m = learned(["STOPPED_ABRUPT"], 0.2, 0.1)
    assert m.factor("STOPPED_ABRUPT", 0.2, 0.1) == 0.5  # the floor: never silenced
    assert m.factor("STOPPED_ABRUPT", 0.8, 0.8) == 1.0  # elsewhere: unchanged
    assert m.factor("COLLISION", 0.2, 0.1) == 1.0  # another kind: unchanged
    p = tmp_path / "cam.normal.json"
    m.save(p, "cam")
    m2 = NormalModel.load(p)
    assert m2.factor("STOPPED_ABRUPT", 0.2, 0.1) == 0.5 and m2.summary()["signals"] == 8


def test_crash_at_a_queue_spot_is_still_confirmed():
    # normal traffic stops abruptly-ish at this spot all the time (a queue); a real crash there still alerts
    dets, _ = crash_scene()
    sc = Scene()
    sc.engine.normal = learned(["STOPPED_ABRUPT", "OCCLUDED_ANOMALY"], 690 / W, 420 / H)
    sc.run(dets, 9.0)
    assert len(sc.confirmed()) == 1, [s["description"] for s in sc.signals()]
    assert any("normal traffic" in s["description"] for s in sc.signals("STOPPED_ABRUPT"))
