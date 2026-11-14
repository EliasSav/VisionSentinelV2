"""A cyclist falls and the detector no longer recognises them lying down: the system must still catch the fall."""
import cv2
import numpy as np

from visionsentinel.config import QualityConfig
from visionsentinel.perception.quality import FrameQualityAnalyzer

from synth import FPS, H, W, Scene, car, quality


def road(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(90, 130, (H // 16, W // 16, 3), dtype=np.uint8), (W, H),
                     interpolation=cv2.INTER_NEAREST)
    for x in range(0, W, 120):
        cv2.line(img, (x, 0), (x, H), (200, 200, 200), 3)
    return img


def run_fall(fallen_visible: bool):
    """A cyclist (detected as a person) riding at ~3 L/s who falls at t=4 s in the middle of the road.
    After the fall they are no longer detected; if `fallen_visible`, the image shows a motionless blob there."""
    bg = road()
    qa = FrameQualityAnalyzer(QualityConfig())
    sc = Scene()
    sc.engine.patch_provider = qa.patch
    t_fall = 4.0
    for i in range(int(9.0 * FPS)):
        ts = i / FPS
        img = bg.copy()
        dets = []
        x = 300 + 130 * min(ts, t_fall)
        if ts < t_fall:
            d = car(x, 380, seed=5, w=24, h=60, label="person")
            dets.append(d)
            x1, y1, x2, y2 = d.xyxy.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 160), -1)
        elif fallen_visible:
            cv2.rectangle(img, (int(x) - 10, 395), (int(x) + 55, 420), (30, 30, 160), -1)  # lying down, motionless
        noise = np.random.default_rng(i).normal(0, 2.0, img.shape)  # sensor noise, like a real camera
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        q = qa.analyze(img, ts, [d.xyxy for d in dets], [])
        sc.tracker.update(dets, ts, q.visibility_at, frame_size=(W, H))
        sc.events += sc.engine.update(ts, sc.tracker, q)
    return sc


def test_fall_with_undetected_rider_is_confirmed():
    sc = run_fall(fallen_visible=True)
    kinds = [s["kind"] for s in sc.signals()]
    assert "VANISHED_IN_ROAD" in kinds and "OBJECT_ON_ROAD" in kinds, [s["description"] for s in sc.signals()]
    conf = sc.confirmed()
    assert len(conf) == 1 and conf[0].confirmed_ts - 4.0 < 5.0


def test_rider_leaving_nothing_behind_is_not_confirmed():
    # vanishes the same way (e.g. the detector loses them), but nothing remained on the road: no confirmed accident
    sc = run_fall(fallen_visible=False)
    assert not sc.confirmed(), [s["description"] for s in sc.signals()]
