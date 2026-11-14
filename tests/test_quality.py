"""Image quality analysis: occlusions, frozen frames, scene cuts, moving camera."""
import cv2
import numpy as np

from visionsentinel.config import QualityConfig
from visionsentinel.perception.quality import FrameQualityAnalyzer


def textured(seed=0, w=640, h=360):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (h // 8, w // 8, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST)
    for k in range(0, w, 40):
        cv2.line(img, (k, 0), (k, h), (230, 230, 230), 2)
    return img


def run(frames, fps=25.0):
    qa = FrameQualityAnalyzer(QualityConfig())
    return [qa.analyze(f, i / fps) for i, f in enumerate(frames)]


def test_clean_static_scene_is_fully_visible():
    img = textured()
    reps = run([img.copy() for _ in range(30)])
    assert all(not r.occluded.any() for r in reps[12:])
    assert reps[-1].global_visibility > 0.9


def test_dark_blurry_blob_near_lens_is_occlusion():
    img = textured()
    frames = [img.copy() for _ in range(30)]
    for i in range(20, 30):
        f = frames[i]
        mask = np.zeros(f.shape[:2], np.float32)
        cv2.ellipse(mask, (320, 180), (140, 80), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        frames[i] = (f * (1 - mask[..., None]) + 35 * mask[..., None]).astype(np.uint8)
    reps = run(frames)
    occ = reps[25]
    assert occ.occluded.any()
    assert occ.visibility_at(np.array([280, 160, 360, 200])) < 0.3  # centrul petei
    assert occ.visibility_at(np.array([10, 10, 60, 40])) > 0.8  # the free corner


def test_frozen_stream_detected():
    img = textured()
    reps = run([img.copy() for _ in range(60)])  # 2.4 s identice
    assert reps[-1].frozen and not reps[-1].usable


def test_scene_cut_detected():
    a, b = textured(1), np.full((360, 640, 3), 20, np.uint8)
    reps = run([a] * 10 + [b] * 3)
    assert reps[10].scene_cut


def test_moving_camera_detected():
    big = cv2.resize(textured(2), (1600, 360))
    frames = [np.ascontiguousarray(big[:, 8 * i: 8 * i + 640]) for i in range(40)]  # continuous panning
    reps = run(frames)
    assert any(r.camera_moving for r in reps[10:])
