"""Object detection with YOLO26.

Two backends with the same interface (`detector(frame) -> list[Detection]`):

- `ultralytics`: PyTorch on the GPU (RTX 4060), with .pt or .engine (TensorRT) models. The main option.
- `onnx`: onnxruntime (CPU or CUDA). Needs no PyTorch; useful on laptops without a GPU and in tests.

The ONNX export of YOLO26 is "end-to-end" (no separate NMS): the output is [1, 300, 6] =
(x1, y1, x2, y2, score, class). Classic exports [1, 4+nc, N] (YOLO11/YOLOv8) are supported too, with NMS.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

from ..config import DetectorConfig
from ..structs import COCO_TO_LABEL, Detection

ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"


class Detector(Protocol):
    name: str

    def __call__(self, frame: np.ndarray) -> list[Detection]: ...


def letterbox(img: np.ndarray, new_shape: tuple[int, int], color=(114, 114, 114)):
    h, w = img.shape[:2]
    nh, nw = new_shape
    r = min(nh / h, nw / w)
    uh, uw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (uw, uh), interpolation=cv2.INTER_LINEAR)
    top = (nh - uh) // 2
    left = (nw - uw) // 2
    out = cv2.copyMakeBorder(resized, top, nh - uh - top, left, nw - uw - left, cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


class OnnxYoloDetector:
    def __init__(self, path: str, conf: float = 0.2, imgsz: int | None = None, use_gpu: bool = True):
        import onnxruntime as ort

        if not Path(path).exists():
            raise FileNotFoundError(f"ONNX model not found: {path} (run scripts/download_models.py)")
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider",) if use_gpu and p in avail] + ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shp = inp.shape
        if isinstance(shp[2], int) and isinstance(shp[3], int):
            self.input_hw = (shp[2], shp[3])
        else:
            s = imgsz or 640
            self.input_hw = (s, s)
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.end2end = str(meta.get("end2end", "False")) == "True"
        try:
            self.names = ast.literal_eval(meta.get("names", "{}"))
        except Exception:
            self.names = {}
        self.conf = conf
        self.name = f"onnx:{Path(path).name}@{self.input_hw[0]}"
        self.provider = self.sess.get_providers()[0]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        return self._detect(frame)

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        img, r, (padx, pady) = letterbox(frame, self.input_hw)
        blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: blob})[0]
        if self.end2end or (out.ndim == 3 and out.shape[-1] == 6):
            rows = out[0]
            rows = rows[rows[:, 4] >= self.conf]
            boxes, scores, classes = rows[:, :4], rows[:, 4], rows[:, 5].astype(int)
        else:
            pred = out[0].T  # [N, 4+nc]
            cls_scores = pred[:, 4:]
            classes = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(pred)), classes]
            keep = scores >= self.conf
            pred, scores, classes = pred[keep], scores[keep], classes[keep]
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            if len(boxes):
                idx = cv2.dnn.NMSBoxesBatched(
                    [list(map(float, [b[0], b[1], b[2] - b[0], b[3] - b[1]])) for b in boxes],
                    scores.tolist(), classes.tolist(), self.conf, 0.5)
                idx = np.array(idx).reshape(-1)
                boxes, scores, classes = boxes[idx], scores[idx], classes[idx]
        H, W = frame.shape[:2]
        dets: list[Detection] = []
        for b, s, c in zip(boxes, scores, classes):
            label = COCO_TO_LABEL.get(int(c))
            if label is None:
                continue
            x1 = (b[0] - padx) / r
            y1 = (b[1] - pady) / r
            x2 = (b[2] - padx) / r
            y2 = (b[3] - pady) / r
            xyxy = np.array([max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)], dtype=np.float32)
            if xyxy[2] - xyxy[0] < 2 or xyxy[3] - xyxy[1] < 2:
                continue
            dets.append(Detection(xyxy=xyxy, conf=float(s), label=label))
        return dets


class UltralyticsDetector:
    def __init__(self, model: str, conf: float = 0.2, imgsz: int = 960, device: str = "auto", half: bool = True):
        from ultralytics import YOLO  # local import: PyTorch is heavy
        import torch

        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = bool(half and device != "cpu")
        if not Path(model).exists():
            # ultralytics downloads the official models (e.g. yolo26s.pt) by name
            os.makedirs(Path(model).parent or ".", exist_ok=True)
            model_arg = Path(model).name
        else:
            model_arg = model
        self.model = YOLO(model_arg)
        self.conf = conf
        self.imgsz = imgsz
        self.classes = sorted(COCO_TO_LABEL.keys())
        self._prec = self._pick_precision_arg() if self.half else {}
        self.name = f"ultralytics:{Path(model_arg).name}@{imgsz}:{device}{':fp16' if self.half else ''}"

    def _pick_precision_arg(self) -> dict:
        """Newer Ultralytics versions replaced `half=True` with `quantize=16` (and print a warning on
        every frame for `half`). Try the new argument first, then the old one."""
        import logging

        dummy = np.zeros((64, 64, 3), np.uint8)
        for kw in ({"quantize": 16}, {"half": True}):
            try:
                self.model.predict(dummy, imgsz=64, device=self.device, verbose=False, **kw)
                if "half" in kw:
                    # stay on `half`, but without hundreds of identical warnings in the terminal
                    logging.getLogger("ultralytics").addFilter(
                        lambda r: "'half' is deprecated" not in r.getMessage())
                return kw
            except Exception:  # noqa: BLE001 - argument unknown to the installed version
                continue
        return {}

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 classes=self.classes, verbose=False, **self._prec)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy().astype(np.float32)
        conf = b.conf.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        return [Detection(xyxy=xyxy[i], conf=float(conf[i]), label=COCO_TO_LABEL[int(cls[i])])
                for i in range(len(xyxy)) if int(cls[i]) in COCO_TO_LABEL]


class TiledDetector:
    """Detection on the full image + on overlapping tiles, merged with NMS.

    Equivalent to a higher resolution for fixed-input models (e.g. ONNX 640): small, distant
    objects (a fallen bicycle 50 m away) become detectable. Costs (rows*columns + 1) inferences
    per frame, so it is meant for the GPU or for tests.
    """

    def __init__(self, base, tiles: tuple[int, int], overlap: float = 0.15):
        self.base = base
        self.cols, self.rows = tiles
        self.overlap = overlap
        self.name = f"{base.name}+tiles{self.cols}x{self.rows}"

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        H, W = frame.shape[:2]
        dets = list(self.base(frame))
        tw, th = W / self.cols, H / self.rows
        ox, oy = tw * self.overlap, th * self.overlap
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = int(max(0, c * tw - ox)), int(max(0, r * th - oy))
                x2, y2 = int(min(W, (c + 1) * tw + ox)), int(min(H, (r + 1) * th + oy))
                tw_, th_ = x2 - x1, y2 - y1
                edge = 3.0
                for d in self.base(frame[y1:y2, x1:x2]):
                    b = d.xyxy
                    # objects cut by an inner tile edge: the full image / the neighbouring tile covers them
                    cut = ((b[0] <= edge and x1 > 0) or (b[1] <= edge and y1 > 0)
                           or (b[2] >= tw_ - 1 - edge and x2 < W) or (b[3] >= th_ - 1 - edge and y2 < H))
                    if cut:
                        continue
                    d.xyxy = b + np.array([x1, y1, x1, y1], dtype=np.float32)
                    dets.append(d)
        return nms_merge(dets)


def nms_merge(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    if len(dets) < 2:
        return dets
    from ..structs import label_group
    boxes = [[float(d.xyxy[0]), float(d.xyxy[1]), float(d.xyxy[2] - d.xyxy[0]), float(d.xyxy[3] - d.xyxy[1])]
             for d in dets]
    groups = sorted({label_group(d.label) for d in dets})
    gid = [groups.index(label_group(d.label)) for d in dets]
    keep = cv2.dnn.NMSBoxesBatched(boxes, [d.conf for d in dets], gid, 0.0, iou_thr)
    return [dets[i] for i in np.array(keep).reshape(-1)]


def create_detector(cfg: DetectorConfig) -> Detector:
    backend = cfg.backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401
            backend = "ultralytics"
        except Exception:
            backend = "onnx"
    if backend == "ultralytics":
        det = UltralyticsDetector(cfg.model, conf=cfg.conf, imgsz=cfg.imgsz, device=cfg.device, half=cfg.half)
    else:
        det = OnnxYoloDetector(cfg.onnx_model, conf=cfg.conf, imgsz=cfg.imgsz, use_gpu=cfg.device != "cpu")
    if tuple(cfg.tiles) != (1, 1):
        det = TiledDetector(det, tuple(cfg.tiles))
    return det


def appearance_feature(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """HSV histogram of the central part of the object: a colour signature for re-identification."""
    x1, y1, x2, y2 = xyxy.astype(int)
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 6:
        return None
    cx1, cy1 = x1 + w // 6, y1 + h // 6
    cx2, cy2 = x2 - w // 6, y2 - h // 6
    crop = frame[max(0, cy1):max(0, cy2), max(0, cx1):max(0, cx2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).flatten()
    # achromatic colours (white/black/grey - most cars) show up in the brightness
    vhist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    feat = np.concatenate([hist, vhist * 0.5]).astype(np.float32)
    s = feat.sum()
    return feat / s if s > 0 else None


def appearance_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.5  # unknown: neutral
    # 1 - Bhattacharyya distance
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    return max(0.0, min(1.0, bc))


class CachedDetector:
    """Remembers the detections of every frame in a .npz file and replays them on the next run.

    Detection is by far the slowest step, while the decision logic (tracking, signals, incidents) is what
    gets tuned. With a cache, a clip is detected once (e.g. with YOLO26m at 1280 on the laptop's GPU) and
    every later run - on any computer - replays exactly the same detections in a fraction of the time.
    The frame index set by the pipeline (`set_key`) is the cache key.
    """

    def __init__(self, base: Optional[Detector], path: str | Path):
        self.base = base
        self.path = Path(path)
        self.key: Optional[int] = None
        self.boxes: dict[int, np.ndarray] = {}
        self.labels: list[str] = []
        self.dirty = False
        self.source_name = getattr(base, "name", "?")
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.labels = [str(x) for x in data["labels"]]
            self.source_name = str(data["detector"]) if "detector" in data else "cache"
            keys, offsets, rows = data["keys"], data["offsets"], data["rows"]
            for i, k in enumerate(keys):
                self.boxes[int(k)] = rows[offsets[i]:offsets[i + 1]]
        self.name = f"cache[{self.source_name}]"

    def set_key(self, key: int) -> None:
        self.key = int(key)

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        k = self.key
        if k is not None and k in self.boxes:
            return [Detection(xyxy=r[:4].astype(np.float32), conf=float(r[4]), label=self.labels[int(r[5])])
                    for r in self.boxes[k]]
        if self.base is None:
            return []  # not in the cache and no detector to compute it
        dets = self.base(frame)
        if k is not None:
            rows = []
            for d in dets:
                if d.label not in self.labels:
                    self.labels.append(d.label)
                rows.append([*map(float, d.xyxy), d.conf, self.labels.index(d.label)])
            self.boxes[k] = np.array(rows, np.float32).reshape(-1, 6)
            self.dirty = True
        return dets

    def save(self) -> None:
        if not self.dirty:
            return
        keys = sorted(self.boxes)
        offsets = np.cumsum([0] + [len(self.boxes[k]) for k in keys])
        rows = np.concatenate([self.boxes[k] for k in keys]) if keys else np.zeros((0, 6), np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, keys=np.array(keys, np.int64), offsets=offsets, rows=rows,
                            labels=np.array(self.labels), detector=np.array(self.source_name))
        self.dirty = False
