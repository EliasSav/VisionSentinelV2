"""Geometry: zones (polygons) and image -> map calibration (homography)."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np


class Zone:
    """A polygon in normalized coordinates (0..1), tested in pixels."""

    def __init__(self, pts_norm: Sequence[Sequence[float]]):
        self.pts_norm = np.array(pts_norm, dtype=np.float32)

    def contains(self, x: float, y: float, frame_w: int, frame_h: int) -> bool:
        if len(self.pts_norm) < 3:
            return True
        poly = self.pts_norm * np.array([frame_w, frame_h], dtype=np.float32)
        return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0

    def to_px(self, frame_w: int, frame_h: int) -> np.ndarray:
        return (self.pts_norm * np.array([frame_w, frame_h])).astype(np.int32)


class GeoCalibration:
    """Homography from the road plane in the image to GPS coordinates.

    Calibrated with >= 4 points: the same landmarks (pedestrian-crossing corners, road markings)
    marked in the image and on the map. Internally we work in metres (local projection) so we can
    also report speeds in km/h.
    """

    def __init__(self, image_pts_norm: Sequence[Sequence[float]], geo_pts: Sequence[Sequence[float]]):
        if len(image_pts_norm) < 4 or len(image_pts_norm) != len(geo_pts):
            raise ValueError("Calibration needs at least 4 image <-> GPS point pairs")
        self.lat0 = float(np.mean([p[0] for p in geo_pts]))
        self.lng0 = float(np.mean([p[1] for p in geo_pts]))
        self.m_per_deg_lat = 111_320.0
        self.m_per_deg_lng = 111_320.0 * math.cos(math.radians(self.lat0))
        src = np.array(image_pts_norm, dtype=np.float64)
        dst = np.array([self._to_m(*p) for p in geo_pts], dtype=np.float64)
        self.H, _ = cv2.findHomography(src, dst, 0)
        if self.H is None:
            raise ValueError("Cannot compute the homography (collinear points?)")

    def _to_m(self, lat: float, lng: float) -> tuple[float, float]:
        return ((lng - self.lng0) * self.m_per_deg_lng, (lat - self.lat0) * self.m_per_deg_lat)

    def image_to_meters(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        p = self.H @ np.array([x_norm, y_norm, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def image_to_geo(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        mx, my = self.image_to_meters(x_norm, y_norm)
        return self.lat0 + my / self.m_per_deg_lat, self.lng0 + mx / self.m_per_deg_lng

    @classmethod
    def maybe(cls, image_pts, geo_pts) -> Optional["GeoCalibration"]:
        try:
            return cls(image_pts, geo_pts) if image_pts and geo_pts else None
        except ValueError:
            return None
