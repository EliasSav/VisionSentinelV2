"""What the system "sees", drawn over the image (for the demo and for debugging).

`Overlay.data()` turns one processed frame into a small JSON-friendly description (boxes, labels,
trails, the occlusion map, fresh signals, incidents) in source-pixel coordinates. The dashboard
draws that description itself, as vectors on a canvas at the screen's full resolution, so boxes
and text stay sharp at any size. `Overlay.render()` draws the same description into the image
with OpenCV, for annotated.mp4, the --show window and the MJPEG fallback stream.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from ..analysis.kinematics import approx_kmh
from ..perception.tracker import TrackState
from ..pipeline import FrameResult
from ..structs import TWO_WHEELER, VEHICLE

# BGR, matching the dashboard palette (vehicles lime, two-wheelers cyan, pedestrians violet)
COLORS = {  # BGR; the browser's palette (app.js COL): vehicles blue, two-wheelers orange, people green, accidents red
    "vehicle": (255, 163, 77),
    "two_wheeler": (46, 154, 255),
    "person": (122, 224, 62),
    "lost": (170, 170, 170),
    "danger": (31, 18, 193),
    "warn": (77, 72, 229),
    "ok": (90, 220, 90),
    "muted": (160, 160, 160),
}
VERIFICATION_TAG = {"verified": "VERIFIED BY AI", "rejected": "REJECTED BY AI",
                    "needs_review": "AI UNSURE", "unverified": "AI UNAVAILABLE"}
FONT = cv2.FONT_HERSHEY_DUPLEX


def _kind(label: str) -> str:
    return "vehicle" if label in VEHICLE else "two_wheeler" if label in TWO_WHEELER else "person"


def _dashed_rect(img, p1, p2, color, thickness=1, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def _chip(img, text: str, org: tuple[int, int], color, scale: float, above: bool = True) -> None:
    """Text on a dark rounded-looking chip, so it stays readable over any background."""
    th = max(1, int(round(scale * 1.6)))
    (tw, tth), base = cv2.getTextSize(text, FONT, scale, th)
    pad = max(2, int(round(4 * scale)))
    x, y = org
    y0 = y - tth - base - 2 * pad if above else y
    y0 = max(0, y0)
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    cv2.rectangle(img, (x, y0), (x + tw + 2 * pad, y0 + tth + base + 2 * pad), (20, 22, 26), -1)
    cv2.rectangle(img, (x, y0), (x + 3, y0 + tth + base + 2 * pad), color, -1)
    cv2.putText(img, text, (x + pad + 2, y0 + pad + tth), FONT, scale, (240, 240, 236), th, cv2.LINE_AA)


class Overlay:
    def __init__(self, camera_name: str = "", show_grid: bool = True):
        self.camera_name = camera_name
        self.show_grid = show_grid
        self.flash: deque[tuple[float, dict]] = deque()
        self.incidents: dict[int, dict] = {}

    def on_event(self, e: dict) -> None:
        t = e["type"]
        if t == "signal":
            self.flash.append((e["ts"], e))
        elif t == "incident.verified":
            inc = self.incidents.get(e["incident_id"])
            if inc is not None:
                inc["verification"] = e["status"]
        elif t.startswith("incident."):
            inc = e.get("incident")
            if inc:
                prev = self.incidents.get(inc["id"], {})
                self.incidents[inc["id"]] = {**inc, **{k: v for k, v in prev.items() if k.startswith("verification")}}
            elif e.get("incident_id") in self.incidents and "score" in e:
                self.incidents[e["incident_id"]]["score"] = e["score"]
                self.incidents[e["incident_id"]]["state"] = e["state"]

    # ------------------------------------------------------------------ description
    def data(self, r: FrameResult, fps: float = 0.0) -> dict:
        q = r.quality
        W, H = q.frame_size
        rows, cols = q.visibility.shape
        occ = np.flatnonzero(q.occluded.reshape(-1)).tolist()
        dim = np.flatnonzero(((q.visibility < 0.6) & ~q.occluded).reshape(-1)).tolist()

        tracks = []
        for t in r.tracks:
            if t.state == TrackState.TENTATIVE:
                continue
            item = {"id": t.id, "label": t.label, "kind": _kind(t.label)}
            if t.state == TrackState.LOST:
                item.update(box=[round(float(x), 1) for x in t.xyxy], lost=True,
                            unseen=round(r.ts - t.last_seen, 1))
            else:
                trail = [(float((o.xyxy[0] + o.xyxy[2]) / 2), float(o.xyxy[3]))
                         for o in t.history if r.ts - o.ts < 2.5]
                step = max(1, len(trail) // 40)
                trail = trail[::step] + ([trail[-1]] if trail and (len(trail) - 1) % step else [])
                item.update(box=[round(float(x), 1) for x in t.last_xyxy], lost=False,
                            v=round(t.speed_recent(0.6), 1), trail=[[round(x, 1), round(y, 1)] for x, y in trail])
            tracks.append(item)

        while self.flash and r.ts - self.flash[0][0] > 2.5:
            self.flash.popleft()
        signals = [{"kind": e["kind"], "x": round(e["location"][0], 1), "y": round(e["location"][1], 1),
                    "impact": e["phase"] == "impact", "inferred": bool(e["inferred"]), "age": round(r.ts - ts0, 2)}
                   for ts0, e in self.flash]

        incidents = [{"id": i["id"], "state": i["state"], "x": round(i["location"][0], 1),
                      "y": round(i["location"][1], 1), "score": round(i["score"], 3),
                      "verification": i.get("verification"), "inferred": bool(i.get("inferred")),
                      "tracks": list(i.get("tracks", []))}
                     for i in self.incidents.values() if i["state"] != "expired"]

        return {"ts": round(r.ts, 3), "w": W, "h": H, "fps": round(fps, 1), "vis": round(q.global_visibility, 3),
                "flags": list(q.flags), "grid": {"rows": rows, "cols": cols, "occ": occ, "dim": dim},
                "tracks": tracks, "signals": signals, "incidents": incidents}

    # ------------------------------------------------------------------ raster drawing
    def draw(self, frame: np.ndarray, r: FrameResult, fps: float = 0.0) -> np.ndarray:
        return self.render(frame, self.data(r, fps))

    def render(self, frame: np.ndarray, d: dict) -> np.ndarray:
        img = frame.copy()
        H, W = img.shape[:2]
        s = max(W, H) / 1280.0
        th = max(1, int(round(2 * s)))
        fs = 0.48 * s

        # visibility map: occluded cells reddish, unclear cells darker
        if self.show_grid and (d["grid"]["occ"] or d["grid"]["dim"]):
            rows, cols = d["grid"]["rows"], d["grid"]["cols"]
            ch, cw = H / rows, W / cols
            tint = img.copy()
            for idx, col in [(i, (0, 0, 200)) for i in d["grid"]["occ"]] + [(i, (40, 40, 40)) for i in d["grid"]["dim"]]:
                i, j = divmod(idx, cols)
                cv2.rectangle(tint, (int(j * cw), int(i * ch)), (int((j + 1) * cw), int((i + 1) * ch)), col, -1)
            img = cv2.addWeighted(tint, 0.30, img, 0.70, 0)

        for t in d["tracks"]:
            b = [int(round(x)) for x in t["box"]]
            if t["lost"]:
                _dashed_rect(img, (b[0], b[1]), (b[2], b[3]), COLORS["lost"], max(1, th - 1), dash=int(8 * s) or 4)
                _chip(img, f"#{t['id']} unseen {t['unseen']:.1f}s", (b[0], b[1] - 2), COLORS["lost"], fs * 0.85)
                continue
            color = COLORS[t["kind"]]
            pts = np.array(t["trail"], np.float32).reshape(-1, 1, 2)
            if len(pts) > 1:
                cv2.polylines(img, [np.round(pts).astype(np.int32)], False, color, max(1, th - 1), cv2.LINE_AA)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, th, cv2.LINE_AA)
            kmh = approx_kmh(t["label"], t["v"])
            speed = "stopped" if t["v"] < 0.3 else f"{kmh:.0f} km/h" if kmh is not None else f"{t['v']:.1f} L/s"
            _chip(img, f"#{t['id']} {t['label']} {speed}", (b[0], b[1] - 2), color, fs)

        for e in d["signals"]:
            x, y = int(e["x"]), int(e["y"])
            col = COLORS["warn"] if e["impact"] else COLORS["ok"]
            cv2.circle(img, (x, y), int(18 * s), col, th, cv2.LINE_AA)
            _chip(img, e["kind"] + (" (inferred)" if e["inferred"] else ""), (x + int(22 * s), y), col, fs, above=False)

        banner = None
        for inc in d["incidents"]:
            x, y = int(inc["x"]), int(inc["y"])
            if inc["state"] == "confirmed":
                pulse = 0.5 + 0.5 * np.sin(d["ts"] * 8)
                cv2.circle(img, (x, y), int((40 + 10 * pulse) * s), COLORS["danger"], th + 1, cv2.LINE_AA)
                ver = inc.get("verification")
                tag = VERIFICATION_TAG.get(ver, "AI CHECKING...")
                banner = (f"ACCIDENT CONFIRMED #{inc['id']}  score {inc['score']:.2f}"
                          + ("  (impact inferred through occlusion)" if inc["inferred"] else "") + f"  |  {tag}",
                          COLORS["danger"] if ver != "rejected" else COLORS["muted"])
            elif banner is None and inc["state"] == "candidate":
                cv2.circle(img, (x, y), int(34 * s), COLORS["warn"], th, cv2.LINE_AA)
                banner = (f"Possible incident #{inc['id']}  score {inc['score']:.2f}", COLORS["warn"])

        # top bar
        bar_h = int(30 * s)
        cv2.rectangle(img, (0, 0), (W, bar_h), (0, 0, 0), -1)
        flags = ",".join(d["flags"]) if d["flags"] else "ok"
        txt = f"{self.camera_name}  t={d['ts']:6.2f}s  visibility {d['vis'] * 100:3.0f}%  [{flags}]"
        if d["fps"]:
            txt += f"  {d['fps']:4.1f} fps"
        cv2.putText(img, txt, (int(8 * s), int(21 * s)), FONT, fs, (255, 255, 255), 1, cv2.LINE_AA)
        if banner:
            text, col = banner
            cv2.rectangle(img, (0, H - int(40 * s)), (W, H), (0, 0, 0), -1)
            cv2.putText(img, text, (int(10 * s), H - int(13 * s)), FONT, fs * 1.3, col, th, cv2.LINE_AA)
        return img
