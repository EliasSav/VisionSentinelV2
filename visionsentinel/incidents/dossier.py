"""The incident dossier: everything the dispatch centre receives, in a single folder.

incidents/<camera>_<date-time>_<id>/
  clip.mp4            the seconds before the impact + after confirmation (H.264)
  keyframes/*.jpg     the chosen key frames (the clearest ones), with the incident area marked
  incident.json       all the data: signals, score, AI verification, camera, hashes
  report.pdf          a report ready to send / print
  report.html         the same report as one self-contained web page (key frames embedded; Print / Save PDF)
  alert.cap.xml       an alert in the standard emergency format CAP 1.2 (OASIS)
  manifest.sha256     SHA-256 hashes of the files (proof they were not modified)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import CameraConfig
from ..ingest.buffer import BufferedFrame
from ..media import write_clip
from ..verify.vlm import Verification
from .keyframes import Keyframe, annotate_region

SIGNAL_TEXT = {
    "HARD_BRAKE": "Hard brake",
    "ABRUPT_TURN": "Abrupt change of direction",
    "COLLISION": "Contact between road users",
    "OCCLUDED_ANOMALY": "Inferred anomaly (unseen area)",
    "VANISHED_IN_ROAD": "Road user vanished in the middle of the road",
    "STOPPED_ABRUPT": "Vehicle left stopped after an abrupt stop",
    "PERSON_DOWN": "Person down",
    "PEOPLE_AROUND": "People next to the involved vehicles",
    "OBJECT_ON_ROAD": "Something motionless left on the road",
    "LEFT_AT_SCENE": "Vehicle left standing at the impact spot",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_b64(path: Path) -> str:
    import base64
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def _fmt_time(wall: Optional[dt.datetime], rel: float) -> str:
    if wall is not None:
        return wall.strftime("%d.%m.%Y %H:%M:%S")
    return f"second {rel:.1f} of the clip"


class DossierWriter:
    def __init__(self, root: Path, camera: CameraConfig, source_is_live: bool):
        self.root = Path(root)
        self.camera = camera
        self.live = source_is_live

    def write(self, incident: dict, frames: list[BufferedFrame], keyframes: list[Keyframe],
              verification: Optional[Verification], wall_t0: Optional[float] = None,
              pre_s: float = 10.0) -> Path:
        now = dt.datetime.now().astimezone()
        wall_impact = (dt.datetime.fromtimestamp(wall_t0 + incident["impact_ts"]).astimezone()
                       if wall_t0 is not None else None)
        stamp = (wall_impact or now).strftime("%Y%m%d-%H%M%S")
        folder = self.root / f"{self.camera.id}_{stamp}_{incident['id']}"
        (folder / "keyframes").mkdir(parents=True, exist_ok=True)

        # 1) clip
        clip_frames = [f for f in frames if f.ts >= incident["impact_ts"] - pre_s]
        fps = 25.0
        if len(clip_frames) > 2:
            dts = np.diff([f.ts for f in clip_frames])
            fps = float(np.clip(1.0 / max(np.median(dts), 1e-3), 1.0, 60.0))
        codec = write_clip((f.image() for f in clip_frames), folder / "clip.mp4", fps) if clip_frames else ""

        # 2) key frames
        kf_files = []
        for i, k in enumerate(keyframes, 1):
            name = f"{i:02d}_{k.label}_{k.rel_t:+.1f}s.jpg".replace("+", "p").replace("-", "m")
            img = k.image if k.is_crop else annotate_region(k.image, k.region)
            cv2.imwrite(str(folder / "keyframes" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            kf_files.append({"file": f"keyframes/{name}", "label": k.label, "caption": k.caption,
                             "rel_t": round(k.rel_t, 2), "ts": round(k.ts, 3), "crop": k.is_crop,
                             "zoom": round(k.zoom, 2), "visibility": round(k.visibility, 3)})

        geo = incident.get("geo") or ([self.camera.lat, self.camera.lng] if self.camera.lat is not None else None)
        record = {
            "schema": "visionsentinel.incident/1",
            "generated_at": now.isoformat(timespec="seconds"),
            "camera": {"id": self.camera.id, "name": self.camera.name, "lat": self.camera.lat,
                       "lng": self.camera.lng, "live": self.live},
            "impact_time": wall_impact.isoformat(timespec="seconds") if wall_impact else None,
            "impact_rel_s": incident["impact_ts"],
            "confirmed_rel_s": incident.get("confirmed_ts"),
            "geo": geo,
            "incident": incident,
            "verification": verification.to_dict() if verification else None,
            "media": {"clip": "clip.mp4" if codec else None, "clip_codec": codec, "clip_fps": round(fps, 2),
                      "clip_frames": len(clip_frames), "keyframes": kf_files},
        }
        self._finish(folder, record)
        return folder

    def update_verification(self, folder: Path, verification: Verification) -> dict:
        """The AI answered after the dossier was written: puts its verdict into incident.json, the PDF, the CAP
        alert and the hashes. The clip and the key frames stay as they are."""
        folder = Path(folder)
        record = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
        record["verification"] = verification.to_dict()
        record["verified_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        self._finish(folder, record)
        return record

    def _finish(self, folder: Path, record: dict) -> None:
        # incident.json, then the PDF report + CAP alert, then the hashes of everything
        (folder / "incident.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            write_pdf(folder / "report.pdf", record, folder)
            (folder / "report_error.txt").unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001 - the report must never block the alert
            (folder / "report_error.txt").write_text(f"The PDF could not be generated: {e}", encoding="utf-8")
        try:  # the same report as a web page (the team's template): what the dashboard opens
            from .report_html import write_html
            write_html(folder / "report.html", record, folder)
        except Exception as e:  # noqa: BLE001 - the report must never block the alert
            (folder / "report_error.txt").write_text(f"The HTML report could not be generated: {e}", encoding="utf-8")
        write_cap(folder / "alert.cap.xml", record, folder, exercise=not self.live)
        lines = []
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name != "manifest.sha256":
                lines.append(f"{sha256_file(p)}  {p.relative_to(folder).as_posix()}")
        (folder / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def opinion_line(o: dict) -> str:
    """One AI's answer in one line: "uncertain (55%) · qwen3-vl:4b-instruct · 9.1 s"."""
    r = o.get("result") or {}
    said = "unavailable" if o.get("status") == "unverified" else (
        {"yes": "accident", "no": "no accident"}.get(r.get("accident"), "unsure")
        + (f" ({r['confidence']:.0%})" if isinstance(r.get("confidence"), (int, float)) else ""))
    bits = [said, o.get("model") or ""]
    if o.get("latency_s"):
        bits.append(f"{o['latency_s']:.1f} s")
    if o.get("cached"):
        bits.append("saved answer for this clip")
    if o.get("error"):
        bits.append(str(o["error"])[:120])
    return " · ".join(b for b in bits if b)


# ---------------------------------------------------------------------- CAP 1.2
def write_cap(path: Path, rec: dict, folder: Path, exercise: bool) -> None:
    NS = "urn:oasis:names:tc:emergency:cap:1.2"
    ET.register_namespace("", NS)

    def sub(parent, tag, text=None):
        e = ET.SubElement(parent, f"{{{NS}}}{tag}")
        if text is not None:
            e.text = str(text)
        return e

    inc, ver = rec["incident"], rec.get("verification") or {}
    vr = ver.get("result") or {}
    status = ver.get("status", "unverified")
    root = ET.Element(f"{{{NS}}}alert")
    sub(root, "identifier", f"VS-{rec['camera']['id']}-{folder.name}")
    sub(root, "sender", f"visionsentinel@{rec['camera']['id']}")
    sub(root, "sent", rec["generated_at"])
    sub(root, "status", "Exercise" if exercise else "Actual")  # a test clip = an exercise
    sub(root, "msgType", "Alert")
    sub(root, "scope", "Restricted")
    sub(root, "restriction", "112 dispatch / traffic police")
    info = sub(root, "info")
    sub(info, "language", "en-US")
    sub(info, "category", "Transport")
    sub(info, "event", "Road traffic accident")
    sub(info, "urgency", "Immediate")
    sev = {"severe": "Severe", "moderate": "Moderate", "minor": "Minor"}.get(vr.get("severity", ""), "Unknown")
    sub(info, "severity", sev)
    sub(info, "certainty", {"verified": "Observed", "unverified": "Likely", "pending": "Likely"}.get(status, "Possible"))
    sub(info, "senderName", "VisionSentinel")
    sub(info, "headline", f"Road traffic accident detected - {rec['camera']['name']}")
    desc = vr.get("description") or summary_sentence(rec)
    sub(info, "description", desc)
    sub(info, "instruction", "Check the attached clip and images; dispatch a crew if confirmed.")
    for o in ver.get("opinions") or []:
        p = sub(info, "parameter")
        sub(p, "valueName", f"ai_opinion_{o.get('by', 'ai')}")
        sub(p, "value", opinion_line(o))
    for k, v in (("local_score", inc.get("score")), ("ai_verification", ver.get("status_text", "-")),
                 ("inferred_through_occlusion", "yes" if inc.get("inferred") else "no"),
                 ("impact_time", rec.get("impact_time") or f"t={inc['impact_ts']:.1f}s")):
        p = sub(info, "parameter")
        sub(p, "valueName", k)
        sub(p, "value", v)
    clip = folder / "clip.mp4"
    if clip.exists():
        res = sub(info, "resource")
        sub(res, "resourceDesc", "Video clip of the incident")
        sub(res, "mimeType", "video/mp4")
        sub(res, "size", clip.stat().st_size)
        sub(res, "uri", "clip.mp4")
        sub(res, "digest", sha1_b64(clip))  # CAP 1.2 requires SHA-1; SHA-256 is in manifest.sha256
    area = sub(info, "area")
    sub(area, "areaDesc", rec["camera"]["name"])
    if rec.get("geo"):
        lat, lng = rec["geo"]
        sub(area, "circle", f"{lat:.6f},{lng:.6f} 0.05")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def summary_sentence(rec: dict) -> str:
    inc = rec["incident"]
    kinds = [SIGNAL_TEXT.get(k, k).lower() for k in inc.get("kinds", [])]
    s = f"Possible accident at {rec['camera']['name']}: " + ", ".join(kinds) + "."
    if inc.get("inferred"):
        s += " The moment of impact was not seen directly (occlusion); inferred from the trajectories."
    return s


# ---------------------------------------------------------------------- PDF
def _find_font() -> tuple[Optional[str], Optional[str]]:
    """A TTF font with full Unicode coverage (place names like Timișoara, °, ²). The default ReportLab font
    (Helvetica) lacks those glyphs."""
    win = os.environ.get("WINDIR", r"C:\Windows")
    pairs = [
        (rf"{win}\Fonts\arial.ttf", rf"{win}\Fonts\arialbd.ttf"),
        (rf"{win}\Fonts\segoeui.ttf", rf"{win}\Fonts\segoeuib.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ]
    for reg, bold in pairs:
        if Path(reg).exists():
            return reg, bold if Path(bold).exists() else reg
    return None, None


def _ascii(s: str) -> str:
    tr = str.maketrans("ăâîșşțţĂÂÎȘŞȚŢ", "aaissttAAISSTT")
    return s.translate(tr)


def write_pdf(path: Path, rec: dict, folder: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg, bold = _find_font()
    fix = (lambda s: s)
    if reg:
        try:
            pdfmetrics.registerFont(TTFont("VS", reg))
            pdfmetrics.registerFont(TTFont("VS-Bold", bold))
            F, FB = "VS", "VS-Bold"
        except Exception:  # noqa: BLE001
            F, FB, fix = "Helvetica", "Helvetica-Bold", _ascii
    else:
        F, FB, fix = "Helvetica", "Helvetica-Bold", _ascii

    def esc(s) -> str:
        s = fix(str(s))
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    inc, ver = rec["incident"], rec.get("verification") or {}
    vr = ver.get("result") or {}
    status = ver.get("status", "unverified")
    status_color = {"verified": "#C62828", "unverified": "#E65100", "needs_review": "#F9A825",
                    "rejected": "#546E7A", "pending": "#1565C0"}.get(status, "#E65100")

    st_title = ParagraphStyle("t", fontName=FB, fontSize=17, leading=21)
    st_sub = ParagraphStyle("s", fontName=F, fontSize=9.5, textColor=colors.HexColor("#555555"), leading=13)
    st_h = ParagraphStyle("h", fontName=FB, fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4)
    st_p = ParagraphStyle("p", fontName=F, fontSize=9.5, leading=13.5)
    st_cell = ParagraphStyle("c", fontName=F, fontSize=9, leading=12)
    st_cellb = ParagraphStyle("cb", fontName=FB, fontSize=9, leading=12)
    st_cap = ParagraphStyle("cap", fontName=F, fontSize=7.5, leading=9, alignment=TA_CENTER,
                            textColor=colors.HexColor("#444444"))
    st_badge = ParagraphStyle("b", fontName=FB, fontSize=10, textColor=colors.white, alignment=TA_CENTER)

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=fix(f"Incident report {inc['id']}"), author="VisionSentinel")
    W = A4[0] - 32 * mm
    story = []
    story.append(Paragraph(esc(f"Incident report #{inc['id']} - road traffic accident"), st_title))
    story.append(Paragraph(esc(f"{rec['camera']['name']} · generated {rec['generated_at']} · VisionSentinel"), st_sub))
    story.append(Spacer(1, 4 * mm))
    badge = Table([[Paragraph(esc(ver.get("status_text", "Not verified").upper()), st_badge)]], colWidths=[W])
    badge.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(status_color)),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(badge)
    story.append(Spacer(1, 4 * mm))

    geo = rec.get("geo")
    geo_txt = (f"{geo[0]:.5f}, {geo[1]:.5f} · maps.google.com/?q={geo[0]:.5f},{geo[1]:.5f}" if geo
               else "unknown (camera without coordinates)")
    yn = lambda v: "-" if v is None else ("yes" if v else "no")  # noqa: E731
    rows = [
        ("Camera", rec["camera"]["name"]),
        ("Location (GPS)", geo_txt),
        ("Impact time", _fmt_time(dt.datetime.fromisoformat(rec["impact_time"]) if rec.get("impact_time") else None,
                                    inc["impact_ts"])),
        ("Confirmed locally", f"+{(inc.get('confirmed_ts') or inc['impact_ts']) - inc['impact_ts']:.1f} s after "
                              f"the impact, score {inc['score']:.2f}"),
        ("AI verification", f"{ver.get('status_text', '-')}" + (f" · {ver.get('model')} in {ver.get('latency_s', 0):.1f} s"
                                                            if ver.get("model") and vr else "")
         + (f" · {ver.get('error')}" if ver.get("error") else "")),
        *[(("Gemini" if len(ver.get("opinions") or []) == 1 else "Gemini (second opinion)") if o.get("by") == "gemini"
           else "Local AI", opinion_line(o)) for o in (ver.get("opinions") or [])],
        ("Incident type", vr.get("incident_type_text", "-")),
        ("Estimated severity", vr.get("severity_text", "-")),
        ("Vehicles involved", vr.get("vehicles_involved", "-")),
        ("People on the road", yn(vr.get("people_on_road"))),
        ("Injured person visible", yn(vr.get("injured_person_visible"))),
        ("Smoke / fire", yn(vr.get("fire_or_smoke"))),
        ("Lanes blocked", yn(vr.get("lanes_blocked"))),
    ]
    t = Table([[Paragraph(esc(a), st_cellb), Paragraph(esc(b), st_cell)] for a, b in rows],
              colWidths=[48 * mm, W - 48 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F3F5F7")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)

    story.append(Paragraph(esc("What can be seen"), st_h))
    story.append(Paragraph(esc(vr.get("description") or summary_sentence(rec)), st_p))
    if inc.get("inferred"):
        story.append(Spacer(1, 2 * mm))
        note = Table([[Paragraph(esc("The moment of impact was NOT seen directly (occlusion: an obstacle in front "
                                     "of the camera or a signal drop). The incident was inferred by comparing "
                                     "the state of the vehicles before and after the unseen period."), st_cell)]], colWidths=[W])
        note.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF3E0")),
                                  ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#FB8C00"))]))
        story.append(note)

    story.append(Paragraph(esc("Why the system raised the alarm"), st_h))
    for s in sorted(inc.get("signals", []), key=lambda s: s["ts"]):
        extra = " (inferred)" if s.get("inferred") and not s["description"].startswith("Inferred") else ""
        story.append(Paragraph(esc(f"• t={s.get('event_ts', s['ts']):.1f} s - {s['description']}{extra}"), st_p))

    kfs = rec["media"]["keyframes"]
    if kfs:
        story.append(Paragraph(esc("Key frames"), st_h))
        cells, row = [], []
        cw = (W - 6 * mm) / 3
        for k in kfs:
            p = folder / k["file"]
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            ih = min(cw * h / w, 55 * mm)
            iw = ih * w / h
            # the PDF gets a downscaled copy (the report stays small; the originals are in keyframes/)
            sc_ = min(1.0, 900 / max(h, w))
            small = cv2.resize(img, (int(w * sc_), int(h * sc_)), interpolation=cv2.INTER_AREA) if sc_ < 1 else img
            ok_, buf_ = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            row.append([Image(io.BytesIO(buf_.tobytes()), width=iw, height=ih), Paragraph(esc(k["caption"]), st_cap)])
            if len(row) == 3:
                cells.append(row)
                row = []
        if row:
            cells.append(row + [""] * (3 - len(row)))
        if cells:
            g = Table(cells, colWidths=[cw + 2 * mm] * 3)
            g.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(g)

    story.append(Paragraph(esc("Evidence integrity"), st_h))
    clip = folder / "clip.mp4"
    if clip.exists():
        story.append(Paragraph(esc(f"clip.mp4 - SHA-256 {sha256_file(clip)}"), st_sub))
    story.append(Paragraph(esc("The hashes of all files are in manifest.sha256. Report generated automatically, "
                               "locally, without an internet connection. The final decision belongs to the dispatcher."), st_sub))
    doc.build(story)
