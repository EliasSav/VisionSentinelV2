"""report.html: the incident report as one self-contained web page (the team's "Sentinel" report template, 15 Nov).

Written next to report.pdf in every dossier and rewritten when the AI's verdict arrives (DossierWriter._finish). The
key frames are embedded (data: URIs), so the file can be opened, mailed or printed on its own ("Print / Save PDF").
Colours: dark red for the report, the brand orange only for the logo (user, 15 Nov). The motion values in "Why the
alarm was raised" are shown in km/h (speeds) and m/s² (decelerations): the rules measure in road-user sizes per
second (L/s), converted with a typical size per kind (analysis.kinematics.TYPICAL_SIZE_M), so they are estimates.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import re
from pathlib import Path
from typing import Optional

from ..analysis.kinematics import TYPICAL_SIZE_M

STYLE = Path(__file__).with_name("report_style.css")

SIGNAL_TITLE = {
    "HARD_BRAKE": "Hard braking", "ABRUPT_TURN": "Abrupt change of direction", "COLLISION": "Contact signal",
    "OCCLUDED_ANOMALY": "Anomaly behind an obstruction", "VANISHED_IN_ROAD": "Road user vanished on the road",
    "STOPPED_ABRUPT": "Vehicle stopped abruptly", "PERSON_DOWN": "Person on the ground",
    "PEOPLE_AROUND": "People gathering at the vehicles", "OBJECT_ON_ROAD": "Something left on the road",
    "LEFT_AT_SCENE": "Vehicle left at the impact spot",
}
FRAME_TITLE = {"before": "Before the impact", "impact": "The moment of impact", "after": "After the impact",
               "confirmation": "Local confirmation", "detail": "Closer look", "reference": "Earlier reference"}
HAZARD_TEXT = {"fire": "fire", "smoke": "smoke", "fuel_leak": "fuel leak", "vehicle_overturned": "overturned vehicle",
               "tanker_or_hazmat": "tanker / dangerous goods"}
VEHICLES = ("car", "truck", "bus", "tram")
NUM = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}

LOGO = ('<svg viewBox="0 0 42 46" fill="none" aria-hidden="true"><path d="M21 2 38 12v22L21 44 4 34V12Z" '
        'stroke="currentColor" stroke-width="2"/><path d="m11 15 10 16 10-16M16 14l5 8 5-8" stroke="currentColor" '
        'stroke-width="2"/></svg>')
SHIELD = ('<svg class="shield" viewBox="0 0 32 36" fill="none" aria-hidden="true"><path d="M16 2 30 7v10c0 8.5-6 '
          '14.5-14 17C8 31.5 2 25.5 2 17V7Z" stroke="currentColor" stroke-width="2"/><path d="m10 18 4.5 4.5L23 13" '
          'stroke="currentColor" stroke-width="2"/></svg>')

LABEL_RE = re.compile(r"\b(car|truck|bus|tram|motorcycle|bicycle|person)\s*#(\d+)", re.I)
DECEL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*L/s(?:²|\^2)")
RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s*L/s")
SPEED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*L/s")


def e(s) -> str:
    return html.escape("" if s is None else str(s))


def rel(x) -> str:
    return f"{float(x or 0):+.1f}".replace("-", "−")


def clock(t: dt.datetime) -> str:
    """'01:45:14 UTC+02:00' (time zone names differ between Windows and Linux; the offset does not)."""
    off = t.strftime("%z")
    return t.strftime("%H:%M:%S") + (f" UTC{off[:3]}:{off[3:]}" if off else "")


def in_km_h(text: str) -> str:
    """'Hard brake: car #1 from 3.1 to 0.3 L/s (deceleration 3.3 L/s²)' -> 'Hard brake: car #1 from 28 to 3 km/h
    (deceleration 8.3 m/s²)', with the size of the first road user named (a car if none)."""
    m = LABEL_RE.search(text or "")
    size = TYPICAL_SIZE_M.get(m.group(1).lower(), 2.5) if m else 2.5
    kmh = lambda v: f"{float(v) * size * 3.6:.0f}"  # noqa: E731
    text = DECEL_RE.sub(lambda g: f"{float(g.group(1)) * size:.1f} m/s²", text or "")
    text = RANGE_RE.sub(lambda g: f"{kmh(g.group(1))} to {kmh(g.group(2))} km/h", text)
    return SPEED_RE.sub(lambda g: f"{kmh(g.group(1))} km/h", text)


def _road_users(signals: list) -> dict[str, set]:
    seen: dict[str, set] = {}
    for s in signals:
        for label, tid in LABEL_RE.findall(s.get("description") or ""):
            seen.setdefault(label.lower(), set()).add(tid)
    return seen


def _users_text(users: dict[str, set]) -> str:
    parts = []
    for label in ("car", "truck", "bus", "tram", "motorcycle", "bicycle", "person"):
        n = len(users.get(label, ()))
        if n:
            name = {"person": "pedestrian"}.get(label, label)
            parts.append(f"{n} {name}{'s' if n > 1 else ''}")
    return ", ".join(parts) or "not identified"


WORD_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
COUNT_RE = re.compile(r"\b(two|three|four|five|[2-5])\s+(?:\w+\s+)?(vehicles|cars)\b", re.I)


def _vehicle_count(r: dict) -> Optional[int]:
    """How many vehicles the AI saw ("Two vehicles have collided ..."): the tracker may follow one car under several
    ids around a crash (accident.mp4: #9, #13, #15, #18 for two cars), so its count is not shown as "involved"."""
    for text in (r.get("description"), r.get("evidence")):
        m = COUNT_RE.search(text or "")
        if m:
            return WORD_NUM[m.group(1).lower()]
    return None


def _involved(r: dict, users: dict[str, set]) -> str:
    kind = r.get("incident_type") or ""
    if kind == "two_wheeler_fall":
        return "1 cyclist" if users.get("bicycle") else "1 motorcyclist" if users.get("motorcycle") else "1 rider"
    if kind == "vehicle_vs_pedestrian":
        return "1 vehicle, 1 pedestrian"
    if kind == "vehicle_vs_two_wheeler":
        return "1 vehicle, 1 cyclist / motorcyclist"
    if kind == "single_vehicle":
        return "1 vehicle"
    n = _vehicle_count(r)
    if kind == "vehicle_collision":
        return f"{n} vehicles" if n else "2 or more vehicles"
    return _users_text(users)


def _data_uri(path: Path) -> str:
    try:
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return ""


def _status(v: Optional[dict], live: bool) -> tuple[str, str, str, str]:
    """(css class, title, subtitle, tag)"""
    where = "Live camera" if live else "Test clip"
    if not v or v.get("status") == "pending":
        return "amber", "Possible accident · the AI check is running", where, "AI CHECKING"
    st, by = v.get("status"), v.get("decided_by") or ""
    ops = v.get("opinions") or []
    if st == "verified":
        if by == "both":
            return "", "Accident verified by both AIs", f"Local vision model + Gemini second opinion · {where}", "VERIFIED"
        if by == "gemini" and len(ops) <= 1:
            return "", "Accident verified by the AI (Gemini)", f"Gemini (Google) · {where}", "VERIFIED"
        if by == "gemini":
            return "", "Accident verified by Gemini", f"The local model was not sure; Gemini confirmed · {where}", "VERIFIED"
        return "", "Accident verified by the local AI", f"Local vision model · {where}", "VERIFIED"
    if st == "needs_review":
        return "amber", "Possible accident · the AI is not sure", f"Check the images · {where}", "AI UNSURE"
    if st == "unverified":
        return "amber", "Possible accident · the AI check could not run", f"Kept as an alert · {where}", "UNVERIFIED"
    if st == "rejected":
        return "muted", "Dismissed by the AI: likely a false alarm", where, "REJECTED"
    return "amber", v.get("status_text") or "Possible accident", where, (st or "").upper()


def _headline(r: dict, users: dict[str, set], status: str) -> tuple[str, str]:
    """(h1 html, summary h2 html)"""
    kind = r.get("incident_type") or ""
    if status == "rejected":
        return "Likely a<br><span>false alarm.</span>", "No accident<br>confirmed."
    first, second = {
        "vehicle_vs_pedestrian": ("Pedestrian", "struck."), "vehicle_vs_two_wheeler": ("Two-wheeler", "struck."),
        "two_wheeler_fall": ("Two-wheeler", "fall."), "single_vehicle": ("Single-vehicle", "crash."),
        "debris_or_cargo": ("Debris on", "the road."),
    }.get(kind, ("Road traffic", "accident."))
    if status in ("needs_review", "unverified", "pending", ""):
        first = "Possible " + first[0].lower() + first[1:]
    h1 = f"{e(first)}<br><span>{e(second)}</span>"
    nveh = _vehicle_count(r)
    if kind == "vehicle_collision":
        h2 = f"{NUM.get(nveh, nveh)} vehicles.<br>One collision." if nveh else "Vehicles collided."
    elif kind == "two_wheeler_fall":
        who = "cyclist" if users.get("bicycle") else "motorcyclist" if users.get("motorcycle") else "rider"
        h2 = f"One {who}.<br>One fall."
    elif kind == "vehicle_vs_pedestrian":
        h2 = "A vehicle.<br>A pedestrian."
    else:
        h2 = e((r.get("incident_type_text") or "Possible accident").capitalize()) + "."
    return h1, h2


def write_html(path: Path, rec: dict, folder: Path) -> None:
    inc = rec.get("incident") or {}
    cam = rec.get("camera") or {}
    v = rec.get("verification") or None
    r = (v or {}).get("result") or {}
    status = (v or {}).get("status") or "pending"
    live = bool(cam.get("live"))
    signals = sorted(inc.get("signals") or [], key=lambda s: s.get("event_ts", s.get("ts", 0)))
    users = _road_users(signals)
    gen = dt.datetime.fromisoformat(rec["generated_at"]) if rec.get("generated_at") else dt.datetime.now().astimezone()
    impact_wall = dt.datetime.fromisoformat(rec["impact_time"]) if rec.get("impact_time") else None
    num = int(inc.get("id") or 0)
    cls, st_title, st_sub, st_tag = _status(v, live)
    h1, h2 = _headline(r, users, status)
    source = cam.get("name") or cam.get("id") or "camera"
    src_tag = ("LIVE · " if live else "TEST CLIP · ") + (cam.get("name") if live else cam.get("id", "") + ".mp4")
    when = (impact_wall or gen)

    def at(ts: float) -> str:
        if impact_wall is not None:
            return (impact_wall + dt.timedelta(seconds=ts - float(rec.get("impact_rel_s") or 0))).strftime("%H:%M:%S")
        return f"t = {ts:.1f} s"

    # key frames (embedded) and close-ups
    kfs = (rec.get("media") or {}).get("keyframes") or []
    frames = [k for k in kfs if not k.get("crop")]
    crops = [k for k in kfs if k.get("crop")]
    ordered = frames + crops
    uris = [_data_uri(folder / k["file"]) for k in ordered]
    hero_i = next((i for i, k in enumerate(frames) if k.get("label") == "impact"), 0)
    titles = [FRAME_TITLE.get(k.get("label"), (k.get("label") or "frame").capitalize()) for k in ordered]
    times = [f"{(k.get('label') or '').upper()} · {rel(k.get('rel_t'))} s" for k in ordered]

    def frame_btn(i: int, k: dict) -> str:
        name = titles[i] if k.get("crop") else (k.get("label") or "").capitalize()
        return (f'<button class="frame" data-index="{i}" aria-pressed="{str(i == hero_i).lower()}"><img src="{uris[i]}" '
                f'alt="{e(titles[i])}, {rel(k.get("rel_t"))} seconds"><span><b>{e(name)}</b>'
                f'<em>{rel(k.get("rel_t"))} s</em></span></button>')

    frames_html = "".join(frame_btn(i, k) for i, k in enumerate(frames)) or '<p class="empty">No key frames.</p>'
    crops_html = "".join(frame_btn(len(frames) + j, k) for j, k in enumerate(crops))

    # what the AI saw
    hz = r.get("hazards") if isinstance(r.get("hazards"), dict) else {}
    dangers = [HAZARD_TEXT[k] for k in HAZARD_TEXT if hz.get(k) == "yes"]
    unsure = [HAZARD_TEXT[k] for k in HAZARD_TEXT if hz.get(k) == "unsure"]
    if r.get("incident_type") == "two_wheeler_fall":
        dangers = [d for d in dangers if d != "overturned vehicle"]
        unsure = [d for d in unsure if d != "overturned vehicle"]
    if not hz:
        danger_text = "Not assessed"
    elif dangers:
        danger_text = ", ".join(dangers).capitalize()
    else:
        danger_text = "None confirmed" + (f" · not ruled out: {', '.join(unsure)}" if unsure else "") if unsure else "None seen"
    ind = r.get("indicators") if isinstance(r.get("indicators"), dict) else {}
    description = r.get("description") or ("The AI check is still running." if status == "pending" else
                                           "No description from the AI.")
    sev = r.get("severity_text") or "unknown"
    geo = rec.get("geo")
    geo_text = f"{geo[0]:.5f}, {geo[1]:.5f}" if geo and len(geo) == 2 and geo[0] is not None else "Unknown · no coordinates"
    confirmed_after = (inc.get("confirmed_ts") - inc.get("impact_ts")) if inc.get("confirmed_ts") is not None else None
    details = [
        ("Camera / source", source, ""), ("Location / GPS", geo_text, ""),
        ("Road users involved", _involved(r, users), ""),
        ("Person on the ground", "Yes" if ind.get("person_on_ground") else "No" if ind else "Not assessed",
         "flag" if ind.get("person_on_ground") else ""),
        ("Dangers at the scene", danger_text, "flag" if dangers else ""),
        ("Evidence score", f"{round(float(inc.get('score') or 0) * 100)} / 100", ""),
        ("Impact", impact_wall.strftime("%Y-%m-%d · %H:%M:%S") if impact_wall else f"second {float(inc.get('impact_ts') or 0):.1f} of the clip", ""),
        ("Confirmed after", f"{confirmed_after:.1f} s" if confirmed_after is not None else "—", ""),
    ]
    details_html = "".join(f'<div><dt>{e(a)}</dt><dd{" class=" + chr(34) + c + chr(34) if c else ""}>{e(b)}</dd></div>'
                           for a, b, c in details)

    # the AI's opinions
    ops = (v or {}).get("opinions") or []
    if not ops and v and v.get("result"):
        ops = [{"by": "local", "status": status, "result": r}]
    cards = []
    for o in ops:
        orr = o.get("result") or {}
        who = "Gemini (Google)" if o.get("by") == "gemini" else "Local vision model"
        said = {"yes": ("Accident", "YES"), "no": ("No accident", "NO")}.get(orr.get("accident"), ("Not sure", "UNSURE"))
        if o.get("status") == "unverified":
            said = ("Unavailable", "—")
        conf = orr.get("confidence") if isinstance(orr.get("confidence"), (int, float)) else None
        chips = "".join(f"<span>{e(t)}</span>" for t in (orr.get("indicators_text") or [])[:6])
        cards.append(f'<div class="ai-card"><div class="ai-title"><b>{e(who)}</b><span>{said[1]}</span></div>'
                     f'<strong>{said[0]}</strong>'
                     + (f'<div class="bar"><i style="width:{conf * 100:.0f}%"></i></div><p>Confidence {conf:.0%}'
                        f'{" · " + e(orr.get("evidence")) if orr.get("evidence") else ""}</p>' if conf is not None else
                        f'<p>{e(o.get("error") or orr.get("evidence") or "")}</p>')
                     + (f'<div class="chips">{chips}</div>' if chips else "") + "</div>")
    ai_html = ""
    if cards:
        note = "Two independent AI opinions." if len(cards) > 1 else "One AI opinion."
        ai_html = (f'<section class="ai-section"><div class="section-heading"><h2><small>03</small>AI assessment</h2>'
                   f'<span>{len(cards)} OPINION{"S" if len(cards) > 1 else ""}</span></div><div class="ai-grid">'
                   f'{"".join(cards)}</div><p class="ai-note">{note} The AI only describes what it sees; the decision '
                   f'rules are fixed and documented.</p></section>')

    # why the alarm was raised: every signal, motion values in km/h and m/s²
    items = []
    for s in signals:
        t = s.get("event_ts", s.get("ts", 0.0))
        title = SIGNAL_TITLE.get(s.get("kind"), (s.get("kind") or "").replace("_", " ").capitalize())
        if s.get("inferred"):
            title += " (inferred)"
        items.append(f'<li><time>{e(at(t))}</time><h3>{e(title)}</h3><p>{e(in_km_h(s.get("description") or ""))}</p></li>')
    timeline = "".join(items) or '<li><h3>No signals recorded</h3></li>'

    # integrity: the clip's hash (every file is in manifest.sha256)
    clip = folder / "clip.mp4"
    clip_hash = ""
    if clip.is_file():
        import hashlib
        h = hashlib.sha256()
        with open(clip, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        clip_hash = h.hexdigest()

    js_titles = "[" + ",".join('"' + t.replace('"', "'") + '"' for t in titles) + "]"
    js_times = "[" + ",".join('"' + t + '"' for t in times) + "]"
    hero_uri = uris[hero_i] if uris else ""
    hero_title = titles[hero_i] if titles else "No key frame"
    hero_time = times[hero_i] if times else ""
    footer_right = ("Generated automatically · " + ("live camera" if live else "test clip, an exercise: no emergency "
                                                    "service was alerted"))
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vision Sentinel — Incident report #{num}</title>
<style>
{STYLE.read_text(encoding="utf-8")}</style>
</head>
<body>
<header>
  <div class="brand">{LOGO}<div><strong>VISION<b>SENTINEL</b></strong><small>TRAFFIC INTELLIGENCE</small></div></div>
  <div class="header-tag">INCIDENT INTELLIGENCE <span>/</span> REPORT {num:03d}</div>
  <button class="print" id="print">Print / Save PDF ↗</button>
</header>
<main>
  <div class="crumb"><span>Incident reports &nbsp;/&nbsp; {"Live camera" if live else "Test clip"} &nbsp;/&nbsp; <b>Report #{num}</b></span><span class="preview">{"LIVE CAMERA" if live else "TEST CLIP · EXERCISE"}</span></div>
  <div class="intro"><div><p class="eyebrow">INCIDENT REPORT / {e(when.strftime("%d %B %Y").upper())}</p><h1>{h1}</h1><p class="subtitle">{e(source)} &nbsp;·&nbsp; Generated at {e(clock(gen))}</p></div><div class="number"><small>CASE REFERENCE</small>#{num:03d}</div></div>
  <div class="status {cls}"><span class="status-dot"></span><div><strong>{e(st_title)}</strong><p>{e(st_sub)}</p></div><span class="tag">{e(st_tag)}</span></div>
  <div class="hero">
    <div class="visual"><img id="hero" src="{hero_uri}" alt="{e(hero_title)}"><div class="image-top"><span><i></i>{e(src_tag.upper())}</span><span>EVIDENCE / <b id="frame-index">{hero_i + 1:02d}</b></span></div><div class="image-bottom"><div><p id="frame-time">{e(hero_time)}</p><h2 id="frame-title">{e(hero_title)}</h2></div><button id="enlarge" aria-label="Enlarge selected evidence frame">Expand frame ↗</button></div></div>
    <section class="summary" aria-label="Incident summary"><span class="micro">WHAT CAN BE SEEN</span><h2>{h2}</h2><p>{e(description)}</p><dl><div><dt>Incident type</dt><dd>{e((r.get("incident_type_text") or "not classified yet").capitalize())}</dd></div><div><dt>Estimated severity</dt><dd class="severity">{e(sev.capitalize())}</dd></div><div><dt>Dangers at the scene</dt><dd{' class="severity"' if dangers else ""}>{e(danger_text)}</dd></div></dl></section>
  </div>
  <section class="panel incident-overview"><h2>Incident details</h2><dl class="details">{details_html}</dl></section>
  <div class="layout"><div>
    <section class="section"><div class="section-heading"><h2><small>01</small>Visual evidence</h2><span>{len(frames)} KEY FRAMES</span></div><div class="frames">{frames_html}</div><p class="hint">Select a frame to inspect it in the main view. Times are relative to the estimated impact.</p></section>
    {f'<section class="section"><div class="section-heading"><h2><small>02</small>Closer inspection</h2><span>DETAIL CROPS</span></div><div class="crops">{crops_html}</div></section>' if crops else ""}
    {ai_html}
  </div><aside>
    <section class="panel"><h2>Why the alarm was raised</h2><ol class="timeline">{timeline}</ol><p class="hint">Speeds in km/h and decelerations in m/s² are estimated from typical road-user sizes (within about a third); the detection rules themselves measure in road-user sizes per second.</p></section>
  </aside></div>
  <div class="integrity">{SHIELD}<div><h2>Integrity</h2><p>Every file of this report is listed with its SHA-256 hash in manifest.sha256: any change to the clip, the frames or this report can be detected.</p>{f'<p>clip.mp4</p><span class="hash">{clip_hash}</span>' if clip_hash else ""}</div><span class="tag">SHA-256</span></div>
  <div class="footer"><span>VISION SENTINEL <b>/</b> TRAFFIC INTELLIGENCE</span><span>{e(footer_right)}</span></div>
  <p class="print-note">Generated automatically by VisionSentinel. The AI describes what it sees; fixed rules decide.</p>
</main>
<dialog id="viewer" aria-labelledby="viewer-title"><div class="modal-head"><h2 id="viewer-title">Evidence frame</h2><button id="close" aria-label="Close enlarged frame">Close ×</button></div><img id="viewer-image" alt="Enlarged evidence frame"></dialog>
<script>
const frames=Array.from(document.querySelectorAll('.frame'));
const labels={js_titles};
const times={js_times};
let current={hero_i};
function selectFrame(button){{current=Number(button.dataset.index);document.getElementById('hero').src=button.querySelector('img').src;document.getElementById('hero').alt=button.querySelector('img').alt;document.getElementById('frame-title').textContent=labels[current];document.getElementById('frame-time').textContent=times[current];document.getElementById('frame-index').textContent=String(current+1).padStart(2,'0');frames.forEach(frame=>frame.setAttribute('aria-pressed',String(frame===button)));}}
frames.forEach(button=>button.addEventListener('click',()=>selectFrame(button)));
const viewer=document.getElementById('viewer');
document.getElementById('enlarge').addEventListener('click',()=>{{document.getElementById('viewer-image').src=document.getElementById('hero').src;document.getElementById('viewer-title').textContent=labels[current]+' / '+times[current];viewer.showModal();}});
document.getElementById('close').addEventListener('click',()=>viewer.close());
viewer.addEventListener('click',event=>{{if(event.target===viewer){{const rect=viewer.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)viewer.close();}}}});
document.getElementById('print').addEventListener('click',()=>window.print());
</script>
</body>
</html>
"""
    path.write_text(page, encoding="utf-8")
