"""Stage 2: key frames, verification with the local model, the incident dossier, the send queue."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from visionsentinel.config import ChannelConfig, DispatchConfig, Settings, VerifierConfig
from visionsentinel.dispatch.outbox import Outbox, build_message
from visionsentinel.incidents.dossier import DossierWriter, sha256_file
from visionsentinel.incidents.keyframes import select_keyframes
from visionsentinel.incidents.manager import IncidentManager
from visionsentinel.ingest.buffer import FrameRingBuffer
from visionsentinel.verify.vlm import SCHEMA, OllamaVerifier

from fakes import FakeOllama, FakeWebhook
from synth import FPS, H, W, Scene, quality
from test_events import crash_scene

YES = {"accident": "yes", "confidence": 0.9, "incident_type": "vehicle_collision", "vehicles_involved": 2,
       "people_on_road": False, "injured_person_visible": False, "fire_or_smoke": False, "lanes_blocked": True,
       "severity": "moderate", "visibility_problems": [], "evidence": "Two cars collided in the intersection.",
       "description": "Two cars collided in the intersection and are blocking a lane."}


def render(dets, bird=False) -> np.ndarray:
    img = np.full((H, W, 3), 110, np.uint8)
    for k in range(0, W, 80):
        cv2.line(img, (k, 0), (k, H), (150, 150, 150), 2)
    for d in dets:
        x1, y1, x2, y2 = d.xyxy.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 200), -1)
    if bird:
        cv2.ellipse(img, (640, 360), (300, 180), 0, 0, 360, (30, 30, 30), -1)
    return img


def crash_run(hide=None, bird_at=None):
    """Runs the synthetic collision scene and fills a ring buffer with rendered frames."""
    dets_at, vis_at = crash_scene(hide)
    sc = Scene()
    buf = FrameRingBuffer(30)
    for i in range(int(9.0 * FPS)):
        ts = i / FPS
        dets = dets_at(ts)
        vf = (lambda b, ts=ts: vis_at(ts, b))
        sc.tracker.update(dets, ts, vf, frame_size=(W, H))
        evs = sc.engine.update(ts, sc.tracker, quality(ts, vf))
        sc.events += evs
        bird = bird_at is not None and bird_at[0] <= ts < bird_at[1]
        boxes = {t.id: tuple(map(float, t.last_xyxy)) for t in sc.tracker.confirmed() if t.last_seen == ts}
        buf.push(ts, render(dets, bird), visibility=0.3 if bird else 1.0, occluded=0.4 if bird else 0.0,
                 boxes=boxes)
    return sc, buf


@pytest.fixture
def ollama_yes():
    srv = FakeOllama(YES)
    yield srv
    srv.close()


def test_keyframes_skip_the_bird(tmp_path):
    sc, buf = crash_run(bird_at=(2.85, 3.2))
    inc = sc.confirmed()[0].to_dict()
    kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    labels = [k.label for k in kfs]
    assert "before" in labels and "impact" in labels and "after" in labels and "detail" in labels
    impact = next(k for k in kfs if k.label == "impact")
    assert impact.visibility > 0.9, "the impact frame must be picked before/after the bird, not with it"
    assert all(k.region is not None for k in kfs)


def test_vlm_request_and_verified(ollama_yes):
    sc, buf = crash_run()
    inc = sc.confirmed()[0].to_dict()
    kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    v = OllamaVerifier(VerifierConfig(url=ollama_yes.url)).verify(kfs, inc)
    assert v.status == "verified", v
    body = ollama_yes.requests[-1]
    assert body["format"] == SCHEMA and body["think"] is False and body["options"]["temperature"] == 0
    assert len(body["messages"][1]["images"]) == min(len(kfs), VerifierConfig().max_images)
    assert v.result["description"].startswith("Two cars")
    assert v.result["incident_type_text"] == "collision between vehicles" and v.result["severity_text"] == "moderate"


@pytest.mark.parametrize("reply,score,expected", [
    ({**YES, "accident": "no", "confidence": 0.9}, 0.80, "needs_review"),  # by default the AI never dismisses
    ({**YES, "accident": "no", "confidence": 0.9}, 0.97, "needs_review"),  # huge local score: a human decides
    ({**YES, "accident": "uncertain", "confidence": 0.5}, 0.80, "needs_review"),
    ({**YES, "accident": "yes", "confidence": 85}, 0.80, "verified"),  # 0-100 confidence normalized
    ("not sure, maybe", 0.80, "needs_review"),  # an answer without JSON
])
def test_vlm_decisions(reply, score, expected):
    srv = FakeOllama(reply)
    try:
        sc, buf = crash_run()
        inc = {**sc.confirmed()[0].to_dict(), "score": score}
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        assert OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc).status == expected
    finally:
        srv.close()


def test_vlm_unavailable_or_model_missing():
    sc, buf = crash_run()
    inc = sc.confirmed()[0].to_dict()
    kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    v = OllamaVerifier(VerifierConfig(url="http://127.0.0.1:9", timeout_s=2)).verify(kfs, inc)
    assert v.status == "unverified" and "Ollama" in v.error
    srv = FakeOllama(YES, models=["llama3:8b"])
    try:
        v = OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc)
        assert v.status == "unverified" and "ollama pull" in v.error
    finally:
        srv.close()


def test_dossier_files_and_integrity(tmp_path, ollama_yes):
    sc, buf = crash_run()
    inc = sc.confirmed()[0].to_dict()
    frames = buf.window(0, 99)
    kfs = select_keyframes(frames, inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    ver = OllamaVerifier(VerifierConfig(url=ollama_yes.url)).verify(kfs, inc)
    s = Settings()
    s.camera.id, s.camera.name, s.camera.lat, s.camera.lng = "test", "Test camera, Timișoara", 45.75, 21.23
    folder = DossierWriter(tmp_path, s.camera, source_is_live=False).write(inc, frames, kfs, ver)

    assert (folder / "clip.mp4").stat().st_size > 1000
    assert len(list((folder / "keyframes").glob("*.jpg"))) == len(kfs)
    rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
    assert rec["verification"]["status"] == "verified" and rec["incident"]["id"] == inc["id"]
    assert (folder / "report.pdf").read_bytes()[:4] == b"%PDF"
    # the web report (the team's template): self-contained, the verdict, the frames embedded, speeds in km/h
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "Incident report #" in page and "Accident verified by the local AI" in page
    assert page.count('src="data:image/jpeg;base64,') >= len(kfs)
    assert "L/s" not in re.sub(r'data:image/jpeg;base64,[^"]+', "", page) and "km/h" in page
    assert "manifest.sha256" in page and "report.html" in (folder / "manifest.sha256").read_text()
    cap = ET.parse(folder / "alert.cap.xml").getroot()
    ns = {"c": "urn:oasis:names:tc:emergency:cap:1.2"}
    assert cap.find("c:status", ns).text == "Exercise"  # a test clip, not a real alert
    assert cap.find("c:info/c:language", ns).text == "en-US"
    assert cap.find("c:info/c:certainty", ns).text == "Observed"
    assert cap.find("c:info/c:area/c:circle", ns).text.startswith("45.75")
    for line in (folder / "manifest.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha256_file(folder / name) == digest


def test_outbox_survives_no_internet(tmp_path):
    hook = FakeWebhook(fail_first=2)
    try:
        cfg = DispatchConfig(channels=[ChannelConfig(type="webhook", url=hook.url)], retry_s=0.0)
        folder = tmp_path / "inc1"
        folder.mkdir()
        msg = {"id": "inc1", "status": "verified", "title": "ACCIDENT", "text": "test", "image": None}
        ob = Outbox(tmp_path / "outbox", cfg, start=False)
        ob.enqueue(msg, folder)
        assert ob.flush_once() == 0 and ob.pending_count() == 1  # "no internet"
        # the program restarts: the alert is still on disk
        ob2 = Outbox(tmp_path / "outbox", cfg, start=False)
        assert ob2.pending_count() == 1
        ob2.flush_once()
        assert ob2.flush_once() == 1 and ob2.pending_count() == 0
        assert len(hook.received) == 1
    finally:
        hook.close()


def test_manager_end_to_end(tmp_path, ollama_yes):
    hook = FakeWebhook()
    try:
        s = Settings()
        s.verifier.url = ollama_yes.url
        s.dossier.post_s = 2.0
        s.dispatch = DispatchConfig(channels=[ChannelConfig(type="webhook", url=hook.url)])
        dets_at, vis_at = crash_scene()
        sc = Scene()
        buf = FrameRingBuffer(30)
        outbox = Outbox(tmp_path / "outbox", s.dispatch, start=False)
        mgr = IncidentManager(s, sc.engine, buf, tmp_path / "incidents", live=False,
                              verifier=OllamaVerifier(s.verifier), outbox=outbox)
        events = []
        for i in range(int(9.0 * FPS)):
            ts = i / FPS
            dets = dets_at(ts)
            sc.tracker.update(dets, ts, None, frame_size=(W, H))
            evs = sc.engine.update(ts, sc.tracker, quality(ts))
            boxes = {t.id: tuple(map(float, t.last_xyxy)) for t in sc.tracker.confirmed() if t.last_seen == ts}
            buf.push(ts, render(dets), boxes=boxes)
            mgr.on_events(evs, ts)
            mgr.tick(ts)
            events += mgr.poll()
        events += mgr.finish(9.0)
        ver = [e for e in events if e["type"] == "incident.verified"]
        assert len(ver) == 1 and ver[0]["status"] == "verified" and ver[0]["queued"]
        assert Path(ver[0]["folder"], "report.pdf").exists()
        assert ver[0]["status_text"] == "Verified by AI" and ver[0]["description"].startswith("Two cars")
        assert sc.engine.incidents[0].verification == "verified"
        assert outbox.flush_once() == 1 and len(hook.received) == 1
        payload = hook.received[0]
        assert b"ACCIDENT" in payload
    finally:
        hook.close()


def test_build_message(tmp_path):
    rec = {"camera": {"id": "c", "name": "CAM_04 Giroc"}, "geo": [45.7, 21.23], "impact_time": None,
           "incident": {"id": 1, "score": 0.91, "impact_ts": 11.5, "inferred": True},
           "verification": {"status": "verified", "status_text": "Verified by AI",
                            "result": {"description": "A cyclist fell.", "severity_text": "moderate",
                                       "incident_type_text": "cyclist/motorcyclist fall"}},
           "media": {"keyframes": [{"file": "keyframes/03_after_p0.8s.jpg", "label": "after", "crop": False}]}}
    m = build_message(rec, tmp_path)
    assert m["title"].startswith("ACCIDENT") and "A cyclist fell." in m["text"] and "occlusion" in m["text"]
    assert "maps.google.com" in m["text"] and m["image"] == "keyframes/03_after_p0.8s.jpg"


def test_vlm_fallback_when_server_rejects_schema():
    """An Ollama that rejects the JSON schema (400) must still work with plain format=json."""
    from fakes import _OllamaHandler

    class Picky(FakeOllama):
        pass

    srv = Picky(YES)
    orig = _OllamaHandler.do_POST

    def do_post(self):
        import json as _j
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        body = _j.loads(raw or b"{}")
        if self.path == "/api/chat" and (isinstance(body.get("format"), dict) or "think" in body):
            msg = b'{"error":"invalid format or think option"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        self.rfile = __import__("io").BytesIO(raw)
        self.headers.replace_header("Content-Length", str(len(raw)))
        orig(self)

    _OllamaHandler.do_POST = do_post
    try:
        sc, buf = crash_run()
        inc = sc.confirmed()[0].to_dict()
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        v = OllamaVerifier(VerifierConfig(url=srv.url))
        r1 = v.verify(kfs, inc)
        assert r1.status == "verified", r1.error
        assert v.notes and "plain json format" in " ".join(v.notes)
        assert v.verify(kfs, inc).status == "verified"  # the second time works directly
    finally:
        _OllamaHandler.do_POST = orig
        srv.close()


def test_no_think_flag_for_models_without_thinking():
    """If Ollama says the model does not "think", we do not send `think` (some versions answer 400)."""
    srv = FakeOllama(YES)
    srv.capabilities = ["completion", "vision"]
    try:
        sc, buf = crash_run()
        inc = sc.confirmed()[0].to_dict()
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        v = OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc)
        assert v.status == "verified" and "think" not in srv.requests[-1]
        assert v.attempts and v.attempts[0].startswith("full request: HTTP 200")
    finally:
        srv.close()


def test_auto_prefers_instruct_model():
    srv = FakeOllama(YES, models=["qwen3-vl:4b", "llama3:8b", "qwen3-vl:4b-instruct"])
    try:
        v = OllamaVerifier(VerifierConfig(url=srv.url))
        ok, msg = v.available()
        assert ok and v.model == "qwen3-vl:4b-instruct"
        sc, buf = crash_run()
        inc = sc.confirmed()[0].to_dict()
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        assert v.verify(kfs, inc).model == "qwen3-vl:4b-instruct"
        assert srv.requests[-1]["model"] == "qwen3-vl:4b-instruct"
    finally:
        srv.close()
    # an explicitly named model that is not installed is reported with the pull command
    srv = FakeOllama(YES, models=["qwen3-vl:4b"])
    try:
        ok, msg = OllamaVerifier(VerifierConfig(url=srv.url, model="qwen3-vl:8b-instruct")).available()
        assert not ok and "ollama pull qwen3-vl:8b-instruct" in msg
    finally:
        srv.close()


def test_thinking_only_answer_is_retried_then_reviewed():
    """A thinking model that spends its budget reasoning: one retry with a larger budget; if it still
    writes no answer, the incident goes to a human (needs_review) with a hint to install an instruct model."""
    sc, buf = crash_run()
    inc = sc.confirmed()[0].to_dict()
    kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    srv = FakeOllama(YES, models=["qwen3-vl:4b"])
    srv.capabilities = ["completion", "vision", "thinking"]
    srv.thinking_replies = 1
    try:
        v = OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc)
        assert v.status == "verified", v.error
        assert srv.requests[-1]["options"]["num_predict"] == VerifierConfig().thinking_num_predict
        assert any(a.startswith("thinking model, larger budget") for a in v.attempts)
        srv.thinking_replies = 2
        v = OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc)
        assert v.status == "needs_review" and "instruct" in v.error
        assert v.status_text == "AI unsure: check the images"
    finally:
        srv.close()


INDICATORS_NONE = {k: False for k in __import__("visionsentinel.verify.vlm", fromlist=["INDICATORS"]).INDICATORS}


@pytest.mark.parametrize("indicators,expected", [
    (None, "verified"),  # an answer without the indicator list (simplified request): trust the verdict
    ({}, "needs_review"),  # "yes" but nothing visible to point at: a human decides
    ({"vehicles_touching": True}, "needs_review"),  # touching alone: could be parking bumper to bumper
    ({"vehicles_touching": True, "people_helping": True}, "verified"),
    ({"visible_damage": True}, "verified"),
    ({"person_on_ground": True}, "verified"),
])
def test_yes_needs_visible_evidence(indicators, expected):
    from visionsentinel.verify.vlm import decide, normalize
    r = {**YES}
    if indicators is not None:
        r["indicators"] = {**INDICATORS_NONE, **indicators}
    assert decide(normalize(r), 0.8, VerifierConfig()) == expected


def test_prompt_has_scene_reference_and_blur_warning():
    from visionsentinel.incidents.keyframes import Keyframe
    from visionsentinel.verify.vlm import build_prompt, limit_keyframes
    img = np.zeros((90, 160, 3), np.uint8)
    kfs = [Keyframe("reference", -15.2, 1.0, img, 1.0), Keyframe("before", -2.0, 14.0, img, 1.0),
           Keyframe("before", -0.7, 15.3, img, 1.0), Keyframe("impact", 0.0, 16.0, img, 1.0),
           Keyframe("after", 0.8, 16.8, img, 1.0), Keyframe("after", 2.5, 18.5, img, 1.0),
           Keyframe("detail", 0.0, 16.0, img, 1.0, is_crop=True, zoom=4.0),
           Keyframe("detail", 0.8, 16.8, img, 1.0, is_crop=True, zoom=1.5)]
    kept = limit_keyframes(kfs, 6)
    assert len(kept) == 6 and kept[0].label == "reference" and sum(k.is_crop for k in kept) == 2
    p = build_prompt(kept, {"inferred": False}, scene="A roundabout with parking on the right.")
    assert p.startswith("About this camera: A roundabout") and "15 s earlier" in p
    assert "magnified 4.0x - heavily magnified" in p and "most of its alerts are normal traffic" in p


def test_cut_off_ai_answer_is_repaired_but_cannot_dismiss_the_alert():
    """A small model's answer cut off after the checklist ("no", confidence 1.0): read it, but a broken answer alone
    never dismisses an alert - a human decides."""
    cut = ('{"accident": "no", "confidence": 1.0, "indicators": {"vehicles_touching": false, "visible_damage": false, '
           '"debris_on_road": false, "vehicle_unusual_position": false, "person_on_ground": false, '
           '"fallen_two_wheeler": false, "people_helping": false, "smoke_or_fire": false')
    srv = FakeOllama(cut)
    try:
        sc, buf = crash_run()
        inc = {**sc.confirmed()[0].to_dict(), "score": 0.78}
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        v = OllamaVerifier(VerifierConfig(url=srv.url)).verify(kfs, inc)
        assert v.status == "needs_review" and v.result["accident"] == "no" and v.result["answer_repaired"]
        assert "repaired" in v.error
    finally:
        srv.close()


def test_repair_json_cases():
    from visionsentinel.verify.vlm import parse_json
    assert parse_json('{"accident": "yes" "confidence": 0.8,}') == {"accident": "yes", "confidence": 0.8,
                                                                  "_repaired": True}
    assert parse_json('{"accident": "yes", "confidence": 0.8, "description": "Two cars hi')["description"] == "Two cars hi"
    assert parse_json('{"accident": "no", "indicators": {"visible_damage": False, "debr')["indicators"] == {
        "visible_damage": False}
    assert parse_json('{"accident": "yes", "confidence": 0.9}') == {"accident": "yes", "confidence": 0.9}


def test_vlm_can_dismiss_only_when_allowed():
    srv = FakeOllama({**YES, "accident": "no", "confidence": 0.9})
    try:
        sc, buf = crash_run()
        inc = {**sc.confirmed()[0].to_dict(), "score": 0.80}
        kfs = select_keyframes(buf.window(0, 99), inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                               tuple(inc["location"]), buf.size)
        assert OllamaVerifier(VerifierConfig(url=srv.url, can_dismiss=True)).verify(kfs, inc).status == "rejected"
        inc["score"] = 0.97  # a huge local score: even a trusted model does not bury it alone
        assert OllamaVerifier(VerifierConfig(url=srv.url, can_dismiss=True)).verify(kfs, inc).status == "needs_review"
    finally:
        srv.close()


def test_close_up_is_a_close_up():
    """The detail crop covers at most ~half the picture, even if the involved cars crossed the whole frame."""
    from visionsentinel.incidents.keyframes import incident_region

    class F:
        def __init__(self, boxes):
            self.boxes = boxes
    frames = [F({1: (0, 300, 200, 420)}), F({1: (1000, 300, 1270, 420)}), F({2: (500, 600, 700, 715)})]
    x1, y1, x2, y2 = incident_region(frames, {1, 2}, (100.0, 420.0), (1280, 720))
    assert x2 - x1 <= 0.56 * 1280 and y2 - y1 <= 0.56 * 720 and x1 <= 100 <= x2 and y1 <= 420 <= y2


def test_prompt_states_who_was_measured():
    """A cyclist who fell alone: the prompt says no vehicle took part, so the model should not invent "hit by a van"."""
    from visionsentinel.verify.vlm import measured_facts
    fall = {"kinds": ["COLLISION", "OBJECT_ON_ROAD", "VANISHED_IN_ROAD"], "confirmed_ts": 14.8, "signals": [
        {"kind": "VANISHED_IN_ROAD", "ts": 12.3, "description": "Person #16 was doing 2.4 L/s and vanished in the road"},
        {"kind": "COLLISION", "ts": 12.6, "description": "Contact between bicycle #15 and bicycle #20 (closing at 5 L/s)"},
        {"kind": "OBJECT_ON_ROAD", "ts": 14.3, "description": "Where person #16 vanished: it did not reappear"},
        {"kind": "COLLISION", "ts": 22.0, "description": "Contact between person #34 and car #36 (later, elsewhere)"}]}
    text = " ".join(measured_facts(fall))
    assert "No car, van, truck or bus" in text and "fall" in text and "car #36" not in text
    crash = {"kinds": ["COLLISION", "HARD_BRAKE"], "signals": [
        {"kind": "HARD_BRAKE", "ts": 5.0, "description": "Car #11 braked hard"},
        {"kind": "COLLISION", "ts": 5.1, "description": "Contact between car #11 and truck #4"}]}
    text = " ".join(measured_facts(crash))
    assert "No car" not in text and "a car and a truck" in text


def test_one_bicycle_followed_twice_is_not_a_contact_and_filler_is_dropped():
    from visionsentinel.verify.vlm import clean_description, measured_facts, normalize
    twin = {"kinds": ["COLLISION", "VANISHED_IN_ROAD"], "signals": [
        {"kind": "VANISHED_IN_ROAD", "ts": 12.58, "description": "Bicycle #15 was doing 3.0 L/s and vanished"},
        {"kind": "COLLISION", "ts": 12.58, "description": "Contact between bicycle #15 and bicycle #20"},
        {"kind": "VANISHED_IN_ROAD", "ts": 12.78, "description": "Bicycle #20 was doing 3.0 L/s and vanished"}]}
    text = " ".join(measured_facts(twin))
    assert "No contact" in text and "bicycles" not in text
    assert clean_description("A cyclist fell. No visible smoke or fire. No other vehicles are involved.") == \
        "A cyclist fell. No other vehicles are involved."
    assert clean_description("A cyclist fell. The scene is clear of debris or smoke.") == "A cyclist fell."
    # the solo cyclist fall, Qwen 4B on 14 Nov: its own "two_wheeler_fall", yet a van and an SUV "showing contact"
    solo = normalize({"accident": "yes", "confidence": 0.9, "incident_type": "two_wheeler_fall",
                      "indicators": {"vehicles_touching": True, "fallen_two_wheeler": True, "person_on_ground": True},
                      "description": "A cyclist has fallen and is lying on the road next to a fallen bicycle. A white "
                                     "van and a black SUV are nearby, showing signs of contact and damage. No other "
                                     "road users are involved."})
    assert solo["description"] == ("A cyclist has fallen and is lying on the road next to a fallen bicycle. "
                                   "No other road users are involved.")
    assert "vehicles touching" not in solo["indicators_text"] and "fallen bicycle/motorcycle" in solo["indicators_text"]
    hit = normalize({"accident": "yes", "confidence": 0.9, "incident_type": "vehicle_vs_two_wheeler",
                     "description": "A white van hit a cyclist."})
    assert hit["description"] == "A white van hit a cyclist."  # a real collision keeps its vehicles
    assert normalize({"accident": "no", "confidence": 0.9, "description": "No accident is visible."})[
        "description"] == "No accident is visible."


def test_the_report_shows_speeds_in_km_h():
    """The rules measure in road-user sizes per second (L/s); the report converts with a typical size per kind."""
    from visionsentinel.incidents.report_html import _involved, in_km_h
    assert in_km_h("Hard brake: car #1 from 3.1 to 0.3 L/s (deceleration 3.3 L/s²)") == \
        "Hard brake: car #1 from 28 to 3 km/h (deceleration 8.2 m/s²)"
    assert in_km_h("Person #466 was doing 2.2 L/s and vanished") == "Person #466 was doing 7 km/h and vanished"
    # accident.mp4: the tracker followed the two cars as #9, #13, #15, #18; the AI counted two
    users = {"car": {"9", "13", "15", "18"}}
    assert _involved({"incident_type": "vehicle_collision", "description": "Two vehicles have collided."}, users) == \
        "2 vehicles"
    assert _involved({"incident_type": "two_wheeler_fall"}, {"bicycle": {"15", "21"}, "person": {"18"}}) == "1 cyclist"
