"""Community alerts: volunteers near a sure accident are asked to help (sign-up, who gets a push, the help page)."""
import json
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from visionsentinel.community import texts
from visionsentinel.community.alerts import CommunityAlerter
from visionsentinel.community.volunteers import VolunteerRegistry, distance_m
from visionsentinel.config import CommunityConfig
from visionsentinel.server.hub import LiveHub
from visionsentinel.server.web import LiveServer
from visionsentinel.storage.timescale import TimescaleStore
from visionsentinel.config import TimeSeriesConfig

CAM = (45.7003, 21.2336)  # Giroc, Semenic x Trandafirilor
TERMS = "2026-11-14"  # the sign-up terms (18+, own responsibility) every volunteer here accepted
FALL = {"incident_type": "two_wheeler_fall", "injured_person_visible": True, "people_on_road": False,
        "fire_or_smoke": False, "lanes_blocked": True}


def offset(lat, lng, north_m=0.0, east_m=0.0):
    return lat + north_m / 111_320.0, lng + east_m / (111_320.0 * np.cos(np.radians(lat)))


def make(tmp_path, live=True, demo=False, geo=True, **cfg):
    sent, events = [], []
    c = CommunityConfig(store=str(tmp_path / "volunteers.json"), **cfg)
    reg = VolunteerRegistry(tmp_path / "volunteers.json", c.radii_m, c.default_radius_m)
    a = CommunityAlerter(c, reg, "Giroc · Semenic × Trandafirilor roundabout", *(CAM if geo else (None, None)),
                         live=live, demo=demo, public_url="http://192.168.1.38:8080", publish=sent.append,
                         emit=events.append)
    return a, reg, sent, events


def drain(a):
    a.pool.submit(lambda: None).result(timeout=5)


def verified(iid=1, status="verified", result=FALL):
    return {"type": "incident.verified", "ts": 20.0, "incident_id": iid, "status": status, "result": result,
            "description": "A cyclist is lying on the road next to a fallen bicycle."}


def test_registry_rounds_snaps_filters_and_persists(tmp_path):
    reg = VolunteerRegistry(tmp_path / "v.json", [500, 1000, 2000], 1000)
    near = reg.register(terms=TERMS, *offset(*CAM, north_m=300), radius_m=1000, first_aid=True)
    far = reg.register(terms=TERMS, *offset(*CAM, east_m=1500), radius_m=900)  # snapped to the nearest offered radius: 1000
    wide = reg.register(terms=TERMS, *offset(*CAM, east_m=1500), radius_m=2000, lang="en")
    assert far["radius_m"] == 1000 and len(str(near["lat"]).split(".")[1]) <= 3  # ~100 m, not the exact spot
    got = reg.near(*CAM)
    assert [v["id"] for v, _ in got] == [near["id"], wide["id"]]  # nearest first, the 1 km one at 1.5 km left out
    assert 200 < got[0][1] < 400
    with pytest.raises(ValueError):
        reg.register(0, 0, terms=TERMS)
    assert VolunteerRegistry(tmp_path / "v.json", [1000], 1000).count() == 3  # kept on disk
    assert reg.remove(wide["token"]) and not reg.remove("nope") and reg.count() == 2
    assert 1450 < distance_m(*CAM, *offset(*CAM, east_m=1500)) < 1550


def test_a_verified_accident_alerts_the_volunteers_in_range(tmp_path):
    a, reg, sent, events = make(tmp_path)
    near = reg.register(terms=TERMS, *offset(*CAM, north_m=300), radius_m=1000, first_aid=True)
    reg.register(terms=TERMS, *offset(*CAM, east_m=1500), radius_m=1000)
    wide = reg.register(terms=TERMS, *offset(*CAM, east_m=1500), radius_m=2000, lang="en")
    a.on_event({"type": "incident.confirmed", "ts": 14.0, "incident": {"id": 1, "kinds": ["VANISHED_IN_ROAD"]}})
    a.on_event(verified())
    drain(a)
    assert {p["topic"] for p in sent} == {near["topic"], wide["topic"]}
    ro = next(p for p in sent if p["topic"] == near["topic"])
    en = next(p for p in sent if p["topic"] == wide["topic"])
    assert "Ajutor necesar" in ro["title"] and "m de tine" in ro["title"] and ro["priority"] == 5
    assert "biciclist" in ro["message"] and "Se vede o persoană rănită" in ro["message"]
    assert "1.5 km from you" in en["title"] and "cyclist" in en["message"]
    assert ro["click"].startswith("http://192.168.1.38:8080/help/") and f"v={near['id']}" in ro["click"]
    assert {"action": "view", "label": "Sună la 112", "url": "tel:112"} in ro["actions"]
    # no emoji (in the title or as ntfy emoji tags); the first button = directions on foot to the camera
    assert "tags" not in ro and all(ord(ch) < 0x2000 or ch in "ăâîșțĂÂÎȘȚ" for ch in ro["title"] + ro["message"])
    assert [b["label"] for b in ro["actions"]] == ["Traseu", "Ce să fac", "Sună la 112"]
    route = ro["actions"][0]["url"]
    assert route.startswith("https://www.google.com/maps/dir/?api=1&destination=45.70030%2C21.23360")
    assert "travelmode=walking" in route  # 300 m away
    assert en["actions"][0]["label"] == "Directions"
    ev = events[-1]
    assert ev["type"] == "community.alerted" and ev["counts"]["notified"] == 2 and ev["first_aid"] == 1
    a.on_event(verified())  # the same accident again: no second push
    drain(a)
    assert len(sent) == 2


def test_only_accidents_the_ai_verified_alert_anyone(tmp_path):
    """The AI alone decides (13 Nov: the operator's confirm / dismiss buttons were removed)."""
    a, reg, sent, events = make(tmp_path)
    reg.register(terms=TERMS, *offset(*CAM, north_m=100))
    a.on_event(verified(status="needs_review", result={**FALL, "accident": "uncertain"}))
    a.on_event(verified(iid=2, status="unverified", result={}))
    a.on_event(verified(iid=3, status="rejected", result={**FALL, "accident": "no"}))
    drain(a)
    assert not sent and not events  # the AI was not sure / not available / said no: nobody is sent to it
    assert not hasattr(a, "on_review") and not hasattr(a, "cancel")
    a.on_event(verified(iid=4))
    drain(a)
    assert len(sent) == 1 and events[-1]["source"] == "ai"


def test_test_clips_alert_nobody_unless_it_is_a_demo(tmp_path):
    a, reg, sent, _ = make(tmp_path / "a", live=False, geo=False)
    reg.register(terms=TERMS, *CAM)
    a.on_event(verified())
    drain(a)
    assert not sent and not a.active
    d, reg2, sent2, _ = make(tmp_path / "b", live=False, demo=True, geo=False)
    jury = reg2.register(terms=TERMS, *offset(45.7537, 21.2257, north_m=400))  # at the venue
    reg2.register(terms=TERMS, *CAM, lang="en")  # far away from the demo place: a demo alerts everyone anyway
    d.on_event(verified())
    drain(d)
    assert len(sent2) == 2 and all(p["title"].startswith("[DEMO") for p in sent2)
    # a clip has no real place: it is shown at community.demo_place, so distance, map and directions still work
    ro = next(p for p in sent2 if p["topic"] == jury["topic"])
    near = texts.distance_text(distance_m(45.7537, 21.2257, jury["lat"], jury["lng"]))  # ~350 m (kept to ~100 m)
    assert f"{near} de tine" in ro["title"] and ro["message"].startswith("Timișoara, city centre (demo).")
    assert "6.0 km from you" in next(p for p in sent2 if p["topic"] != jury["topic"])["title"]
    info = d.help_info(d.by_incident[1], "ro", jury["id"])
    assert info["lat"] == 45.7537 and "destination=45.75370%2C21.22570" in info["route_url"] and info["demo"]
    assert info["distance_text"] == near and info["inside_radius"]
    live, reg3, _, _ = make(tmp_path / "c", live=False, demo=True)  # a clip with the camera's own lat / lng
    assert (live.lat, live.lng) == CAM


def test_help_page_content_and_answers(tmp_path):
    a, reg, sent, events = make(tmp_path)
    v = reg.register(terms=TERMS, *offset(*CAM, north_m=200))
    a.on_event(verified())
    drain(a)
    token = a.by_incident[1]
    info = a.help_info(token, "ro")
    assert info["maps_url"] == "https://www.google.com/maps/search/?api=1&query=45.70030%2C21.23360"
    assert info["waze_url"] == "https://waze.com/ul?ll=45.70030%2C21.23360&navigate=yes"
    assert info["distance_m"] is None and "travelmode" not in info["route_url"]  # who opened it is not known
    mine = a.help_info(token, "ro", v["id"])  # opened from this volunteer's push: their distance, on foot
    assert mine["distance_text"] == "200 m" and mine["inside_radius"] and "travelmode=walking" in mine["route_url"]
    assert v["lat"] not in mine.values() and v["lng"] not in mine.values()  # never their place
    assert info["what"].startswith("Un biciclist") and "persoană rănită" in info["what"]
    assert info["steps"][0].startswith("Siguranța ta") and any("casca" in s for s in info["steps"])
    assert any("Sună la 112" in s for s in info["steps"]) and not info["dispatch_connected"]
    assert "GPS 45.70030, 21.23360" in info["call_text"]
    en = a.help_info(token, "en")
    assert en["steps"][0].startswith("Your own safety") and "helmet" in " ".join(en["steps"])
    assert a.respond(token, "going", v["id"])["going"] == 1
    c = a.respond(token, "arrived", v["id"])  # the same volunteer: the last answer counts
    assert c == {"notified": 1, "going": 0, "arrived": 1, "declined": 0}
    assert a.respond(token, "dancing", v["id"]) is None and a.respond("nope", "going", "x") is None
    assert events[-1]["type"] == "community.response" and events[-1]["counts"]["arrived"] == 1


def test_steps_are_written_in_advance_per_kind():
    fire = texts.steps({"incident_type": "vehicle_collision", "fire_or_smoke": True}, "en", False)
    assert any("Smoke or fire" in s for s in fire) and not any("switch off the engines" in s for s in fire)
    car = texts.steps({"incident_type": "vehicle_collision"}, "ro", True)
    assert any("Dispeceratul a fost anunțat" in s for s in car) and any("motorul" in s for s in car)
    assert texts.what_happened({"incident_type": "made_up"}, "en") == "A road accident."


def test_a_volunteer_is_not_flooded(tmp_path):
    a, reg, sent, _ = make(tmp_path, max_alerts_per_10min=1)
    reg.register(terms=TERMS, *offset(*CAM, north_m=100))
    a.on_event(verified(iid=1))
    a.on_event(verified(iid=2))
    drain(a)
    assert len(sent) == 1


def test_a_demo_alerts_on_every_run(tmp_path):
    """The limit protects real volunteers; a demonstration replayed for the jury must ring every time (13 Nov: the
    4th run in 10 minutes rang nobody)."""
    reg = None
    for run in range(5):  # five runs of the same clip, one after another (the registry is kept on disk)
        d, reg, sent, _ = make(tmp_path, live=False, demo=True, geo=False, max_alerts_per_10min=3)
        if run == 0:
            reg.register(45.7537, 21.2257, terms=TERMS)
        d.on_event(verified())
        drain(d)
        assert len(sent) == 1, run


def test_web_routes_are_public_and_the_qr_code_reads_back(tmp_path):
    a, reg, sent, _ = make(tmp_path)
    hub = LiveHub({"id": "giroc_cam04", "name": "Giroc"})
    hub.community = a
    srv = LiveServer(hub, "127.0.0.1", 0, operator_password="s3cret").start()  # the operator lock must not apply
    base = f"http://127.0.0.1:{srv.port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        with urllib.request.urlopen(base + "/volunteer", timeout=5) as r:
            assert r.status == 200 and b"/api/volunteers" in r.read()
        with urllib.request.urlopen(base + "/join", timeout=5) as r:  # the QR code full screen, for the presentation
            assert r.status == 200 and b"/qr/volunteer.png" in r.read()
        code, reg_ans = post("/api/volunteers", {"lat": CAM[0], "lng": CAM[1], "radius_m": 500, "first_aid": True,
                                                 "accept_terms": True})
        assert code == 200 and reg_ans["topic"].startswith("vs-") and reg_ans["subscribe_url"].endswith(reg_ans["topic"])
        assert reg_ans["app_url"].startswith("ntfy://ntfy.sh/")
        assert post("/api/volunteers", {"lat": 999, "lng": 0, "accept_terms": True})[0] == 400
        assert post("/api/volunteers/test", {"token": reg_ans["token"]})[0] == 200 and sent[-1]["topic"] == reg_ans["topic"]
        status = json.loads(urllib.request.urlopen(base + "/api/community", timeout=5).read())
        assert status["volunteers"] == 1 and status["volunteer_url"] == "http://192.168.1.38:8080/volunteer"
        png = urllib.request.urlopen(base + "/qr/volunteer.png", timeout=5).read()
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert cv2.QRCodeDetector().detectAndDecode(img)[0] == "http://192.168.1.38:8080/volunteer"

        a.on_event(verified())
        drain(a)
        token = a.by_incident[1]
        with urllib.request.urlopen(base + f"/help/{token}", timeout=5) as r:
            assert b"/respond" in r.read()
        info = json.loads(urllib.request.urlopen(base + f"/api/help/{token}?lang=en", timeout=5).read())
        assert info["what"].startswith("A cyclist") and info["counts"]["notified"] == 1
        vid = a.cases[token]["recipients"][0]["id"]
        info = json.loads(urllib.request.urlopen(base + f"/api/help/{token}?lang=en&v={vid}", timeout=5).read())
        assert info["distance_text"] == "100 m" and info["route_url"].startswith("https://www.google.com/maps/dir/")
        with urllib.request.urlopen(base + "/static/minimap.js", timeout=5) as r:
            assert b"tile.openstreetmap.org" in r.read()
        code, ans = post(f"/api/help/{token}/respond", {"status": "going", "who": "v1"})
        assert code == 200 and ans["counts"]["going"] == 1
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/help/unknown", timeout=5)
        assert post("/api/volunteers/unsubscribe", {"token": reg_ans["token"]})[0] == 200 and reg.count() == 0
    finally:
        srv.stop()


def test_volunteer_counts_reach_the_dashboard_and_tiger(tmp_path):
    hub = LiveHub({"id": "g", "name": "G"})
    hub.publish_event({"type": "incident.confirmed", "ts": 6.0, "incident": {
        "id": 1, "state": "confirmed", "score": 0.9, "impact_ts": 3.0, "confirmed_ts": 6.0, "signals": [],
        "tracks": [], "inferred": False, "location": [1, 1]}})
    counts = {"notified": 3, "going": 1, "arrived": 0, "declined": 0}
    hub.publish_event({"type": "community.alerted", "ts": 9.0, "incident_id": 1, "counts": counts, "demo": True})
    assert hub.incidents[1]["community"]["counts"] == counts and hub.incidents[1]["community"]["demo"]

    rows = []
    s = TimescaleStore(TimeSeriesConfig(url="x"), "x", "g", time0=time.time(), live=True, connect=lambda u: None)
    s._put = lambda kind, row: rows.append((kind, row))
    s.on_event({"type": "community.response", "ts": 10.0, "incident_id": 1, "status": "going", "counts": counts})
    assert rows and rows[0][0] == "volunteers" and rows[0][1][:3] == (3, 1, 0)
