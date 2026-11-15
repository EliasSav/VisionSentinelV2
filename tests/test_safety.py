"""Volunteers are never sent into danger (a jury member's question): who is called depends on what the AI sees.

fire / a leak / a tanker -> nobody is called, the volunteers in range are told to keep away; serious injuries, smoke,
an overturned vehicle or a fire / leak / tanker the AI could not rule out -> only first-aid certificate holders (a
fallen bicycle is never an "overturned vehicle"; a danger the local AI reports is double-checked by Gemini);
only people who accepted the sign-up terms are ever called; enough "on my way" -> the others need not come; a new
danger seen in a later look -> STOP to everyone who was called.
"""
import json

import pytest

from visionsentinel.community import safety, texts
from visionsentinel.community.alerts import CommunityAlerter
from visionsentinel.community.volunteers import VolunteerRegistry
from visionsentinel.config import CommunityConfig
from visionsentinel.verify.vlm import HAZARDS, Verification, normalize

from test_community import CAM, TERMS, drain, offset
from test_reports_first import make as make_manager, run_scene, wait_for

CRASH = {"incident_type": "vehicle_collision", "severity": "moderate", "injured_person_visible": False,
         "fire_or_smoke": False, "hazards": {k: "no" for k in HAZARDS}}


def with_hazards(**hz):
    return {**CRASH, "hazards": {**CRASH["hazards"], **hz}}


def make(tmp_path, **cfg):
    sent, events = [], []
    c = CommunityConfig(store=str(tmp_path / "volunteers.json"), **cfg)
    reg = VolunteerRegistry(tmp_path / "volunteers.json", c.radii_m, c.default_radius_m)
    a = CommunityAlerter(c, reg, "Giroc roundabout", *CAM, live=True, public_url="https://x.sslip.io",
                         publish=sent.append, emit=events.append)
    return a, reg, sent, events


def verified(result, iid=1):
    return {"type": "incident.verified", "ts": 20.0, "incident_id": iid, "status": "verified", "result": result,
            "description": "Two cars collided."}


@pytest.mark.parametrize("result, level, reasons", [
    (CRASH, "help", []),
    (with_hazards(fire="yes"), "hold", ["fire"]),
    (with_hazards(smoke="yes", fuel_leak="yes"), "hold", ["fuel_leak", "smoke"]),
    (with_hazards(tanker_or_hazmat="yes"), "hold", ["tanker_or_hazmat"]),
    (with_hazards(smoke="yes"), "trained", ["smoke"]),  # smoke alone: first-aiders, from a distance (STOP if worse)
    (with_hazards(vehicle_overturned="yes"), "trained", ["vehicle_overturned"]),
    ({**with_hazards(vehicle_overturned="yes"), "incident_type": "two_wheeler_fall"}, "help", []),  # a fallen bike
    ({**CRASH, "hazards": None, "fire_or_smoke": True}, "hold", ["fire_or_smoke"]),  # an answer without `hazards`
    ({**CRASH, "hazards": None, "indicators": {"smoke_or_fire": True}}, "hold", ["fire_or_smoke"]),
    ({**CRASH, "fire_or_smoke": True}, "help", ["unsure:smoke"]),  # the flag says smoke, the hazards do not: a caution
    (with_hazards(fire="unsure"), "trained", ["unsure:fire"]),  # a fire the AI could not rule out
    (with_hazards(smoke="unsure"), "help", ["unsure:smoke"]),  # smoke not ruled out: a caution for everyone
    (with_hazards(moving_traffic="yes"), "help", ["moving_traffic"]),  # an older answer: a caution, not a filter
    ({**CRASH, "severity": "severe"}, "trained", ["severe"]),
])
def test_the_level_follows_what_the_ai_sees(result, level, reasons):
    d = safety.assess(result)
    assert d.level == level and d.reasons == reasons


def test_what_to_do_with_a_danger_the_ai_could_not_rule_out_is_a_setting():
    unsure = with_hazards(fire="unsure")
    assert safety.assess(unsure, "hold").level == "hold"
    assert safety.assess(unsure, "help").level == "help"
    assert "a fire cannot be ruled out" in safety.assess(unsure).text("en")
    assert "foc" in safety.assess(unsure).text("ro")


def test_the_ai_answer_carries_hazards_yes_no_unsure():
    r = normalize({"accident": "yes", "confidence": 0.9, "hazards": {"fire": True, "smoke": "No", "fuel_leak": "?"}})
    assert r["hazards"]["fire"] == "yes" and r["hazards"]["smoke"] == "no" and r["hazards"]["fuel_leak"] == "unsure"
    assert r["hazards"]["vehicle_overturned"] == "unsure"  # a field the model left out: not ruled out
    assert "moving_traffic" not in r["hazards"]  # no longer asked (14 Nov)
    assert "hazards" not in normalize({"accident": "yes", "confidence": 0.9})  # an older answer: no invented hazards


def test_signing_up_needs_the_terms(tmp_path):
    a, reg, *_ = make(tmp_path)
    with pytest.raises(ValueError, match="18"):
        a.register({"lat": CAM[0], "lng": CAM[1]})
    with pytest.raises(ValueError):
        a.register({"lat": CAM[0], "lng": CAM[1], "accept_terms": "yes"})  # only an explicit true counts
    with pytest.raises(ValueError):
        reg.register(*CAM)
    a.register({"lat": CAM[0], "lng": CAM[1], "accept_terms": True, "first_aid": True})
    v = reg.everyone()[0][0]
    assert v["terms"] == CommunityConfig().terms_version and v["terms_at"] and v["first_aid"] is True


def test_people_who_never_accepted_the_terms_are_not_called(tmp_path):
    (tmp_path / "volunteers.json").write_text(json.dumps({"volunteers": [  # signed up before the terms existed
        {"id": "old1", "topic": "vs-old", "token": "t-old", "lat": CAM[0], "lng": CAM[1], "radius_m": 1000,
         "first_aid": True, "lang": "ro", "alerts": []}]}), encoding="utf-8")
    a, reg, sent, events = make(tmp_path)
    new = reg.register(*offset(*CAM, north_m=200), terms=TERMS)
    a.on_event(verified(CRASH))
    drain(a)
    assert [p["topic"] for p in sent] == [new["topic"]]


def test_serious_cases_call_only_first_aid_certificate_holders(tmp_path):
    a, reg, sent, events = make(tmp_path)
    medic = reg.register(*offset(*CAM, north_m=200), first_aid=True, terms=TERMS)
    reg.register(*offset(*CAM, north_m=300), terms=TERMS)
    a.on_event(verified({**CRASH, "severity": "severe"}))
    drain(a)
    assert [p["topic"] for p in sent] == [medic["topic"]]
    assert sent[0]["title"].startswith("Prim ajutor necesar")
    assert "Atenție: rănile par grave" in sent[0]["message"] and "de la distanță" in sent[0]["message"]
    assert events[-1]["level"] == "trained" and events[-1]["safety"]["reasons"] == ["severe"]


def test_a_dangerous_scene_calls_nobody_and_warns_the_volunteers_in_range(tmp_path):
    a, reg, sent, events = make(tmp_path)
    v = reg.register(*offset(*CAM, north_m=200), first_aid=True, terms=TERMS)
    case = a.on_event(verified(with_hazards(fire="yes"))) or a.cases[a.by_incident[1]]
    drain(a)
    msg = sent[0]
    assert msg["title"] == texts.t("hold_title", "ro") and "Pericol: se vede foc" in msg["message"]
    assert all("maps" not in x["url"] for x in msg.get("actions", []))  # no directions to a burning car
    info = a.help_info(case["token"], "en", v["id"])
    assert info["level"] == "hold" and info["steps"] == texts.hold_steps("en")
    assert events[-1]["level"] == "hold"
    # and without the notice nobody hears anything
    a2, reg2, sent2, _ = make(tmp_path / "quiet", hold_notice=False)
    reg2.register(*offset(*CAM, north_m=200), terms=TERMS)
    a2.on_event(verified(with_hazards(fuel_leak="yes")))
    drain(a2)
    assert sent2 == []


def test_enough_people_on_the_way_the_others_need_not_come(tmp_path):
    a, reg, sent, events = make(tmp_path, max_going=2)
    vols = [reg.register(*offset(*CAM, north_m=100 * (i + 1)), terms=TERMS) for i in range(4)]
    a.on_event(verified(CRASH))
    drain(a)
    token = a.by_incident[1]
    sent.clear()
    a.respond(token, "going", vols[0]["id"])
    drain(a)
    assert sent == []
    a.respond(token, "going", vols[1]["id"])
    a.respond(token, "going", vols[2]["id"])  # a third one: the message goes out only once
    drain(a)
    told = {p["topic"] for p in sent}
    assert told == {vols[2]["topic"], vols[3]["topic"]} and len(sent) == 2
    assert all(p["title"] == texts.t("enough_title", "ro") for p in sent)
    assert a.help_info(token, "ro")["enough"] is True
    assert any(e["type"] == "community.enough" and e["told"] == 2 for e in events)


def test_a_danger_seen_later_sends_a_stop_to_everyone_called(tmp_path):
    a, reg, sent, events = make(tmp_path)
    vols = [reg.register(*offset(*CAM, north_m=200), terms=TERMS, lang="en"),
            reg.register(*offset(*CAM, north_m=300), terms=TERMS)]
    a.on_event(verified(CRASH))
    drain(a)
    token = a.by_incident[1]
    a.respond(token, "going", vols[0]["id"])
    sent.clear()
    a.on_event({"type": "incident.rechecked", "ts": 50.0, "incident_id": 1, "result": {"hazards": {"fire": "no"}}})
    drain(a)
    assert sent == []  # nothing new: nothing sent
    a.on_event({"type": "incident.rechecked", "ts": 80.0, "incident_id": 1,
                "result": {"hazards": {**CRASH["hazards"], "fire": "yes", "smoke": "yes"}}})
    drain(a)
    assert {p["topic"] for p in sent} == {v["topic"] for v in vols}
    en = next(p for p in sent if p["topic"] == vols[0]["topic"])
    assert en["title"] == "STOP: do not go near" and "fire is visible" in en["message"]
    info = a.help_info(token, "en", vols[0]["id"])
    assert "fire is visible" in info["stopped"] and info["steps"] == texts.hold_steps("en")
    assert any(e["type"] == "community.stopped" for e in events)
    sent.clear()
    a.on_event({"type": "incident.rechecked", "ts": 99.0, "incident_id": 1,
                "result": {"hazards": {**CRASH["hazards"], "fire": "yes"}}})
    drain(a)
    assert sent == []  # one STOP per case


class TwoLooks:
    """The first check: a plain crash. The second look, with newer frames: the car is on fire."""

    def __init__(self):
        self.looks = []

    def verify(self, kfs, inc):
        self.looks.append(bool(inc.get("recheck")))
        hz = {k: "no" for k in HAZARDS}
        if inc.get("recheck"):
            hz["fire"] = "yes"
        return Verification(status="verified", model="fake-vl", images=len(kfs),
                            result={"accident": "yes", "description": "Two cars collided.", "hazards": hz})


def test_the_manager_looks_at_the_scene_again_after_the_alert(tmp_path):
    ai = TwoLooks()
    mgr, sc, buf, _ = make_manager(tmp_path, ai)
    mgr.recheck_s = [1.0]
    events = run_scene(mgr, sc, buf, seconds=9.0)
    wait_for(mgr, events, "incident.verified")
    mgr.tick(mgr.last_ts + 1.5)
    again = wait_for(mgr, events, "incident.rechecked")
    assert again[0]["result"]["hazards"]["fire"] == "yes" and ai.looks == [False, True]
    mgr.tick(mgr.last_ts + 10)  # only the looks that were asked for
    assert ai.looks == [False, True]


def test_traffic_still_moving_warns_everyone_called(tmp_path):
    """An answer from before 14 Nov evening (accident.mp4, Qwen): no danger, but traffic still moving past."""
    a, reg, sent, events = make(tmp_path)
    v = reg.register(*offset(*CAM, north_m=200), terms=TERMS)  # no first-aid certificate: still called
    a.on_event(verified(with_hazards(moving_traffic="yes")))
    drain(a)
    assert [p["topic"] for p in sent] == [v["topic"]] and sent[0]["title"].startswith("Ajutor necesar")
    assert "Atenție: traficul încă trece pe lângă accident" in sent[0]["message"]
    info = a.help_info(a.by_incident[1], "en", v["id"])
    assert info["level"] == "help" and info["level_reasons"] == "traffic is still moving past the crash"


def test_sign_ups_from_before_the_terms_are_dropped_on_start(tmp_path):
    (tmp_path / "v.json").write_text(json.dumps({"volunteers": [
        {"id": "old1", "topic": "vs-old", "token": "t-old", "lat": CAM[0], "lng": CAM[1], "radius_m": 1000,
         "first_aid": True, "lang": "ro", "alerts": []},
        {"id": "new1", "topic": "vs-new", "token": "t-new", "lat": CAM[0], "lng": CAM[1], "radius_m": 1000,
         "first_aid": False, "lang": "ro", "alerts": [], "terms": TERMS}]}), encoding="utf-8")
    reg = VolunteerRegistry(tmp_path / "v.json", [1000], 1000)
    assert reg.count() == 1 and reg.dropped == 1  # the counter shows only people who can be called
    assert VolunteerRegistry(tmp_path / "v.json", [1000], 1000).count() == 1  # saved: gone for good


def test_the_cyclist_fall_calls_everyone_in_range(tmp_path):
    """The real answer for bikecrash.mp4 (14 Nov, 21:37, Qwen): the fallen bicycle as "vehicle_overturned: yes". It held
    everyone back ("do not go there") for a cyclist who fell alone: now the volunteers in range are called."""
    a, reg, sent, events = make(tmp_path)
    v = reg.register(*offset(*CAM, north_m=200), terms=TERMS)  # no first-aid certificate
    bike = {"incident_type": "two_wheeler_fall", "severity": "moderate", "fire_or_smoke": False,
            "hazards": {"fire": "no", "smoke": "no", "fuel_leak": "no", "vehicle_overturned": "yes",
                        "tanker_or_hazmat": "no", "moving_traffic": "yes"}}
    a.on_event(verified(bike))
    drain(a)
    assert [p["topic"] for p in sent] == [v["topic"]] and sent[0]["title"].startswith("Ajutor necesar")
    assert "răsturnat" not in sent[0]["message"] and events[-1]["level"] == "help"


def test_smoke_that_shows_up_after_the_call_sends_a_stop(tmp_path):
    a, reg, sent, events = make(tmp_path)
    v = reg.register(*offset(*CAM, north_m=200), terms=TERMS, lang="en")
    a.on_event(verified(CRASH))
    drain(a)
    sent.clear()
    a.on_event({"type": "incident.rechecked", "ts": 50.0, "incident_id": 1,
                "result": {"hazards": {**CRASH["hazards"], "smoke": "unsure"}}})
    drain(a)
    assert sent == []  # smoke that cannot be ruled out is not a reason to stop people
    a.on_event({"type": "incident.rechecked", "ts": 80.0, "incident_id": 1,
                "result": {"hazards": {**CRASH["hazards"], "smoke": "yes"}}})
    drain(a)
    assert [p["topic"] for p in sent] == [v["topic"]] and sent[0]["title"] == "STOP: do not go near"
    assert "smoke is visible" in sent[0]["message"]
