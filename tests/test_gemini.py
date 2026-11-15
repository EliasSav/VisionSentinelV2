"""Gemini as a second opinion: asked only when the local model is not sure; its "yes" verifies the incident."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from visionsentinel.config import GeminiConfig, Settings, VerifierConfig
from visionsentinel.dispatch.outbox import build_message
from visionsentinel.incidents.dossier import DossierWriter
from visionsentinel.incidents.keyframes import select_keyframes
from visionsentinel.verify.gemini import GeminiVerifier, SecondOpinionVerifier, combine
from visionsentinel.verify.vlm import OllamaVerifier, Verification

from fakes import FakeGemini, FakeOllama
from test_stage2 import YES, crash_run

UNSURE = {**YES, "accident": "uncertain", "confidence": 0.5, "description": "Two cars are close together."}
GEM_YES = {**YES, "description": "A white car has hit the side of a red car; both are stopped across the lane."}
GEM_NO = {**YES, "accident": "no", "confidence": 0.9, "incident_type": "none", "description": "Cars waiting."}


@pytest.fixture(scope="module")
def scene():
    sc, buf = crash_run()
    inc = sc.confirmed()[0].to_dict()
    frames = buf.window(0, 99)
    kfs = select_keyframes(frames, inc["impact_ts"], inc["confirmed_ts"], set(inc["tracks"]),
                           tuple(inc["location"]), buf.size)
    return inc, frames, kfs


def gemini(srv, models=("gemini-3.8-flash", "gemini-3.5-flash-lite"), cache_dir=None, **kw):
    cfg = GeminiConfig(url=srv.url, models=list(models), api_key="test-key", **kw)
    return GeminiVerifier(cfg, VerifierConfig(), "test-key", cache_dir=cache_dir)


def both(local_reply, gem_srv, **kw):
    ollama = FakeOllama(local_reply, models=("qwen3-vl:4b-instruct",))
    return ollama, SecondOpinionVerifier(OllamaVerifier(VerifierConfig(url=ollama.url)), gemini(gem_srv, **kw),
                                         VerifierConfig())


def test_gemini_confirms_what_the_local_ai_was_unsure_about(scene, tmp_path):
    inc, frames, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": GEM_YES})
    ollama, v2 = both(UNSURE, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "verified" and v.decided_by == "gemini" and v.model == "gemini-3.8-flash"
        assert v.status_text == "Verified by AI (Gemini second opinion)"
        assert v.result["description"].startswith("A white car has hit")  # Gemini's words go into the alert
        assert [o["by"] for o in v.opinions] == ["local", "gemini"]
        assert v.opinions[0]["result"]["accident"] == "uncertain" and v.opinions[1]["result"]["accident"] == "yes"
        model, headers, body = gem.requests[0]
        assert headers.get("x-goog-api-key") == "test-key"
        gen = body["generationConfig"]
        assert gen["responseMimeType"] == "application/json" and gen["responseJsonSchema"]["required"]
        parts = body["contents"][0]["parts"]
        images = [p for p in parts if "inlineData" in p]
        assert len(images) == min(len(kfs), 7) and images[0]["inlineData"]["mimeType"] == "image/jpeg"
        assert "What the motion detector measured" in parts[0]["text"]  # the same facts as the local model
        assert "physical evidence of an accident" in body["systemInstruction"]["parts"][0]["text"]

        # into the dossier, the CAP alert and the message
        s = Settings()
        folder = DossierWriter(tmp_path, s.camera, source_is_live=False).write(inc, frames, kfs, v)
        rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
        assert rec["verification"]["decided_by"] == "gemini" and len(rec["verification"]["opinions"]) == 2
        cap = ET.parse(folder / "alert.cap.xml").getroot()
        ns = {"c": "urn:oasis:names:tc:emergency:cap:1.2"}
        names = [p.find("c:valueName", ns).text for p in cap.findall("c:info/c:parameter", ns)]
        assert "ai_opinion_local" in names and "ai_opinion_gemini" in names
        msg = build_message(rec, folder)
        assert msg["status"] == "verified" and "Gemini confirmed" in msg["text"]
    finally:
        ollama.close()
        gem.close()


def test_gemini_is_not_asked_when_the_local_ai_is_sure(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": GEM_YES})
    ollama, v2 = both(YES, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "verified" and v.decided_by == "" and not v.opinions and not gem.requests
    finally:
        ollama.close()
        gem.close()


@pytest.mark.parametrize("gem_reply,status,decided_by,desc_from", [
    (GEM_YES, "verified", "both", "gemini"),  # both say yes: Gemini's (more careful) description goes in
    (GEM_NO, "needs_review", "", "local"),  # Gemini clearly says no: the two disagree, a human decides
    (UNSURE, "verified", "", "local"),  # Gemini unsure: the local yes stands
    (503, "verified", "", "local"),  # Gemini unavailable: the local yes stands
])
def test_always_mode_gemini_checks_the_local_yes(scene, gem_reply, status, decided_by, desc_from):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": gem_reply, "gemini-3.5-flash-lite": gem_reply})
    ollama, v2 = both(YES, gem, when="always")
    try:
        v = v2.verify(kfs, inc)
        assert (v.status, v.decided_by) == (status, decided_by), v.error
        assert len(v.opinions) == 2 and v.opinions[0]["result"]["accident"] == "yes"
        want = (GEM_YES if desc_from == "gemini" else YES)["description"]
        assert v.result["description"] == want
        if decided_by == "both":
            assert v.status_text == "Verified by both AIs (local + Gemini)" and v.model == "gemini-3.8-flash"
        if status == "needs_review":
            assert "disagree" in v.error
    finally:
        ollama.close()
        gem.close()


def test_two_noes_still_go_to_a_human_by_default(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": GEM_NO})
    ollama, v2 = both({**YES, "accident": "no", "confidence": 0.9}, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "needs_review" and v.decided_by == ""
        assert [o["result"]["accident"] for o in v.opinions] == ["no", "no"]
        v2.judge = VerifierConfig(can_dismiss=True)  # dismissing allowed: two confident noes reject it
        gem.replies["gemini-3.8-flash"] = GEM_NO
        v2.gemini.judge = v2.judge
        v2.local.cfg = VerifierConfig(url=v2.local.cfg.url, can_dismiss=True)
        assert v2.verify(kfs, inc).status == "rejected"
    finally:
        ollama.close()
        gem.close()


def test_quota_used_up_moves_to_the_next_model(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": 429, "gemini-3.5-flash-lite": GEM_YES})
    try:
        g = gemini(gem)
        v = g.verify(kfs, inc)
        assert v.status == "verified" and v.model == "gemini-3.5-flash-lite"
        n = len(gem.requests)
        g.verify(kfs, inc)  # the exhausted model is skipped for a while (no wasted request)
        assert [m for m, _, _ in gem.requests[n:]] == ["gemini-3.5-flash-lite"]
    finally:
        gem.close()


def test_request_is_simplified_when_the_api_rejects_a_field(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-2.5-flash": GEM_YES}, reject_fields=("thinkingConfig", "responseJsonSchema"))
    try:
        g = gemini(gem, models=("gemini-2.5-flash",))
        v = g.verify(kfs, inc)
        assert v.status == "verified", v.error
        assert "thinkingConfig" not in gem.requests[-1][2]["generationConfig"]
        assert g._mods["gemini-2.5-flash"] == ["no_thinking", "no_schema"]
        n = len(gem.requests)
        g.verify(kfs, inc)
        assert len(gem.requests) == n + 1  # remembered: one request the next time
    finally:
        gem.close()


def test_a_slow_or_busy_model_rests_and_the_next_one_answers(scene):
    import time as _t
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": 503, "gemini-3.5-flash-lite": GEM_YES})
    try:
        g = gemini(gem)
        assert g.verify(kfs, inc).model == "gemini-3.5-flash-lite"
        assert g._resting["gemini-3.8-flash"] > _t.time() + 200  # skipped for the next incidents
        n = len(gem.requests)
        g.verify(kfs, inc)
        assert [m for m, _, _ in gem.requests[n:]] == ["gemini-3.5-flash-lite"]
    finally:
        gem.close()


def test_a_dropped_connection_is_tried_once_more(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.5-flash-lite": ["drop", GEM_YES]})
    try:
        v = gemini(gem, models=("gemini-3.5-flash-lite",)).verify(kfs, inc)
        assert v.status == "verified" and any("connection dropped" in a for a in v.attempts)
    finally:
        gem.close()


def test_local_ai_down_gemini_stands_in(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": UNSURE})
    try:
        dead = OllamaVerifier(VerifierConfig(url="http://127.0.0.1:9"))
        v = SecondOpinionVerifier(dead, gemini(gem), VerifierConfig()).verify(kfs, inc)
        assert v.status == "needs_review" and v.decided_by == "gemini" and "could not run" in v.error
    finally:
        gem.close()


@pytest.mark.parametrize("reply, status", [(GEM_YES, "verified"), (UNSURE, "needs_review")])
def test_a_server_without_a_local_model_gemini_alone_decides(scene, reply, status):
    """A CPU server (run.py --no-vlm): no "local AI could not run" note, one opinion, Gemini's verdict."""
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": reply})
    try:
        g = gemini(gem)
        g.alone = True
        v = SecondOpinionVerifier(None, g, VerifierConfig()).verify(kfs, inc)
        assert v.status == status and v.decided_by == "gemini" and v.model == "gemini-3.8-flash"
        assert [o["by"] for o in v.opinions] == ["gemini"] and "could not run" not in (v.error or "")
        assert len(gem.requests) == 1 and "the only AI check" in g.describe()
    finally:
        gem.close()


def test_gemini_down_the_local_verdict_stands(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": 500, "gemini-3.5-flash-lite": 503})
    ollama, v2 = both(UNSURE, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "needs_review" and v.model == "qwen3-vl:4b-instruct" and "Gemini unavailable" in v.error
        assert v.opinions[1]["status"] == "unverified"
    finally:
        ollama.close()
        gem.close()


def test_a_bad_key_is_reported_plainly(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": 403})
    try:
        v = gemini(gem).verify(kfs, inc)
        assert v.status == "unverified" and "GEMINI_API_KEY" in v.error
    finally:
        gem.close()


def test_a_replayed_clip_reuses_the_answer(scene, tmp_path):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": GEM_YES})
    try:
        g = gemini(gem, cache_dir=tmp_path / "cache")
        g.clip = "bikecrash.mp4"
        assert g.verify(kfs, inc).status == "verified" and len(gem.requests) == 1
        again = g.verify(kfs, {**inc, "impact_ts": inc["impact_ts"] + 0.1})  # the next loop of the demo
        assert again.status == "verified" and len(gem.requests) == 1 and again.result.get("cached")
        assert "same clip, same moment" in again.attempts[0]
        g.clip = ""  # a live camera: never reused
        g.verify(kfs, inc)
        assert len(gem.requests) == 2
        local = Verification(status="needs_review", model="qwen", result={"accident": "uncertain", "confidence": 0.5})
        assert combine(local, again, VerifierConfig()).opinions[1]["cached"]
    finally:
        gem.close()


def test_no_key_no_gemini():
    assert GeminiVerifier.from_settings(GeminiConfig(api_key="env:VS_TEST_NO_SUCH_KEY"), VerifierConfig()) is None
    assert GeminiVerifier.from_settings(GeminiConfig(enabled=False, api_key="k"), VerifierConfig()) is None
    assert GeminiVerifier.from_settings(GeminiConfig(api_key="k"), VerifierConfig()) is not None


HZ_NO = {"fire": "no", "smoke": "no", "fuel_leak": "no", "vehicle_overturned": "no", "tanker_or_hazmat": "no"}
SEES_OVERTURNED = {**YES, "hazards": {**HZ_NO, "vehicle_overturned": "yes"}, "fire_or_smoke": True}


@pytest.mark.parametrize("gem_reply,overturned,decided_by,smoke_flag", [
    ({**GEM_YES, "hazards": HZ_NO}, "unsure", "both", False),  # Gemini sees no overturned car (accident.mp4, 14 Nov)
    ({**GEM_YES, "hazards": {**HZ_NO, "vehicle_overturned": "yes"}}, "yes", "both", False),  # both see it
    ({**GEM_NO, "hazards": HZ_NO}, "unsure", "", False),  # Gemini not sure there is an accident: the verdict stays
    (GEM_YES, "yes", "both", False),  # Gemini's answer without hazards: the local answer about dangers stands
    (503, "yes", "", True),  # Gemini unavailable: the local answer stands, and the report says it was not checked
])
def test_a_danger_the_local_ai_reports_is_checked_by_gemini(scene, gem_reply, overturned, decided_by, smoke_flag):
    """Who is called depends on the dangers (community/safety.py): a "yes" from the small local model is asked again."""
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": gem_reply})
    ollama, v2 = both(SEES_OVERTURNED, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "verified" and v.decided_by == decided_by and len(gem.requests) >= 1
        assert v.result["hazards"]["vehicle_overturned"] == overturned
        assert bool(v.result.get("fire_or_smoke")) is smoke_flag
        assert [o["by"] for o in v.opinions] == ["local", "gemini"]
        if gem_reply == 503:
            assert "dangers were not double-checked" in v.error
    finally:
        ollama.close()
        gem.close()


def test_no_danger_reported_gemini_is_not_asked(scene):
    inc, _, kfs = scene
    gem = FakeGemini({"gemini-3.8-flash": GEM_YES})
    ollama, v2 = both({**YES, "hazards": HZ_NO}, gem)
    try:
        v = v2.verify(kfs, inc)
        assert v.status == "verified" and not gem.requests and v.result["hazards"] == HZ_NO
    finally:
        ollama.close()
        gem.close()
