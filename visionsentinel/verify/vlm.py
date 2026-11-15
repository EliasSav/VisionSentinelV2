"""Incident verification with a LOCAL vision-language model (Qwen3-VL through Ollama).

Unlike the old version (one frame squashed to 512x512 + keyword search, where "no crash"
contained "CRASH" and "white" contained "HIT"), here:
- the model gets 4-6 frames in order (before / impact / after), picked to be clear, plus
  magnified close-ups of the incident area; the aspect ratio is preserved;
- the answer is JSON with a fixed schema (Ollama "structured outputs"), so we never parse free text;
- the final decision combines the model with the kinematic score, and "not sure" stays "AI unsure".

Statuses:
  verified      the model clearly confirms the accident -> alert
  unverified    the model is unavailable / failed -> alert marked "unverified" (one extra alarm is
                better than a missed accident)
  needs_review  the model is unsure or contradicts a very high local score -> the report goes out marked
                "AI unsure" (the dispatcher who receives it judges from the images); no volunteers are asked
  rejected      the model clearly says it is NOT an accident -> not sent automatically, kept in history
"""
from __future__ import annotations

import base64
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np
import requests

from ..config import VerifierConfig
from ..incidents.keyframes import Keyframe, annotate_region

# Concrete things the model must say it SEES. A "yes" without any of them is not trusted (models happily
# "see" a collision when told something was flagged; a dark grille at 4x zoom looks like a smashed bumper).
INDICATORS = ["vehicles_touching", "visible_damage", "debris_on_road", "vehicle_unusual_position",
              "person_on_ground", "fallen_two_wheeler", "people_helping", "smoke_or_fire"]
STRONG_INDICATORS = ["visible_damage", "debris_on_road", "vehicle_unusual_position", "person_on_ground",
                     "fallen_two_wheeler", "smoke_or_fire"]
INDICATOR_TEXT = {"vehicles_touching": "vehicles touching", "visible_damage": "visible damage",
                  "debris_on_road": "debris on the road", "vehicle_unusual_position": "vehicle in an unusual position",
                  "person_on_ground": "person on the ground", "fallen_two_wheeler": "fallen bicycle/motorcycle",
                  "people_helping": "people helping someone", "smoke_or_fire": "smoke or fire"}

# Dangers for people who would come to help (community/safety.py decides who is called). "unsure" is a valid answer:
# a small, blurry or far scene often cannot rule out smoke, and that uncertainty is itself information.
# 14 Nov: "moving_traffic" is no longer asked (nearly every crash has traffic around; the question made Qwen end every
# description with "Other vehicles are still moving past the scene"), and the hazards come AFTER the description in
# the schema (structured output is generated in schema order: the description is written before the dangers).
HAZARDS = ["fire", "smoke", "fuel_leak", "vehicle_overturned", "tanker_or_hazmat"]
HAZARD_VALUES = ("yes", "no", "unsure")
PROMPT_VERSION = "2026-11-14b"  # part of Gemini's answer cache key: answers to an older prompt are not reused

SCHEMA = {
    "type": "object",
    "properties": {
        "accident": {"type": "string", "enum": ["yes", "no", "uncertain"]},
        "confidence": {"type": "number"},
        "indicators": {"type": "object", "properties": {k: {"type": "boolean"} for k in INDICATORS},
                       "required": INDICATORS},
        "incident_type": {"type": "string", "enum": [
            "vehicle_collision", "vehicle_vs_pedestrian", "vehicle_vs_two_wheeler", "two_wheeler_fall",
            "single_vehicle", "debris_or_cargo", "none", "other"]},
        "vehicles_involved": {"type": "integer"},
        "people_on_road": {"type": "boolean"},
        "injured_person_visible": {"type": "boolean"},
        "fire_or_smoke": {"type": "boolean"},
        "lanes_blocked": {"type": "boolean"},
        "severity": {"type": "string", "enum": ["minor", "moderate", "severe", "unknown"]},
        "visibility_problems": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "string"},
        "description": {"type": "string"},
        "hazards": {"type": "object", "properties": {k: {"type": "string", "enum": list(HAZARD_VALUES)}
                                                     for k in HAZARDS}, "required": HAZARDS},
    },
    "required": ["accident", "confidence", "indicators", "incident_type", "severity", "evidence", "description",
                 "hazards"],
}

SYSTEM = (
    "You check alerts raised by an automatic system watching ONE fixed traffic camera. Its motion detector "
    "raises many false alarms: cars stopping at a give-way line or in a queue, cars parking or pulling over, "
    "people walking past or getting into a car, vehicles hiding each other. Your job is to tell real accidents "
    "from these. Answer \"yes\" only when the images show physical evidence of an accident. A vehicle that is "
    "merely stopped, slow, or close to another vehicle is not evidence. Tiny or blurry objects are not evidence: "
    "dark grilles, shadows and reflections often look like damage when magnified. If you are not sure, answer "
    "\"uncertain\". Report only what is visible. Reply with JSON only, no reasoning."
)

TYPE_TEXT = {
    "vehicle_collision": "collision between vehicles",
    "vehicle_vs_pedestrian": "vehicle hit a pedestrian",
    "vehicle_vs_two_wheeler": "vehicle hit a cyclist/motorcyclist",
    "two_wheeler_fall": "cyclist/motorcyclist fall",
    "single_vehicle": "single-vehicle crash",
    "debris_or_cargo": "debris or cargo on the road",
    "none": "no accident",
    "other": "other incident",
}
SEVERITY_TEXT = {"minor": "minor", "moderate": "moderate", "severe": "severe", "unknown": "unknown"}
STATUS_TEXT = {"verified": "Verified by AI", "unverified": "Not verified (AI unavailable)",
               "needs_review": "AI unsure: check the images", "rejected": "Rejected by AI (likely a false alarm)",
               "pending": "AI check in progress"}

INSTALL_HINT = "ollama pull qwen3-vl:4b-instruct"


@dataclass
class Verification:
    status: str  # verified | unverified | needs_review | rejected | pending (the report is out, the AI is still checking)
    model: str = ""
    latency_s: float = 0.0
    result: dict = field(default_factory=dict)
    error: str = ""
    images: int = 0
    attempts: list[str] = field(default_factory=list)  # diagnostics: which requests were sent and how long they took
    # every AI asked, in order ({"by": "local" | "gemini", "model", "status", "result", ...}); empty when only the
    # local model was asked. `model` / `result` above are those of the opinion that decided the status.
    opinions: list[dict] = field(default_factory=list)
    decided_by: str = ""  # "" = the local model; "gemini" = the second opinion settled it; "both" = both said yes

    @property
    def status_text(self) -> str:
        if self.decided_by == "gemini" and self.status == "verified":
            alone = [o.get("by") for o in self.opinions] == ["gemini"]  # no local model (a CPU server)
            return "Verified by AI (Gemini)" if alone else "Verified by AI (Gemini second opinion)"
        if self.decided_by == "both" and self.status == "verified":
            return "Verified by both AIs (local + Gemini)"
        return STATUS_TEXT.get(self.status, self.status)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status_text"] = self.status_text
        return d


def _encode(img: np.ndarray, max_side: int) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def limit_keyframes(kfs: list[Keyframe], n: int) -> list[Keyframe]:
    """At most n images (fewer = faster answer). Keeps the reference, the close-ups and the frames around the impact."""
    if len(kfs) <= n:
        return kfs
    crops = [k for k in kfs if k.is_crop]
    refs = [k for k in kfs if k.label == "reference"][:1]
    full = sorted((k for k in kfs if not k.is_crop and k.label != "reference"), key=lambda k: abs(k.rel_t - 0.5))
    keep = refs + full[: max(1, n - len(crops) - len(refs))] + crops
    keep = keep[:n]
    return sorted(keep, key=lambda k: (k.is_crop, k.ts))


def parse_json(text: str) -> dict:
    """Extracts the JSON object from the answer (tolerates ```json ... ``` or text around it). An answer that
    was cut off or slightly malformed is repaired; the result then carries `_repaired: True`."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0:
        raise ValueError("the model's answer contains no JSON")
    if b > a:
        try:
            return json.loads(text[a:b + 1])
        except json.JSONDecodeError:
            pass
    try:
        out = json.loads(repair_json(text[a:]))
    except json.JSONDecodeError as e:
        raise ValueError(f"the model's answer is not valid JSON ({e})") from None
    if not isinstance(out, dict):
        raise ValueError("the model's answer contains no JSON object")
    out["_repaired"] = True
    return out


def repair_json(s: str) -> str:
    """Best-effort fix of a JSON answer that a small model cut off or garbled: Python literals, missing or
    trailing commas, an unfinished string, a key without its value, unclosed braces."""
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r'(true|false|null|\d|"|\]|\})(\s+)("[A-Za-z_][\w ]*"\s*:)', r"\1,\2\3", s)  # missing comma
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing comma
    # cut off: close the open string, drop a dangling key / comma, close the open braces
    stack: list[str] = []
    in_str = esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        s += '"'
    s = s.rstrip()
    s = re.sub(r',?\s*"[^"]*"\s*:\s*$', "", s)  # "key": without a value
    s = re.sub(r'([{,])\s*"[^"]*"$', r"\1", s)  # a key cut off before its colon
    s = re.sub(r",\s*$", "", s.rstrip())
    return s + "".join(reversed(stack))


ROAD_USER = re.compile(r"\b(car|truck|bus|tram|motorcycle|bicycle|person) #(\d+)", re.I)
VEHICLES = {"car", "truck", "bus", "tram"}
PLURAL = {"bus": "buses", "person": "people"}


def measured_facts(incident: dict) -> list[str]:
    """What the motion detector measured, in plain words, so the model does not invent who was involved (e.g. "a
    cyclist hit by a white van" when the cyclist fell alone and the van only passed by)."""
    users: dict[int, str] = {}
    pairs: list[tuple[tuple[int, str], tuple[int, str]]] = []
    vanished: dict[int, float] = {}
    until = incident.get("confirmed_ts")
    for sg in incident.get("signals") or []:
        if until is not None and sg.get("ts", 0.0) > until + 3.0:
            continue  # what was known when the alert was raised (a saved record also holds later events)
        found = [(int(i), t.lower()) for t, i in ROAD_USER.findall(sg.get("description", ""))]
        for i, t in found:
            users.setdefault(i, t)
        if sg.get("kind") == "VANISHED_IN_ROAD" and found:
            vanished.setdefault(found[0][0], float(sg.get("ts", 0.0)))
        if sg.get("kind") == "COLLISION" and len(found) >= 2:
            pairs.append((found[0], found[1]))
    contacts: list[tuple[str, str]] = []
    for (ia, ta), (ib, tb) in pairs:
        # two tracks of the same bicycle/person that vanish together are one object followed twice, not a contact
        if (ta == tb and ta not in VEHICLES and ia in vanished and ib in vanished
                and abs(vanished[ia] - vanished[ib]) <= 0.6):
            users.pop(ib, None)
            continue
        contacts.append(tuple(sorted((ta, tb))))
    if not users:
        return []
    kinds = set(incident.get("kinds") or [])
    # kinds only, no counts: one object is sometimes followed as two tracks
    names = [PLURAL.get(t, t + "s") if n > 1 else t for t, n in Counter(users.values()).most_common()]
    out = ["Road users in the detected events: " + ", ".join(names) + "."]
    if not set(users.values()) & VEHICLES:
        out.append("No car, van, truck or bus was part of the detected events: a vehicle that only passes by or "
                   "stands nearby is not involved.")
    if contacts:
        pairs = "; ".join(f"a {a} and a {b}" for a, b in dict.fromkeys(contacts))
        out.append(f"Contact was measured between {pairs} (the detector can be wrong about contact).")
    else:
        out.append("No contact between two road users was measured.")
    if kinds & {"VANISHED_IN_ROAD", "PERSON_DOWN", "OBJECT_ON_ROAD"} and set(users.values()) - VEHICLES:
        out.append("A cyclist, motorcyclist or pedestrian dropped out of sight in the middle of the road, as happens "
                   "when someone falls.")
    if kinds & {"HARD_BRAKE", "ABRUPT_TURN"}:
        out.append("A road user braked or swerved very sharply.")
    if kinds & {"STOPPED_ABRUPT", "LEFT_AT_SCENE"}:
        out.append("A vehicle stopped abruptly and stayed where it stopped.")
    return out


ABSENT = re.compile(r"^(no|there (is|are) no|nothing|neither)\b", re.I)
# "Other vehicles are still moving past the scene.", "Traffic continues to flow around the crash."
PASSING = re.compile(r"\b(traffic|vehicles|cars)\b[^.]*\b(moving|passing|driving|flowing|continu\w*)\b", re.I)
# "A white van and a black SUV are nearby, suggesting a collision." (the solo cyclist fall, 10 + 14 Nov)
GUESS = re.compile(r"\bsuggest(s|ing)?\b", re.I)


def clean_description(text: str) -> str:
    """For a confirmed accident: drops filler sentences about what is NOT there ("No visible smoke or fire.", "No
    people are helping."), which small models add despite being asked not to. Kept: "no other vehicle is involved".
    Also drops sentences about the traffic passing by and guesses ("..., suggesting a collision")."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    def filler(p: str) -> bool:
        if "involved" in p.lower():
            return False
        if ABSENT.match(p) or re.search(r"\bclear of\b", p, re.I) or GUESS.search(p):
            return True
        return bool(PASSING.search(p)) and not re.search(r"collid|crashed|\bhit\b|damag|struck|overturn|fell|fallen", p, re.I)
    keep = [p for p in parts if not filler(p)]
    return " ".join(keep or parts[:1])


MOTOR = re.compile(r"\b(cars?|vans?|suvs?|trucks?|lorr(y|ies)|bus(es)?|sedans?|hatchbacks?|pickups?)\b", re.I)


def solo_fall_description(text: str) -> str:
    """The AI itself called it a two_wheeler_fall (no other road user caused it), yet the 4B model still writes "A white
    van and a black SUV are nearby, showing signs of contact and damage" for the solo cyclist fall (10 + 14 Nov): its
    own sentences about cars / vans contradict its classification, so they are dropped (not "no car is involved")."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    keep = [p for p in parts if not MOTOR.search(p) or re.search(r"\b(no|not|none)\b|involved", p, re.I)]
    return " ".join(keep or parts[:1])


def build_prompt(keyframes: list[Keyframe], incident: dict, scene: str = "") -> str:
    lines = []
    if scene:
        lines.append(f"About this camera: {scene.strip()}")
    lines.append("The images are, in time order:")
    for i, k in enumerate(keyframes, 1):
        if k.label == "reference":
            lines.append(f"Image {i}: the same view {abs(k.rel_t):.0f} s earlier, before anything was flagged. Use it "
                         f"to see which vehicles were already parked or waiting there.")
        elif k.is_crop:
            blur = " - heavily magnified, so blurry: do not read damage from blur" if k.zoom >= 2.5 else ""
            lines.append(f"Image {i}: close-up of the flagged area at t={k.rel_t:+.1f} s, magnified {k.zoom:.1f}x{blur}")
        else:
            lines.append(f"Image {i}: full camera view at t={k.rel_t:+.1f} s, relative to the moment the motion "
                         f"detector reacted")
    lines.append("The yellow rectangle marks where the motion detector reacted. That alone is not evidence of an "
                 "accident: most of its alerts are normal traffic.")
    if incident.get("inferred"):
        lines.append("Note: the moment of impact was hidden (something covered the lens or the stream dropped), "
                     "so compare the BEFORE and AFTER frames carefully.")
    low = [k for k in keyframes if k.visibility < 0.6 and not k.is_crop]
    if low:
        lines.append("Some frames have reduced visibility (rain, glare, blur or an object close to the lens).")
    facts = measured_facts(incident)
    if facts:
        lines.append("What the motion detector measured (from tracking the road users, not from the images; it can "
                     "be wrong): " + " ".join(facts))
    lines.append(
        "Question: do these images show a traffic accident or its aftermath? Evidence that counts: vehicles "
        "touching at an unnatural angle, crumpled or broken parts, glass or debris on the road, a vehicle facing "
        "the wrong way, on its side or off the road, a person lying on the road, a fallen bicycle or motorcycle, "
        "people crouching over someone, smoke or fire. Set an indicator to true only if you can actually see it.\n"
        "Fill the JSON fields: accident (yes/no/uncertain), confidence (0..1), indicators (true/false each), "
        "incident_type, vehicles_involved, people_on_road, injured_person_visible, fire_or_smoke, lanes_blocked, "
        "severity, visibility_problems, evidence (one short sentence: what exactly you see that supports your "
        "answer), description (1-3 short, plain sentences for an emergency dispatcher: who is involved, where they "
        "are and in what state, e.g. \"A cyclist is lying in the road next to a fallen bicycle.\"), hazards.\n"
        "Rules for the description: describe only what is visible. Say that a vehicle hit someone only if the "
        "images show the contact; otherwise say the cause is not visible. A cyclist or motorcyclist who fell with "
        "no other road user touching them is a two_wheeler_fall, even if cars pass nearby: do not guess a collision "
        "from vehicles that are only nearby. Mention damage only if it is clearly visible. Do not list things that "
        "are absent (no \"no smoke or fire\") and do not describe the traffic passing by.\n"
        "hazards, for people who may be sent to help (yes / no / unsure each). Answer yes only for what you can "
        "point to in an image: fire = flames; smoke = a plume of smoke rising from a vehicle (dust or debris thrown "
        "up by the impact, exhaust and haze are not smoke); fuel_leak = liquid running or pooling under a damaged "
        "vehicle; vehicle_overturned = a car, van, truck or bus lying on its side or roof (a fallen bicycle or "
        "motorcycle is not an overturned vehicle, nor is a car standing at an angle); tanker_or_hazmat = a tanker or "
        "a vehicle with orange hazard plates. Answer unsure only when the images are too small, dark or blurry to "
        "tell."
    )
    return "\n".join(lines)


class OllamaVerifier:
    def __init__(self, cfg: VerifierConfig):
        self.cfg = cfg
        self.model: Optional[str] = None  # the model actually used (resolved from "auto")
        self._think_supported = True
        self._mods: list = []
        self.notes: list[str] = []
        self._caps: dict[str, list[str]] = {}
        self.scene = ""  # the camera's scene description (set by run.py), given to the model as context

    # ------------------------------------------------------------------ which model
    def installed(self) -> list[str]:
        r = requests.get(f"{self.cfg.url}/api/tags", timeout=2.0)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]

    def resolve_model(self, names: list[str]) -> tuple[Optional[str], str]:
        """Picks the model to use. With "auto", prefers Qwen3-VL *instruct* variants (they answer directly)."""
        have = set(names) | {n.removesuffix(":latest") for n in names}
        if self.cfg.model != "auto":
            m = self.cfg.model
            if m in have or f"{m}:latest" in have:
                return m, "ok"
            return None, f"Model {m} is not downloaded. Run: ollama pull {m}"
        for m in self.cfg.preferred_models:
            if m in have:
                return m, "ok"
        vl = [n for n in names if "qwen3-vl" in n or "qwen2.5vl" in n]
        for pick in ([n for n in vl if "instruct" in n], [n for n in vl if "thinking" not in n], vl):
            if pick:
                return pick[0], "ok"
        return None, f"No Qwen3-VL model is installed. Run: {INSTALL_HINT}"

    def available(self) -> tuple[bool, str]:
        try:
            names = self.installed()
        except Exception as e:  # noqa: BLE001
            return False, f"Ollama is not answering at {self.cfg.url} ({type(e).__name__}). Start the Ollama app."
        model, msg = self.resolve_model(names)
        if model is None:
            return False, msg
        self.model = model
        if self.is_thinking_only(model):
            return True, (f"{model} is a 'thinking' model: verification will be slow. "
                          f"For fast answers: {INSTALL_HINT}")
        return True, "ok"

    def capabilities(self, model: str) -> Optional[list[str]]:
        """What the model can do (Ollama /api/show), e.g. ["completion", "vision", "thinking"]. None = unknown."""
        if model not in self._caps:
            try:
                r = requests.post(f"{self.cfg.url}/api/show", json={"model": model}, timeout=5)
                caps = r.json().get("capabilities") if r.ok else None
                self._caps[model] = list(caps) if isinstance(caps, list) else []
            except Exception:  # noqa: BLE001
                self._caps[model] = []
        return self._caps[model] or None

    def is_thinking_only(self, model: str) -> bool:
        caps = self.capabilities(model) or []
        return "thinking" in caps and "instruct" not in model

    def warmup(self) -> None:
        """Loads the model onto the GPU ahead of time (the first verification doesn't wait for loading)."""
        if self.model is None:
            return
        try:
            requests.post(f"{self.cfg.url}/api/generate",
                          json={"model": self.model, "prompt": "", "keep_alive": self.cfg.keep_alive},
                          timeout=self.cfg.timeout_s)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ request fallbacks
    @staticmethod
    def _fallbacks(r):
        """Simpler variants of the request, in the order we try them after an HTTP 400."""
        if r.status_code != 400:
            return []

        def no_think(b):
            return {k: v for k, v in b.items() if k != "think"}

        def json_mode(b):  # JSON schema -> plain "json" (older / more tolerant servers)
            return {**b, "format": "json"} if isinstance(b.get("format"), dict) else b

        def fewer_images(b):
            msgs = [dict(m) for m in b["messages"]]
            imgs = msgs[-1].get("images", [])
            if len(imgs) > 4:  # keep impact, after and the close-ups
                msgs[-1]["images"] = imgs[-4:]
            return {**b, "messages": msgs}

        def no_system(b):
            msgs = [m for m in b["messages"] if m["role"] != "system"]
            sysm = next((m["content"] for m in b["messages"] if m["role"] == "system"), "")
            if sysm and msgs:
                msgs[0] = {**msgs[0], "content": sysm + "\n\n" + msgs[0]["content"]}
            return {**b, "messages": msgs}

        return [("without think", no_think), ("plain json format", json_mode), ("4 images", fewer_images),
                ("without system message", no_system)]

    # ------------------------------------------------------------------ verification
    def verify(self, keyframes: list[Keyframe], incident: dict) -> Verification:
        cfg = self.cfg
        if not keyframes:
            return Verification(status="unverified", model=cfg.model, error="no frames to verify")
        ok, msg = self.available()
        if not ok:
            return Verification(status="unverified", model=cfg.model, error=msg)
        model = self.model or cfg.model
        keyframes = limit_keyframes(keyframes, cfg.max_images)
        imgs = [_encode(k.image if k.is_crop else annotate_region(k.image, k.region), cfg.max_side)
                for k in keyframes]
        body = {
            "model": model,
            "stream": False,
            "keep_alive": cfg.keep_alive,
            "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": cfg.num_ctx, "num_predict": cfg.num_predict},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(keyframes, incident, self.scene), "images": imgs},
            ],
        }
        caps = self.capabilities(model)
        # `think` only for models that can "think" (otherwise some Ollama versions answer 400);
        # for those we switch it off: long reasoning before the JSON is slow and can cut the answer.
        if (caps is None and self._think_supported) or (caps is not None and "thinking" in caps):
            body["think"] = False
        for mod in self._mods:  # simplifications that earlier requests needed
            body = mod(body)
        t0 = time.perf_counter()
        attempts: list[str] = []
        content = ""
        try:
            r = self._post(body, attempts, "full request")
            # If the server rejects the request (400), try simpler variants one by one and remember the
            # one that works (Ollama versions differ in what they accept).
            first_error = "" if r.ok else f"HTTP {r.status_code}: {r.text[:300]}"
            applied = []
            for name, mod in self._fallbacks(r):
                if r.ok:
                    break
                body = mod(body)  # simplifications accumulate
                applied.append((name, mod))
                r = self._post(body, attempts, name)
            if r.ok and applied:
                self._mods += [m for _, m in applied]
                self.notes += [f"fallback: {n} (first error: {first_error})" for n, _ in applied]
            if not r.ok and first_error:
                raise RuntimeError(f"{first_error} | after simplifying: HTTP {r.status_code}: {r.text[:200]}")
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            content, thinking = self._content(r)
            if not content.strip() and thinking:
                # A "thinking" model used its whole budget reasoning. One more try, with room to finish.
                body = {**body, "options": {**body["options"], "num_predict": cfg.thinking_num_predict}}
                body.pop("think", None)
                r = self._post(body, attempts, "thinking model, larger budget")
                r.raise_for_status()
                content, thinking = self._content(r)
                if not content.strip() and "{" in thinking:
                    content = thinking[thinking.find("{"):]  # the JSON ended up in the reasoning part
                if not content.strip():
                    raise ValueError(f"the model only produced reasoning ('thinking') and no answer. "
                                     f"Install an instruct model: {INSTALL_HINT}")
            if content.strip() and self._cut(r):
                # cut off: the images + prompt filled the context or the answer budget. Once more, with room.
                o = body["options"]
                body = {**body, "options": {**o, "num_ctx": 2 * o.get("num_ctx", cfg.num_ctx),
                                            "num_predict": 2 * o.get("num_predict", cfg.num_predict)}}
                r2 = self._post(body, attempts, "answer was cut off, more room")
                if r2.ok:
                    c2, _ = self._content(r2)
                    if c2.strip():
                        content, r = c2, r2
            result = parse_json(content)
        except requests.Timeout:
            return Verification(status="unverified", model=model, latency_s=time.perf_counter() - t0,
                                error=f"timed out after {cfg.timeout_s:.0f} s", images=len(imgs), attempts=attempts)
        except Exception as e:  # noqa: BLE001
            raw = f" | answer: {content[:600]!r}" if content else ""
            return Verification(status="needs_review" if "JSON" in str(e) or "answer" in str(e) else "unverified",
                                model=model, latency_s=time.perf_counter() - t0,
                                error=(f"{type(e).__name__}: {e}"[:300] + raw),
                                images=len(body["messages"][-1].get("images", [])), attempts=attempts)
        latency = time.perf_counter() - t0
        repaired = bool(result.pop("_repaired", False))
        result = normalize(result)
        status = decide(result, float(incident.get("score", 0.0)), cfg)
        note = ""
        if repaired:
            result["answer_repaired"] = True
            result["raw_answer"] = content[:1500]
            note = (f"the model's answer was cut off or malformed and had to be repaired ({model}"
                    + (f"; a 'thinking' model - {INSTALL_HINT}" if self.is_thinking_only(model) else "") + ")")
            if status == "rejected":
                status = "needs_review"  # an incomplete answer does not get to dismiss an alert on its own
        return Verification(status=status, model=model, latency_s=latency, result=result, images=len(imgs),
                            attempts=attempts, error=note)

    def _post(self, body: dict, attempts: list[str], name: str):
        ta = time.perf_counter()
        r = requests.post(f"{self.cfg.url}/api/chat", json=body, timeout=self.cfg.timeout_s)
        info = ""
        if r.ok:
            try:
                d = r.json()
                info = (f" (prompt {d.get('prompt_eval_count', '?')} tokens, answer {d.get('eval_count', '?')} tokens"
                        f", stop: {d.get('done_reason', '?')})")
            except ValueError:
                pass
        attempts.append(f"{name}: HTTP {r.status_code} in {time.perf_counter() - ta:.1f} s{info}")
        return r

    @staticmethod
    def _cut(r) -> bool:
        """The model stopped because it ran out of room (answer budget or context), not because it had finished."""
        try:
            return r.json().get("done_reason") == "length"
        except ValueError:
            return False

    @staticmethod
    def _content(r) -> tuple[str, str]:
        msg = r.json().get("message", {})
        return (msg.get("content", "") or ""), (msg.get("thinking", "") or "")


def normalize(r: dict) -> dict:
    out = dict(r)
    acc = str(out.get("accident", "uncertain")).lower().strip()
    out["accident"] = acc if acc in ("yes", "no", "uncertain") else "uncertain"
    try:
        c = float(out.get("confidence", 0.0))
    except (TypeError, ValueError):
        c = 0.0
    if c > 1.0:  # some models answer 0-100
        c = c / 100.0
    out["confidence"] = float(np.clip(c, 0.0, 1.0))
    out.setdefault("incident_type", "other")
    out.setdefault("severity", "unknown")
    out.setdefault("evidence", "")
    out["description"] = str(out.get("description") or "")
    if out.get("accident") == "yes":  # for a "no", what is absent IS the answer
        out["description"] = clean_description(out["description"])
        if out["incident_type"] == "two_wheeler_fall":
            out["description"] = solo_fall_description(out["description"])
    if isinstance(out.get("hazards"), dict):  # yes / no / unsure; booleans from a loose model count too
        hz = out["hazards"]
        out["hazards"] = {k: ("yes" if hz.get(k) is True else "no" if hz.get(k) is False
                              else str(hz.get(k) or "unsure").lower().strip()) for k in HAZARDS}
        out["hazards"] = {k: v if v in HAZARD_VALUES else "unsure" for k, v in out["hazards"].items()}
    else:
        out.pop("hazards", None)  # an older answer (cached, or a simplified request): community/safety.py copes
    if isinstance(out.get("indicators"), dict):
        out["indicators"] = {k: bool(out["indicators"].get(k, False)) for k in INDICATORS}
        if out["incident_type"] == "two_wheeler_fall" and out.get("accident") == "yes":
            out["indicators"]["vehicles_touching"] = False  # a fall with no other road user: nothing touched
        out["indicators_text"] = [INDICATOR_TEXT[k] for k in INDICATORS if out["indicators"][k]]
    else:
        out.pop("indicators", None)
    out["incident_type_text"] = TYPE_TEXT.get(out["incident_type"], out["incident_type"])
    out["severity_text"] = SEVERITY_TEXT.get(out["severity"], out["severity"])
    return out


def decide(r: dict, local_score: float, cfg: VerifierConfig) -> str:
    acc, conf = r["accident"], r["confidence"]
    if acc == "yes" and conf >= cfg.accept_conf:
        ind = r.get("indicators")
        if ind is None:
            return "verified"  # an answer without the indicator list (a simplified request): trust the verdict
        # a "yes" must point at something visible; vehicles merely touching needs a second sign (people helping)
        if any(ind.get(k) for k in STRONG_INDICATORS) or (ind.get("vehicles_touching") and ind.get("people_helping")):
            return "verified"
        return "needs_review"
    if acc == "no" and conf >= cfg.reject_conf:
        # by default the model never buries an alert on its own (a 4B model said "no, 0.98" to a truck that hit a
        # bridge): its "no" leaves the alert marked unsure. `can_dismiss: true` lets a trusted model reject it.
        # Even then, if the kinematic score is huge, the model alone does not get to bury the alert.
        return "rejected" if cfg.can_dismiss and local_score < 0.95 else "needs_review"
    return "needs_review"
