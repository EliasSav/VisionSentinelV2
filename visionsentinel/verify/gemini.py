"""A second opinion from Gemini (Google's API) when the local model is not sure.

Every confirmed incident is checked first by the local model (Qwen3-VL on our own GPU, no internet). Only when it
does not confirm the incident (it is unsure, it says "no", or it could not run) are the same frames sent to Gemini,
with the same question, the same JSON schema and the same tracker facts (`vlm.build_prompt`). Gemini is a much larger
model: it reads small, distant or partly hidden details the local one misses.

How the two opinions combine (`combine`):
  Gemini says yes (with visible evidence)       -> VERIFIED, Gemini's description goes into the alert
  local unavailable                             -> Gemini's verdict stands in for it
  both unsure / disagree / Gemini unavailable   -> the local verdict stands (the report says "AI unsure")
  both say "no", and `verifier.can_dismiss`     -> REJECTED (by default it stays "AI unsure")

Requests: `POST {url}/models/{model}:generateContent` with the key in the `x-goog-api-key` header, the images as
`inlineData` JPEGs and `responseMimeType: application/json` + `responseJsonSchema` (the schema of vlm.py).
`gemini.models` is tried in order: a quota error (429), a timeout, a busy server (5xx) or an unknown model
(404) moves on to the next one; a model that was out of quota or slow is skipped for a few minutes.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import requests

from ..config import GeminiConfig, VerifierConfig, resolve_source
from ..incidents.keyframes import Keyframe, annotate_region
from .vlm import (HAZARDS, INDICATOR_TEXT, INDICATORS, PROMPT_VERSION, SCHEMA, SYSTEM, Verification, _encode,
                  build_prompt, decide, limit_keyframes, normalize, parse_json)

OPINION_KEYS = ("accident", "confidence", "description", "evidence", "incident_type", "incident_type_text",
                "severity", "severity_text", "indicators_text", "hazards")
# the dangers that change who is called (community/safety.py): a "yes" from the local model is checked by Gemini
CHECKED_HAZARDS = ("fire", "smoke", "fuel_leak", "vehicle_overturned", "tanker_or_hazmat")


def opinion(v: Verification, by: str, cached: bool = False) -> dict:
    """What one AI said, for the dossier and the dashboard."""
    r = v.result or {}
    return {"by": by, "model": v.model, "status": v.status, "status_text": v.status_text,
            "latency_s": round(v.latency_s, 2), "error": v.error, "cached": cached,
            "result": {k: r.get(k) for k in OPINION_KEYS if k in r}}


class GeminiVerifier:
    def __init__(self, cfg: GeminiConfig, judge: VerifierConfig, api_key: str, cache_dir: Optional[Path] = None):
        self.cfg = cfg
        self.judge = judge  # accept / reject thresholds: the same rules as for the local model
        self.api_key = api_key
        self.cache_dir = cache_dir  # where answers for test clips are kept (see GeminiConfig.cache_clips)
        self.clip = ""  # the test clip being played (run.py sets it; empty for a live camera = never cached)
        self.scene = ""
        self.model: Optional[str] = None  # the last model that answered
        self.alone = False  # True when there is no local model (run.py with --no-vlm): Gemini alone decides
        self._mods: dict[str, list[str]] = {}  # per model: request simplifications a 400 asked for
        self._resting: dict[str, float] = {}  # model -> until when it is skipped (quota used up, slow, busy)

    @classmethod
    def from_settings(cls, cfg: GeminiConfig, judge: VerifierConfig,
                      cache_dir: Optional[Path] = None) -> Optional["GeminiVerifier"]:
        """None when switched off or when no API key is set (the system then works exactly as before)."""
        if not cfg.enabled:
            return None
        try:
            key = resolve_source(cfg.api_key) if cfg.api_key.startswith("env:") else cfg.api_key
        except ValueError:
            return None
        return cls(cfg, judge, key, cache_dir) if key else None

    def describe(self) -> str:
        if self.alone:
            return f"{self.cfg.models[0]} (Google), the only AI check (no local model here)"
        return f"{self.cfg.models[0]} (Google), second opinion " + (
            "on every incident" if self.cfg.when == "always" else "when the local AI is not sure")

    # ------------------------------------------------------------------ the request
    def _body(self, keyframes: list[Keyframe], incident: dict, mods: list[str]) -> dict:
        parts: list[dict] = [{"text": build_prompt(keyframes, incident, self.scene)}]
        for i, k in enumerate(keyframes, 1):
            img = k.image if k.is_crop else annotate_region(k.image, k.region)
            parts.append({"text": f"Image {i}:"})
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": _encode(img, self.cfg.max_side)}})
        gen: dict = {"responseMimeType": "application/json", "maxOutputTokens": 8192}
        if "no_schema" not in mods:
            gen["responseJsonSchema"] = SCHEMA
        if "no_thinking" not in mods and self.cfg.thinking_level:
            gen["thinkingConfig"] = {"thinkingLevel": self.cfg.thinking_level}
        return {"systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": parts}], "generationConfig": gen}

    def _post(self, model: str, body: dict, attempts: list[str], name: str) -> requests.Response:
        t0 = time.perf_counter()
        r = requests.post(f"{self.cfg.url}/models/{model}:generateContent", json=body, timeout=self.cfg.timeout_s,
                          headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
        info = ""
        if r.ok:
            try:
                u = r.json().get("usageMetadata", {})
                info = (f" (prompt {u.get('promptTokenCount', '?')} tokens, answer {u.get('candidatesTokenCount', '?')}"
                        f", thinking {u.get('thoughtsTokenCount', 0)})")
            except ValueError:
                pass
        attempts.append(f"{model} {name}: HTTP {r.status_code} in {time.perf_counter() - t0:.1f} s{info}")
        return r

    @staticmethod
    def _text(r: requests.Response) -> tuple[str, str]:
        """The answer's text (thought summaries skipped) and why it stopped."""
        d = r.json()
        cands = d.get("candidates") or []
        if not cands:
            block = (d.get("promptFeedback") or {}).get("blockReason", "no answer")
            raise ValueError(f"Gemini gave no answer ({block})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), cands[0].get("finishReason", "")

    # ------------------------------------------------------------------ verification
    def verify(self, keyframes: list[Keyframe], incident: dict) -> Verification:
        if not keyframes:
            return Verification(status="unverified", model="gemini", error="no frames to verify")
        key = self._cache_key(incident)
        hit = self._cache_get(key)
        if hit is not None:
            return hit
        keyframes = limit_keyframes(keyframes, self.cfg.max_images)
        attempts: list[str] = []
        errors: list[str] = []
        t0 = time.perf_counter()
        for model in self.cfg.models:
            if time.time() < self._resting.get(model, 0.0):  # quota used up / too slow a moment ago: skip it
                continue
            mods = self._mods.setdefault(model, [])
            try:
                try:
                    r = self._post(model, self._body(keyframes, incident, mods), attempts, "request")
                except requests.ConnectionError:  # a dropped connection (seen 13 Nov): once more, after a breath
                    attempts.append(f"{model} request: connection dropped, trying once more")
                    time.sleep(1.5)
                    r = self._post(model, self._body(keyframes, incident, mods), attempts, "request (again)")
                # a 400 = this model does not accept part of the request: simplify, remember what worked
                for mod in ("no_thinking", "no_schema"):
                    if r.status_code != 400 or mod in mods:
                        continue
                    mods.append(mod)
                    r = self._post(model, self._body(keyframes, incident, mods), attempts, mod.replace("_", " "))
                if r.status_code == 429:
                    self._resting[model] = time.time() + 600
                    errors.append(f"{model}: quota used up (HTTP 429)")
                    continue
                if r.status_code in (401, 403):
                    return Verification(status="unverified", model=model, latency_s=time.perf_counter() - t0,
                                        error=f"Gemini refused the API key (HTTP {r.status_code}): check "
                                              "GEMINI_API_KEY", attempts=attempts)
                if r.status_code >= 500:  # overloaded: give it a few minutes
                    self._resting[model] = time.time() + 300
                if not r.ok:
                    errors.append(f"{model}: HTTP {r.status_code} {r.text[:160]}")
                    continue
                text, finish = self._text(r)
                result = parse_json(text)
            except requests.Timeout:
                self._resting[model] = time.time() + 300  # do not make the next incidents wait for it too
                errors.append(f"{model}: no answer within {self.cfg.timeout_s:.0f} s")
                continue
            except Exception as e:  # noqa: BLE001
                errors.append(f"{model}: {type(e).__name__}: {e}"[:200])
                continue
            self.model = model
            repaired = bool(result.pop("_repaired", False))
            result = normalize(result)
            status = decide(result, float(incident.get("score", 0.0)), self.judge)
            note = ""
            if repaired or finish not in ("", "STOP"):
                note = f"Gemini's answer was incomplete ({finish or 'repaired'})"
                if status == "rejected":
                    status = "needs_review"
            v = Verification(status=status, model=model, latency_s=time.perf_counter() - t0, result=result,
                             images=len(keyframes), attempts=attempts, error=note)
            self._cache_put(key, v)
            return v
        return Verification(status="unverified", model=self.cfg.models[0] if self.cfg.models else "gemini",
                            latency_s=time.perf_counter() - t0, attempts=attempts,
                            error=("; ".join(errors) or "no Gemini model left to ask")[:400])

    # ------------------------------------------------------------------ test clips: one answer per moment
    def _cache_key(self, incident: dict) -> Optional[str]:
        if self.cache_dir is None or not self.cfg.cache_clips or not self.clip:
            return None
        clip = self.clip
        moment = round(float(incident.get("impact_ts", 0.0)) * 2) / 2  # the same accident, give or take 0.5 s
        key = f"{clip}|{moment:.1f}|{','.join(self.cfg.models)}|{PROMPT_VERSION}"  # a new prompt: ask again
        return hashlib.sha256(key.encode()).hexdigest()[:24]

    def _cache_get(self, key: Optional[str]) -> Optional[Verification]:
        if key is None:
            return None
        p = self.cache_dir / f"{key}.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        d.pop("status_text", None)
        v = Verification(**{k: d[k] for k in Verification.__dataclass_fields__ if k in d})
        v.attempts = [f"the answer Gemini gave for this clip at {d.get('saved_at', '?')} (same clip, same moment)"]
        v.latency_s = 0.0
        v.result = {**v.result, "cached": True}
        return v

    def _cache_put(self, key: Optional[str], v: Verification) -> None:
        if key is None or v.status == "unverified":
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            d = {**v.to_dict(), "saved_at": time.strftime("%Y-%m-%d %H:%M")}
            (self.cache_dir / f"{key}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass


def combine(local: Verification, second: Verification, judge: VerifierConfig) -> Verification:
    """One verdict from the local model's and Gemini's (see the module docstring)."""
    cached = bool((second.result or {}).get("cached"))
    ops = [opinion(local, "local"), opinion(second, "gemini", cached)]
    total = local.latency_s + second.latency_s
    attempts = list(local.attempts) + [f"gemini: {a}" for a in second.attempts]

    def from_gemini(note: str = "") -> Verification:
        return Verification(status=second.status, model=second.model, latency_s=total, result=second.result,
                            error=note, images=second.images, attempts=attempts, opinions=ops, decided_by="gemini")

    if second.status == "verified":
        return from_gemini()
    if local.status == "unverified" and second.status != "unverified":
        return from_gemini(f"the local AI could not run ({local.error[:120]}); Gemini answered instead")
    status = local.status
    both_no = (local.result or {}).get("accident") == "no" and (second.result or {}).get("accident") == "no"
    if status == "needs_review" and both_no and second.status == "rejected" and judge.can_dismiss:
        status = "rejected"  # two models, both confidently "no", and dismissing is allowed
    err = local.error
    if second.status == "unverified":
        err = "; ".join(x for x in (err, f"Gemini unavailable: {second.error[:160]}") if x)
    return Verification(status=status, model=local.model, latency_s=total, result=local.result, error=err,
                        images=local.images, attempts=attempts, opinions=ops)


class SecondOpinionVerifier:
    """The local model first; Gemini when it is not sure, or on every incident with `gemini.when: always`
    (then Gemini also checks the local model's "yes": see check_local_yes). Without a local model (a server with no
    graphics card, run.py --no-vlm) Gemini alone checks every incident."""

    def __init__(self, local, gemini: GeminiVerifier, judge: VerifierConfig):
        self.local = local  # OllamaVerifier, or None when the local AI is switched off
        self.gemini = gemini
        self.judge = judge

    def verify(self, keyframes: list[Keyframe], incident: dict) -> Verification:
        if self.local is None:  # no local model (a CPU server): Gemini is the only AI check, its verdict stands
            only = self.gemini.verify(keyframes, incident)
            only.opinions = [opinion(only, "gemini", bool((only.result or {}).get("cached")))]
            only.decided_by = "gemini"
            return only
        first = self.local.verify(keyframes, incident)
        if first.status == "verified" and self.gemini.cfg.when != "always":
            if not reported_hazards(first.result):
                return first
            # a danger decides who is called, and the small model sometimes sees one that is not there: Gemini looks
            return check_hazards(first, self.gemini.verify(keyframes, incident))
        second = self.gemini.verify(keyframes, incident)
        final = combine(first, second, self.judge)
        if first.status == "verified":  # "always" mode: Gemini checks the local yes too
            final = check_local_yes(first, second, final, self.judge)
            if final.status == "verified" and final.result is not None:
                final.result = merged_hazards(first.result, second, final.result)
        return final


def reported_hazards(result: Optional[dict]) -> list[str]:
    hz = (result or {}).get("hazards")
    return [k for k in CHECKED_HAZARDS if isinstance(hz, dict) and hz.get(k) == "yes"]


def merged_hazards(local: Optional[dict], second: Verification, base: dict) -> dict:
    """`base` (the result that stands) with the dangers as both AIs see them: the same answer -> that answer, a
    different one -> "unsure". Gemini unavailable, or an answer without hazards: the local answer stands."""
    hz1 = (local or {}).get("hazards")
    hz2 = (second.result or {}).get("hazards") if second.status != "unverified" else None
    if not isinstance(hz1, dict):
        return base
    if not isinstance(hz2, dict):  # nothing to check against: the local answer about the dangers stands
        return {**base, "hazards": dict(hz1)}
    merged = {k: hz1.get(k, "unsure") if hz1.get(k, "unsure") == hz2.get(k, "unsure") else "unsure" for k in HAZARDS}
    out = {**base, "hazards": merged, "hazards_checked_by": "both AIs"}
    seen = merged.get("fire") == "yes" or merged.get("smoke") == "yes"
    if not seen:  # the smoke / fire flags follow the checked answer (community texts and safety.py read them)
        out["fire_or_smoke"] = False
        if isinstance(out.get("indicators"), dict) and out["indicators"].get("smoke_or_fire"):
            out["indicators"] = {**out["indicators"], "smoke_or_fire": False}
            out["indicators_text"] = [INDICATOR_TEXT[k] for k in INDICATORS if out["indicators"].get(k)]
    return out


def check_hazards(first: Verification, second: Verification) -> Verification:
    """`gemini.when: unsure`, the local model said yes AND reported a danger (fire, smoke, a leak, an overturned
    vehicle, a tanker). Who is called depends on it (community/safety.py) and on 14 Nov the small model said
    "overturned" for a fallen bicycle and for a car that was not overturned, and "smoke" for the dust of an impact,
    so Gemini looks too. The verdict stays verified; the dangers are merged (merged_hazards); when Gemini also says
    yes, its (more careful) description is used, like check_local_yes."""
    cached = bool((second.result or {}).get("cached"))
    ops = [opinion(first, "local"), opinion(second, "gemini", cached)]
    attempts = list(first.attempts) + [f"gemini (dangers check): {a}" for a in second.attempts]
    both = second.status == "verified"
    base = second.result if both else first.result
    err = first.error
    if second.status == "unverified":
        err = "; ".join(x for x in (err, f"Gemini unavailable, the dangers were not double-checked: "
                                         f"{second.error[:140]}") if x)
    return Verification(status="verified", model=second.model if both else first.model,
                        latency_s=first.latency_s + second.latency_s,
                        result=merged_hazards(first.result, second, dict(base or {})), error=err,
                        images=first.images, attempts=attempts, opinions=ops, decided_by="both" if both else "")


def check_local_yes(first: Verification, second: Verification, final: Verification,
                    judge: VerifierConfig) -> Verification:
    """`gemini.when: always` and the local model said yes. The small local model sometimes "sees" damage, debris or
    an overturned car that are not in the frames (accident.mp4, 13 Nov), so:
      Gemini says yes too         -> VERIFIED by both, with Gemini's (more careful) description
      Gemini clearly says no      -> NEEDS REVIEW: the two AIs disagree, the report says "AI unsure"
      Gemini unsure / unavailable -> the local yes stands (verified)"""
    r2 = second.result or {}
    if second.status == "verified":
        final.status, final.decided_by = "verified", "both"
        final.model, final.result = second.model, second.result
        return final
    if second.status != "unverified" and r2.get("accident") == "no" and r2.get("confidence", 0) >= judge.reject_conf:
        final.status, final.decided_by = "needs_review", ""
        final.model, final.result = first.model, first.result
        final.error = (f"the two AIs disagree: the local AI sees an accident, Gemini does not "
                       f"({r2.get('confidence', 0):.0%}: {str(r2.get('evidence') or r2.get('description') or '')[:140]})")
        return final
    final.status, final.decided_by = "verified", ""
    final.model, final.result = first.model, first.result
    return final
