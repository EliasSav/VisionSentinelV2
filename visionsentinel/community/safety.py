"""Is it safe to call volunteers to this accident? (A jury member's question: a burning car must not draw people in.)

The AI only DESCRIBES what it sees (vlm.SCHEMA: `hazards` yes / no / unsure, `fire_or_smoke`, `severity`, the
`smoke_or_fire` indicator). The decision is made here, by fixed rules that lean towards caution:

  help     an ordinary crash, no danger seen: everyone in range gets "help needed" (directions, what to do, 112);
           a danger the AI could not rule out about smoke / an overturned vehicle adds a caution, same people
  trained  serious injuries, smoke from a vehicle, a vehicle on its side or roof, or a fire / leak / tanker the AI could
           not rule out: only the volunteers who declared a valid first-aid certificate are called, told to look from
           a safe distance first
  hold     fire, a fuel leak, a tanker / dangerous goods: nobody is called to the scene; the volunteers in range may
           get a "keep away, call 112 if you are already safe nearby" notice instead

14 Nov, first real runs: the small local model said "overturned" for a fallen bicycle and for a car that was not
overturned, and "smoke" for the dust of an impact, so smoke / overturned holding everyone back stopped the demo and
the cyclist's fall ("not that serious"). Now they only narrow the call to first-aiders, a fallen two-wheeler is
never an "overturned vehicle", and a danger the local model reports is checked by Gemini first
(gemini.check_hazards: the two disagree -> "unsure").

The app never tells anyone that a scene is safe: it only holds people back or warns them. When the danger shows up
after the alert (a car catches fire a minute later), alerts.py sends a STOP to everyone who was called.
"""
from __future__ import annotations

from dataclasses import dataclass, field

LEVELS = ("help", "trained", "hold")
HOLD_HAZARDS = ("fire", "fuel_leak", "tanker_or_hazmat")  # "yes" -> nobody is called to the scene
CAUTION_HAZARDS = ("smoke", "vehicle_overturned")  # "yes" -> first-aiders only; "unsure" -> a caution for everyone
TWO_WHEELER = ("two_wheeler_fall",)  # a fallen bicycle / motorcycle lies on its side: that is not an overturned vehicle
UNSURE_POLICIES = ("help", "trained", "hold")

REASONS = {  # code -> (Romanian, English): short, for the push, the help page, the dashboard and the report
    "fire": ("se vede foc", "fire is visible"),
    "smoke": ("se vede fum", "smoke is visible"),
    "fire_or_smoke": ("se vede fum sau foc", "smoke or fire is visible"),
    "fuel_leak": ("se scurge combustibil sau alt lichid", "fuel or another liquid is leaking"),
    "vehicle_overturned": ("un vehicul e răsturnat", "a vehicle is overturned"),
    "tanker_or_hazmat": ("e implicată o cisternă sau un vehicul cu mărfuri periculoase",
                         "a tanker or a vehicle with dangerous goods is involved"),
    "moving_traffic": ("traficul încă trece pe lângă accident", "traffic is still moving past the crash"),
    "severe": ("rănile par grave", "the injuries look serious"),
    "unsure:fire": ("nu se poate exclude un foc", "a fire cannot be ruled out"),
    "unsure:smoke": ("nu se poate exclude fumul", "smoke cannot be ruled out"),
    "unsure:fuel_leak": ("nu se poate exclude o scurgere de combustibil", "a fuel leak cannot be ruled out"),
    "unsure:vehicle_overturned": ("nu e clar dacă un vehicul e răsturnat", "it is unclear whether a vehicle is overturned"),
    "unsure:tanker_or_hazmat": ("nu se poate exclude o cisternă / mărfuri periculoase",
                                "a tanker / dangerous goods cannot be ruled out"),
}
LEVEL_TEXT = {
    "help": ("ajutor: toți voluntarii din zonă", "help: every volunteer in range"),
    "trained": ("doar voluntarii cu curs de prim ajutor", "only volunteers with first-aid training"),
    "hold": ("nimeni chemat la fața locului (pericol)", "nobody called to the scene (danger)"),
}


@dataclass
class SafetyDecision:
    level: str = "help"
    reasons: list[str] = field(default_factory=list)  # codes of REASONS

    def text(self, lang: str = "en") -> str:
        i = 1 if lang == "en" else 0
        return ", ".join(REASONS.get(r, (r, r))[i] for r in self.reasons)

    def to_dict(self) -> dict:
        return {"level": self.level, "reasons": list(self.reasons), "reasons_text": self.text("en"),
                "reasons_text_ro": self.text("ro"), "level_text": LEVEL_TEXT[self.level][1]}


def _raise(level: str, to: str) -> str:
    return to if LEVELS.index(to) > LEVELS.index(level) else level


def assess(result: dict, unsure: str = "trained") -> SafetyDecision:
    """The level for an AI answer (its normalized `result`). `unsure` = what a fire / leak / tanker the AI could not
    rule out leads to (community.hazard_unsure: help / trained / hold)."""
    result = result or {}
    has_hz = isinstance(result.get("hazards"), dict)
    hz = dict(result["hazards"]) if has_hz else {}
    if result.get("incident_type") in TWO_WHEELER:
        hz.pop("vehicle_overturned", None)
    ind = result.get("indicators") if isinstance(result.get("indicators"), dict) else {}
    smoke_flag = bool(result.get("fire_or_smoke") or ind.get("smoke_or_fire"))
    seen = [k for k in HOLD_HAZARDS if hz.get(k) == "yes"]
    if not has_hz and smoke_flag:
        seen.insert(0, "fire_or_smoke")  # an older answer without `hazards`: smoke and fire cannot be told apart
    if seen:
        return SafetyDecision("hold", seen + [k for k in CAUTION_HAZARDS if hz.get(k) == "yes"])
    level, reasons = "help", []
    unsure_hold = [k for k in HOLD_HAZARDS if hz.get(k) == "unsure"]
    if unsure_hold and unsure in UNSURE_POLICIES and unsure != "help":
        level = _raise(level, unsure)
        reasons += [f"unsure:{k}" for k in unsure_hold]
    for k in CAUTION_HAZARDS:
        if hz.get(k) == "yes":
            level = _raise(level, "trained")
            reasons.append(k)
        elif hz.get(k) == "unsure" or (k == "smoke" and smoke_flag and hz.get("fire") != "yes"):
            reasons.append(f"unsure:{k}")  # the flag and the hazards disagree, or not ruled out: a caution
    if hz.get("moving_traffic") == "yes":  # older answers (the AI is no longer asked): a caution, not a filter
        reasons.append("moving_traffic")
    if result.get("severity") == "severe":
        level = _raise(level, "trained")
        reasons.append("severe")
    return SafetyDecision(level, list(dict.fromkeys(reasons)))


def became_dangerous(before: SafetyDecision, now: SafetyDecision) -> list[str]:
    """The dangers seen in a later look that were not there when people were called (-> a STOP push): anything that
    holds people back, or smoke that was not there before (a crashed car that starts smoking may catch fire)."""
    if before.level == "hold":
        return []
    if now.level == "hold":
        return [r for r in now.reasons if r not in before.reasons] or list(now.reasons)
    if "smoke" in now.reasons and "smoke" not in before.reasons:
        return ["smoke"]
    return []
