"""What volunteers read: the push, the help page, the first-aid steps. Romanian and English.

The first-aid steps are WRITTEN HERE, in advance, from standard first-aid guidance (safety first, call 112, do not
move the injured person unless in danger, breathing check, the dispatcher guides CPR, keep warm, stay). The AI never
writes medical advice: it only tells which kind of accident it is and what is visible (the fields of vlm.SCHEMA),
and that picks the set of steps below.
"""
from __future__ import annotations

WHAT = {  # incident_type -> one sentence
    "two_wheeler_fall": {"ro": "Un biciclist sau motociclist a căzut pe carosabil.",
                         "en": "A cyclist or motorcyclist has fallen on the road."},
    "vehicle_vs_two_wheeler": {"ro": "Un vehicul a lovit un biciclist sau motociclist.",
                               "en": "A vehicle has hit a cyclist or motorcyclist."},
    "vehicle_vs_pedestrian": {"ro": "Un vehicul a lovit un pieton.", "en": "A vehicle has hit a pedestrian."},
    "vehicle_collision": {"ro": "Coliziune între vehicule.", "en": "A collision between vehicles."},
    "single_vehicle": {"ro": "Un vehicul a lovit un obstacol sau a ieșit de pe drum.",
                       "en": "A vehicle has hit an obstacle or left the road."},
    "debris_or_cargo": {"ro": "Obiecte sau încărcătură căzute pe carosabil.",
                        "en": "Objects or cargo have fallen onto the road."},
    "other": {"ro": "Accident rutier.", "en": "A road accident."},
}
FLAGS = [  # (result field, sentence)
    ("injured_person_visible", {"ro": "Se vede o persoană rănită.", "en": "An injured person is visible."}),
    ("people_on_road", {"ro": "Sunt oameni pe carosabil.", "en": "There are people on the road."}),
    ("fire_or_smoke", {"ro": "Se vede fum sau foc: păstrați distanța!", "en": "Smoke or fire is visible: keep away!"}),
    ("lanes_blocked", {"ro": "Benzi blocate.", "en": "Lanes are blocked."}),
]

SAFETY = {
    "ro": "Siguranța ta e pe primul loc: nu intra în trafic. Dacă ești cu mașina, oprește în siguranță, pornește "
          "avariile, pune vesta reflectorizantă și triunghiul.",
    "en": "Your own safety comes first: do not step into traffic. If you are driving, stop safely, switch on the "
          "hazard lights, put on the reflective vest and set up the warning triangle.",
}
CALL_112 = {
    "ro": "Sună la 112 și spune unde ești, ce s-a întâmplat, câți răniți sunt și dacă respiră. Dispecerul îți spune "
          "ce să faci.",
    "en": "Call 112: say where you are, what happened, how many are injured and whether they are breathing. The "
          "dispatcher will tell you what to do.",
}
CALL_112_CONNECTED = {
    "ro": "Dispeceratul a fost anunțat automat. Sună la 112 doar dacă vezi ceva grav (persoana nu răspunde, nu "
          "respiră, e prinsă în vehicul sau e foc): dispecerul te poate ghida.",
    "en": "The dispatch centre has been alerted automatically. Call 112 only if you see something serious (the person "
          "does not respond, is not breathing, is trapped, or there is fire): the dispatcher can guide you.",
}
COMMON = {
    "ro": ["Nu muta persoana rănită decât dacă e în pericol imediat (foc, trafic).",
           "Verifică dacă răspunde și dacă respiră. Dacă nu respiră normal, spune-i dispecerului 112: te ghidează "
           "la masaj cardiac.",
           "Ține persoana caldă, vorbește-i liniștit și rămâi lângă ea până vin echipajele."],
    "en": ["Do not move the injured person unless they are in immediate danger (fire, traffic).",
           "Check whether they respond and are breathing. If they are not breathing normally, tell the 112 "
           "dispatcher: they will guide you through chest compressions.",
           "Keep the person warm, talk to them calmly and stay with them until the crews arrive."],
}
EXTRA = {
    "two_wheeler": {"ro": "Nu scoate casca unui motociclist rănit.", "en": "Do not remove an injured rider's helmet."},
    "vehicles": {"ro": "Dacă e sigur, oprește motorul vehiculelor implicate. Nu fuma în apropiere.",
                 "en": "If it is safe, switch off the engines of the vehicles involved. Do not smoke nearby."},
    "fire": {"ro": "Fum sau foc: nu te apropia de vehicul și ține-i pe ceilalți la distanță.",
             "en": "Smoke or fire: do not go near the vehicle and keep others away."},
}

UI = {
    "title": {"ro": "Ajutor necesar", "en": "Help needed"},
    "demo": {"ro": "DEMONSTRAȚIE", "en": "DEMO"},
    "away": {"ro": "la {d} de tine", "en": "{d} from you"},
    "can_help": {"ro": "Poți ajuta? Atinge pentru hartă, traseu și ce să faci.",
                 "en": "Can you help? Tap for the map, directions and what to do."},
    "route": {"ro": "Traseu", "en": "Directions"},
    "what_to_do": {"ro": "Ce să fac", "en": "What to do"},
    "call": {"ro": "Sună la 112", "en": "Call 112"},
    "test_title": {"ro": "VisionSentinel: notificare de test", "en": "VisionSentinel: test notification"},
    "test": {"ro": "Ești înscris ca voluntar. Așa vei fi anunțat dacă are loc un accident aproape de tine.",
             "en": "You are signed up as a volunteer. This is how you will be told about an accident near you."},
}


def t(key: str, lang: str, **kw) -> str:
    text = UI[key]["en" if lang == "en" else "ro"]
    return text.format(**kw) if kw else text


def what_happened(result: dict, lang: str) -> str:
    """One or two sentences from the AI's structured answer (never its free text: that is in English only)."""
    lang = "en" if lang == "en" else "ro"
    kind = result.get("incident_type") or "other"
    parts = [WHAT.get(kind, WHAT["other"])[lang]]
    parts += [text[lang] for field, text in FLAGS if result.get(field)]
    return " ".join(parts)


def steps(result: dict, lang: str, dispatch_connected: bool) -> list[str]:
    """The pre-written first-aid steps for this kind of accident."""
    lang = "en" if lang == "en" else "ro"
    kind = result.get("incident_type") or "other"
    out = [SAFETY[lang], (CALL_112_CONNECTED if dispatch_connected else CALL_112)[lang]]
    if result.get("fire_or_smoke"):
        out.append(EXTRA["fire"][lang])
    out += COMMON[lang]
    if kind in ("two_wheeler_fall", "vehicle_vs_two_wheeler"):
        out.append(EXTRA["two_wheeler"][lang])
    if kind in ("vehicle_collision", "single_vehicle") and not result.get("fire_or_smoke"):
        out.append(EXTRA["vehicles"][lang])
    return out


def distance_text(d_m: float) -> str:
    """Rounded: the volunteers' places are only kept to ~100 m, so "37 m" would be a false precision."""
    if d_m >= 950:
        return f"{d_m / 1000:.1f} km"
    return f"{max(100, round(d_m / 50) * 50):.0f} m"
