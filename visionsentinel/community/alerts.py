"""Who is asked to help with a sure accident, what they read, and what they answer.

When: an accident the AI verified (the local model, or Gemini when the local one was not sure). Never for a
suspicion or an "AI unsure" incident: sending people to a false alarm would cost their trust (and their time).
Who: the volunteers whose radius covers the camera (its lat / lng). A test clip has no real place, so clips alert
nobody unless the run is started with --community-demo: then everyone registered gets a push marked DEMO (e.g. the
jury), and the clip is placed at `community.demo_place` so the map, the distance and the directions still work.
What: a push (ntfy) "Help needed 350 m from you" with three buttons (Directions = Google Maps from the phone's own
position, What to do = the help page, Call 112) and a tap = the help page: where (map), what is visible (from the
AI's structured answer; never images, never plates), the pre-written first-aid steps (texts.py), a call-112 button,
and "on my way / on scene / I can't". The answers appear in the dashboard's case file.
Safety first (safety.py): fire, smoke, a fuel leak, an overturned vehicle or a tanker -> nobody is called, the
volunteers in range get "keep away" instead; serious injuries, moving traffic or a danger the AI could not rule out ->
only the volunteers with a first-aid certificate. Only people who accepted the sign-up terms are ever called. After
`max_going` "on my way" answers the others are told they need not come; a later look at the scene that finds a new
danger (`incident.rechecked`, from the incident manager) sends a STOP to everyone who was called.
"""
from __future__ import annotations

import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional
from urllib.parse import urlencode, urlparse

import requests

from ..config import CommunityConfig
from . import safety, texts
from .volunteers import VolunteerRegistry, accepted_terms, distance_m

RESULT_FIELDS = ("incident_type", "incident_type_text", "injured_person_visible", "people_on_road", "fire_or_smoke",
                 "lanes_blocked", "vehicles_involved", "severity", "hazards", "indicators")
KIND_TO_TYPE = [("PERSON_DOWN", "other"), ("VANISHED_IN_ROAD", "two_wheeler_fall"), ("COLLISION", "vehicle_collision")]
STATUSES = ("going", "arrived", "declined")
WALK_MAX_M = 1500  # directions on foot up to here, by car beyond


def maps_links(lat: float, lng: float, distance: Optional[float] = None) -> dict:
    """A pin, directions from wherever the phone is (Google Maps asks the phone for its position), and Waze."""
    where = f"{lat:.5f},{lng:.5f}"
    route = {"api": "1", "destination": where}
    if distance is not None:
        route["travelmode"] = "walking" if distance <= WALK_MAX_M else "driving"
    return {"maps_url": "https://www.google.com/maps/search/?" + urlencode({"api": "1", "query": where}),
            "route_url": "https://www.google.com/maps/dir/?" + urlencode(route),
            "waze_url": "https://waze.com/ul?" + urlencode({"ll": where, "navigate": "yes"})}


class CommunityAlerter:
    def __init__(self, cfg: CommunityConfig, registry: VolunteerRegistry, place: str, lat: Optional[float],
                 lng: Optional[float], live: bool, demo: bool = False, public_url: str = "",
                 publish: Optional[Callable[[dict], None]] = None, emit: Optional[Callable[[dict], None]] = None):
        self.cfg = cfg
        self.registry = registry
        self.live = live
        self.demo = demo and not live  # a test clip played for a demonstration
        if self.demo and (lat is None or lng is None):  # a clip has no real place: show it at the demo place
            place, lat, lng = cfg.demo_place, cfg.demo_lat, cfg.demo_lng
        self.place = place if live else f"{place} ({texts.t('demo', 'en').lower()})"
        self.lat, self.lng = lat, lng
        self.public_url = public_url.rstrip("/")
        self.publish = publish or self._post
        self.emit = emit or (lambda e: None)
        self.cases: dict[str, dict] = {}  # help token -> case
        self.by_incident: dict[int, str] = {}
        self.results: dict[int, dict] = {}  # incident id -> the AI's latest structured answer (+ its description)
        self.kinds: dict[int, list] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="community")
        self._lock = threading.Lock()
        self.last_ts = 0.0

    @property
    def active(self) -> bool:
        """Live cameras always; test clips only for a demonstration (the cloud demo loop must not spam people)."""
        return self.live or self.demo

    # ------------------------------------------------------------------ inputs
    def on_event(self, e: dict) -> None:
        t = e.get("type")
        if e.get("ts") is not None:
            self.last_ts = float(e["ts"])
        if t == "incident.confirmed":
            self.kinds[e["incident"]["id"]] = list(e["incident"].get("kinds") or [])
        elif t == "incident.verified":
            iid = e["incident_id"]
            r = {k: (e.get("result") or {}).get(k) for k in RESULT_FIELDS}
            r["description"] = e.get("description") or ""
            self.results[iid] = r
            if e.get("status") == "verified":
                self.alert(iid, source="ai")
        elif t == "incident.rechecked":  # a later look at the scene, after people were called
            self.recheck(e["incident_id"], e.get("result") or {})

    # ------------------------------------------------------------------ alerting
    def alert(self, iid: int, source: str = "ai") -> Optional[dict]:
        if not self.cfg.enabled or not self.active:
            return None
        with self._lock:
            if iid in self.by_incident:
                return self.cases[self.by_incident[iid]]
            token = secrets.token_urlsafe(12)
            self.by_incident[iid] = token
        result = dict(self.results.get(iid) or {})
        if not result.get("incident_type"):
            kinds = self.kinds.get(iid, [])
            result["incident_type"] = next((typ for k, typ in KIND_TO_TYPE if k in kinds), "other")
        geo = self.lat is not None and self.lng is not None
        if self.demo or not geo:
            candidates = self.registry.everyone()  # a demo: everyone signed up (the jury), wherever they are
            if geo:
                candidates = sorted(((v, distance_m(self.lat, self.lng, v["lat"], v["lng"])) for v, _ in candidates),
                                    key=lambda x: x[1])
        else:
            candidates = self.registry.near(self.lat, self.lng)
        decision = safety.assess(result, self.cfg.hazard_unsure)
        candidates = [(v, d) for v, d in candidates if accepted_terms(v)]  # 18+, own responsibility, own safety
        if decision.level == "trained":  # serious, or a danger not ruled out: first-aid certificate holders only
            candidates = [(v, d) for v, d in candidates if v.get("first_aid")]
        elif decision.level == "hold" and not self.cfg.hold_notice:  # danger: nobody is called, nobody is told
            candidates = []
        if self.demo:  # a demonstration: every run alerts (the limit protects real volunteers from a bad day)
            recipients = list(candidates)
        else:
            recipients = [(v, d) for v, d in candidates
                          if self.registry.note_alert(v["id"], self.cfg.max_alerts_per_10min)]
        case = {
            "token": token, "incident_id": iid, "place": self.place, "lat": self.lat, "lng": self.lng,
            **(maps_links(self.lat, self.lng) if geo else {"maps_url": None, "route_url": None, "waze_url": None}),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "result": result, "demo": self.demo, "source": source,
            "recipients": [{"id": v["id"], "topic": v["topic"], "lang": v["lang"],
                            "distance_m": round(d) if d is not None else None,
                            "radius_m": v.get("radius_m"), "first_aid": v.get("first_aid", False)}
                           for v, d in recipients],
            "responses": {}, "errors": [],
            "safety": decision.to_dict(), "level": decision.level, "stopped": [], "enough_sent": False,
        }
        with self._lock:
            self.cases[token] = case
        for r in case["recipients"]:
            msg = self._hold_message(case, r) if decision.level == "hold" else self._alert_message(case, r)
            self.pool.submit(self._send, case, msg)
        self.emit({"type": "community.alerted", "ts": self.last_ts, "incident_id": iid, "source": source,
                   "demo": self.demo, "counts": self.counts(case), "level": decision.level,
                   "safety": decision.to_dict(),
                   "first_aid": sum(1 for r in case["recipients"] if r["first_aid"])})
        return case

    def recheck(self, iid: int, result: dict) -> Optional[list[str]]:
        """A later look at the scene. A new danger (a car caught fire) sends a STOP to everyone who was called."""
        token = self.by_incident.get(iid)
        case = self.cases.get(token) if token else None
        if case is None or case["stopped"]:
            return None
        before = safety.SafetyDecision(case["level"], list(case["safety"].get("reasons", [])))
        now = safety.assess({**case["result"], **{k: v for k, v in result.items() if v is not None}},
                            self.cfg.hazard_unsure)
        new = safety.became_dangerous(before, now)
        if not new:
            return None
        why = safety.SafetyDecision("hold", new)
        case["stopped"] = new
        case["safety"] = {**now.to_dict(), "was": case["level"]}
        for r in case["recipients"]:
            lang = r["lang"]
            msg = {"topic": r["topic"], "title": texts.t("stop_title", lang), "priority": 5,
                   "message": texts.t("stop_body", lang, place=case["place"], why=why.text(lang)),
                   "click": self.help_url(case["token"], lang, r["id"])}
            if not self.cfg.dispatch_connected:
                msg["actions"] = [{"action": "view", "label": texts.t("call", lang), "url": "tel:112"}]
            self.pool.submit(self._send, case, msg)
        self.emit({"type": "community.stopped", "ts": self.last_ts, "incident_id": iid, "reasons": new,
                   "reasons_text": why.text("en"), "counts": self.counts(case)})
        return new

    def _alert_message(self, case: dict, r: dict) -> dict:
        """The push: no emoji, the distance in the title, three buttons. A tap on it opens the help page."""
        lang = r["lang"]
        url = self.help_url(case["token"], lang, r["id"])
        away = f" {texts.t('away', lang, d=texts.distance_text(r['distance_m']))}" if r["distance_m"] is not None else ""
        head = texts.t("title_trained" if case["level"] == "trained" else "title", lang)
        title = (f"[{texts.t('demo', lang)}] " if case["demo"] else "") + f"{head}{away}"
        body = f"{case['place']}. {texts.what_happened(case['result'], lang)} {texts.t('can_help', lang)}"
        if case["safety"].get("reasons"):  # trained, or help with a caution (traffic still moving past)
            why = safety.SafetyDecision(case["level"], case["safety"]["reasons"]).text(lang)
            body = f"{case['place']}. {texts.what_happened(case['result'], lang)} {texts.t('caution', lang, why=why)}"
        actions = []
        if case["lat"] is not None:
            route = maps_links(case["lat"], case["lng"], r["distance_m"])["route_url"]
            actions.append({"action": "view", "label": texts.t("route", lang), "url": route})
        actions.append({"action": "view", "label": texts.t("what_to_do", lang), "url": url})
        if not self.cfg.dispatch_connected:
            actions.append({"action": "view", "label": texts.t("call", lang), "url": "tel:112"})
        return {"topic": r["topic"], "title": title, "message": body, "priority": 5, "click": url,
                "actions": actions[:3]}  # ntfy shows at most 3 buttons

    def _hold_message(self, case: dict, r: dict) -> dict:
        """Danger at the scene: nobody is called; the volunteers in range are told to keep away (no directions)."""
        lang = r["lang"]
        why = safety.SafetyDecision("hold", case["safety"].get("reasons", [])).text(lang)
        title = (f"[{texts.t('demo', lang)}] " if case["demo"] else "") + texts.t("hold_title", lang)
        msg = {"topic": r["topic"], "title": title, "priority": 4,
               "message": texts.t("hold_body", lang, place=case["place"], why=why),
               "click": self.help_url(case["token"], lang, r["id"])}
        if not self.cfg.dispatch_connected:
            msg["actions"] = [{"action": "view", "label": texts.t("call", lang), "url": "tel:112"}]
        return msg

    def _send(self, case: dict, payload: dict) -> None:
        try:
            self.publish(payload)
        except Exception as e:  # noqa: BLE001 - one unreachable phone must not stop the others
            case["errors"] = (case["errors"] + [f"{type(e).__name__}: {e}"[:160]])[-10:]

    def _post(self, payload: dict) -> None:
        r = requests.post(self.cfg.ntfy_url.rstrip("/"), json=payload, timeout=10)
        r.raise_for_status()

    def help_url(self, token: str, lang: str, vid: str = "") -> str:
        return f"{self.public_url}/help/{token}?lang={lang}" + (f"&v={vid}" if vid else "")

    # ------------------------------------------------------------------ the volunteers' side (web routes)
    def register(self, data: dict) -> dict:
        if data.get("accept_terms") is not True:  # 18+, own responsibility, own safety first, 112 first
            raise ValueError("to sign up, confirm that you are at least 18 and accept the terms")
        v = self.registry.register(data.get("lat"), data.get("lng"), data.get("radius_m"),
                                   bool(data.get("first_aid")), str(data.get("lang") or "ro"),
                                   str(data.get("place") or ""), terms=self.cfg.terms_version)
        host = urlparse(self.cfg.ntfy_url).netloc or "ntfy.sh"
        return {"topic": v["topic"], "token": v["token"], "radius_m": v["radius_m"], "lang": v["lang"],
                "subscribe_url": f"{self.cfg.ntfy_url.rstrip('/')}/{v['topic']}", "app_url": f"ntfy://{host}/{v['topic']}"}

    def unregister(self, token: str) -> bool:
        return self.registry.remove(token)

    def test(self, token: str) -> bool:
        v = self.registry.by_token(token)
        if v is None:
            return False
        lang = v["lang"]
        self.publish({"topic": v["topic"], "title": texts.t("test_title", lang), "message": texts.t("test", lang),
                      "priority": 3})
        return True

    def respond(self, token: str, status: str, who: str) -> Optional[dict]:
        if status not in STATUSES or not who:
            return None
        with self._lock:
            case = self.cases.get(token)
            if case is None:
                return None
            if len(case["responses"]) >= 500 and who not in case["responses"]:
                return self.counts(case)
            case["responses"][str(who)[:40]] = status
            counts = self.counts(case)
            enough = (status == "going" and not case["enough_sent"] and case["level"] != "hold"
                      and not case["stopped"] and counts["going"] >= self.cfg.max_going > 0)
            if enough:
                case["enough_sent"] = True
        self.emit({"type": "community.response", "ts": self.last_ts, "incident_id": case["incident_id"],
                   "status": status, "counts": counts})
        if enough:  # no crowd at the scene: the others need not come
            busy = {w for w, st in case["responses"].items() if st in ("going", "arrived")}
            others = [r for r in case["recipients"] if r["id"] not in busy]
            for r in others:
                lang = r["lang"]
                self.pool.submit(self._send, case, {
                    "topic": r["topic"], "title": texts.t("enough_title", lang), "priority": 3,
                    "message": texts.t("enough_body", lang, place=case["place"], n=counts["going"]),
                    "click": self.help_url(case["token"], lang, r["id"])})
            self.emit({"type": "community.enough", "ts": self.last_ts, "incident_id": case["incident_id"],
                       "told": len(others), "counts": counts})
        return counts

    def help_info(self, token: str, lang: str = "ro", vid: str = "") -> Optional[dict]:
        """What the help page shows. `vid` (from the push link) = which volunteer opened it: their distance and
        directions on foot or by car; never their place."""
        case = self.cases.get(token)
        if case is None:
            return None
        lang = "en" if lang == "en" else "ro"
        r = case["result"]
        geo = case["lat"] is not None
        gps = f" (GPS {case['lat']:.5f}, {case['lng']:.5f})" if geo else ""
        call_text = {"ro": f"Accident rutier la {case['place']}{gps}. {texts.what_happened(r, 'ro')}",
                     "en": f"Road accident at {case['place']}{gps}. {texts.what_happened(r, 'en')}"}[lang]
        me = next((x for x in case["recipients"] if vid and x["id"] == vid), None)
        dist = me["distance_m"] if me is not None else None
        links = maps_links(case["lat"], case["lng"], dist) if geo else {"maps_url": None, "route_url": None,
                                                                        "waze_url": None}
        return {"incident_id": case["incident_id"], "place": case["place"], "lat": case["lat"], "lng": case["lng"], **links,
                "time": case["time"],
                "demo": case["demo"], "distance_m": dist,
                "distance_text": texts.distance_text(dist) if dist is not None else "",
                "inside_radius": (dist <= me["radius_m"]) if dist is not None and me.get("radius_m") else None,
                "what": texts.what_happened(r, lang), "ai_description": r.get("description") or "",
                "steps": (texts.hold_steps(lang) if case["level"] == "hold" or case["stopped"]
                          else texts.steps(r, lang, self.cfg.dispatch_connected)),
                "dispatch_connected": self.cfg.dispatch_connected, "call_text": call_text,
                "counts": self.counts(case), "lang": lang,
                # safety: the level this case was sent at, why, a STOP, and whether enough people are on the way
                "level": case["level"],
                "level_reasons": safety.SafetyDecision(case["level"], case["safety"].get("reasons", [])).text(lang)
                if not case["stopped"] else "",
                "stopped": safety.SafetyDecision("hold", case["stopped"]).text(lang) if case["stopped"] else "",
                "enough": bool(case["enough_sent"]), "max_going": self.cfg.max_going}

    @staticmethod
    def counts(case: dict) -> dict:
        vals = list(case["responses"].values())
        return {"notified": len(case["recipients"]), "going": vals.count("going"), "arrived": vals.count("arrived"),
                "declined": vals.count("declined")}

    def status(self) -> dict:
        return {"enabled": self.cfg.enabled, "active": self.active, "live": self.live, "demo": self.demo,
                "volunteers": self.registry.count(), "volunteer_url": f"{self.public_url}/volunteer",
                "radii_m": self.registry.radii_m, "default_radius_m": self.registry.default_radius_m,
                "place": self.place, "lat": self.lat, "lng": self.lng, "dispatch_connected": self.cfg.dispatch_connected}

    def close(self) -> None:
        self.pool.shutdown(wait=False)  # pushes already queued are still sent before the program exits
