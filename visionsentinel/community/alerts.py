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
from . import texts
from .volunteers import VolunteerRegistry, distance_m

RESULT_FIELDS = ("incident_type", "incident_type_text", "injured_person_visible", "people_on_road", "fire_or_smoke",
                 "lanes_blocked", "vehicles_involved", "severity")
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
        }
        with self._lock:
            self.cases[token] = case
        for r in case["recipients"]:
            self.pool.submit(self._send, case, self._alert_message(case, r))
        self.emit({"type": "community.alerted", "ts": self.last_ts, "incident_id": iid, "source": source,
                   "demo": self.demo, "counts": self.counts(case),
                   "first_aid": sum(1 for r in case["recipients"] if r["first_aid"])})
        return case

    def _alert_message(self, case: dict, r: dict) -> dict:
        """The push: no emoji, the distance in the title, three buttons. A tap on it opens the help page."""
        lang = r["lang"]
        url = self.help_url(case["token"], lang, r["id"])
        away = f" {texts.t('away', lang, d=texts.distance_text(r['distance_m']))}" if r["distance_m"] is not None else ""
        title = (f"[{texts.t('demo', lang)}] " if case["demo"] else "") + f"{texts.t('title', lang)}{away}"
        body = f"{case['place']}. {texts.what_happened(case['result'], lang)} {texts.t('can_help', lang)}"
        actions = []
        if case["lat"] is not None:
            route = maps_links(case["lat"], case["lng"], r["distance_m"])["route_url"]
            actions.append({"action": "view", "label": texts.t("route", lang), "url": route})
        actions.append({"action": "view", "label": texts.t("what_to_do", lang), "url": url})
        if not self.cfg.dispatch_connected:
            actions.append({"action": "view", "label": texts.t("call", lang), "url": "tel:112"})
        return {"topic": r["topic"], "title": title, "message": body, "priority": 5, "click": url,
                "actions": actions[:3]}  # ntfy shows at most 3 buttons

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
        v = self.registry.register(data.get("lat"), data.get("lng"), data.get("radius_m"),
                                   bool(data.get("first_aid")), str(data.get("lang") or "ro"),
                                   str(data.get("place") or ""))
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
        self.emit({"type": "community.response", "ts": self.last_ts, "incident_id": case["incident_id"],
                   "status": status, "counts": counts})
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
                "steps": texts.steps(r, lang, self.cfg.dispatch_connected),
                "dispatch_connected": self.cfg.dispatch_connected, "call_text": call_text,
                "counts": self.counts(case), "lang": lang}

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
