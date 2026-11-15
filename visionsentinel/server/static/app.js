// VisionSentinel Command: everything comes from the machine running the analysis (no CDN).
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pad = (n, w = 2) => String(Math.max(0, Math.round(n))).padStart(w, "0");
const MONO = "Consolas, 'Cascadia Mono', 'SF Mono', ui-monospace, Menlo, monospace";

const FLAG = {
  occluded: "obstacle in front of the camera", low_light: "low light", blur: "blurry image",
  low_contrast: "low contrast, possibly fog", camera_moving: "the camera is moving", frozen: "the image froze",
  scene_cut: "scene change", shake: "the camera is shaking",
};
const SIGNAL = {
  HARD_BRAKE: "Hard brake", ABRUPT_TURN: "Abrupt change of direction", COLLISION: "Contact between road users",
  OCCLUDED_ANOMALY: "Anomaly in an unseen area", VANISHED_IN_ROAD: "Road user vanished mid-road",
  STOPPED_ABRUPT: "Vehicle left stopped", PERSON_DOWN: "Person down", PEOPLE_AROUND: "People next to the vehicles",
  OBJECT_ON_ROAD: "Something left on the road", LEFT_AT_SCENE: "Vehicle left at the impact spot",
};
// overlay palette (matches the legend in style.css and viz/overlay.py): vehicles blue, two-wheelers orange, people
// green; an accident dark red, a possible one a lighter red (dashed until confirmed)
const COL = { vehicle: "#4da3ff", two_wheeler: "#ff9a2e", person: "#3ee07a", lost: "#9aa7ae", incident: "#c1121f",
  candidate: "#e5484d", rejected: "#9aa7ae", impact: "#e5484d", aftermath: "#e9f0f3" };
// km/h, approximate: L/s (the rules' unit, box sizes per second) x a typical size in metres (kinematics.TYPICAL_SIZE_M)
const SIZE_M = { car: 2.5, truck: 4.5, bus: 5.0, tram: 5.0, motorcycle: 1.5, bicycle: 1.4, person: 0.9 };
const speedText = (t) => t.v < 0.3 ? "STOPPED"
  : SIZE_M[t.label] ? `${Math.round(t.v * SIZE_M[t.label] * 3.6)} KM/H` : `${t.v.toFixed(1)} L/s`;
// the signals' texts ("Hard brake: car #1 from 3.1 to 0.3 L/s (deceleration 3.3 L/s²)") in km/h and m/s², with the
// size of the first road user named (a car if none): the same as the report (incidents/report_html.in_km_h)
const NAMED = /\b(car|truck|bus|tram|motorcycle|bicycle|person)\s*#\d+/i;
function inKmH(text) {
  if (!text || !text.includes("L/s")) return text || "";
  const m = NAMED.exec(text), size = SIZE_M[m ? m[1].toLowerCase() : "car"] || 2.5;
  const kmh = (v) => Math.round(parseFloat(v) * size * 3.6);
  return text.replace(/(\d+(?:\.\d+)?)\s*L\/s(?:²|\^2)/g, (_, v) => `${(parseFloat(v) * size).toFixed(1)} m/s²`)
    .replace(/(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s*L\/s/g, (_, a, b) => `${kmh(a)} to ${kmh(b)} km/h`)
    .replace(/(\d+(?:\.\d+)?)\s*L\/s/g, (_, v) => `${kmh(v)} km/h`);
}
// dark chips (the accident red) get light text
const inkFor = (hex) => {
  const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => {
    v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 0.2 ? "#ffffff" : "#1b1613";
};
const NAME = { vehicle: "VEHICLE", two_wheeler: "TWO-WHEELER", person: "PEDESTRIAN" };

const state = { camera: {}, stats: {}, series: [], incidents: new Map(), events: [], finished: false,
  picked: null, whyOpen: false, connected: false, caseKey: "" };
let soundOn = false;
let audio = null;

function store(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
    localStorage.setItem(key, JSON.stringify(value));
  } catch (_) { /* private mode / blocked storage: just don't remember */ }
  return null;
}

// ---------------------------------------------------------------- time
function isLive() { return state.camera.source === "live"; }
function wallOf(ts) { return state.camera.wall_t0 != null ? new Date((state.camera.wall_t0 + ts) * 1000) : null; }
function clockOf(ts) {
  const w = wallOf(ts);
  if (w) return w.toLocaleTimeString("en-GB");
  const t = Math.max(0, ts || 0);
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
}
const sec = (x) => `${(+x).toFixed(1)} s`;

// ---------------------------------------------------------------- connection
function connect() {
  const es = new EventSource("events");
  es.addEventListener("open", () => setLink(true));
  es.addEventListener("error", () => setLink(false));
  es.addEventListener("state", (m) => loadState(JSON.parse(m.data)));
  es.addEventListener("stats", (m) => onStats(JSON.parse(m.data)));
  es.addEventListener("event", (m) => onEvent(JSON.parse(m.data), true));
}
function setLink(on) {
  state.connected = on;
  $("link").className = "link " + (on ? "on" : "off");
  $("linkText").textContent = on ? "connected" : "reconnecting";
  renderStatus();
}

function loadState(s) {
  state.camera = s.camera || {};
  if (state.camera.history && !state.history) setTimeout(refreshHistory, 500);
  if (state.camera.community) setTimeout(refreshCommunity, 300);
  state.stats = s.stats || {};
  state.series = s.series || [];
  state.finished = !!s.finished;
  state.incidents = new Map((s.incidents || []).map((i) => [i.id, i]));
  state.events = [];
  $("log").innerHTML = "";
  (s.events || []).forEach((e) => onEvent(e, false));
  renderCamera();
  renderAll();
}

function onStats(st) {
  if (!st || st.ts == null) return;
  if (state.stats.ts != null && st.ts < state.stats.ts - 1) state.series = []; // the source restarted
  state.stats = st;
  state.finished = !!st.finished;
  state.series.push({ ts: st.ts, visibility: st.visibility, tracks: st.tracks, fps: st.fps });
  if (state.series.length > 900) state.series.splice(0, state.series.length - 900);
  renderKpis();
  renderTraffic();
  renderSystem();
  renderStatus();
  renderCase();
}

function onEvent(e, live) {
  state.events.push(e);
  if (state.events.length > 600) state.events.splice(0, 200);
  const t = e.type;
  if (t === "incident.created" || t === "incident.confirmed" || t === "incident.expired") {
    const prev = state.incidents.get(e.incident.id) || {};
    state.incidents.set(e.incident.id, { ...e.incident, verification_detail: prev.verification_detail,
      files: prev.files, folder: prev.folder });
    if (t === "incident.confirmed" && live) { if (state.camera.verifier === "off" && !learning()) alarm(); state.picked = null; }
  } else if (t === "incident.updated") {
    const inc = state.incidents.get(e.incident_id);
    if (inc) Object.assign(inc, { score: e.score, state: e.state });
  } else if (t.startsWith("community.")) {
    const inc = state.incidents.get(e.incident_id);
    if (inc) {
      const c = inc.community || {};
      inc.community = { ...c, counts: e.counts || c.counts, demo: e.demo ?? c.demo, level: e.level ?? c.level,
                        safety: e.safety ?? c.safety,
                        stopped: t === "community.stopped" ? (e.reasons_text || "a new danger") : c.stopped,
                        enough: t === "community.enough" ? true : c.enough };
    }
    refreshCommunity();
  } else if (t === "incident.reported") {
    if (state.incidents.has(e.incident_id) && e.folder) refreshFiles(); // the report can be opened while the AI checks
  } else if (t === "incident.verified") {
    const inc = state.incidents.get(e.incident_id);
    if (inc) {
      inc.verification = e.status;
      inc.verification_detail = e;
      if (e.folder) refreshFiles();
      if (live && e.status === "verified") alarm(); // the siren only once the AI agrees
    }
  } else if (t === "zones.updated") {
    state.camera.zones = e.zones;
    renderView();
  } else if (t === "run.waiting" || t === "run.started") {
    state.camera.waiting = t === "run.waiting";
    renderAll();
  } else if (t === "stream.down" || t === "stream.reconnected") {
    // a live camera that stopped delivering: say so, instead of showing the last picture as if it were live
    if (t === "stream.down") state.camera.stream_down = { reason: e.reason, wall: e.wall };
    else delete state.camera.stream_down;
    renderAll();
  }
  logLine(e);
  if ((t.startsWith("incident.") || t.startsWith("community.")) && live) renderAll();
}

async function refreshFiles() {
  try {
    const s = await (await fetch("api/state")).json();
    for (const i of s.incidents || []) {
      const mine = state.incidents.get(i.id);
      if (mine) { mine.files = i.files; mine.folder = i.folder; }
    }
    renderCase(true);
  } catch (_) { /* picked up on the next reload */ }
}

// ---------------------------------------------------------------- what is going on right now
// The AI alone decides: a confirmed incident waits only for its verdict (no operator buttons since 13 Nov).
function aiChecking(i) {
  return i.state === "confirmed" && (!i.verification || i.verification === "pending");
}
function activeAlarm() {
  const now = state.stats.ts ?? 0;
  return [...state.incidents.values()]
    .filter((i) => i.state === "confirmed" && i.verification !== "rejected" && now - i.impact_ts < 120)
    .sort((a, b) => b.id - a.id)[0];
}
// "Accident" (red) only when the AI agrees (local or Gemini), or when AI checks are turned off.
// Until then the system says "possible accident" (amber): a local score alone is not enough to cry wolf.
function learning() { return (state.camera.normal || {}).mode === "learning"; }
function minutes(s) { const m = (s || 0) / 60; return m < 10 ? `${m.toFixed(1)} min` : m < 120 ? `${Math.round(m)} min` : `${(m / 60).toFixed(1)} h`; }
function isAccident(i) {
  if (learning()) return false; // learning mode: nothing is an alert, it is all normal traffic being learned
  return i.verification === "verified" || (state.camera.verifier === "off" && i.state === "confirmed");
}
// a weak suspicion (one signal, low score) is only noted in the journal; the banner turns amber from 0.45 on
const SUSPECT_SCORE = 0.45;
function suspected() { return [...state.incidents.values()].filter((i) => i.state === "candidate" && (i.score || 0) >= SUSPECT_SCORE).sort((a, b) => b.id - a.id)[0]; }
function incidentKind(inc) {
  const r = (inc.verification_detail && inc.verification_detail.result) || {};
  if (r.incident_type_text && r.incident_type && r.incident_type !== "none") return r.incident_type_text.charAt(0).toUpperCase() + r.incident_type_text.slice(1);
  const k = inc.kinds || [];
  if (k.includes("COLLISION")) return "Possible collision";
  if (k.some((x) => ["VANISHED_IN_ROAD", "OBJECT_ON_ROAD", "PERSON_DOWN"].includes(x))) return "Possible fall";
  if (k.includes("OCCLUDED_ANOMALY")) return "Anomaly in an unseen area";
  return "Abnormal stop";
}
function lastSignal(inc) {
  const s = [...(inc.signals || [])].sort((a, b) => b.ts - a.ts)[0];
  return s ? inKmH(s.description) : "";
}

function status() {
  const st = state.stats, flags = st.flags || [], vis = st.visibility;
  const alarmInc = activeAlarm(), sus = suspected();
  if (!state.connected && st.ts == null) return { tone: "muted", feed: "CONNECTING", detail: "Waiting for the dashboard server", title: "Connecting to the camera.", text: "The page reconnects by itself.", stage: 0 };
  const down = state.camera.stream_down;
  if (down && !alarmInc) return { tone: "amber", feed: "CAMERA STREAM OFFLINE · RECONNECTING", detail: down.reason || "",
    title: "The camera is not sending a picture right now.", stage: 0,
    text: `${down.reason ? down.reason.charAt(0).toUpperCase() + down.reason.slice(1) + ". " : ""}VisionSentinel asks for the stream again every 30 s and carries on by itself; the picture below is the last one received.` };
  if (state.camera.waiting) return { tone: "amber", feed: "READY · WAITING FOR START", detail: state.camera.clip || "", title: "Ready. The clip starts when you press Start.",
    text: "Give the audience time to scan the QR code on the main page and subscribe, then press Start.", stage: 0 };
  if (alarmInc && learning()) return { tone: "amber", inc: alarmInc, action: "Open case", stage: 1, feed: "LEARNING · WOULD HAVE ALERTED", detail: incidentKind(alarmInc),
    title: "This would have been an alert.", text: `${incidentKind(alarmInc)} at ${clockOf(alarmInc.impact_ts)}. Learning mode: if this is normal traffic, signals like these count for less here from now on.` };
  if (alarmInc) {
    const v = alarmInc.verification_detail;
    const facts = `${incidentKind(alarmInc)} at ${clockOf(alarmInc.impact_ts)}`
      + (alarmInc.confirmed_ts != null ? `, confirmed ${sec(alarmInc.confirmed_ts - alarmInc.impact_ts)} later` : "")
      + ` (evidence score ${Math.round((alarmInc.score || 0) * 100)}/100).`;
    const desc = (v && v.description) || facts;
    const base = { tone: "red", inc: alarmInc, action: "Open incident", stage: 2, detail: incidentKind(alarmInc) };
    const maybe = { ...base, tone: "amber", action: "Open case" };
    if (!v && isAccident(alarmInc)) return { ...base, feed: "ACCIDENT CONFIRMED", title: "Accident detected.", text: facts };
    if (!v) return { ...maybe, feed: "POSSIBLE ACCIDENT · AI CHECKING", title: "Possible accident. The local AI is checking.", text: `${facts} The clearest frames are being checked now; it becomes an alarm only if the AI agrees.` };
    if (v.status === "verified") return { ...base, feed: "AI VERIFICATION COMPLETE", title: v.decided_by === "gemini" ? (geminiAlone() ? "Accident confirmed by Gemini." : "Accident confirmed by Gemini (the local AI was not sure).") : v.decided_by === "both" ? "Accident confirmed by both AIs (local + Gemini)." : "Accident confirmed by the local AI.", text: desc };
    if (v.status === "needs_review") return { ...maybe, feed: "POSSIBLE ACCIDENT · AI UNSURE", title: "Possible accident. The AI is not sure.", text: `${desc} The report says so; volunteers are only asked to help with a sure accident.` };
    return { ...maybe, feed: "POSSIBLE ACCIDENT · AI UNAVAILABLE", title: "Possible accident. The AI check was not available.", text: `${desc} The report went out without an AI check.` };
  }
  if (sus) return { tone: "amber", inc: sus, action: "Open case", stage: 1, feed: "INCIDENT SUSPECTED", detail: incidentKind(sus),
    title: "A movement needs a closer look.", text: `${lastSignal(sus) || incidentKind(sus) + "."} Gathering evidence before confirming.` };
  if (state.finished) return { tone: "muted", feed: "CLIP ENDED", detail: "Last frame shown", title: "The clip has ended.", text: "The incident history and the dossiers remain available.", stage: 0 };
  if (flags.includes("frozen")) return { tone: "muted", feed: "IMAGE FROZEN", detail: "No new frames", title: "The camera stopped sending new frames.", text: "The last frame is shown. Analysis resumes as soon as the image moves again.", stage: 0 };
  if (flags.includes("camera_moving") || flags.includes("scene_cut")) return { tone: "amber", feed: "CAMERA NOT FIXED", detail: "Conclusions paused", title: "The camera is moving.", text: "No conclusions are drawn until the view settles: a moving camera makes every road user look like it moves.", stage: 0 };
  if (flags.includes("occluded")) return { tone: "amber", feed: "CAMERA PARTIALLY OBSTRUCTED", detail: "Tracks held in memory", title: "Part of the scene is temporarily hidden.", text: "Road users behind the obstruction are remembered and their positions predicted. Predicted positions are not direct observations.", stage: 0 };
  if ((vis != null && vis < 0.6) || flags.some((f) => ["blur", "low_contrast", "low_light"].includes(f)))
    return { tone: "amber", feed: "VISIBILITY DEGRADED", detail: flags.map((f) => FLAG[f]).filter(Boolean).join(" · ") || "Low visibility", title: "Reduced visibility. Increased uncertainty.", text: "Less of the scene is clear, so the evidence counts for less. Review incidents with care.", stage: 0 };
  const n = st.tracks ?? 0;
  if (learning()) { const l = st.learn || { s: 0, n: 0 };
    return { tone: "green", feed: "LEARNING NORMAL TRAFFIC", detail: `${minutes(l.s)} observed`, title: "Learning what normal traffic looks like here.",
      text: `${minutes(l.s)} observed, ${l.n} everyday signal${l.n === 1 ? "" : "s"} noted. Alerts and AI checks are off while learning.`, stage: 0 }; }
  return { tone: "green", feed: "TRAFFIC NORMAL", detail: `${n} road user${n === 1 ? "" : "s"} in view`, title: "All clear. Eyes on the road.",
    text: `${n} road user${n === 1 ? "" : "s"} in view. No incident needs attention.`, stage: 0 };
}

// ---------------------------------------------------------------- rendering
function renderAll() { renderKpis(); renderTraffic(); renderSystem(); renderStatus(); renderCase(true); }

// no local model on this server (a CPU server): Gemini alone checks the incidents
function geminiAlone() { return state.camera.verifier === "Gemini only"; }
function host() { return (state.camera && state.camera.host) || "this laptop"; }


function renderCamera() {
  const c = state.camera, live = isLive();
  const name = c.name || "Camera";
  $("cameraName").textContent = name;
  $("introEyebrow").textContent = `CAMERA WORKSPACE · ${String(c.id || "cam").toUpperCase()}`;
  const where = c.lat != null ? `${c.lat.toFixed(4)}, ${c.lng.toFixed(4)}` : "location not set";
  $("cameraSub").textContent = live
    ? `${where} · live stream, analysed on ${host()} as it arrives`
    : `${where} · test clip ${c.clip || ""}, played back like a live camera`;
  const size = c.size ? `${c.size[0]}×${c.size[1]}` : "";
  $("sourceText").textContent = `${live ? "Live" : "Test clip"}${size ? " · " + size : ""}${c.fps ? " · " + Math.round(c.fps) + " fps" : ""}`;
  $("sourceTitle").textContent = name.split("·")[0].trim() || name;
  $("sourceTag").textContent = live ? "LIVE" : "CLIP";
  $("sourceMeta").textContent = live ? "Public stream" : (c.clip || "");
  $("stageRight").textContent = live ? "01 / LIVE STREAM" : "01 / TEST CLIP";
  const mode = $("feedMode");
  mode.className = "feed-mode" + (live ? " live" : "");
  mode.innerHTML = `<i></i>${live ? "LIVE" : "TEST CLIP / REPLAY"}${learning() ? " · LEARNING" : ""}`;
  $("footerRight").textContent = `VISIONSENTINEL 2.0 · ${(c.detector || "").toUpperCase()} · ${live ? "LIVE" : "TEST CLIP"}`;
}

function renderStatus() {
  const s = status();
  document.body.dataset.tone = s.tone;
  $("video").dataset.tone = s.tone;
  $("video").classList.toggle("alarm", s.tone === "red");
  $("bannerSymbol").textContent = s.tone === "green" ? "✓" : s.tone === "muted" ? "–" : "!";
  $("bannerTitle").textContent = s.title;
  $("bannerText").textContent = s.text;
  $("startBtn").hidden = !state.camera.waiting;
  const act = $("bannerAction");
  act.hidden = !s.action;
  if (s.action) act.firstChild.textContent = s.action + " ";
  $("feedStatus").textContent = s.feed;
  $("feedDetail").textContent = s.detail;
  const dot = { green: "green", amber: "amber", red: "red", muted: "" }[s.tone];
  $("toolbarDot").className = "dot " + dot;
  $("stageDot").className = "dot " + (s.tone === "muted" ? "" : "green");
  $("toolbarText").textContent = { green: "Watching the road", amber: s.inc ? "Gathering evidence" : "Watching with reduced certainty",
    red: "Incident in progress", muted: s.feed.charAt(0) + s.feed.slice(1).toLowerCase() }[s.tone];
  document.querySelectorAll("#stages > span").forEach((el) => el.classList.toggle("on", +el.dataset.stage <= s.stage && state.connected));
  const waiting = [...state.incidents.values()].filter(aiChecking).length;
  $("navCount").hidden = !waiting;
  $("navCount").textContent = waiting;
}

function renderKpis() {
  const st = state.stats;
  const vis = st.visibility != null ? Math.round(st.visibility * 100) : null;
  const kv = $("kVis");
  kv.textContent = vis != null ? `${vis}%` : "–";
  kv.className = vis == null ? "" : vis < 60 ? "warn" : "";
  $("kVisNote").textContent = (st.flags || []).length ? (st.flags || []).map((f) => FLAG[f] || f).join(", ") : "of the image is clear";
  $("kTracks").innerHTML = st.tracks != null ? `${pad(st.tracks)}${st.lost ? `<span>+${st.lost}</span>` : ""}` : "–";
  $("kTracksNote").textContent = st.lost ? `tracked now, +${st.lost} remembered out of sight` : "tracked right now";
  $("kFps").innerHTML = st.fps != null ? `${Math.round(st.fps)}<span class="text-unit">FPS</span>` : `–<span class="text-unit">FPS</span>`;
  const conf = [...state.incidents.values()].filter((i) => i.state === "confirmed");
  const waiting = conf.filter(aiChecking).length;
  const unsure = conf.filter((i) => ["needs_review", "unverified"].includes(i.verification)).length;
  const accidents = conf.filter(isAccident).length;
  const dismissed = conf.filter((i) => i.verification === "rejected").length;
  $("kInc").textContent = pad(accidents);
  $("kInc").className = accidents ? "bad" : "";
  $("kIncNote").textContent = waiting ? `${waiting} being checked by the AI` : unsure ? `${unsure} possible, the AI was not sure`
    : dismissed ? `${dismissed} false alarm${dismissed === 1 ? "" : "s"} filtered out` : "verified by the AI";
}

function renderTraffic() {
  const st = state.stats, c = st.counts || { cars: 0, two_wheelers: 0, heavy: 0, pedestrians: 0 };
  const total = c.cars + c.two_wheelers + c.heavy + c.pedestrians;
  $("usersTotal").textContent = total;
  const win = st.window_s || 900;
  $("usersWindow").textContent = (st.ts || 0) < win ? `since the start (${Math.max(1, Math.round((st.ts || 0) / 60))} min)` : `in the last ${Math.round(win / 60)} minutes`;
  const parts = [c.cars, c.two_wheelers, c.heavy, c.pedestrians];
  [...$("compBar").children].forEach((el, i) => { el.style.width = total ? `${(parts[i] / total) * 100}%` : "0"; });
  $("cCars").textContent = c.cars; $("cTwo").textContent = c.two_wheelers; $("cHeavy").textContent = c.heavy; $("cPed").textContent = c.pedestrians;
  $("nowTracked").textContent = `${st.tracks ?? 0} in view now`;
}

// One site, two analyses: the demo (/dashboard) links to the live Giroc camera (/live/dashboard) and back.
function renderLinks() {
  const l = (state.camera && state.camera.links) || {};
  const url = l.live || l.demo || "";
  $("navOther").hidden = !url;
  if (!url) return;
  $("navOther").href = url;
  $("navOtherText").textContent = l.live ? "Live camera" : "Demo";
}

// Short, readable names for the System panel (user, 15 Nov): "ultralytics:yolo26m.pt@1280:0:fp16" -> "YOLO26 medium ·
// graphics card", "qwen3-vl:4b-instruct · ready" -> "Qwen3-VL 4B · ready", "gemini-3.5-flash-lite (Google), second
// opinion when the local AI is not sure" -> "Gemini 3.5 Flash-Lite · when the local AI is unsure". The full ids stay in
// the terminal, incident.json and the PDF.
function niceDetector(d) {
  if (!d) return "—";
  const m = /yolo(\d+)([nsmlx])/i.exec(d);
  const size = { n: "nano", s: "small", m: "medium", l: "large", x: "extra large" }[m ? m[2].toLowerCase() : ""];
  const name = m ? `YOLO${m[1]}${size ? " " + size : ""}` : d.replace(/^\w+:/, "").split("@")[0];
  const where = /onnx|:cpu\b/i.test(d) ? "processor" : /fp16|cuda|engine|:\d+(:|$)/i.test(d) ? "graphics card" : "";
  return where ? `${name} · ${where}` : name;
}
function niceAI(t) {
  if (!t) return "—";
  return t.replace(/qwen(\d+(?:\.\d+)?)-vl:(\d+(?:\.\d+)?b)(?:-instruct|-thinking)?/gi, (_, v, b) => `Qwen${v}-VL ${b.toUpperCase()}`)
    .replace(/gemini-(\d+(?:\.\d+)?)-flash-lite/gi, "Gemini $1 Flash-Lite").replace(/gemini-(\d+(?:\.\d+)?)-(flash|pro)/gi,
      (_, v, k) => `Gemini ${v} ${k[0].toUpperCase()}${k.slice(1)}`)
    .replace(/ \(Google\)/, "").replace(/, second opinion when the local AI is not sure/, " · when the local AI is unsure")
    .replace(/, second opinion on every incident/, " · on every incident").replace(/, the only AI check.*$/, " · the only AI check");
}

// the System panel separates parts with a dash, like the Tiger figures (user, 15 Nov): "YOLO26 medium — graphics card"
const dash = (t) => String(t ?? "—").replace(/ · /g, " — ");

function renderSystem() {
  const c = state.camera, st = state.stats;
  renderLinks();
  $("nDetector").textContent = dash(niceDetector(c.detector));
  $("nVerifier").textContent = dash(niceAI((geminiAlone() && c.second_opinion) || c.verifier));
  $("nHistoryRow").hidden = !c.history;
  if (c.history) $("nHistory").textContent = dash(state.history ? state.history.status : "Tiger Data (TimescaleDB)");
  $("nSecondRow").hidden = !c.second_opinion || geminiAlone();
  if (c.second_opinion) $("nSecond").textContent = dash(niceAI(c.second_opinion));
  // where the analysis runs: this laptop (offline) or a cloud server (GPU, or CPU only with Gemini as the AI check)
  const cloud = host() !== "this laptop";
  const kind = /\bCPU\b/.test(host()) ? "CPU " : /\bGPU\b/.test(host()) ? "GPU " : "";
  $("procPill").lastChild.textContent = cloud ? `CLOUD ${kind}PROCESSING` : "LOCAL PROCESSING";
  $("infraEyebrow").textContent = cloud ? "CLOUD INFRASTRUCTURE" : "EDGE INFRASTRUCTURE";
  $("infraTitle").textContent = cloud ? "Quietly working. In the cloud." : "Quietly working. Locally.";
  $("fpsNote").textContent = cloud ? `frames analysed per second, on ${host()}` : "frames analysed per second, on device";
  $("tracksNote").textContent = cloud ? "Distinct tracks, counted on the server" : "Distinct tracks, counted on this device";
  $("footNote").textContent = cloud ? `Processed on ${host()}.` : "Processed on device.";
  const ch = c.channels || [];
  $("nDelivery").textContent = ch.length ? `${ch.join(", ")} — ${st.pending || 0} waiting` : `Not set up — alerts kept on ${host()}`;
  if (c.size) {
    const native = c.native_size && (c.native_size[0] !== c.size[0]) ? ` (from ${c.native_size[0]}×${c.native_size[1]})` : "";
    $("nVideo").textContent = `${c.size[0]}×${c.size[1]}${native} — ${Math.round(c.fps || 0)} fps`;
  }
  // a clip: just its name (user, 15 Nov: no "ended")
  $("nStream").textContent = isLive() ? `${state.camera.stream_down ? "offline, reconnecting" : state.connected ? "receiving" : "waiting"} — ${st.reconnects || 0} reconnect${st.reconnects === 1 ? "" : "s"}`
    : `Test clip ${c.clip || ""}`;
  const nm = c.normal || { mode: "off" }, l = st.learn;
  $("nNormal").textContent = nm.mode === "learning" ? `Learning · ${minutes(l ? l.s : (nm.hours || 0) * 3600)} · ${l ? l.n : nm.signals || 0} signals noted`
    : nm.mode === "using" ? `Learned from ${minutes((nm.hours || 0) * 3600)} · ${nm.signals} everyday signals` : "Not learned yet";
  const verOk = !c.verifier || !/unavailable/.test(c.verifier);
  $("nodeDot").className = "dot " + (state.connected && verOk ? "green" : "amber");
}

// ---------------------------------------------------------------- case file
const ICON = {
  bell: '<svg viewBox="0 0 24 24"><path d="M6 9a6 6 0 0 1 12 0c0 7 3 7 3 8H3c0-1 3-1 3-8m4 12h4"/></svg>',
  shield: '<svg viewBox="0 0 24 24"><path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6Z"/><path d="m8 12 3 3 5-6"/></svg>',
  eye: '<svg viewBox="0 0 24 24"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="m5 12 4 4L19 6"/></svg>',
  close: '<svg viewBox="0 0 24 24"><path d="m6 6 12 12M6 18 18 6"/></svg>',
  download: '<svg viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M7 5v14l11-7Z"/></svg>',
  arrow: '<svg viewBox="0 0 24 24"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>',
};

function caseIncident() {
  const all = [...state.incidents.values()];
  if (state.picked != null && state.incidents.has(state.picked)) return state.incidents.get(state.picked);
  return activeAlarm() || suspected() || all.filter((i) => i.state === "confirmed").sort((a, b) => b.id - a.id)[0] || null;
}

function casePill(inc) {
  if (!inc) return ["ALL CLEAR", "green"];
  if (inc.state === "candidate") return ["WATCHING", "amber"];
  if (inc.state === "expired") return ["NOT CONFIRMED", "muted"];
  const v = inc.verification_detail;
  if (!v) return ["AI CHECKING", "amber"];
  return { verified: ["VERIFIED", "red"], needs_review: ["AI UNSURE", "amber"], unverified: ["UNVERIFIED", "amber"], rejected: ["REJECTED BY AI", "muted"] }[v.status] || ["AI UNSURE", "amber"];
}

function keyframes(inc) {
  const files = (inc.files || []).filter((f) => f.startsWith("keyframes/") && !f.includes("_detail_"));
  const rel = (f) => { const m = f.match(/_([mp])(\d+\.\d)s/); return m ? (m[1] === "m" ? -1 : 1) * parseFloat(m[2]) : 0; };
  const of = (k) => files.filter((f) => f.includes(`_${k}_`)).sort((a, b) => rel(a) - rel(b));
  const before = of("before")[0], impact = of("impact")[0], after = of("after").slice(-1)[0] || of("confirmation")[0];
  return [["Before", before], ["Impact", impact], ["After", after]].filter(([, f]) => f).map(([label, f]) => ({ label, f, t: rel(f) }));
}

function aiNote(inc) {
  if (inc.state !== "confirmed") {
    return `<div class="ai-note pending"><div class="ai-head">${ICON.shield} LOCAL AI ASSESSMENT <span>NOT YET</span></div>
      <p>The incident is not confirmed yet. If it is, the clearest frames are checked here by a vision model running on ${esc(host())}.</p></div>`;
  }
  const v = inc.verification_detail;
  if (!v) return `<div class="ai-note pending"><div class="ai-head">${ICON.shield} LOCAL AI ASSESSMENT <span>RUNNING</span></div>
      <p>Checking the clearest frames before, during and after the impact<span class="dots"></span></p></div>`;
  const r = v.result || {};
  const chips = [...(r.indicators_text || [])];
  if (r.severity_text && r.severity !== "unknown") chips.push(`${r.severity_text} severity`);
  if (r.vehicles_involved) chips.push(`${r.vehicles_involved} vehicle${r.vehicles_involved === 1 ? "" : "s"}`);
  if (r.people_on_road) chips.push("people on the road");
  if (r.injured_person_visible) chips.push("injured person visible");
  if (r.lanes_blocked) chips.push("lanes blocked");
  if (r.fire_or_smoke) chips.push("smoke or fire");
  const cls = { verified: "", rejected: "", needs_review: "review", unverified: "bad" }[v.status] ?? "";
  const tag = { verified: "AGREES", rejected: "DISAGREES", needs_review: "UNSURE", unverified: "UNAVAILABLE" }[v.status] || "";
  const ops = (v.opinions || []).filter((o) => o.by === "gemini").length ? v.opinions : [];
  if (ops.length) return twoOpinions(v, ops, cls, tag, chips);
  const text = v.description || (v.status === "unverified" ? "The AI check could not run, so the alert was kept as unverified: a missed accident is worse than an extra alarm."
    : v.status === "rejected" ? "The model sees no accident in these frames: likely a false alarm."
    : v.status === "needs_review" && v.error ? "The AI's answer was incomplete or unreadable, so the incident stays a possible accident." : "");
  return `<div class="ai-note ${cls}"><div class="ai-head">${ICON.shield} LOCAL AI ASSESSMENT <span>${tag}</span></div>
    ${text ? `<p>${esc(text)}</p>` : ""}
    ${chips.length ? `<div class="chips">${chips.map((c) => `<span>${esc(c)}</span>`).join("")}</div>` : ""}
    ${v.error && v.status !== "verified" ? `<small>${esc(v.error)}</small>` : ""}</div>`;
}

// The local AI was not sure, so Gemini (Google) was asked too: both opinions, and which one settled it.
// On a server without a graphics card Gemini is the only AI check: one opinion.
function twoOpinions(v, ops, cls, tag, chips) {
  const said = ops.map((o) => (o.result || {}).accident);
  const head = v.decided_by === "gemini" ? (v.status === "verified" ? "CONFIRMED BY GEMINI" : "GEMINI'S VERDICT")
    : v.decided_by === "both" ? "BOTH AGREE"
    : said.includes("yes") && said.includes("no") ? "THE AIS DISAGREE"
    : v.status === "verified" ? "LOCAL AI CONFIRMED"
    : { rejected: "BOTH SAY NO", needs_review: "NOT SURE", unverified: "UNAVAILABLE" }[v.status] || tag;
  const one = (o) => {
    const r = o.result || {};
    const said = o.status === "unverified" ? "UNAVAILABLE" : ({ yes: "ACCIDENT", no: "NO ACCIDENT", uncertain: "UNSURE" }[r.accident] || "UNSURE");
    const pct = o.status !== "unverified" && r.confidence != null ? ` · ${Math.round(r.confidence * 100)}%` : "";
    const who = o.by === "gemini" ? "Gemini" : "Local AI";
    const text = r.description || r.evidence || o.error || "";
    return `<div class="op ${o.by}"><b>${who}</b><span>${said}${pct}</span>
      ${text ? `<p>${esc(text)}</p>` : ""}</div>`;
  };
  const title = ops.length > 1 ? "AI ASSESSMENT · TWO OPINIONS" : "AI ASSESSMENT · GEMINI";
  return `<div class="ai-note ${cls}"><div class="ai-head">${ICON.shield} ${title} <span>${head}</span></div>
    ${chips.length ? `<div class="chips">${chips.map((c) => `<span>${esc(c)}</span>`).join("")}</div>` : ""}
    <div class="ops">${ops.map(one).join("")}</div></div>`;
}

function renderCase(force) {
  const inc = caseIncident();
  const others = [...state.incidents.values()].filter((i) => !inc || i.id !== inc.id).sort((a, b) => b.id - a.id);
  const st = state.stats;
  const key = JSON.stringify([inc, others.map((o) => [o.id, o.state, o.verification]),
    inc ? 0 : [st.tracks, Math.round((st.visibility || 0) * 100)], state.camera.verifier, state.whyOpen]);
  if (!force && key === state.caseKey) return;
  state.caseKey = key;
  const [pill, pillTone] = casePill(inc);
  const history = others.length ? `<div class="history"><span class="eyebrow">OTHER INCIDENTS</span>${others.slice(0, 6).map((o) => {
    const [p] = casePill(o);
    return `<button type="button" data-pick="${o.id}"><span class="dot ${o.state === "confirmed" ? "red" : o.state === "candidate" ? "amber" : ""}"></span>#${o.id} ${esc(incidentKind(o))}<small>${clockOf(o.impact_ts)} · ${p.toLowerCase()}</small></button>`;
  }).join("")}</div>` : "";

  if (!inc) {
    $("caseBody").innerHTML = `<div class="panel-heading"><div><span class="eyebrow">CASE FILE</span><h2>Nothing happening.</h2></div><span class="pill ${pillTone}">${pill}</span></div>
      <div class="case-body">
        <div class="incident-type"><span class="event-icon calm">${ICON.shield}</span><div><strong>No open incident</strong>
          <p>${esc(state.camera.name || "Camera")}</p></div></div>
        <div class="event-meta">
          <span>Road users in view<strong>${st.tracks ?? "–"} tracked${st.lost ? `, ${st.lost} remembered` : ""}</strong></span>
          <span>Scene visibility<strong>${st.visibility != null ? Math.round(st.visibility * 100) + "%" : "–"}</strong></span>
        </div>
        <div class="ai-note"><div class="ai-head">${ICON.shield} LOCAL AI ASSESSMENT <span>STANDBY</span></div>
          <p>When an incident is confirmed, the clearest frames before, during and after the impact are checked here by a vision model running on ${esc(host())}, before anyone is alerted.</p>
          <small>${esc(state.camera.verifier || "")}</small></div>
        ${history}
      </div>`;
    return;
  }

  const confirmed = inc.state === "confirmed";
  const title = confirmed ? (inc.verification === "rejected" ? "Dismissed by the AI: likely a false alarm." : "From signal to understanding.")
    : inc.state === "candidate" ? "Something moved wrong. Gathering evidence." : "It did not add up to an accident.";
  const icon = confirmed ? `<span class="event-icon">${ICON.bell}</span>` : `<span class="event-icon warn">${ICON.eye}</span>`;
  const after = inc.confirmed_ts != null ? `confirmed ${sec(inc.confirmed_ts - inc.impact_ts)} later` : inc.state === "expired" ? "expired without confirmation" : "not confirmed yet";
  const score = Math.round((inc.score || 0) * 100);
  const frames = keyframes(inc);
  const evidence = frames.length ? `<div class="evidence-strip">${frames.map((k) =>
      `<button type="button" data-frame="${esc(k.f)}" data-label="${k.label}"><img loading="lazy" src="files/${inc.id}/${esc(k.f)}" alt="${k.label} frame"><span>${k.label} <b>${k.t > 0 ? "+" : ""}${k.t.toFixed(1)}s</b></span></button>`).join("")}</div>`
    : `<div class="evidence-wait">${confirmed ? (state.camera.dossiers === false ? "Dossiers are turned off for this run." : "The clearest before, impact and after frames appear here once the dossier is written.") : "Evidence frames are collected when the incident is confirmed."}</div>`;
  const has = (f) => (inc.files || []).includes(f);
  const report = has("report.html") ? "report.html" : has("report.pdf") ? "report.pdf" : "";  // the web report first
  const files = confirmed ? `<div class="row">
      <a class="secondary" ${report ? `href="files/${inc.id}/${report}" target="_blank" rel="noopener"` : 'aria-disabled="true"'}>${ICON.download} ${report ? "Report" : "Report…"}</a>
      <button class="secondary" type="button" data-clip="${inc.id}" ${has("clip.mp4") ? "" : 'aria-disabled="true"'}>${ICON.play} Clip</button></div>` : "";
  const signals = [...(inc.signals || [])].sort((a, b) => a.ts - b.ts);
  const why = signals.length ? `<details class="why" ${state.whyOpen ? "open" : ""}><summary>Why it raised the alarm · ${signals.length} signal${signals.length === 1 ? "" : "s"}</summary><ol>${signals.map((s) =>
    `<li><time>${clockOf(s.event_ts ?? s.ts)}</time><span>${esc(inKmH(s.description))}</span></li>`).join("")}</ol></details>` : "";

  $("caseBody").innerHTML = `<div class="panel-heading"><div><span class="eyebrow">CASE FILE / #${pad(inc.id, 3)}</span><h2>${esc(title)}</h2></div><span class="pill ${pillTone}">${pill}</span></div>
    <div class="case-body state-${esc(inc.state)}">
      <div class="incident-type">${icon}<div><strong>${esc(incidentKind(inc))}</strong><p>${esc(state.camera.name || "Camera")}${inc.inferred ? " · impact inferred, not seen directly" : ""}</p></div></div>
      <div class="event-meta">
        <span>Detected at<strong>${clockOf(inc.impact_ts)} · ${after}</strong></span>
        <span>Local evidence score<strong>${score} of 100</strong><span class="score-bar"><i style="width:${score}%"></i></span></span>
      </div>
      ${aiNote(inc)}
      ${communityNote(inc)}
      ${evidence}
      ${files ? `<div class="report-actions">${files}</div>` : ""}
      ${why}
      ${history}
    </div>`;
}

// ---------------------------------------------------------------- community (volunteers nearby)
// The safety level (community/safety.py): who was called and why, a STOP sent later, enough people on the way.
function communityNote(inc) {
  const c = inc.community;
  if (!c || !c.counts) return "";
  const n = c.counts, why = (c.safety && c.safety.reasons_text) || "";
  const demo = c.demo ? " · DEMO" : "";
  if (c.level === "hold") {
    return `<div class="case-community hold"><b>VOLUNTEERS HELD BACK${demo}</b>
      <p>Nobody was called to the scene: ${esc(why)}. ${n.notified} volunteer${n.notified === 1 ? "" : "s"} in range told to keep away.</p></div>`;
  }
  const head = c.level === "trained" ? `FIRST-AID VOLUNTEERS ONLY${demo}` : `VOLUNTEERS ASKED TO HELP${demo}`;
  const note = c.stopped ? `<p class="stop">STOP sent to everyone called: ${esc(c.stopped)}.</p>`
    : c.level === "trained" && why ? `<p>Only volunteers with a first-aid certificate were called: ${esc(why)}.</p>`
    : c.enough ? "<p>Enough people on the way: the others were told they need not come.</p>"
    : why ? `<p>Told to be careful: ${esc(why)}.</p>` : "";
  return `<div class="case-community${c.stopped ? " hold" : c.level === "trained" ? " trained" : ""}"><b>${head}</b>${note}<div class="counts"><span><strong>${n.notified}</strong>notified</span>
    <span><strong>${n.going}</strong>on the way</span><span><strong>${n.arrived}</strong>on scene</span><span><strong>${n.declined}</strong>can't</span></div></div>`;
}
// The volunteers: one line in the System panel (the sign-up QR code is on the main page, /).
async function refreshCommunity() {
  if (!state.camera || !state.camera.community) return;
  try {
    const c = await (await fetch("api/community", { cache: "no-store" })).json();
    const mode = c.live ? (c.lat == null ? "camera has no lat / lng" : "within their radius") : c.demo ? "demo: everyone" : "off for test clips";
    $("nVolRow").hidden = false;
    $("nVol").textContent = `${c.volunteers ?? 0} signed up — ${mode}`;
  } catch (_) { /* next poll */ }
}
setInterval(refreshCommunity, 15000);

// Start a clip that waits for the presenter (--wait-start / --community-demo). On a public server the operator
// password is asked once (VS_OPERATOR_PASSWORD), like the zone editor.
async function startRun() {
  let key = "";
  try { key = sessionStorage.getItem("vsOperator") || ""; } catch (_) { /* private mode */ }
  const send = () => fetch("api/start", { method: "POST", headers: { "Content-Type": "application/json", "X-Operator-Password": key }, body: "{}" });
  try {
    let r = await send();
    if (r.status === 401) {
      const pw = window.prompt("Operator password:");
      if (!pw) return false;
      key = pw; try { sessionStorage.setItem("vsOperator", pw); } catch (_) { /* this page only */ }
      r = await send();
    }
    return r.ok;
  } catch (_) { return false; }
}

// ---------------------------------------------------------------- journal
function logLine(e) {
  const t = e.type;
  let dot = "green", title = "", small = "";
  if (t === "signal") { dot = "amber"; title = SIGNAL[e.kind] || e.kind; small = inKmH(e.description); }
  else if (t === "incident.created") { dot = "amber"; title = `Possible incident #${e.incident.id}`; small = `Evidence score ${Math.round(e.incident.score * 100)} · gathering more`; }
  else if (t === "incident.confirmed") { dot = "red"; title = `Accident #${e.incident.id} confirmed`; small = `Score ${Math.round(e.incident.score * 100)} · impact and aftermath both seen`; }
  else if (t === "incident.expired") { dot = ""; title = `Incident #${e.incident.id} not confirmed`; small = "No aftermath followed; no alert"; }
  else if (t === "incident.verified") {
    dot = { verified: "red", rejected: "green", needs_review: "amber", unverified: "amber" }[e.status] || "amber";
    if (e.decided_by === "gemini" && e.status === "verified") title = `Gemini confirms accident #${e.incident_id}` + (geminiAlone() ? "" : " (the local AI was not sure)");
    else if (e.decided_by === "both" && e.status === "verified") title = `Both AIs agree: accident #${e.incident_id}`;
    else title = { verified: `Local AI agrees: accident #${e.incident_id}`, rejected: `Local AI rejects #${e.incident_id}`, needs_review: `The AI is not sure about #${e.incident_id}`, unverified: `AI check unavailable for #${e.incident_id}` }[e.status] || e.status_text;
    small = e.description || e.error || "";
  } else if (t === "zones.updated") {
    state.camera.zones = e.zones;
    renderView();
  }
  else if (t === "incident.reported") { dot = "amber"; title = `Report #${e.incident_id} written`; small = e.status === "pending" ? "Clip, frames and PDF ready · the AI check runs next" : "Clip, frames and PDF ready"; }
  else if (t === "community.alerted" && e.level === "hold") { dot = "amber"; title = `Volunteers held back from #${e.incident_id}${e.demo ? " (demo)" : ""}`; small = `Danger at the scene: ${(e.safety && e.safety.reasons_text) || "see the report"}. ${e.counts.notified} told to keep away`; }
  else if (t === "community.alerted") { dot = "red"; title = `${e.counts.notified} ${e.level === "trained" ? "first-aid " : ""}volunteer${e.counts.notified === 1 ? "" : "s"} asked to help with #${e.incident_id}${e.demo ? " (demo)" : ""}`; small = e.level === "trained" ? `Certificate holders only: ${(e.safety && e.safety.reasons_text) || ""}` : "The AI verified the accident"; }
  else if (t === "community.stopped") { dot = "red"; title = `STOP sent for #${e.incident_id}`; small = `A new danger: ${e.reasons_text}`; }
  else if (t === "community.enough") { dot = "green"; title = `Enough volunteers on the way to #${e.incident_id}`; small = `${e.told} told they need not come`; }
  else if (t === "incident.rechecked") { const hz = Object.entries((e.result && e.result.hazards) || {}).filter(([, v]) => v === "yes").map(([k]) => k.replace(/_/g, " ")); dot = hz.length ? "red" : ""; title = `Second look at #${e.incident_id}`; small = hz.length ? `Now visible: ${hz.join(", ")}` : "No new danger"; }
  else if (t === "community.response") { dot = e.status === "declined" ? "" : "green"; title = { going: "A volunteer is on the way", arrived: "A volunteer is on scene", declined: "A volunteer cannot come" }[e.status] + ` · #${e.incident_id}`; small = `${e.counts.going} on the way · ${e.counts.arrived} on scene`; }
  else if (t === "incident.alerted") { dot = "red"; title = `Alert sent for #${e.incident_id}`; small = e.reason || ""; }
  else if (t === "incident.error") { dot = "red"; title = `Error in incident #${e.incident_id}`; small = e.error; }
  else if (t === "camera.status") { dot = e.flags.length ? "amber" : "green"; title = e.flags.length ? "Camera: " + e.flags.map((f) => FLAG[f] || f).join(", ") : "Camera: clear image"; small = `Visibility ${Math.round((e.visibility || 0) * 100)}%`; }
  else if (t === "stream.reconnected") { dot = ""; title = "Live stream reconnected"; small = "A fresh link was fetched automatically"; }
  else if (t === "stream.down") { dot = "amber"; title = "Camera stream offline"; small = `${e.reason || "No frames"} · reconnecting by itself`; }
  else if (t === "zones.updated") { dot = "green"; title = "Zones updated"; const zs = e.zones.stop_zones || [], isl = zs.filter((z) => z.kind === "island").length; small = `${(e.zones.roi || []).length ? "Roadway + " : ""}${zs.length - isl} stop zones${isl ? ` + ${isl} no-people areas` : ""}, applied immediately`; }
  else return;
  const li = document.createElement("li");
  li.innerHTML = `<time>${clockOf(e.ts)}</time><i class="dot ${dot}"></i><span>${esc(title)}${small ? `<small>${esc(small)}</small>` : ""}</span>`;
  const log = $("log");
  log.prepend(li);
  while (log.children.length > 150) log.lastChild.remove();
  $("journalCount").textContent = log.children.length;
}

// ---------------------------------------------------------------- event reconstruction (last minute)
// Event reconstruction (user, 15 Nov: "looks nice but I don't understand what happens there"): the clip / the last
// minute with the story told on it - BEFORE / DURING (impact -> confirmation) / AFTER bands, the accident marker with
// its time, a scale for both lines, the warning signs as dots, and a tooltip that reads any point in plain words.
let laneHits = [], laneView = null;
function laneSpan(now) {
  // a test clip fills the chart from its start (a 13 s clip used to sit in the last fifth of a 60 s window)
  if (isLive()) return { t0: now - 60, span: 60 };
  const t0 = Math.max(0, now - 60);
  return { t0, span: Math.max(10, now - t0) };
}
function drawLane() {
  const cv = $("lane");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (!w) return;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const now = state.stats.ts ?? 0, { t0, span } = laneSpan(now);
  const X = (ts) => ((ts - t0) / span) * w;
  const top = 20, bottom = h - 22, ch = bottom - top;
  laneHits = [];
  // the axis under the chart: seconds back (live) or the clip's own time
  const live = isLive();
  $("laneFrom").textContent = live ? "−60 s" : clockOf(t0);
  $("laneMid").textContent = live ? "−30 s" : clockOf(t0 + span / 2);
  // BEFORE / DURING / AFTER around the newest confirmed accident in view
  const conf = state.events.filter((e) => e.type === "incident.confirmed" && e.incident.impact_ts >= t0 - 1).pop();
  g.font = `600 9.5px ${MONO}`; g.textBaseline = "middle";
  if (conf) {
    const xi = X(conf.incident.impact_ts), xc = X(conf.incident.confirmed_ts ?? conf.incident.impact_ts);
    g.fillStyle = "rgba(193, 18, 31, .16)"; g.fillRect(xi, top, Math.max(2, xc - xi), ch);
    g.fillStyle = "rgba(255, 255, 255, .025)"; g.fillRect(xc, top, w - xc, ch);
    const tag = (txt, x0, x1, col) => { if (x1 - x0 < g.measureText(txt).width + 8) return; g.fillStyle = col; g.fillText(txt, x0 + 5, 9); };
    tag("BEFORE", 0, xi, "#8d9aa0"); tag("DURING", xi, xc, "#e5484d"); tag("AFTER", xc, w, "#8d9aa0");
  }
  // grid
  g.strokeStyle = "rgba(41,59,61,.75)"; g.lineWidth = 1;
  for (let y = top; y <= bottom + 0.5; y += ch / 3) { g.beginPath(); g.moveTo(0, Math.round(y) + 0.5); g.lineTo(w, Math.round(y) + 0.5); g.stroke(); }
  const step = span <= 20 ? 2 : span <= 40 ? 5 : 10;
  for (let t = Math.ceil(t0 / step) * step; t <= now + 0.01; t += step) { const x = Math.round(X(t)) + 0.5; g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); }
  const pts = state.series.filter((p) => p.ts >= t0 - 1);
  const maxT = Math.max(4, ...pts.map((p) => p.tracks || 0));
  const Y = (v) => bottom - (v / maxT) * (ch - 6);
  // the two scales: road users on the left, visibility on the right
  // (drawn after the lines, on a small dark backdrop, so the lines never cross the words)
  const scales = () => {
    g.font = `10px ${MONO}`;
    for (const [txt, right] of [[`${maxT} road users`, false], ["100% visible", true]]) {
      const tw = g.measureText(txt).width + 8, x = right ? w - tw - 2 : 2;
      g.fillStyle = "rgba(21, 29, 32, .92)"; g.fillRect(x, top + 2, tw, 15);
      g.fillStyle = right ? "#9aa7ae" : "#ff9a52"; g.fillText(txt, x + 4, top + 10);
    }
  };
  if (pts.length > 1) {
    g.beginPath();
    pts.forEach((p, i) => (i ? g.lineTo(X(p.ts), Y(p.tracks || 0)) : g.moveTo(X(p.ts), Y(p.tracks || 0))));
    g.strokeStyle = "#ff8c34"; g.lineWidth = 1.8; g.lineJoin = "round"; g.stroke();
    g.lineTo(X(pts[pts.length - 1].ts), bottom); g.lineTo(X(pts[0].ts), bottom); g.closePath();
    g.fillStyle = "rgba(255, 140, 52,.08)"; g.fill();
    g.beginPath();
    pts.filter((p) => p.visibility != null).forEach((p, i) => { const y = bottom - p.visibility * (ch - 6); i ? g.lineTo(X(p.ts), y) : g.moveTo(X(p.ts), y); });
    g.setLineDash([3, 4]); g.strokeStyle = "rgba(141,158,172,.8)"; g.lineWidth = 1; g.stroke(); g.setLineDash([]);
  }
  scales();
  // warning signs as dots near the baseline (impact: red, after the impact: white); the accident as a marker
  for (const e of state.events) {
    if (e.ts < t0 || e.ts > now + 1) continue;
    if (e.type === "signal") {
      const x = X(e.event_ts ?? e.ts), y = bottom + (e.phase === "impact" ? -6 : -15);
      g.fillStyle = e.phase === "impact" ? "#e5484d" : "#e9f0f3";
      g.beginPath(); g.arc(x, y, 3.5, 0, Math.PI * 2); g.fill();
      laneHits.push({ x, y, e });
    } else if (e.type === "incident.confirmed") {
      const x = Math.round(X(e.incident.impact_ts)) + 0.5;
      g.strokeStyle = "#e5484d"; g.setLineDash([3, 3]); g.lineWidth = 1.2;
      g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); g.setLineDash([]);
      g.font = `600 10px ${MONO}`;
      const label = `Accident #${e.incident.id} · ${clockOf(e.incident.impact_ts)}`;
      const tw = g.measureText(label).width + 12;
      const lx = Math.min(x + 6, w - tw);
      g.fillStyle = "#c1121f"; g.fillRect(lx, top + 1, tw, 18);
      g.fillStyle = "#ffffff"; g.fillText(label, lx + 6, top + 10.5);
      laneHits.push({ x, y: top + 10, e, accident: true });
    }
  }
  laneView = { t0, span, w, pts, maxT };
}
// the tooltip: a warning sign (what it was, in km/h), the accident, or what the line shows at that moment
function laneTip(ev) {
  const cv = $("lane"), tip = $("laneTip");
  if (!laneView) return;
  const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
  const hit = laneHits.filter((hh) => Math.abs(hh.x - x) < 9 && Math.abs(hh.y - y) < 14)
    .sort((a, b) => Math.abs(a.x - x) - Math.abs(b.x - x))[0];
  let html;
  if (hit && hit.accident) {
    const inc = hit.e.incident;
    html = `<b>Accident #${inc.id}</b><span>${esc(clockOf(inc.impact_ts))} · confirmed ${sec((inc.confirmed_ts ?? inc.impact_ts) - inc.impact_ts)} later with an evidence score of ${Math.round((inc.score || 0) * 100)}/100</span>`;
  } else if (hit) {
    const e = hit.e;
    html = `<b>${esc(SIGNAL[e.kind] || e.kind)}${e.phase === "impact" ? " · impact sign" : " · after the impact"}</b><span>${esc(clockOf(e.event_ts ?? e.ts))} · ${esc(inKmH(e.description || ""))}</span>`;
  } else {
    const ts = laneView.t0 + (x / laneView.w) * laneView.span;
    const p = laneView.pts.reduce((a, q) => (!a || Math.abs(q.ts - ts) < Math.abs(a.ts - ts) ? q : a), null);
    if (!p || Math.abs(p.ts - ts) > 1.5) { tip.hidden = true; return; }
    html = `<b>${esc(clockOf(p.ts))}</b><span>${p.tracks ?? 0} road user${p.tracks === 1 ? "" : "s"} in view${p.visibility != null ? ` · the camera sees ${Math.round(p.visibility * 100)}% of the scene clearly` : ""}</span>`;
  }
  tip.innerHTML = html;
  tip.hidden = false;
  const tw = tip.offsetWidth;
  tip.style.left = `${Math.max(0, Math.min(x + 14, r.width - tw))}px`;
  tip.style.top = `${Math.max(0, y - tip.offsetHeight - 10)}px`;
}
$("lane").addEventListener("mousemove", laneTip);
$("lane").addEventListener("click", laneTip);
$("lane").addEventListener("mouseleave", () => { $("laneTip").hidden = true; });

// ---------------------------------------------------------------- live view: sharp vector overlay
// The server sends the clean camera frame + a description of what the system sees (boxes, labels,
// trails, occlusion map). It is drawn here at the screen's own resolution, so it stays crisp.
const layers = Object.assign({ boxes: true, labels: true, trails: true, occlusion: true, zones: false }, store("vs.layers") || {});
const ZONE_COL = { give_way: "#f6c16b", parking: "#7bdce3", bus_stop: "#d6b8ff", other: "#9aa7ae", island: "#93a5ff" };
const view = { bmp: null, meta: null };

function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  return { w, h, dpr };
}

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// Labels are laid out in priority order (incidents, moving objects, signals, remembered objects): each takes
// the first free spot (above the box, stacked higher, or just inside it). A low-priority label with no free
// spot is dropped rather than drawn over another one.
function layoutChips(g, reqs, bounds) {
  const placed = [];
  const hit = (a) => placed.some((b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h);
  for (const r of reqs.sort((a, b) => a.prio - b.prio)) {
    const fs = r.size || 10.5;
    g.font = `600 ${fs}px ${MONO}`;
    const h = Math.round(fs + 7), w = Math.ceil(g.measureText(r.text).width) + 12;
    const x = Math.round(Math.min(Math.max(r.x, bounds.minX), bounds.maxX - w));
    const ys = r.below ? [r.y, r.y + h + 2, r.y - h - 2] : [r.y - h, r.y - 2 * h - 2, r.y - 3 * h - 4];
    if (r.inside != null) ys.push(r.inside);
    const spots = ys.map((y) => ({ x, y: Math.round(Math.min(Math.max(y, bounds.minY), bounds.maxY - h)), w, h }));
    const spot = spots.find((s) => !hit(s)) || (r.optional ? null : spots[0]);
    if (spot) placed.push({ ...spot, r, fs });
  }
  for (const c of placed) {
    g.font = `600 ${c.fs}px ${MONO}`;
    if (c.r.ghost) {
      g.fillStyle = "rgba(9,19,26,.82)"; g.fillRect(c.x, c.y, c.w, c.h);
      g.strokeStyle = c.r.color; g.lineWidth = 1; g.strokeRect(c.x + 0.5, c.y + 0.5, c.w - 1, c.h - 1);
      g.fillStyle = c.r.color;
    } else {
      g.fillStyle = c.r.color; g.fillRect(c.x, c.y, c.w, c.h);
      g.fillStyle = inkFor(c.r.color);
    }
    g.textBaseline = "middle"; g.textAlign = "left";
    g.fillText(c.r.text, c.x + 6, c.y + c.h / 2 + 0.5);
  }
}

function hatch(g, x, y, w, h, color, step = 7) {
  g.save();
  g.beginPath(); g.rect(x, y, w, h); g.clip();
  g.strokeStyle = color; g.lineWidth = 2;
  g.beginPath();
  for (let k = -h; k < w; k += step) { g.moveTo(x + k, y + h); g.lineTo(x + k + h, y); }
  g.stroke();
  g.restore();
}

function renderView() {
  const cv = $("view"), m = view.meta, bmp = view.bmp;
  if (!m || !bmp) return;
  const ratio = `${m.w} / ${m.h}`;
  if (view.ratio !== ratio) { view.ratio = ratio; $("video").style.aspectRatio = ratio; } // no letterbox bars
  const { w, h, dpr } = fitCanvas(cv);
  const ui = w < 560 ? 0.8 : 1; // smaller labels on a phone
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#0d1518"; g.fillRect(0, 0, w, h);
  const s = Math.min(w / m.w, h / m.h);
  const ox = (w - m.w * s) / 2, oy = (h - m.h * s) / 2;
  const X = (x) => ox + x * s, Y = (y) => oy + y * s;
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(bmp, ox, oy, m.w * s, m.h * s);
  const bounds = { minX: ox + 4, maxX: ox + m.w * s - 4, minY: oy + 4, maxY: oy + m.h * s - 4 };
  const labels = [];

  // occlusion map: covered cells hatched amber (like a "do not trust" area), unclear cells hatched dark
  if (layers.occlusion && m.grid) {
    const cw = (m.w / m.grid.cols) * s, chh = (m.h / m.grid.rows) * s;
    const cell = (idx) => [ox + (idx % m.grid.cols) * cw, oy + Math.floor(idx / m.grid.cols) * chh];
    for (const i of m.grid.dim) { const [x, y] = cell(i); hatch(g, x, y, cw, chh, "rgba(8,12,14,.3)", 8); }
    for (const i of m.grid.occ) { const [x, y] = cell(i); g.fillStyle = "rgba(41,42,45,.35)"; g.fillRect(x, y, cw, chh); hatch(g, x, y, cw, chh, "rgba(255,191,89,.32)", 8); }
    const occ = new Set(m.grid.occ);
    g.strokeStyle = "#f6c16b"; g.lineWidth = 1; g.setLineDash([4, 3]); g.beginPath();
    for (const i of occ) { // outline only the outer edges of the covered area
      const [x, y] = cell(i), c = i % m.grid.cols;
      if (!occ.has(i - m.grid.cols)) { g.moveTo(x, y); g.lineTo(x + cw, y); }
      if (!occ.has(i + m.grid.cols)) { g.moveTo(x, y + chh); g.lineTo(x + cw, y + chh); }
      if (c === 0 || !occ.has(i - 1)) { g.moveTo(x, y); g.lineTo(x, y + chh); }
      if (c === m.grid.cols - 1 || !occ.has(i + 1)) { g.moveTo(x + cw, y); g.lineTo(x + cw, y + chh); }
    }
    g.stroke(); g.setLineDash([]);
  }

  // zones drawn in the zone editor: the roadway outline and the places where stopping is normal
  const zones = state.camera.zones;
  if (layers.zones && zones) {
    const P = (p) => [ox + p[0] * m.w * s, oy + p[1] * m.h * s];
    const path = (pts) => { g.beginPath(); pts.forEach((p, i) => { const [x, y] = P(p); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); };
    if ((zones.roi || []).length >= 3) {
      path(zones.roi); g.setLineDash([8, 5]); g.strokeStyle = "#ff8c34"; g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);
    }
    for (const z of zones.stop_zones || []) {
      const c = ZONE_COL[z.kind] || ZONE_COL.other;
      path(z.points); g.fillStyle = hexA(c, 0.14); g.fill(); g.strokeStyle = hexA(c, 0.8); g.lineWidth = 1.2; g.stroke();
    }
  }

  // trails: dashed, fading towards the past
  if (layers.trails) {
    g.lineCap = "round"; g.setLineDash([5, 4]);
    for (const t of m.tracks) {
      if (t.lost || !t.trail || t.trail.length < 2) continue;
      const n = t.trail.length;
      g.strokeStyle = COL[t.kind]; g.lineWidth = 2;
      for (let i = 1; i < n; i++) {
        g.globalAlpha = 0.15 + 0.85 * (i / (n - 1));
        g.beginPath(); g.moveTo(X(t.trail[i - 1][0]), Y(t.trail[i - 1][1])); g.lineTo(X(t.trail[i][0]), Y(t.trail[i][1])); g.stroke();
      }
    }
    g.globalAlpha = 1; g.setLineDash([]);
  }

  // boxes
  const byId = new Map(m.tracks.map((t) => [t.id, t]));
  for (const t of m.tracks) {
    const [x1, y1, x2, y2] = [X(t.box[0]), Y(t.box[1]), X(t.box[2]), Y(t.box[3])];
    const color = t.lost ? COL.lost : COL[t.kind];
    if (layers.boxes) {
      if (!t.lost) { g.fillStyle = hexA(color, 0.06); g.fillRect(x1, y1, x2 - x1, y2 - y1); }
      g.setLineDash(t.lost ? [5, 4] : []);
      g.strokeStyle = "rgba(0,0,0,.35)"; g.lineWidth = t.lost ? 2.5 : 3.5; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      g.strokeStyle = color; g.lineWidth = t.lost ? 1.25 : 2; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      g.setLineDash([]);
    }
    if (layers.labels) {
      const speed = speedText(t);
      const text = t.lost ? `#${t.id} OUT OF SIGHT ${t.unseen.toFixed(1)}s` : `${NAME[t.kind] || t.label.toUpperCase()} #${t.id} · ${speed}`;
      labels.push({ text, x: x1, y: y1 - 1, inside: y1 + 2, color, size: (t.lost ? 9.5 : 10.5) * ui, prio: t.lost ? 4 : 2, optional: t.lost, ghost: t.lost });
    }
  }

  // fresh signals (2.5 s)
  for (const e of m.signals) {
    const x = X(e.x), y = Y(e.y), col = e.impact ? COL.impact : COL.aftermath;
    const r = Math.max(10, 0.026 * m.h * s);
    g.globalAlpha = Math.max(0.35, 1 - e.age / 2.5);
    g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.stroke();
    g.beginPath(); g.moveTo(x - r * 0.45, y); g.lineTo(x + r * 0.45, y); g.moveTo(x, y - r * 0.45); g.lineTo(x, y + r * 0.45); g.stroke();
    g.globalAlpha = 1;
    if (layers.labels) labels.push({ text: e.kind.replace(/_/g, " ") + (e.inferred ? " (INFERRED)" : ""), x: x + r + 4, y: y - 9, below: true, color: col, size: 9.5 * ui, prio: 3, optional: true });
  }

  // incidents: a frame around everyone involved
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 140);
  for (const inc of m.incidents) {
    if (inc.state === "expired") continue;
    const boxes = (inc.tracks || []).map((id) => byId.get(id)).filter(Boolean).map((t) => t.box);
    let bx1, by1, bx2, by2;
    if (boxes.length) {
      bx1 = Math.min(...boxes.map((b) => b[0])); by1 = Math.min(...boxes.map((b) => b[1]));
      bx2 = Math.max(...boxes.map((b) => b[2])); by2 = Math.max(...boxes.map((b) => b[3]));
      const px = Math.max(12, (bx2 - bx1) * 0.12), py = Math.max(12, (by2 - by1) * 0.12);
      bx1 -= px; by1 -= py; bx2 += px; by2 += py;
    } else {
      const half = m.h * 0.09;
      bx1 = inc.x - half; by1 = inc.y - half; bx2 = inc.x + half; by2 = inc.y + half;
    }
    const [x1, y1, x2, y2] = [X(Math.max(0, bx1)), Y(Math.max(0, by1)), X(Math.min(m.w, bx2)), Y(Math.min(m.h, by2))];
    const confirmed = inc.state === "confirmed";
    const dismissed = inc.verification === "rejected";
    const accident = confirmed && isAccident(inc);
    const col = dismissed ? COL.rejected : accident ? COL.incident : COL.candidate;
    g.setLineDash(confirmed ? [] : [7, 5]);
    if (accident) { g.strokeStyle = hexA(col, 0.25 + 0.25 * pulse); g.lineWidth = 8; g.strokeRect(x1, y1, x2 - x1, y2 - y1); }
    g.strokeStyle = col; g.lineWidth = accident ? 3 : dismissed ? 1.5 : 2; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.setLineDash([]);
    const check = { needs_review: "AI UNSURE", unverified: "AI UNAVAILABLE" }[inc.verification] || "AI CHECKING";
    const tag = !confirmed ? `POSSIBLE INCIDENT #${inc.id}`
      : dismissed ? `#${inc.id} REJECTED BY AI`
      : accident ? `ACCIDENT #${inc.id} · ${inc.verification === "verified" ? "VERIFIED BY AI" : "CONFIRMED"}`
      : `POSSIBLE ACCIDENT #${inc.id} · ${check}`;
    labels.push({ text: tag, x: x1, y: y1 - 2, inside: y2 + 4, color: col, size: 11.5 * ui, prio: confirmed ? 0 : 1 });
  }
  if (layers.labels || labels.some((l) => l.prio <= 1)) layoutChips(g, layers.labels ? labels : labels.filter((l) => l.prio <= 1), bounds);

  // frame stamp
  const live = isLive();
  $("frameStamp").innerHTML = `FRAME ${pad(m.id, 5)}<br>${esc(clockOf(m.ts))} / ${live ? "LIVE" : "REPLAY"}`;
}

async function decodeJpeg(bytes) {
  const blob = new Blob([bytes], { type: "image/jpeg" });
  if (typeof createImageBitmap === "function") return createImageBitmap(blob);
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally { URL.revokeObjectURL(url); }
}

async function frameLoop() {
  let after = -1, failures = 0;
  for (;;) {
    try {
      const r = await fetch(`api/frame?after=${after}`, { cache: "no-store" });
      if (r.status === 204) { failures = 0; continue; }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const buf = await r.arrayBuffer();
      const n = new DataView(buf).getUint32(0);
      const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
      const bmp = await decodeJpeg(new Uint8Array(buf, 4 + n));
      if (view.bmp && view.bmp.close) view.bmp.close();
      view.bmp = bmp; view.meta = meta; after = meta.id; failures = 0;
      $("video").classList.add("live");
      renderView();
    } catch (err) {
      failures += 1;
      if (failures >= 4) { startMjpeg(); return; } // an older server or a blocked request: use the plain stream
      await sleep(1000);
    }
  }
}

function startMjpeg() {
  const img = $("stream");
  $("view").hidden = true; img.hidden = false; $("layers").disabled = true;
  img.onload = () => $("video").classList.add("live");
  img.onerror = () => { $("video").classList.remove("live"); setTimeout(startMjpeg, 2000); };
  img.src = "stream.mjpg?t=" + Date.now();
}

function initLayers() {
  for (const box of document.querySelectorAll("#layers input[data-layer]")) {
    box.checked = !!layers[box.dataset.layer];
    box.addEventListener("change", () => {
      layers[box.dataset.layer] = box.checked;
      store("vs.layers", layers);
      renderView();
    });
  }
}

// ---------------------------------------------------------------- navigation
function initNav() {
  const links = [...document.querySelectorAll(".nav a")];
  const select = (id) => links.forEach((a) => a.classList.toggle("selected", a.dataset.nav === id));
  links.forEach((a) => a.addEventListener("click", () => select(a.dataset.nav)));
  if (!("IntersectionObserver" in window)) return;
  const io = new IntersectionObserver((entries) => {
    const seen = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
    if (seen) select(seen.target.dataset.section);
  }, { rootMargin: "-35% 0px -55% 0px" });
  [["overview", ".camera-panel"], ["case", "#case"], ["journal", "#journal"], ["system", "#system"]].forEach(([id, sel]) => {
    const el = document.querySelector(sel);
    if (el) { el.dataset.section = id; io.observe(el); }
  });
}

// ---------------------------------------------------------------- sound, actions
function alarm() {
  if (!soundOn) return;
  audio = audio || new (window.AudioContext || window.webkitAudioContext)();
  const t0 = audio.currentTime;
  [0, 0.28, 0.56].forEach((d, i) => {
    const o = audio.createOscillator(), gn = audio.createGain();
    o.type = "square"; o.frequency.value = i % 2 ? 660 : 880;
    gn.gain.setValueAtTime(0.0001, t0 + d); gn.gain.exponentialRampToValueAtTime(0.18, t0 + d + 0.02);
    gn.gain.exponentialRampToValueAtTime(0.0001, t0 + d + 0.24);
    o.connect(gn).connect(audio.destination); o.start(t0 + d); o.stop(t0 + d + 0.26);
  });
}

function openMedia(kind, src, title, eyebrow) {
  const v = $("mediaVideo"), img = $("mediaImage");
  $("mediaTitle").textContent = title;
  $("mediaEyebrow").textContent = eyebrow;
  v.hidden = kind !== "video"; img.hidden = kind !== "image";
  if (kind === "video") { v.src = src; } else { v.removeAttribute("src"); img.src = src; img.alt = title; }
  $("mediaDialog").showModal();
  if (kind === "video") v.play().catch(() => {});
}

document.addEventListener("click", async (ev) => {
  const b = ev.target.closest("button");
  if (!b) return;
  if (b.id === "soundBtn") {
    soundOn = !soundOn;
    b.setAttribute("aria-pressed", String(soundOn));
    b.title = `Sound alerts: ${soundOn ? "on" : "off"}`;
    if (soundOn) { audio = audio || new (window.AudioContext || window.webkitAudioContext)(); audio.resume(); }
  } else if (b.id === "startBtn") {
    b.disabled = true;
    if (!(await startRun())) b.disabled = false;
  } else if (b.dataset.clip) {
    openMedia("video", `files/${b.dataset.clip}/clip.mp4`, `Incident #${b.dataset.clip} clip`, "EVIDENCE · CLIP");
  } else if (b.dataset.frame) {
    const inc = caseIncident();
    if (inc) openMedia("image", `files/${inc.id}/${b.dataset.frame}`, `${b.dataset.label} the impact · incident #${inc.id}`, "EVIDENCE · KEY FRAME");
  } else if (b.dataset.pick) {
    state.picked = +b.dataset.pick;
    renderCase(true);
  }
});
document.addEventListener("toggle", (ev) => { if (ev.target.classList && ev.target.classList.contains("why")) state.whyOpen = ev.target.open; }, true);
$("mediaDialog").addEventListener("close", () => $("mediaVideo").pause());

// ---------------------------------------------------------------- history (Tiger Data / TimescaleDB)
async function refreshHistory() {
  if (!state.camera || !state.camera.history) return;
  try {
    const h = await (await fetch("api/history", { cache: "no-store" })).json();
    state.history = h;
    renderHistory(h);
  } catch (_) { /* the next poll tries again */ }
}
function renderHistory(h) {
  $("historyPanel").hidden = false;
  const rows = h.traffic || [];
  const keys = ["cars", "two_wheelers", "heavy", "pedestrians"];
  const colors = ["var(--accent)", "#6b9f96", "#cfb36c", "#68808b"];
  const W = 600, H = 150, n = Math.max(24, rows.length), bw = W / n;
  const max = Math.max(1, ...rows.map((r) => keys.reduce((a, k) => a + (r[k] || 0), 0)));
  let svg = "";
  rows.slice(-n).forEach((r, i) => {
    let y = H;
    const x = (n - rows.slice(-n).length + i) * bw;
    keys.forEach((k, j) => {
      const hgt = ((r[k] || 0) / max) * (H - 12);
      if (hgt > 0) { y -= hgt; svg += `<rect x="${x + 1}" y="${y}" width="${Math.max(1, bw - 2)}" height="${hgt}" fill="${colors[j]}" stroke="none"><title>${esc(new Date(r.t).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }))} · ${k.replace("_", "-")}: ${r[k]}</title></rect>`; }
    });
  });
  if (!rows.length) svg = `<text x="300" y="80" text-anchor="middle" fill="#8d9eac" font-size="11">No hourly data yet: the first summary appears within the hour</text>`;
  $("historyChart").innerHTML = svg;
  const inc = h.incidents || {};
  const total = Object.values(inc).reduce((a, b) => a + b, 0);
  $("hIncidents").textContent = total;
  const split = [["verified", "verified"], ["needs_review", "AI unsure"], ["unverified", "unverified"], ["rejected", "rejected"]]
    .filter(([k]) => inc[k]).map(([k, label]) => `${inc[k]} ${label}`).join(" · ");
  const where = total ? `${h.incidents_live || 0} on live cameras · ${h.incidents_clips || 0} from test clips` : "";
  $("hSplit").textContent = [split, where].filter(Boolean).join(" — ") || "none yet";
  // traffic figures from Tiger's hourly continuous aggregate (user, 15 Nov: instead of the signal kinds)
  const tot = (r) => (r.cars || 0) + (r.two_wheelers || 0) + (r.heavy || 0) + (r.pedestrians || 0);
  const busiest = rows.reduce((a, r) => (!a || tot(r) > tot(a) ? r : a), null);
  const vis = rows.map((r) => r.visibility).filter((v) => v != null);
  const hour = (t) => { const d = new Date(t); return isNaN(d) ? "" : `${pad(d.getHours(), 2)}:00`; };
  const sig = (k) => (h.signals || []).filter((x) => x.kind === k).reduce((n, x) => n + (x.n || 0), 0);
  const figs = rows.length ? [
    ["Road users in 24 h", rows.reduce((n, r) => n + tot(r), 0)],
    ["Busiest hour", busiest && tot(busiest) ? `${hour(busiest.t)} — ${tot(busiest)}` : "—"],
    // driving behaviour at this camera (vs_signals_hourly): sudden braking, per hour of recorded traffic
    ["Hard brakes", `${sig("HARD_BRAKE")} — ${(sig("HARD_BRAKE") / rows.length).toFixed(1)} per hour`],
    ["Abrupt stops", `${sig("STOPPED_ABRUPT")} — ${(sig("STOPPED_ABRUPT") / rows.length).toFixed(1)} per hour`],
    ["Average visibility", vis.length ? `${Math.round(100 * vis.reduce((a, v) => a + v, 0) / vis.length)}%` : "—"],
  ] : [];
  $("hSignals").innerHTML = figs.map(([k, v]) => `<li>${esc(k)}<b>${esc(String(v))}</b></li>`).join("")
    || "<li>No traffic recorded in the last 24 hours</li>";
  $("hStatus").textContent = h.error ? `unavailable: ${h.error}` : h.status || "";
}
setInterval(refreshHistory, 60000);

function tickClock() {
  const d = new Date();
  $("clock").textContent = `${d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" }).toUpperCase()} · ${d.toLocaleTimeString("en-GB")}`;
}
setInterval(tickClock, 1000);
tickClock();
setInterval(drawLane, 250);
window.addEventListener("resize", () => { drawLane(); renderView(); });
initLayers();
initNav();
renderCase(true);
connect();
frameLoop();
