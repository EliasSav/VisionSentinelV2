// VisionSentinel zone editor: draw the roadway and the places where stopping is normal, on the camera image.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const KIND = {
  roi: { name: "Roadway", color: "#b6d99b" },
  give_way: { name: "Give-way line", color: "#f6c16b" },
  parking: { name: "Parking", color: "#7bdce3" },
  bus_stop: { name: "Bus stop", color: "#d6b8ff" },
  other: { name: "Other stop area", color: "#9aa7ae" },
  island: { name: "No people here", color: "#93a5ff" },
};

const ed = { img: null, w: 16, h: 9, roi: [], stops: [], saved: null, draft: [], selected: null, drag: null, hover: null, dirty: false };

// ---------------------------------------------------------------- data
async function loadZones() {
  const z = await (await fetch("/api/zones", { cache: "no-store" })).json();
  ed.saved = JSON.parse(JSON.stringify(z));
  ed.roi = (z.roi || []).map((p) => [p[0], p[1]]);
  ed.stops = (z.stop_zones || []).map((s) => ({ name: s.name, kind: s.kind || "other", points: s.points.map((p) => [p[0], p[1]]) }));
  ed.selected = null; ed.draft = []; setDirty(false);
  renderList(); draw();
}

async function loadFrame() {
  try {
    const r = await fetch("/api/frame?after=-1", { cache: "no-store" });
    if (r.status !== 200) { setStatus("No frame yet, retrying…", ""); setTimeout(loadFrame, 1500); return; }
    const buf = await r.arrayBuffer();
    const n = new DataView(buf).getUint32(0);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const bmp = await createImageBitmap(new Blob([new Uint8Array(buf, 4 + n)], { type: "image/jpeg" }));
    if (ed.img && ed.img.close) ed.img.close();
    ed.img = bmp; ed.w = meta.w; ed.h = meta.h;
    $("zview").style.aspectRatio = `${meta.w} / ${meta.h}`;
    $("zview").classList.add("live");
    draw();
    if (!ed.dirty) setStatus("Ready. Pick what you are marking, then click on the image.", "green");
  } catch (e) {
    setStatus("Cannot load the camera image: " + e.message, "amber");
    setTimeout(loadFrame, 3000);
  }
}

async function save() {
  const body = { roi: ed.roi, stop_zones: ed.stops.map((s) => ({ name: s.name, kind: s.kind, points: s.points })) };
  setStatus("Saving…", "");
  const opts = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let key = "";
  try { key = sessionStorage.getItem("vsOperator") || ""; } catch (_) { /* private mode */ }
  const send = () => fetch("/api/zones", { ...opts, headers: { ...opts.headers, "X-Operator-Password": key } });
  let r = await send();
  if (r.status === 401) { // a public server: only the operator may change the zones
    const pw = window.prompt("Operator password:");
    if (pw) { key = pw; try { sessionStorage.setItem("vsOperator", pw); } catch (_) { /* this page only */ } r = await send(); }
  }
  const res = await r.json().catch(() => ({}));
  if (!r.ok || !res.ok) { setStatus("Not saved: " + (res.error || r.status), "amber"); return; }
  ed.saved = res.zones; setDirty(false);
  setStatus(`Saved and applied: ${ed.roi.length ? "roadway + " : ""}${ed.stops.length} stop zone${ed.stops.length === 1 ? "" : "s"}.`, "green");
}

function setDirty(d) {
  ed.dirty = d;
  $("saveBtn").textContent = d ? "Save and apply" : "Saved";
}
function setStatus(text, tone) { $("status").textContent = text; $("statusDot").className = "dot " + (tone || ""); }
const tool = () => document.querySelector('input[name="tool"]:checked').value;

// ---------------------------------------------------------------- geometry
function view() {
  const cv = $("zcanvas");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const s = Math.min(w / ed.w, h / ed.h);
  return { w, h, dpr, ox: (w - ed.w * s) / 2, oy: (h - ed.h * s) / 2, sw: ed.w * s, sh: ed.h * s };
}
function toScreen(p, v) { return [v.ox + p[0] * v.sw, v.oy + p[1] * v.sh]; }
function toNorm(ev, v) {
  const r = $("zcanvas").getBoundingClientRect();
  const x = (ev.clientX - r.left - v.ox) / v.sw, y = (ev.clientY - r.top - v.oy) / v.sh;
  return [Math.min(Math.max(x, 0), 1), Math.min(Math.max(y, 0), 1)];
}
function inside(p, poly) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
function polys() { // [{ref, points, kind}] roadway first so stop zones are picked over it
  return [...ed.stops.map((s, i) => ({ ref: i, points: s.points, kind: s.kind })), ...(ed.roi.length ? [{ ref: "roi", points: ed.roi, kind: "roi" }] : [])];
}
function nearestVertex(ev, v) {
  const r = $("zcanvas").getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  let best = null;
  for (const p of polys()) p.points.forEach((pt, k) => {
    const [x, y] = toScreen(pt, v);
    const d = Math.hypot(x - mx, y - my);
    if (d < 10 && (!best || d < best.d)) best = { d, poly: p, k };
  });
  return best;
}

// ---------------------------------------------------------------- drawing
function drawPoly(g, pts, v, color, opts = {}) {
  if (!pts.length) return;
  g.beginPath();
  pts.forEach((p, i) => { const [x, y] = toScreen(p, v); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  if (opts.closed) {
    g.closePath();
    g.fillStyle = color + (opts.fillA || "26"); g.fill();
  }
  g.setLineDash(opts.dash || []);
  g.strokeStyle = "rgba(0,0,0,.5)"; g.lineWidth = (opts.width || 2) + 2; g.stroke();
  g.strokeStyle = color; g.lineWidth = opts.width || 2; g.stroke();
  g.setLineDash([]);
  if (opts.handles) pts.forEach((p) => {
    const [x, y] = toScreen(p, v);
    g.fillStyle = "#0b1215"; g.beginPath(); g.arc(x, y, 5, 0, Math.PI * 2); g.fill();
    g.strokeStyle = color; g.lineWidth = 2; g.stroke();
  });
  if (opts.label) {
    const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    const [x, y] = toScreen([cx, cy], v);
    g.font = "600 10.5px Consolas, 'Cascadia Mono', ui-monospace, monospace";
    const tw = g.measureText(opts.label).width + 12;
    g.fillStyle = color; g.fillRect(x - tw / 2, y - 9, tw, 18);
    g.fillStyle = "#0c2216"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(opts.label, x, y + 0.5);
    g.textAlign = "left";
  }
}

function draw() {
  const v = view(), g = $("zcanvas").getContext("2d");
  g.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  g.fillStyle = "#0d1518"; g.fillRect(0, 0, v.w, v.h);
  if (ed.img) { g.imageSmoothingQuality = "high"; g.drawImage(ed.img, v.ox, v.oy, v.sw, v.sh); }
  // dim what is outside the roadway, so the drawn road stands out
  if (ed.roi.length >= 3) {
    g.save();
    g.beginPath(); g.rect(v.ox, v.oy, v.sw, v.sh);
    ed.roi.forEach((p, i) => { const [x, y] = toScreen(p, v); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.fillStyle = "rgba(8,12,14,.45)"; g.fill("evenodd"); g.restore();
    drawPoly(g, ed.roi, v, KIND.roi.color, { closed: true, fillA: "00", dash: [8, 5], handles: ed.selected === "roi", width: 2 });
  }
  ed.stops.forEach((s, i) => drawPoly(g, s.points, v, KIND[s.kind].color, {
    closed: true, fillA: ed.selected === i ? "55" : "33", handles: ed.selected === i, width: ed.selected === i ? 3 : 2, label: s.name,
  }));
  if (ed.draft.length) {
    const c = KIND[tool()].color;
    drawPoly(g, ed.hover ? [...ed.draft, ed.hover] : ed.draft, v, c, { dash: [5, 4], handles: true });
  }
}

function renderList() {
  const items = [];
  if (ed.roi.length) items.push(`<li class="${ed.selected === "roi" ? "sel" : ""}"><button type="button" data-sel="roi"><i style="background:${KIND.roi.color}"></i>Roadway<small>${ed.roi.length} points</small></button><button type="button" class="del" data-del="roi" aria-label="Delete the roadway">×</button></li>`);
  ed.stops.forEach((s, i) => items.push(`<li class="${ed.selected === i ? "sel" : ""}"><button type="button" data-sel="${i}"><i style="background:${KIND[s.kind].color}"></i>${esc(s.name)}<small>${KIND[s.kind].name}</small></button><button type="button" class="del" data-del="${i}" aria-label="Delete ${esc(s.name)}">×</button></li>`));
  $("zoneList").innerHTML = items.join("") || `<li class="empty">Nothing drawn yet. Start with the roadway.</li>`;
  $("zoneCount").textContent = (ed.roi.length ? 1 : 0) + ed.stops.length;
}

// ---------------------------------------------------------------- editing
function finishDraft() {
  if (ed.draft.length < 3) { setStatus("A zone needs at least 3 points.", "amber"); return; }
  const k = tool();
  if (k === "roi") { ed.roi = ed.draft; ed.selected = "roi"; }
  else {
    const n = ed.stops.filter((s) => s.kind === k).length + 1;
    ed.stops.push({ name: `${KIND[k].name.toLowerCase()} ${n}`, kind: k, points: ed.draft });
    ed.selected = ed.stops.length - 1;
  }
  ed.draft = []; ed.hover = null; setDirty(true); renderList(); draw();
  setStatus("Zone added. Draw another, or Save and apply.", "green");
}
function remove(ref) {
  if (ref === "roi") ed.roi = []; else ed.stops.splice(ref, 1);
  ed.selected = null; setDirty(true); renderList(); draw();
}

const cv = $("zcanvas");
cv.addEventListener("mousedown", (ev) => {
  if (ev.button !== 0 || ed.draft.length) return;
  const hit = nearestVertex(ev, view());
  if (hit) { ed.drag = hit; ed.selected = hit.poly.ref; renderList(); ev.preventDefault(); }
});
window.addEventListener("mousemove", (ev) => {
  const v = view();
  if (ed.drag) {
    const p = toNorm(ev, v);
    ed.drag.poly.points[ed.drag.k][0] = p[0]; ed.drag.poly.points[ed.drag.k][1] = p[1];
    ed.drag.moved = true; draw(); return;
  }
  if (ed.draft.length && ev.target === cv) { ed.hover = toNorm(ev, v); draw(); }
  cv.style.cursor = nearestVertex(ev, v) && !ed.draft.length ? "grab" : "crosshair";
});
window.addEventListener("mouseup", () => {
  if (ed.drag) { if (ed.drag.moved) setDirty(true); ed.drag = null; draw(); }
});
cv.addEventListener("click", (ev) => {
  if (ev.detail > 1) return; // part of a double-click
  const v = view(), p = toNorm(ev, v);
  if (!ed.draft.length) {
    if (nearestVertex(ev, v)) return;
    // clicking inside an existing zone selects it (unless you are drawing the roadway over it)
    const hit = polys().find((q) => q.ref !== "roi" && inside(p, q.points));
    if (hit && ed.selected !== hit.ref) { ed.selected = hit.ref; renderList(); draw(); return; }
    ed.selected = null;
  }
  if (ed.draft.length >= 3) { // clicking the first point closes the shape
    const [fx, fy] = toScreen(ed.draft[0], v), [cx, cy] = toScreen(p, v);
    if (Math.hypot(fx - cx, fy - cy) < 10) { finishDraft(); return; }
  }
  ed.draft.push(p); renderList(); draw();
  setStatus(`${KIND[tool()].name}: ${ed.draft.length} point${ed.draft.length === 1 ? "" : "s"}. Double-click or Enter to finish.`, "");
});
cv.addEventListener("dblclick", (ev) => { ev.preventDefault(); if (ed.draft.length >= 3) finishDraft(); });
window.addEventListener("keydown", (ev) => {
  if (ev.target.closest && ev.target.closest("input, textarea")) return;
  if (ev.key === "Enter" && ed.draft.length) { finishDraft(); }
  else if (ev.key === "Escape") { ed.draft = []; ed.hover = null; ed.selected = null; renderList(); draw(); setStatus("Cancelled.", ""); }
  else if (ev.key === "Backspace" && ed.draft.length) { ev.preventDefault(); ed.draft.pop(); draw(); }
  else if ((ev.key === "Delete" || ev.key === "Backspace") && ed.selected != null && !ed.draft.length) { ev.preventDefault(); remove(ed.selected); }
});
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("button");
  if (!b) return;
  if (b.dataset.sel != null) { ed.selected = b.dataset.sel === "roi" ? "roi" : +b.dataset.sel; renderList(); draw(); }
  else if (b.dataset.del != null) remove(b.dataset.del === "roi" ? "roi" : +b.dataset.del);
  else if (b.id === "saveBtn") save();
  else if (b.id === "revertBtn") loadZones().then(() => setStatus("Back to the saved zones.", ""));
  else if (b.id === "clearBtn") { ed.roi = []; ed.stops = []; ed.draft = []; ed.selected = null; setDirty(true); renderList(); draw(); setStatus("Cleared. Nothing is saved until you press Save.", "amber"); }
  else if (b.id === "refreshImg") loadFrame();
});
document.querySelectorAll('input[name="tool"]').forEach((r) => r.addEventListener("change", () => { ed.draft = []; ed.hover = null; draw(); }));
window.addEventListener("beforeunload", (ev) => { if (ed.dirty) { ev.preventDefault(); ev.returnValue = ""; } });
window.addEventListener("resize", draw);

fetch("/api/state").then((r) => r.json()).then((s) => { $("camName").textContent = (s.camera && s.camera.name) || "Camera"; }).catch(() => {});
loadZones().then(loadFrame);
