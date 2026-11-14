/* A small map without a library, for the volunteers' pages (sign-up, help): OpenStreetMap tiles, drag to pan,
   +/- (or a pinch, or the mouse wheel) to zoom, pins, radius circles, and a tap that picks a place.
   The phone loads the tiles from openstreetmap.org (with the attribution their tile policy asks for); nothing else
   comes from outside. Web Mercator, 256 px tiles, the same maths as every web map. */
"use strict";
(function () {
  const TILE = 256, MIN_Z = 3, MAX_Z = 18, EARTH_R = 6378137;
  const TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";

  function project(lat, lng, z) { // -> world pixels at zoom z
    const size = TILE * 2 ** z, s = Math.sin(Math.max(-85, Math.min(85, lat)) * Math.PI / 180);
    return [(lng + 180) / 360 * size, (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * size];
  }
  function unproject(x, y, z) {
    const size = TILE * 2 ** z;
    return [Math.atan(Math.sinh(Math.PI * (1 - 2 * y / size))) * 180 / Math.PI, x / size * 360 - 180];
  }
  function metersPerPixel(lat, z) { return 2 * Math.PI * EARTH_R * Math.cos(lat * Math.PI / 180) / (TILE * 2 ** z); }
  const SVG = "http://www.w3.org/2000/svg";

  class MiniMap {
    constructor(el, { lat = 45.7537, lng = 21.2257, zoom = 15, tiles = TILES, zoomIn = "Zoom in", zoomOut = "Zoom out" } = {}) {
      this.el = el; this.z = zoom; this.tiles = tiles;
      [this.lat, this.lng] = [lat, lng];
      this.items = new Set(); this.imgs = new Map(); this.handlers = {}; this.pointers = new Map();
      el.classList.add("minimap");
      el.innerHTML = `<div class="mm-tiles"></div><svg class="mm-layer" aria-hidden="true"></svg><div class="mm-pins"></div>
        <div class="mm-zoom"><button type="button" data-mmz="1" aria-label="${zoomIn}">+</button><button type="button" data-mmz="-1" aria-label="${zoomOut}">&minus;</button></div>
        <a class="mm-credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">&copy; OpenStreetMap</a>`;
      this.tileBox = el.querySelector(".mm-tiles"); this.svg = el.querySelector(".mm-layer"); this.pinBox = el.querySelector(".mm-pins");
      el.querySelectorAll("[data-mmz]").forEach((b) => b.addEventListener("click", (ev) => { ev.stopPropagation(); this.zoomBy(+b.dataset.mmz); }));
      el.addEventListener("pointerdown", (ev) => this._down(ev));
      el.addEventListener("pointermove", (ev) => this._move(ev));
      el.addEventListener("pointerup", (ev) => this._up(ev));
      el.addEventListener("pointercancel", (ev) => this._up(ev, true));
      el.addEventListener("wheel", (ev) => { ev.preventDefault(); const now = Date.now(); if (now - (this._wheel || 0) > 250) { this._wheel = now; this.zoomBy(ev.deltaY < 0 ? 1 : -1); } }, { passive: false });
      if (window.ResizeObserver) new ResizeObserver(() => this.render()).observe(el); else window.addEventListener("resize", () => this.render());
      this.render();
    }

    on(name, fn) { (this.handlers[name] = this.handlers[name] || []).push(fn); return this; }
    _emit(name, ...a) { (this.handlers[name] || []).forEach((fn) => fn(...a)); }

    // ------------------------------------------------------------------ view
    view(lat, lng, z) { this.lat = lat; this.lng = lng; if (z != null) this.z = Math.max(MIN_Z, Math.min(MAX_Z, z)); this.render(); }
    zoomBy(d) { this.view(this.lat, this.lng, this.z + d); }
    /** Show every point (and circle) with some room around them. */
    fit(points, pad = 36, maxZ = 17) {
      const pts = points.filter((p) => p && p.lat != null);
      if (!pts.length) return;
      const W = this.el.clientWidth || 300, H = this.el.clientHeight || 260;
      for (let z = maxZ; z >= MIN_Z; z--) {
        let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
        for (const p of pts) {
          const [x, y] = project(p.lat, p.lng, z), r = (p.radius_m || 0) / metersPerPixel(p.lat, z);
          x1 = Math.min(x1, x - r); y1 = Math.min(y1, y - r); x2 = Math.max(x2, x + r); y2 = Math.max(y2, y + r);
        }
        if (x2 - x1 <= W - 2 * pad && y2 - y1 <= H - 2 * pad || z === MIN_Z) {
          const [lat, lng] = unproject((x1 + x2) / 2, (y1 + y2) / 2, z);
          this.view(lat, lng, z);
          return;
        }
      }
    }
    _origin() { // the world pixel at the top-left corner of the map
      const [cx, cy] = project(this.lat, this.lng, this.z);
      return [cx - this.el.clientWidth / 2, cy - this.el.clientHeight / 2];
    }
    toLatLng(clientX, clientY) {
      const r = this.el.getBoundingClientRect(), [ox, oy] = this._origin();
      const [lat, lng] = unproject(ox + clientX - r.left, oy + clientY - r.top, this.z);
      return { lat, lng: ((lng + 540) % 360) - 180 };
    }

    // ------------------------------------------------------------------ things on the map
    /** kind "pin" ({lat, lng, cls, label}) or "circle" ({lat, lng, radius_m, cls}); returns {set, remove}. */
    add(kind, opts) {
      const item = { kind, ...opts };
      if (kind === "circle") { item.node = document.createElementNS(SVG, "circle"); item.node.setAttribute("class", "mm-circle " + (opts.cls || "")); this.svg.appendChild(item.node); }
      else { item.node = document.createElement("div"); item.node.className = "mm-pin " + (opts.cls || ""); item.node.innerHTML = "<i></i><span></span>"; this.pinBox.appendChild(item.node); }
      item.set = (o) => { Object.assign(item, o); this._place(item); return item; };
      item.remove = () => { item.node.remove(); this.items.delete(item); };
      this.items.add(item);
      this._place(item);
      return item;
    }
    _place(item, origin) {
      const show = item.lat != null && item.lng != null;
      item.node.style.display = show ? "" : "none";
      if (!show) return;
      const [ox, oy] = origin || this._origin(), [x, y] = project(item.lat, item.lng, this.z);
      if (item.kind === "circle") {
        item.node.setAttribute("cx", (x - ox).toFixed(1)); item.node.setAttribute("cy", (y - oy).toFixed(1));
        item.node.setAttribute("r", Math.max(2, (item.radius_m || 0) / metersPerPixel(item.lat, this.z)).toFixed(1));
      } else {
        const px = x - ox, span = item.node.querySelector("span");
        item.node.style.transform = `translate(${px.toFixed(1)}px, ${(y - oy).toFixed(1)}px)`;
        span.textContent = item.label || ""; span.hidden = !item.label;
        // a label that would run off the right edge goes on the pin's left; if neither side has room, it is cut short
        span.style.maxWidth = "";
        const w = item.label ? span.offsetWidth : 0, W = this.el.clientWidth;
        const left = w > 0 && px + 18 + w > W - 6 && px - 18 - w >= 6;
        item.node.classList.toggle("mm-left", left);
        if (w > 0) span.style.maxWidth = `${Math.max(56, left ? px - 24 : W - px - 24)}px`;
      }
    }

    // ------------------------------------------------------------------ drawing
    render() {
      const W = this.el.clientWidth, H = this.el.clientHeight;
      if (!W || !H) return;
      const [ox, oy] = this._origin(), n = 2 ** this.z, need = new Set();
      for (let tx = Math.floor(ox / TILE); tx <= Math.floor((ox + W - 1) / TILE); tx++) {
        for (let ty = Math.max(0, Math.floor(oy / TILE)); ty <= Math.min(n - 1, Math.floor((oy + H - 1) / TILE)); ty++) {
          const key = `${this.z}/${tx}/${ty}`;
          need.add(key);
          let img = this.imgs.get(key);
          if (!img) {
            img = new Image(TILE, TILE);
            img.alt = ""; img.draggable = false; img.decoding = "async";
            img.onerror = () => img.classList.add("mm-missing");
            img.src = this.tiles.replace("{z}", this.z).replace("{x}", ((tx % n) + n) % n).replace("{y}", ty);
            this.tileBox.appendChild(img);
            this.imgs.set(key, img);
          }
          img.style.transform = `translate(${tx * TILE - ox}px, ${ty * TILE - oy}px)`;
        }
      }
      for (const [key, img] of this.imgs) if (!need.has(key)) { img.remove(); this.imgs.delete(key); }
      this.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const item of this.items) this._place(item, [ox, oy]);
    }

    // ------------------------------------------------------------------ touch and mouse
    _down(ev) {
      if (ev.target.closest(".mm-zoom, .mm-credit")) return;
      this.el.setPointerCapture(ev.pointerId);
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (this.pointers.size === 1) {
        const [x, y] = project(this.lat, this.lng, this.z);
        this.drag = { x: ev.clientX, y: ev.clientY, cx: x, cy: y, moved: false };
      } else if (this.pointers.size === 2) {
        this.pinch = this._spread(); this.drag = null;
      }
    }
    _spread() { const [a, b] = [...this.pointers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]) || 1; }
    _move(ev) {
      if (!this.pointers.has(ev.pointerId)) return;
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (this.pointers.size === 2 && this.pinch) {
        const ratio = this._spread() / this.pinch;
        if (ratio > 1.35 || ratio < 0.74) { this.zoomBy(ratio > 1 ? 1 : -1); this.pinch = this._spread(); }
        return;
      }
      const d = this.drag;
      if (!d) return;
      const dx = ev.clientX - d.x, dy = ev.clientY - d.y;
      if (!d.moved && Math.hypot(dx, dy) < 6) return;
      d.moved = true;
      this.el.classList.add("mm-dragging");
      const [lat, lng] = unproject(d.cx - dx, d.cy - dy, this.z);
      this.lat = lat; this.lng = lng;
      this.render();
    }
    _up(ev, cancelled) {
      const d = this.drag, was = this.pointers.size;
      this.pointers.delete(ev.pointerId);
      if (this.pointers.size < 2) this.pinch = null;
      if (this.pointers.size === 0) {
        this.el.classList.remove("mm-dragging");
        if (d && !d.moved && !cancelled && was === 1) this._emit("tap", this.toLatLng(ev.clientX, ev.clientY));
        this.drag = null;
      }
    }
  }
  MiniMap.project = project; MiniMap.unproject = unproject;
  window.MiniMap = MiniMap;
})();
