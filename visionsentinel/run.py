"""Runs VisionSentinel on a video (file or stream) and saves what it saw.

Examples:
  python -m visionsentinel.run --source data/videos/bikecrash.mp4
  python -m visionsentinel.run --source data/videos/bikecrash.mp4 --perturb bird@11.0:0.8 --out runs/bike_bird
  python -m visionsentinel.run --camera configs/cameras/giroc_cam04.yaml --web     # the live Giroc camera

Outputs (in --out):
  annotated.mp4   what the system sees (tracks, occlusions, signals, incidents) - H.264, plays in a browser
  events.jsonl    every event (signals, incidents, camera state, verifications), one per line
  incidents.json  the final incidents with score and explanations
  incidents/      one dossier per confirmed incident: clip, key frames, PDF report, CAP alert
  summary.json    statistics (fps, time per stage, incidents)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import env_value, load_settings, resolve_source
from .dispatch.outbox import Outbox
from .eval.perturb import Perturber
from .incidents.manager import IncidentManager
from .ingest.buffer import FrameRingBuffer
from .ingest.source import VideoSource
from .media import VideoWriter
from .perception.tracker import TrackState
from .pipeline import Pipeline
from .verify.gemini import GeminiVerifier, SecondOpinionVerifier
from .verify.vlm import OllamaVerifier
from .viz.overlay import Overlay

ROOT = Path(__file__).resolve().parent.parent
# --lite: the AI check on a small graphics card (4-6 GB). 5 images at 640 px fit in ~6,000 tokens.
LITE_VERIFIER = {"preferred_models": ["qwen3-vl:2b-instruct", "qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct"],
                 "max_images": 5, "max_side": 640, "num_ctx": 8192, "timeout_s": 180.0}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VisionSentinel - video processing")
    ap.add_argument("--source", help="video file, RTSP/HLS URL or webcam index")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--camera", help="camera config (YAML) - source, zones, calibration")
    ap.add_argument("--out", help="output folder (default runs/<name>)")
    ap.add_argument("--backend", choices=["auto", "ultralytics", "onnx"])
    ap.add_argument("--model", help="a .pt/.engine (ultralytics) or .onnx model")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--tiles", help="tiled detection, e.g. 2x2 (small/distant objects)")
    ap.add_argument("--target-fps", type=float, help="process ~N frames/s (0 = all)")
    ap.add_argument("--perturb", action="append", default=[], help="e.g. bird@11.0:0.6, rain@0:999")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    ap.add_argument("--save-video", action="store_true",
                    help="also write annotated.mp4 for a live camera (off by default: it would grow forever)")
    ap.add_argument("--no-vlm", action="store_true", help="skip the local model check (Ollama)")
    ap.add_argument("--vlm-model", help="e.g. qwen3-vl:4b-instruct (default: auto, the best installed)")
    ap.add_argument("--community-demo", action="store_true",
                    help="a test clip alerts EVERY registered volunteer (marked DEMO), e.g. the jury; without it, only "
                         "live cameras alert the volunteers near them")
    ap.add_argument("--no-community", action="store_true", help="never alert volunteers in this run")
    # one site, two analyses (14 Nov): the demo (the laptop, /) and the Giroc camera (the server, /live/); each page links
    # to the other. Default: VS_LIVE_URL / VS_DEMO_URL from the environment; "" = no link
    ap.add_argument("--live-url", help="where the live camera's page is (a link on the main page and the dashboard)")
    ap.add_argument("--demo-url", help="where the demo's dashboard is (a link from the live camera's page)")
    ap.add_argument("--wait-start", action="store_true",
                    help="with --web and a clip: open the dashboard, then wait for Start (main page / dashboard, or "
                         "Enter here) before playing; on by default with --community-demo, so the audience can scan "
                         "the QR code and subscribe before the accident happens")
    ap.add_argument("--no-gemini", action="store_true",
                    help="never ask Gemini for a second opinion, even with GEMINI_API_KEY set")
    ap.add_argument("--vlm-url", help="the Ollama server doing the AI check (default http://localhost:11434); "
                                      "e.g. a GPU server reached through an SSH tunnel")
    ap.add_argument("--lite", action="store_true",
                    help="for a weaker graphics card: yolo26s at 960 px, ~10 frames/s, the smallest installed "
                         "Qwen3-VL instruct model and fewer, smaller images for the AI check")
    ap.add_argument("--no-dossier", action="store_true", help="do not write incident dossiers")
    ap.add_argument("--show", action="store_true", help="show live in a window (q = quit)")
    ap.add_argument("--web", action="store_true", help="live dashboard in the browser (http://localhost:8080)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = also reachable from a phone on the local network")
    ap.add_argument("--fast", action="store_true", help="with --web, process the clip as fast as possible")
    ap.add_argument("--linger", type=float, default=0.0,
                    help="with --web, close the dashboard N seconds after the clip ends (0 = stay open until Ctrl+C); "
                         "used by the cloud demo loop to play the next clip")
    ap.add_argument("--host-label", default="this laptop",
                    help='where the analysis runs, shown on the dashboard (e.g. "a Vultr cloud GPU")')
    ap.add_argument("--stream-width", type=int, default=0,
                    help="with --web, send the browser frames at most this wide (e.g. 960 on a cloud server: a "
                         "lighter picture over the internet; the analysis still uses the full frame). 0 = as analysed")
    ap.add_argument("--stream-quality", type=int, default=0,
                    help="with --web, JPEG quality of the frames sent to the browser (e.g. 70). 0 = the buffer's own")
    ap.add_argument("--remote-width", type=int, default=0,
                    help="with --web behind the cloud server's proxy (a laptop + ssh tunnel): the frames for browsers "
                         "that come through the public address, at most this wide (e.g. 800); local browsers keep "
                         "the full picture. 0 = like local")
    ap.add_argument("--remote-quality", type=int, default=0, help="JPEG quality of those frames (e.g. 60)")
    ap.add_argument("--remote-fps", type=float, default=0.0, help="at most this many of those frames a second (e.g. 10)")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--det-cache", help="detection cache (.npz): replays saved detections, saves new ones "
                                        "(detect once on the GPU, re-run the decision logic anywhere)")
    ap.add_argument("--learn", action="store_true",
                    help="learn what normal traffic looks like at this camera (no alerts, no AI, no dossiers); "
                         "adds to configs/cameras/<camera>.normal.json. Use footage without accidents")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    overrides: dict = {"detector": {}, "processing": {}, "camera": {}, "verifier": {}, "dossier": {}}
    if args.lite:  # the explicit options below still win (e.g. --lite --imgsz 1280)
        overrides["detector"].update({"model": "models/yolo26s.pt", "imgsz": 960})
        overrides["processing"]["target_fps"] = 10.0
        overrides["verifier"].update(LITE_VERIFIER)
    if args.learn:  # learning mode: everything it sees is normal traffic, nothing is checked or sent
        overrides.update({"verifier": {"enabled": False}, "gemini": {"enabled": False}, "dossier": {"enabled": False},
                          "dispatch": {"channels": []}})
    if args.backend:
        overrides["detector"]["backend"] = args.backend
    if args.model:
        key = "onnx_model" if args.model.endswith(".onnx") else "model"
        overrides["detector"][key] = args.model
        if args.backend is None:
            overrides["detector"]["backend"] = "onnx" if args.model.endswith(".onnx") else "ultralytics"
    if args.imgsz:
        overrides["detector"]["imgsz"] = args.imgsz
    if args.tiles:
        c, r = args.tiles.lower().split("x")
        overrides["detector"]["tiles"] = (int(c), int(r))
    if args.target_fps is not None:
        overrides["processing"]["target_fps"] = args.target_fps
    if args.source:
        overrides["camera"]["source"] = args.source
    if args.no_vlm:
        overrides["verifier"]["enabled"] = False
    if args.no_gemini:
        overrides["gemini"] = {"enabled": False}
    if args.vlm_model:
        overrides["verifier"]["model"] = args.vlm_model
    if args.vlm_url:
        overrides["verifier"]["url"] = args.vlm_url
    if args.no_dossier:
        overrides["dossier"]["enabled"] = False
    if args.web and not args.fast:
        overrides["processing"]["realtime"] = True  # in the dashboard, the clip plays like a real camera
    settings = load_settings(args.config, args.camera, overrides=overrides)
    src_cfg = settings.camera.source
    if not src_cfg:
        ap.error("missing --source (or `camera.source` in the config)")
    src = resolve_source(src_cfg)
    resolver = None
    from .ingest.resolve import make_resolver

    # a public camera page: find the (signed, expiring) stream link behind its player
    resolver = make_resolver(str(src))
    if resolver is not None:
        if not args.quiet:
            print(f"[VisionSentinel] looking for the stream on {resolver.page_url} ...")
        try:
            src = resolver()
        except Exception as e:  # noqa: BLE001
            print(f"[VisionSentinel] cannot find the live stream: {type(e).__name__}: {e}")
            return 2
    is_url = str(src).startswith(("rtsp", "http"))

    name = settings.camera.id if (is_url or str(src_cfg).startswith("env:")) else Path(str(src)).stem
    if args.perturb:
        name += "_" + "_".join(p.split("@")[0] for p in args.perturb)
    out = Path(args.out) if args.out else ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    if settings.camera.name == "Camera":  # a clip without a camera config: name it after the file
        settings.camera.name = f"Test clip {Path(str(src)).name}" if not is_url else "Camera"
    if settings.camera.id == "cam" and not is_url:
        settings.camera.id = Path(str(src)).stem

    try:
        source = VideoSource(src, target_fps=settings.processing.target_fps, realtime=settings.processing.realtime,
                             max_width=settings.processing.max_width, resolver=resolver)
    except RuntimeError as e:
        print(f"[VisionSentinel] {e}" + (" - is the camera online? Check the page in a browser." if resolver else ""))
        return 2
    wall_t0 = time.time() if source.live else None
    # the zones drawn in the zone editor (roadway, give-way lines, parking), saved next to the camera config
    from .analysis import zones as zmod

    zones_path = zmod.zones_file(args.camera, settings.camera.id, ROOT)
    try:
        saved_zones = zmod.load(zones_path)
    except Exception as e:  # noqa: BLE001 - a broken zones file must not stop the camera
        saved_zones = None
        print(f"[VisionSentinel] ignoring {zones_path.name}: {e}")
    if saved_zones is not None:
        settings.camera.roi, settings.camera.stop_zones, settings.camera.no_people_zones = zmod.split(saved_zones)
    current_zones = saved_zones or zmod.from_camera(settings.camera)
    pipe = Pipeline(settings)
    # what normal traffic looks like at this camera: learned with --learn, used otherwise
    from .analysis.normal import NormalModel, normal_file

    normal_path = normal_file(args.camera, settings.camera.id, ROOT)
    try:
        normal = NormalModel.load(normal_path)
    except Exception as e:  # noqa: BLE001 - a broken file must not stop the camera
        normal = None
        print(f"[VisionSentinel] ignoring {normal_path.name}: {e}")
    if args.learn:
        normal = normal or NormalModel()
        normal.sessions += 1
    elif normal is not None and normal.ready:
        pipe.events.normal = normal
    if args.det_cache:
        from .perception.detector import CachedDetector

        cache = CachedDetector(pipe.detector, args.det_cache)
        pipe.detector = cache
    perturber = Perturber(args.perturb)
    overlay = Overlay(settings.camera.name)
    proc_fps = settings.processing.target_fps or source.fps
    if settings.processing.target_fps and settings.processing.target_fps < source.fps:
        proc_fps = source.fps / max(1, round(source.fps / settings.processing.target_fps))
    write_video = not args.no_video and (not source.live or args.save_video)
    writer = VideoWriter(out / "annotated.mp4", proc_fps, source.size) if write_video else None

    # stage 2: buffer, local AI verification, dossier, send queue
    buffer = FrameRingBuffer(settings.dossier.buffer_s, settings.dossier.jpeg_quality)
    local_ai = OllamaVerifier(settings.verifier) if settings.verifier.enabled else None
    if local_ai is not None:
        local_ai.scene = settings.camera.scene
    # Gemini: a second opinion when the local AI is not sure (only with GEMINI_API_KEY set)
    gemini = GeminiVerifier.from_settings(settings.gemini, settings.verifier, cache_dir=ROOT / "runs" / "gemini_cache")
    if gemini is not None:
        gemini.scene = settings.camera.scene
        gemini.clip = "" if source.live else Path(str(src)).name
        gemini.alone = local_ai is None  # --no-vlm (a server without a graphics card): Gemini alone checks
    verifier = SecondOpinionVerifier(local_ai, gemini, settings.verifier) if gemini is not None else local_ai
    outbox = Outbox(ROOT / "outbox", settings.dispatch) if settings.dispatch.channels else None
    manager = None
    if settings.dossier.enabled:
        inc_root = out / "incidents" if not source.live else ROOT / "incidents"
        manager = IncidentManager(settings, pipe.events, buffer, inc_root, source.live, wall_t0, verifier, outbox)

    if not args.quiet:
        shown = src_cfg if resolver is not None or str(src_cfg).startswith("env:") else src  # no tokenized URLs
        native = (f", downscaled from {source.native_size[0]}x{source.native_size[1]}"
                  if source.native_size != source.size else "")
        print(f"[VisionSentinel] source: {shown}  ({source.size[0]}x{source.size[1]} @ {source.fps:.1f} fps"
              f"{f', {source.duration:.1f} s' if source.duration else ''}{native})")
        if resolver is not None and resolver.expires:
            print(f"[VisionSentinel] live link found (valid for {resolver.expires_in() / 3600:.1f} h; "
                  f"renewed automatically)")
        print(f"[VisionSentinel] detector: {pipe.detector.name}  processing: ~{proc_fps:.1f} fps")
        if perturber:
            print(f"[VisionSentinel] perturbations: {', '.join(args.perturb)}")
    verifier_status = "off" if gemini is None else "Gemini only"
    if local_ai is not None:
        ok, msg = local_ai.available()
        verifier_status = (f"{local_ai.model} · ready" if ok and msg == "ok" else f"{local_ai.model} · {msg}" if ok
                           else f"unavailable: {msg}")
        if not args.quiet:
            shown_model = local_ai.model if ok else settings.verifier.model
            print(f"[VisionSentinel] AI verification: {shown_model} - "
                  + ("ready" if ok and msg == "ok" else ("ready, but " + msg) if ok else "UNAVAILABLE: " + msg))
        if ok and settings.verifier.warmup:
            threading.Thread(target=local_ai.warmup, daemon=True).start()
    if gemini is not None and not args.quiet:
        print(f"[VisionSentinel] {'AI verification' if gemini.alone else 'second opinion'}: {gemini.describe()}")
    if gemini is None and local_ai is None and settings.dossier.enabled and not args.learn and not args.quiet:
        print("[VisionSentinel] AI verification: OFF (no local model and no GEMINI_API_KEY): incidents stay "
              "unverified and no volunteer is alerted")
    if not args.quiet:
        if args.learn:
            had = f" (adding to {_minutes(normal.seconds)} learned before)" if normal.seconds else ""
            print(f"[VisionSentinel] LEARNING normal traffic{had}: no alerts, no AI checks. Saved to {normal_path}")
        elif pipe.events.normal is not None:
            s = normal.summary()
            print(f"[VisionSentinel] using what it learned about normal traffic here ({_minutes(normal.seconds)}, "
                  f"{s['signals']} everyday signals)")
    if outbox is not None and not args.quiet:
        print(f"[VisionSentinel] alert channels: {', '.join(c.name for c in outbox.channels)} "
              f"({outbox.pending_count()} waiting)")

    # history in Tiger Data (TimescaleDB): only with TIGER_DATABASE_URL set and a PostgreSQL driver installed
    store = None
    if not args.learn:
        from .storage.timescale import TimescaleStore

        store = TimescaleStore.from_settings(settings.timeseries, settings.camera.id, wall_t0 or time.time(),
                                             source.live)
        if store is not None:
            store.start()
            if not args.quiet:
                print("[VisionSentinel] history: Tiger Data (TimescaleDB) - traffic every "
                      f"{settings.timeseries.sample_s:.0f} s, every signal and incident")

    hub = server = None
    community = None  # volunteers near the camera (set up once the dashboard runs: they need its pages)
    if args.web:
        from .server.hub import LiveHub
        from .server.web import LiveServer

        cam = settings.camera
        operator_password = env_value("VS_OPERATOR_PASSWORD")
        light = {k: v for k, v in (("raw_max_width", args.stream_width), ("raw_quality", args.stream_quality),
                                   ("remote_max_width", args.remote_width), ("remote_quality", args.remote_quality),
                                   ("remote_fps", args.remote_fps)) if v > 0}
        hub = LiveHub({"id": cam.id, "name": cam.name, "lat": cam.lat, "lng": cam.lng,
                       "detector": pipe.detector.name, "source": "live" if source.live else "clip",
                       "clip": None if source.live else Path(str(src)).name,
                       "size": list(source.size), "native_size": list(source.native_size),
                       "fps": round(source.fps, 1), "wall_t0": wall_t0, "verifier": verifier_status,
                       "second_opinion": gemini.describe() if gemini is not None else None,
                       "channels": [c.name for c in outbox.channels] if outbox is not None else [],
                       "dossiers": manager is not None, "zones": current_zones,
                       "host": args.host_label, "operator_locked": bool(operator_password),
                       "history": store is not None,
                       "links": {k: v for k, v in (("live", args.live_url if args.live_url is not None
                                                     else env_value("VS_LIVE_URL")),
                                                    ("demo", args.demo_url if args.demo_url is not None
                                                     else env_value("VS_DEMO_URL"))) if v},
                       "normal": {"mode": "learning" if args.learn else "using" if pipe.events.normal else "off",
                                  **(normal.summary() if normal is not None else {})}}, **light)
        if store is not None:
            hub.history_provider = store.history

        def _apply_zones(z: dict) -> dict:
            z = zmod.save(zones_path, settings.camera.id, z)
            roi, stops, no_people = zmod.split(z)
            pipe.events.set_zones(roi, stops, no_people)
            print(f"[VisionSentinel] zones saved to {zones_path} and applied ({'roadway + ' if roi else ''}"
                  f"{len(stops)} stop zones{f' + {len(no_people)} no-people areas' if no_people else ''})")
            return z

        hub.zones_callback = _apply_zones
        try:
            server = LiveServer(hub, args.host, args.port, operator_password).start()
            print(f"[VisionSentinel] main page: {'  '.join(server.urls())}   detection: {server.urls()[0]}/dashboard"
                  + ("  (the zone editor needs the password from VS_OPERATOR_PASSWORD)" if operator_password else ""))
        except OSError as e:
            # most likely another VisionSentinel still running (e.g. in another terminal): say so and stop, rather
            # than processing without the dashboard that was asked for
            print(f"[VisionSentinel] cannot start the dashboard: port {args.port} is already in use ({e}).\n"
                  "    Another VisionSentinel is probably still running: stop it with Ctrl+C in its terminal,\n"
                  f"    or start this one on another port: --port {args.port + 1}")
            source.close()
            if store is not None:
                store.close(wait_s=1.0)
            return 2
        if settings.community.enabled and not args.no_community and not args.learn:
            community = _start_community(settings, hub, server, store, source.live, args)
            if manager is not None and community.active:  # people may be called: look at the scene again later
                manager.recheck_s = list(settings.community.recheck_s)

    ev_file = open(out / "events.jsonl", "w", encoding="utf-8")

    def emit(e: dict) -> None:
        if store is not None:
            store.on_event(e)
        ev_file.write(json.dumps(e, ensure_ascii=False) + "\n")
        ev_file.flush()
        overlay.on_event(e)
        if hub is not None:
            hub.publish_event(e)
        if not args.quiet:
            _print_event(e)
        if community is not None:
            community.on_event(e)  # a verified accident -> the volunteers nearby (after the verdict is shown)

    timings: dict[str, list[float]] = {}
    road_users = RoadUserCounter()
    pending, pending_t = 0, 0.0
    reconnects = 0
    n = 0
    last_ts = 0.0
    learn_saved = 0.0
    W, H = source.size
    wall0 = time.perf_counter()
    fps_ema = 0.0
    last = time.perf_counter()
    stream_watch = None
    if hub is not None and source.live:
        stream_watch = threading.Thread(target=_watch_stream, args=(source, hub, args.quiet), daemon=True)
        stream_watch.start()
    try:
        if hub is not None and not source.live and (args.wait_start or args.community_demo):
            _wait_for_start(hub)
            wall0 = last = time.perf_counter()
        for pkt in source:
            if args.max_seconds and pkt.ts > args.max_seconds:
                break
            if perturber and perturber.should_drop(pkt.ts):
                continue
            frame = perturber.apply(pkt.image, pkt.ts) if perturber else pkt.image
            if source.reconnects != reconnects:
                reconnects = source.reconnects
                emit({"type": "stream.reconnected", "ts": pkt.ts, "count": reconnects})
            res = pipe.process(frame, pkt.ts, pkt.index)
            if args.learn:
                if res.quality.usable and n:
                    normal.add_time(pkt.ts - last_ts)
                for e in res.events:
                    if e["type"] == "signal":
                        normal.observe(e["kind"], e["location"][0] / W, e["location"][1] / H)
                if pkt.ts - learn_saved >= 60.0:
                    normal.save(normal_path, settings.camera.id)
                    learn_saved = pkt.ts
            last_ts = pkt.ts
            n += 1
            for k, v in res.timings_ms.items():
                timings.setdefault(k, []).append(v)
            jpeg = None
            if manager is not None:
                q = res.quality
                boxes = {t.id: tuple(float(x) for x in t.last_xyxy) for t in res.tracks
                         if t.state == TrackState.CONFIRMED and t.last_seen == pkt.ts}
                jpeg = buffer.push(pkt.ts, frame, visibility=q.global_visibility, occluded=q.occluded_fraction,
                            sharpness=q.sharpness_ratio, usable=q.usable, boxes=boxes)
            for e in res.events:
                emit(e)
            if manager is not None:
                manager.on_events(res.events, pkt.ts)
                manager.tick(pkt.ts)
                for e in manager.poll():
                    emit(e)
            now = time.perf_counter()
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(now - last, 1e-6)) if fps_ema else 1.0 / max(now - last, 1e-6)
            last = now
            if store is not None:
                confirmed = [t for t in res.tracks if t.state == TrackState.CONFIRMED]
                store.observe(confirmed, pkt.ts, len(confirmed), res.quality.global_visibility, fps_ema)
            if hub is not None:
                q = res.quality
                road_users.update(res.tracks, pkt.ts)
                if outbox is not None and now - pending_t > 2.0:
                    pending, pending_t = outbox.pending_count(), now
                hub.publish_stats({"ts": pkt.ts, "fps": round(fps_ema, 1), "visibility": round(q.global_visibility, 3),
                                   "tracks": sum(1 for t in res.tracks if t.state == TrackState.CONFIRMED),
                                   "lost": sum(1 for t in res.tracks if t.state == TrackState.LOST),
                                   "flags": q.flags, "finished": False, "counts": road_users.counts(pkt.ts),
                                   "window_s": road_users.window_s, "reconnects": source.reconnects, "dropped": source.dropped,
                                   "pending": pending,
                                   **({"learn": {"s": round(normal.seconds), "n": normal.summary()["signals"]}}
                                      if args.learn else {})})
            crisp = hub is not None and hub.wants_raw()
            baked = writer is not None or args.show or (hub is not None and hub.viewers > 0)
            if crisp or baked:
                od = overlay.data(res, fps_ema)
                if crisp:
                    # the clean frame + a vector description: the browser draws sharp boxes at screen resolution
                    # a lighter picture for a remote browser (--stream-width / --stream-quality): the server
                    # encodes it once per frame, on demand, instead of sending the buffer's full-size JPEG
                    lighter = (args.stream_width and frame.shape[1] > args.stream_width) or args.stream_quality
                    # the frame itself goes along too: the remote picture (--remote-*) is made from it, not from a JPEG
                    hub.publish_raw(od, jpeg=None if lighter else jpeg, image=frame)
            if baked:
                vis = overlay.render(frame, od)
                if hub is not None:
                    hub.publish_frame(vis)
                if writer is not None:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("VisionSentinel", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        proc_wall = time.perf_counter() - wall0  # video processing only (without waiting for the checks)
        source.close()
        if writer is not None:
            writer.close()
        if args.show:
            cv2.destroyAllWindows()
        # with the dashboard, it stays open after the clip: slow AI checks finish there, while people look
        stay = hub is not None and server is not None
        if manager is not None:
            if manager.busy() and not args.quiet:
                print("[VisionSentinel] writing the last dossiers" + ("" if stay else " and finishing the AI checks") + "...")
            for e in manager.finish(last_ts, wait_ai=not stay):
                emit(e)
        if outbox is not None and not stay:
            outbox.close(wait_s=5.0)
        if not stay:
            ev_file.close()
            if store is not None:
                store.close(wait_s=10.0)
        if args.det_cache:
            pipe.detector.save()
        if args.learn:
            normal.save(normal_path, settings.camera.id)

    wall = time.perf_counter() - wall0
    incidents = [i.to_dict() for i in pipe.events.incidents]
    (out / "incidents.json").write_text(json.dumps(incidents, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "source": str(src_cfg),
        "detector": pipe.detector.name,
        "frames": n,
        "wall_s": round(wall, 2),
        "processing_s": round(proc_wall, 2),
        "fps": round(n / max(proc_wall, 1e-6), 2),
        "skipped_late_frames": source.dropped,
        "timings_ms": {k: round(float(np.mean(v)), 2) for k, v in timings.items()},
        "perturbations": args.perturb,
        "incidents": [{"id": i["id"], "state": i["state"], "score": i["score"], "impact_ts": i["impact_ts"],
                       "confirmed_ts": i["confirmed_ts"], "kinds": i["kinds"], "inferred": i["inferred"],
                       "verification": i.get("verification"),
                       "dossier": str(manager.folders.get(i["id"], "")) if manager else ""}
                      for i in incidents],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        conf = [i for i in summary["incidents"] if i["state"] == "confirmed"]
        print(f"\n[VisionSentinel] {n} frames in {proc_wall:.1f} s ({summary['fps']} fps). "
              f"Confirmed incidents: {len(conf)}, suspected: {sum(i['state'] != 'confirmed' for i in incidents)}")
        if source.dropped > n * 0.2:
            print(f"[VisionSentinel] this computer was slower than the video: {source.dropped} late frames were "
                  "skipped to stay in real time. " + ("Try a smaller model (models/yolo26n.onnx) or a lower "
                  "--target-fps." if pipe.detector.name.startswith("onnx") else "For a weaker graphics card try "
                  "--lite."))
        for i in conf:
            lag = i["confirmed_ts"] - i["impact_ts"]
            print(f"  #{i['id']}: impact at {i['impact_ts']:.2f} s, confirmed at {i['confirmed_ts']:.2f} s "
                  f"(+{lag:.1f} s), score {i['score']:.2f}{', inferred through occlusion' if i['inferred'] else ''}"
                  f"{', AI: ' + i['verification'] if i['verification'] else ''}")
            if i["dossier"]:
                print(f"      dossier: {i['dossier']}")
        if args.learn:
            s = normal.summary()
            print(f"[VisionSentinel] learned normal traffic: {_minutes(normal.seconds)} in total, {s['signals']} "
                  f"everyday signals {s['per_kind'] or ''} -> {normal_path}")
            for h in normal.hot_spots():
                print(f"    {h['kind']:<16} around x={h['x']:.2f}, y={h['y']:.2f}: {h['count']}x "
                      f"(~{h['per_hour']}/h in normal traffic)")
            if not s["ready"]:
                print("    (it starts using this after 10 minutes of normal traffic in total)")
        print(f"[VisionSentinel] results in: {out}")
    if hub is not None and server is not None:
        hub.finished = True
        hub.publish_stats({**hub.stats, "finished": True})
        until = time.time() + args.linger if args.linger > 0 else float("inf")
        print(f"[VisionSentinel] the dashboard stays open at {server.urls()[0]} "
              + (f"for {args.linger:.0f} s" if args.linger > 0 else "(Ctrl+C to stop)"))
        try:
            while time.time() < until or (manager is not None and manager.busy() and time.time() < until + 120):
                time.sleep(1.0)
                if manager is not None:  # AI checks still running: their verdicts reach the dashboard
                    manager.tick(last_ts)
                    for e in manager.poll():
                        emit(e)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
            if outbox is not None:
                outbox.close(wait_s=5.0)
            ev_file.close()
            if store is not None:
                store.close(wait_s=10.0)
    if community is not None:
        community.close()
    return 0


class RoadUserCounter:
    """Distinct road users seen by the tracker in a rolling window (the dashboard's traffic composition)."""

    GROUP = {"car": "cars", "truck": "heavy", "bus": "heavy", "tram": "heavy", "train": "heavy",
             "motorcycle": "two_wheelers", "bicycle": "two_wheelers", "person": "pedestrians"}

    def __init__(self, window_s: float = 900.0):
        self.window_s = window_s
        self.seen: dict[int, list] = {}  # track id -> [group, first seen ts]

    def update(self, tracks, ts: float) -> None:
        for t in tracks:
            if t.state == TrackState.CONFIRMED and t.label in self.GROUP:
                if t.id in self.seen:
                    self.seen[t.id][0] = self.GROUP[t.label]  # the label can settle later (person -> bicycle)
                else:
                    self.seen[t.id] = [self.GROUP[t.label], ts]

    def counts(self, ts: float) -> dict:
        for k in [k for k, v in self.seen.items() if v[1] < ts - self.window_s]:
            del self.seen[k]
        out = {"cars": 0, "heavy": 0, "two_wheelers": 0, "pedestrians": 0}
        for group, _ in self.seen.values():
            out[group] += 1
        return out


def _minutes(seconds: float) -> str:
    m = seconds / 60.0
    return f"{m:.1f} min" if m < 10 else f"{m:.0f} min" if m < 120 else f"{m / 60:.1f} h"


def _start_community(settings, hub, server, store, live: bool, args):
    """Community alerts: volunteers near the camera sign up on /volunteer and are asked to help at a sure accident."""
    from .community.alerts import CommunityAlerter
    from .community.volunteers import VolunteerRegistry

    cfg = settings.community
    reg = VolunteerRegistry(ROOT / cfg.store, cfg.radii_m, cfg.default_radius_m)
    urls = server.urls()
    public_url = env_value("VS_PUBLIC_URL") or next((u for u in urls if "localhost" not in u), urls[0])

    def emit(e: dict) -> None:  # called from web threads too: only thread-safe outputs
        hub.publish_event(e)
        if store is not None:
            store.on_event(e)
        if not args.quiet:
            _print_event(e)

    cam = settings.camera
    c = CommunityAlerter(cfg, reg, cam.name, cam.lat, cam.lng, live, demo=args.community_demo, public_url=public_url,
                         emit=emit)
    hub.community = c
    hub.camera["community"] = True
    if not args.quiet:
        when = ("the volunteers within their radius of this camera" if live and cam.lat is not None
                else "EVERY registered volunteer (demo)" if c.demo
                else "nobody: a test clip has no real place (add --community-demo to alert everyone, e.g. the jury)")
        if getattr(reg, "dropped", 0):
            print(f"[VisionSentinel] community alerts: removed {reg.dropped} sign-up(s) made before the sign-up terms "
                  "(they could not be called anyway)")
        print(f"[VisionSentinel] community alerts: {reg.count()} volunteers · sign-up page {public_url}/volunteer · "
              f"a sure accident alerts {when}")
    return c


def _stream_reason(err: str) -> str:
    if "no public stream" in err:
        return "the camera's page offers no public stream right now"
    if "StreamNotFound" in err:
        return "no stream found on the camera's page"
    if "Cannot open" in err:
        return "the stream does not open"
    return "the stream stopped" + (f" ({err.split(':', 1)[0]})" if err else "")


def _watch_stream(source, hub, quiet: bool) -> None:
    """A live camera that stops delivering leaves the frame loop waiting, so the page would show the last picture as
    if all were well (14 Nov: the Giroc page on the server, frozen for hours). This thread tells the dashboard; the
    loop's own `stream.reconnected` clears it."""
    told = False
    while source._running or source.down_since is not None:
        stalled = source.stalled_for()
        if stalled > 8 and not told:
            told = True
            reason = _stream_reason(source.last_error)
            hub.publish_event({"type": "stream.down", "ts": (hub.stats or {}).get("ts", 0.0), "reason": reason})
            if not quiet:
                print(f"  [stream] no frames for {stalled:.0f} s: {reason}; trying again by itself", flush=True)
        elif stalled == 0:
            told = False
        time.sleep(2.0)


def _wait_for_start(hub) -> None:
    """The dashboard is up and the clip waits for the presenter (Start on the main page or the dashboard, or Enter in
    this terminal): the audience gets time to scan the QR code and subscribe before the accident happens."""
    hub.camera["waiting"] = True
    hub.publish_event({"type": "run.waiting", "ts": 0.0})
    print("[VisionSentinel] ready: the clip starts when you press Start on the main page or the dashboard "
          "(or Enter here)")
    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=lambda: (sys.stdin.readline(), hub.start_event.set()), daemon=True).start()
    while not hub.start_event.wait(0.5):  # short waits: Ctrl+C still stops the program
        pass
    hub.camera["waiting"] = False
    hub.publish_event({"type": "run.started", "ts": 0.0})
    print("[VisionSentinel] started")


def _print_event(e: dict) -> None:
    t = e["type"]
    if t == "signal":
        print(f"  [{e['ts']:6.2f}s] signal {e['kind']:<16} conf {e['confidence']:.2f}  {e['description']}")
    elif t == "incident.created":
        print(f"  [{e['ts']:6.2f}s] >>> incident #{e['incident']['id']} SUSPECTED (score {e['incident']['score']:.2f})")
    elif t == "incident.confirmed":
        print(f"  [{e['ts']:6.2f}s] !!! incident #{e['incident']['id']} CONFIRMED (score {e['incident']['score']:.2f})")
    elif t == "incident.expired":
        print(f"  [{e['ts']:6.2f}s] --- incident #{e['incident']['id']} expired (score {e['incident']['score']:.2f})")
    elif t == "incident.reported":
        print(f"  [{e['ts']:6.2f}s] DOC incident #{e['incident_id']}: report written in {e['total_s']:.1f} s"
              + (" (the AI check runs next)" if e["status"] == "pending" else "") + f"\n           dossier: {e['folder']}")
    elif t == "community.alerted":
        c = e["counts"]
        why = (e.get("safety") or {}).get("reasons_text") or ""
        if e.get("level") == "hold":
            print(f"  [{e['ts']:6.2f}s] HELP incident #{e['incident_id']}: nobody called to the scene ({why}); "
                  f"{c['notified']} volunteer(s) told to keep away" + (" (demo)" if e.get("demo") else ""))
        else:
            only = " (first-aid certificate holders only: " + why + ")" if e.get("level") == "trained" else ""
            print(f"  [{e['ts']:6.2f}s] HELP incident #{e['incident_id']}: {c['notified']} volunteer(s) asked to help"
                  + only + (" (demo)" if e.get("demo") else "")
                  + (f", {e['first_aid']} with first-aid training" if e.get("first_aid") else ""))
    elif t == "community.stopped":
        print(f"  [{e['ts']:6.2f}s] HELP incident #{e['incident_id']}: STOP sent to everyone called - {e['reasons_text']}")
    elif t == "community.enough":
        print(f"  [{e['ts']:6.2f}s] HELP incident #{e['incident_id']}: enough people on the way; {e['told']} told not to come")
    elif t == "incident.rechecked":
        hz = (e.get("result") or {}).get("hazards") or {}
        seen = [k for k, v in hz.items() if v == "yes"]
        print(f"  [{e['ts']:6.2f}s] AI  incident #{e['incident_id']}: second look - "
              + (f"now visible: {', '.join(seen)}" if seen else "no new danger"))
    elif t == "community.response":
        c = e["counts"]
        print(f"  [{e['ts']:6.2f}s] HELP incident #{e['incident_id']}: a volunteer answered '{e['status']}' "
              f"({c['going']} on the way, {c['arrived']} on scene, {c['declined']} can't)")
    elif t == "incident.alerted":
        print(f"  [{e['ts']:6.2f}s] !!! incident #{e['incident_id']}: alert queued - {e['reason']}")
    elif t == "incident.verified":
        extra = f" in {e['latency_s']:.1f} s" if e.get("latency_s") else ""
        print(f"  [{e['ts']:6.2f}s] AI  incident #{e['incident_id']}: {e['status_text']}{extra}"
              + (f" - {e['description']}" if e.get("description") else "")
              + (f" ({e['error']})" if e.get("error") else ""))
        if e.get("error") and e.get("attempts"):
            print("           requests: " + " | ".join(e["attempts"]))
        if e.get("queued"):
            print("           alert queued for sending" + (" (an update to the earlier alert)" if e.get("alerted_early") else ""))
    elif t == "incident.error":
        print(f"  [{e['ts']:6.2f}s] ERROR in incident #{e['incident_id']}: {e['error']}")
    elif t == "camera.status":
        print(f"  [{e['ts']:6.2f}s] camera: {', '.join(e['flags']) or 'ok'} (visibility {e['visibility']:.0%})")
    elif t == "stream.reconnected":
        print(f"  [{e['ts']:6.2f}s] stream reconnected (#{e['count']}, fresh link)")


if __name__ == "__main__":
    sys.exit(main())
