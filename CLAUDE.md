# VisionSentinel - context for Claude

A team project for UniHack Timișoara (48 h). The project is built BEFORE the hackathon and only presented at the
event. The goal: a much more complex, robust and "real" version of VisionSentinel that detects road accidents
from traffic cameras automatically.

> For big changes (architecture, structure, model choice) propose a plan first and wait for the team's go-ahead.
> The whole project (code, comments, UI, reports, docs) is in English.

## Constraints
- Everything runs LOCALLY, with no API keys and no internet. The internet is only used to send the report
  (through an offline queue) and, optionally, for the live stream.
- Demo hardware: RTX 4060 laptop (8 GB VRAM), i7-13700HX, 16 GB DDR5, Windows. Editor: VS Code.
- NOT in git: videos, `runs/`, `.venv/`, models (.pt/.onnx/.engine) and `.env`. Test clips live in `data/videos/`.
- Stream URLs with a token/IP live in `.env`, and the config refers to them with `source: "env:NAME"`.

## Stage 1 DONE (3 Nov 2026) - perception and events
The pipeline in `visionsentinel/` (see the README for details and commands):
- YOLO26 detection: `ultralytics` backend (GPU) or `onnx` (CPU), plus `tiles` for small objects;
- `perception/tracker.py`: ByteTrack tracker with adaptive memory (occlusion / stopped vehicle), re-linking along the
  segment last position -> predicted position, gap records (`Gap`), frame exits;
- `perception/quality.py`: 16x9 visibility map, unexplained blobs = occlusion, frozen, cuts, moving camera.
  CAREFUL: in OpenCV 5.0 `cv2.phaseCorrelate` modifies its input images, so it gets copies;
- `analysis/events.py`: HARD_BRAKE, ABRUPT_TURN, COLLISION (with closing speed), OCCLUDED_ANOMALY, VANISHED_IN_ROAD,
  STOPPED_ABRUPT (maximum deceleration), PERSON_DOWN, PEOPLE_AROUND, OBJECT_ON_ROAD.
  Noisy-OR fusion; confirmation = score >= 0.70 + aftermath traces (or >= 0.90);
- `eval/perturb.py` + `eval/benchmark.py` + `data/annotations.yaml`;
- synthetic tests in `tests/` (52 in total on 7 Nov, all passing).

CPU benchmark (YOLO26n ONNX 640, 10 fps): 14/16 detected, 0 false alarms, ~4 s to alert. On 7 Nov, after the
Giroc fixes: 15/16 (intersection + opaque obstacle now inferred through occlusion), 0 false alarms, 3.7 s.
Known miss: bikecrash + rain (the fallen bicycle is small and, with rain, no longer detected on the CPU).

The old test clips are mostly dashcam footage or montages. Good for a fixed camera: `bikecrash.mp4` and
`accident.mp4` (up to 12.8 s). We need more CCTV clips (the TAD set) and hours of normal traffic from the Giroc
camera, for false alarms per hour.

## Stage 2 DONE (4 Nov 2026) - after confirmation
- `ingest/buffer.py`: JPEG frames + metadata (visibility, occlusion, sharpness, track boxes); `push()` returns the
  JPEG so the dashboard reuses it;
- `incidents/keyframes.py`: the clearest frames before / impact / after + crops on the area of the primary road
  users (`primary_tracks`, not vehicles merged later). Labels: before, impact, after, confirmation, detail;
- `verify/vlm.py`: Ollama `/api/chat` with `format` = JSON schema, `think: false`, `keep_alive`, temperature 0.
  `model: auto` picks the best installed Qwen3-VL, preferring **instruct** variants (`qwen3-vl:4b-instruct`).
  A thinking model that answers with reasoning only is retried once with a larger budget, then -> needs_review.
  Decision: verified / unverified / needs_review / rejected (see the table in the README). Result keys:
  `description`, `incident_type_text`, `severity_text`; the Verification has `status_text`;
- `incidents/dossier.py`: clip.mp4, keyframes/, incident.json, report.pdf (Unicode TTF font: Arial on Windows,
  DejaVu on Linux), alert.cap.xml (CAP 1.2, en-US, `Exercise` for clips), manifest.sha256;
- `incidents/manager.py`: two background lanes. Lane 1 (`_write`) writes the dossier as soon as the incident is
  due, with `Verification(status="pending")`, and emits `incident.reported`; lane 2 (`_verify`, one worker = one
  model on the GPU) runs the AI check, then `DossierWriter.update_verification` rewrites incident.json / PDF / CAP /
  manifest and `incident.verified` follows. The alert is queued after the AI, or after `dispatch.wait_for_ai_s`
  (45 s, wall clock) as "unverified" (`incident.alerted`); a later non-"unverified" verdict sends one "Update:"
  follow-up (`<folder>_ai`). `_claim` makes the first alert per incident atomic. `finish()` waits for the reports,
  then the AI up to its timeout, marks never-started checks unverified, and sends whatever still waits;
  `finish(wait_ai=False)` with `--web` (the dashboard keeps polling the late verdicts). 13 Nov: on a colleague's
  weaker GPU the dossier was written only after the AI answered, so slow/stuck checks meant "no report";
- `dispatch/outbox.py`: on-disk queue (outbox/pending -> sent), retries with backoff, ntfy / telegram / webhook
  channels, configured in `dispatch.channels`;
- tests with a fake Ollama and webhook (`tests/fakes.py`, `tests/test_stage2.py`).

## Local dashboard DONE (4-5 Nov 2026)
- `--web` starts `server/web.py` (stdlib ThreadingHTTPServer, no FastAPI): `/api/frame` (crisp stream),
  `/stream.mjpg` (fallback), `/events` (SSE), `/api/state`, `/files/<id>/...`. (The operator's review route was
  removed on 13 Nov: the AI alone decides.)
  UI in `server/static/` (no CDN). Design (7 Nov): the team's "Command Cinema" study from `templates/`
  (04-command-cinema.html): slate/teal panels, sage accent, Segoe UI + Consolas, camera workspace + case file +
  event reconstruction + traffic composition + system journal + edge infrastructure + metrics. Real data only:
  run.py publishes `counts` (RoadUserCounter, distinct tracks in 15 min), `lost`, `reconnects`, `pending`, and the
  hub camera dict carries detector / verifier status / channels / size / wall_t0. Overlay incidents carry `tracks`
  so the browser frames everyone involved.
- Crisp overlay (5 Nov): `viz/overlay.py` `Overlay.data()` describes boxes/labels/trails/occlusion grid/signals/
  incidents in source pixels; `/api/frame?after=<id>` long-polls one packet = [u32 JSON length][JSON][JPEG of the
  clean frame]. The browser draws the overlay on a canvas at devicePixelRatio, with layer toggles. Falls back to
  MJPEG after 4 failed requests. `Overlay.render()` draws the same description for annotated.mp4 / --show / MJPEG.
- (Until 13 Nov) the operator's decision: `operator.json` in the dossier. Removed: see "AI alone" below; eval_vlm still
  reads operator.json of older dossiers as truth.

## Live camera DONE (5 Nov 2026)
- The old rtsp.me stream is deleted. Giroc town hall now publishes the camera (Semenic × Trandafirilor roundabout,
  2688x1520 @ 25 fps, H.264, HLS with 8-11 s segments) at https://www.giroc.ro/camera-live-giroc -> iframe
  camvia.io/player/embed.php -> `var CONFIG = {"src": "https://edigrup-stream.b-cdn.net/bcdn_token=...&expires=..."}`.
  The signed link lasts ~4 h. The player also contains a private 100.x link (their LAN) - ignored unless nothing else.
- `ingest/resolve.py` `PageResolver`: `source: "page:<url>"` -> follows iframes (with Referer) -> best .m3u8.
- `ingest/source.py`: live frames are paced by CAP_PROP_POS_MSEC (HLS decodes a whole segment in a burst), `ts` is
  media time (continuous across reconnects), re-resolve on reconnect and 90 s before expiry, `max_width` downscale,
  HLS opened with `live_start_index;-2`. `run.py`: no annotated.mp4 for live unless `--save-video`;
  `stream.reconnected` events. Dashboard: LIVE badge. Tested only with a simulated local HLS + fake page (the cloud
  container can't reach giroc.ro / camvia.io / b-cdn.net): verify on the laptop.

## Fewer false alarms at Giroc DONE (7 Nov 2026)
The first live hour at Giroc gave 3 confirmed false alarms (a car queueing in the far NW entry + pedestrians on the
pavement; a scooter rider waiting at the island read as "person down"; a car stopping in the E entry queue next to
a driver getting in) and the AI "verified" one of them (blurry 4x crop read as damage). Fixed in layers:
- Rules (`analysis/events.py`): confirmation needs an IMPACT kind; slow stops (< `slow_stop_speed`) need a sharper
  stop and count 0.55 unless the car just had its own impact; impossible decelerations / identity jumps = tracker
  glitch (ignored after the car's own impact: a crash deforms the box); gap anomalies need `gap_min_speed`;
  person-vehicle contact needs closing speed + a moving vehicle; PEOPLE_AROUND = people who come and stay;
  PERSON_DOWN ignores riders sitting on a two-wheeler (`_ridden`) unless the rider/bike just had an impact;
  proximity merging is depth-aware (`incident_merge_sizes` road-user sizes, not just 18% of the image).
- Zones (`analysis/zones.py`, editor at `/zones`, file `configs/cameras/<cam>.zones.json`): roadway (people outside
  ignored; vehicles that just left it still count), stop zones give_way/parking/bus_stop/other ("stopped" only after
  the car's own impact), "island" = no people here. Giroc zones pre-drawn from a frame.
- Learning (`analysis/normal.py`, `run.py --learn`): 16x9 grid of signal counts per kind from normal traffic ->
  `<cam>.normal.json`; after 10 min learned, a signal common at its spot counts for less (floor 0.5).
- AI (`verify/vlm.py`): skeptical prompt + camera `scene:` text + a reference frame ~15 s earlier + blur warning on
  crops (`Keyframe.zoom`) + an `indicators` evidence checklist; "yes" without strong visible evidence ->
  needs_review. Dashboard: red "Accident" only when AI-verified / operator-confirmed / AI off; amber otherwise.
- Quality: the "obstacle in front of the camera" flag has hysteresis (Giroc has a cable in front of the lens and
  busy traffic; it was flipping every second).
- Replays of the 3 dossiers with cached detections (CPU yolo26s): old rules confirm all 3, new rules 0, new + zones
  0 with almost no signals. Crash benchmark 15/16 (was 14/16). Gap anomalies use the speed over the 2 s before
  the car vanished (a car braking before an impact is already slow in the last second).
- Tools: `scripts/record_stream.py` (record a camera; retries 5xx with fresh links, continues into _partN files,
  clean Ctrl+C, hides tokenized links), `--det-cache` (detect once, replay the rules), benchmark
  `kind: normal` clips + `camera:` + `--det-cache-dir` -> false alarms per hour, `scripts/eval_vlm.py` (score the AI
  check per model on saved dossiers; truth from operator.json or a labels file).

## Giroc at dusk: 15 min recorded, replayed with GPU detections (7 Nov 2026, evening)
`data/videos/giroc_cam04_20261107-1736.mp4` (17:36-17:51, dusk -> dark, headlights) is `giroc_normal_1` in
`data/annotations.yaml`. The user's GPU run (yolo26m@1280, `--det-cache-dir runs/detcache`) gave 3 confirmed false
alarms = 12/h (20 suspicions). Causes and fixes (`analysis/events.py`, `perception/quality.py`):
- a car parked at the far top-left (~21%, 7%) whose detection flickers; a passing car's box was handed to it ->
  "hard brake" + contact + "stopped": `_spots` remembers where vehicles stood still; a stop at a spot where a
  vehicle (or this one earlier) stood still in the last 30 s is not abrupt (`_known_spot`); a hard brake that lands
  on such a spot is a box hand-over (`_on_parked_car`);
- far, small cars (35-40 px) in the night queue at the NW entry, nested boxes from headlights: kinematic signals
  scale with size (`SIZE_SENSITIVE`, x0.5 below 3% of the diagonal); nested boxes = one vehicle (`_duplicates`);
  hard brake / contact inside a stop zone x0.7;
- a car waiting half out of the frame (W entry): no motion signals for boxes touching the frame edge;
- a cyclist riding out of the frame behind the burnt-in camera name: "vanished" ignores road users that would reach
  the edge within 1.5 s, and a rider whose person box ends while the bicycle box rides on (`_twin_carried_on`);
- headlight beams marked as "obstacle in front of the camera": only blobs darker than the background (or much
  brighter) count as unexplained.
Result on the same 15 min (CPU replay of the GPU detections): 3 -> 0 confirmed, 20 -> 7 suspicions (all < 0.45),
10 signals in total. These fixes were made on this footage, so it is now "training" data: score a NEW recording
for an honest false-alarms-per-hour figure. Crash benchmark unchanged: 15/16, 0 false alarms, 3.7 s. The dashboard banner only turns amber for suspicions with
score >= 0.45 (`SUSPECT_SCORE` in app.js); weaker ones stay in the journal.
The camera itself went offline at ~18:00 (the town hall's own player stuck on "Se conectează"); the 60-min learning
recording is still to do (`record_stream.py ... --minutes 60 --give-up 300`).

## Real CCTV crashes: the ACCIDENT benchmark (8 Nov 2026)
Live-camera hunting: YouTube live streams can't be used (the watch page has no stream link any more - SABR -
and getting one means imitating YouTube's apps = bot-check circumvention, refused); Bucharest Piața Victoriei
(SkylineWebcams) offline; Galați roundabout (rtsp.me) blocked by its host. Instead: the ACCIDENT dataset (Picek et
al., CVPR 2026 Workshops; https://www.kaggle.com/datasets/picekl/accident, CC BY-NC-SA 4.0, code
github.com/accidentbench/ACCIDENT): 2,027 real CCTV crash clips (~30 s, impact time/point/type in
`metadata-real.csv`: path, duration, no_frames, width, height, accident_time, center_x, center_y, x1..y2, type).
`scripts/get_accident_clips.py` downloads a type-balanced subset through the Kaggle API (or copies from an unzipped
download, `--from-folder`), keeps clips with >= 5 s before / 6 s after the impact and height >= 360, writes
`data/accident_clips.yaml`. The benchmark now reports `located` (alert within 0.2 of the annotated point) and the
median time to alert. `--exclude <yaml>` picks a held-out set (none of the clips already used).

User's GPU run on 40 urban clips (yolo26m@1280, 15 fps, caches in `runs\detcache`): 13/40 detected (12 located),
3 false alarms, median 4.3 s. Analysed by replaying the cached detections on the CPU (identical result) and dumping
every track + signal per clip. Misses: 9 night/snow/rain clips with < 1 detection per frame (detector limit), crashes
behind trees / at the frame edge, slow intersection crashes with no sharp brake or swerve (a 15 km/h t-bone), and
candidates that reached 0.85-0.89 without aftermath. A pair-based "both cars change motion at contact" signal was
tried offline and dropped: box-based velocity changes at contact are as large in normal traffic (occlusion overlaps).
Fixes (`analysis/events.py`):
- `LEFT_AT_SCENE` (aftermath, 0.30): 4-6 s after the impact, a vehicle that was in a COLLISION of the incident, was
  moving around the impact, was seen without a break > 0.6 s from the impact on, and has stood still since impact+2 s
  (judged on medians: `_standing`, robust to a box jumping between two stuck cars) within 2 sizes of the impact point,
  where no other (not in contact) vehicle stood before the impact. Not used when STOPPED_ABRUPT already covers it (no
  double evidence); a cleanly measured stop is judged by STOPPED_ABRUPT first;
- riders: a person sitting on a two-wheeler (`_ridden`) raises no kinematic signals; `_rider_and_bike` excludes a
  person + the two-wheeler they ride from COLLISION; ABRUPT_TURN needs 2.3 x v_moving for two-wheelers (they weave at
  walking pace); a person's "before" speed must span >= 0.5 s (a rider coming into view with a growing box gave
  "8 L/s hard brakes"). The same rule for vehicles was tried and cost 3 real detections - not used.
Result (CPU replay of the GPU detections): 15/40 detected, 13 located, 2 false alarms, median 4.3 s; crash benchmark
identical per scenario (15/16, 0 FA, now with detection caches); Giroc dusk unchanged (0 confirmed, max 0.44).
Real gain: +1 located detection (a night head-on), -1 false alarm (dense motorbike traffic); one more clip now counts
as "detected" only through the lenient matching (confirmed at the wrong place within 15 s). Tests: 60.

Held-out set `data/accident_clips_b.yaml` (40 other urban clips, `--exclude`; user's GPU run, replayed identically on
the CPU): **4/40 detected, all 4 located, 0 false alarms**. Rules of 7 Nov: 5/40 (the extra one was a motorbike + its
own rider counted as a COLLISION, at the wrong place). Checked that nothing is broken: frames usable, detection density
similar to set A (median 6.4 vs 8.2 detections/frame). The set is harder: far crashes (cars ~40 px), crashes half out
of the frame, a driverless van rolling into a parked car on a home camera, 18/40 at night; 25/40 clips have no signal
at all near the crash. Over 80 clips: 19 detected, 17 located, 2 FA.
Rules of 5 Nov (before the Giroc false-alarm work, `/tmp` replay of the old package): set A 16/40 (14 located, 6 FA),
set B 8/40 (5 located, 5 FA) = 24 detected, 19 located, 11 FA over 80 clips. So the FA work costs 2 located detections
in 80 and removes 9 of 11 false alarms. Recall is limited by what box kinematics can see, not by thresholds: the next
lever would be a looser rule stage + the VLM as the filter (measure with `scripts/eval_vlm.py`), or a learned model
trained on ACCIDENT itself - both need a team decision.

## Observations on the GPU (RTX 4060, yolo26m@1280, 30 fps)
- yolo26m no longer detects the fallen cyclist => the OBJECT_ON_ROAD signal (changed + stable area where it
  vanished) + VANISHED_IN_ROAD confirm the fall at ~2.8 s. On the GPU, OBJECT_ON_ROAD fired without image evidence
  (only "did not reappear"): check the region/thresholds on annotated.mp4 on the laptop.
- Qwen3-VL: the first run gave HTTP 400, then `qwen3-vl:4b` (a thinking model) answered only with reasoning after
  37-55 s. Fixed with the instruct auto-selection + the thinking retry; `scripts/check_ollama.py` shows what the
  installed Ollama accepts and which model the app would use.
- 8 Nov test runs on 3 ACCIDENT clips: the laptop still has only `qwen3-vl:4b` (thinking), so the AI check failed on
  all 3 (twice only reasoning, once a JSON answer cut off after the checklist: "no", confidence 1.0, for a truck hitting
  a low bridge). `parse_json` now repairs cut-off / malformed answers (`repair_json`, `answer_repaired`), JSON found in
  the "thinking" part is used, and a repaired answer can never dismiss an alert (rejected -> needs_review). Truth for
  re-checking those dossiers (+ the 3 Giroc false alarms of 7 Nov as "normal"): `data/vlm_labels.yaml`. Fix on the laptop: `ollama pull qwen3-vl:4b-instruct`.
- 9 Nov, `qwen3-vl:4b-instruct` installed (Ollama 0.40.15, ~10 s per check) and scored with `eval_vlm.py` on those 8:
  crashes: 1 verified (KJdY), 2 "uncertain" (Seattle t-bone: the close-up was the WHOLE frame because the region was
  the union of the cars' boxes over 4.5 s), 2 "no, 0.98" (truck under the bridge: the damage is out of sight) -> were
  REJECTED; Giroc false alarms: all 3 answers cut off -> repaired -> needs_review (0 filtered). Changes:
  `verifier.can_dismiss: false` (default): the AI's "no" -> needs_review, it never buries an alert alone; close-ups
  from the cars' boxes at impact -0.5..+1 s and at most 55% of the frame (`incident_region(max_frac)`); attempts log
  the stop reason + token counts; a cut-off answer (done_reason "length") is retried once with 2x num_ctx/num_predict;
  repaired answers keep `raw_answer`; eval_vlm prints what the AI itself said (yes/unsure/no) per model.
- Re-run after the fixes: new dossiers (new close-ups): KJdY yes, Seattle YES (was "uncertain" with the old
  whole-frame close-up), truck no -> needs_review (no longer dismissed). Giroc false alarms: unsure/no/unsure -> none
  confirmed. The cut-off answers: 7 images = ~7,800 prompt tokens (~1,100 per image), + the Giroc scene text = 8,100
  of `num_ctx` 8,192 -> stop "length" after 14-106 tokens; the retry with 2x room worked but cost 25 s (model
  reload). `num_ctx` is now 12,288 by default (one request, ~11 s).
- 10 Nov: the AI described the solo cyclist fall (bikecrash) as "hit by a white van, visible damage". The prompt now
  starts with what the tracker measured (`measured_facts`: road-user types in the signals known at confirmation, the
  contacts measured or "no contact", "no car/van/truck/bus took part", fall / hard brake / stopped) and rules for the
  description (contact only if visible, else "cause not visible"; solo fall = two_wheeler_fall; no "no smoke or fire"
  padding). `eval_vlm.py --full` prints the full descriptions.
  First re-score: the solo fall still read "a white van and a black SUV are nearby, suggesting a collision" - the facts
  said "contact between a bicycle and a bicycle" (one bicycle followed as tracks #15 and #20, both vanishing 0.2 s
  apart). Now: two same-kind non-vehicle tracks that vanish within 0.6 s are one object (no contact fact); the facts
  come last, right before the question; `clean_description` drops "No smoke / no people helping" filler from "yes"
  answers (keeps "no other vehicle involved"). Seattle / LQ3E / KJdY descriptions were already accurate.

## Weaker GPUs and the cloud (13 Nov 2026)
- Reports first (above). Real-time playback (`--web`) skips frames more than 0.3 s late (`VideoSource.max_lag_s`,
  counted in `dropped` / `skipped_late_frames`) instead of drifting behind.
- `--lite`: yolo26s@960, target 10 fps, verifier prefers `qwen3-vl:2b-instruct`, 5 images at 640 px, num_ctx 8192,
  timeout 180 s. `--vlm-url`: Ollama on another machine.
- Cloud deployment (`deploy/vultr/`): `setup.sh` (root, idempotent: NVIDIA check, apt, venv + the newest CUDA
  PyTorch the driver allows, models, Ollama on 127.0.0.1 + qwen3-vl:4b-instruct, user `vs`, pytest, Caddy with
  `<ip-dashes>.sslip.io` or `VS_DOMAIN`, ufw 22/80/443, systemd), `start.sh` (VS_MODE demo = clips in a loop with
  `--linger`, live = camera then a demo round when offline), `visionsentinel.service` (EnvironmentFile=.env),
  `Caddyfile` (flush_interval -1), `update.sh`. run.py: `--linger`, `--host-label` (dashboard says where it runs),
  `VS_OPERATOR_PASSWORD` locks the POST routes (header X-Operator-Password, 401 + the UI prompts once).
- Gemini second opinion (`verify/gemini.py`, 13 Nov): `GeminiVerifier` (generateContent, `x-goog-api-key`,
  inlineData JPEGs interleaved with "Image i:" labels, responseMimeType JSON + responseJsonSchema = vlm.SCHEMA,
  thinkingConfig low; a 400 drops thinkingConfig then the schema, remembered per model; 429 -> next model, skipped
  10 min; timeout / 5xx -> next model, skipped 5 min; 401/403 -> "check GEMINI_API_KEY"). 13 Nov, the user's key
  (53 characters, accepted): gemini-3.5-flash-lite OK in 1.2 s, gemini-3.8-flash timed out once at 30 s, gemini-2.5-flash
  404 "no longer available to new users" -> removed from the defaults; timeout 40 s. Same prompt (`build_prompt`, measured facts) and `decide()` rules.
  `SecondOpinionVerifier(local, gemini)` asks Gemini when the local status is not verified (`gemini.when: always`
  = every incident); `combine()`: Gemini yes -> verified (`decided_by: gemini`, its result/description); local
  unavailable -> Gemini's verdict; otherwise the local verdict (+ "Gemini unavailable" note); two confident noes
  -> rejected only with can_dismiss. `Verification.opinions` (local + gemini) go to incident.json, PDF rows, CAP
  `ai_opinion_*` parameters, the dashboard ("AI assessment · two opinions"). Test clips: answers cached in
  `runs/gemini_cache/` by clip + impact time (0.5 s) + models (the demo loop must not burn the ~20/day free quota).
  Model ids checked on 13 Nov 2026 (Google docs + articles): gemini-3.8-flash (stable), gemini-3.5-flash-lite;
  generateContent still supported next to the newer Interactions API. eval_vlm.py: `--models auto,gemini-3.8-flash`.
  Tests use `tests/fakes.FakeGemini`; the real API only reached from the user's laptop (`scripts/check_gemini.py`).
- Tiger Data history (`storage/timescale.py`, 13 Nov): `TimescaleStore` (psycopg 3, else psycopg2; lazy import;
  `requirements-cloud.txt`), off without TIGER_DATABASE_URL. Schema on first connect: vs_traffic + vs_signals
  hypertables (by_range, classic create_hypertable as fallback), vs_incidents (incident_key = camera_runstart_id,
  upsert, then verdict/review UPDATEs; batches written in ORDER so the row exists first), continuous aggregates
  vs_traffic_hourly / vs_signals_hourly (materialized_only = false) + refresh and 90-day retention policies (failures
  only noted in `schema_notes`). `observe()` = one traffic row per `sample_s` of video (10 s at most for clips; the
  partial last interval is written on close) with the road users that APPEARED since the last row; `on_event()` from run.py's emit. Writer thread, batches every flush_s, rows kept
  (max 20k) while the DB is down. `history()` -> /api/history -> dashboard panel. Tests: fake connection
  (`tests/test_timescale.py`); the plain-PostgreSQL SQL (tables, upsert, updates, queries) checked on a local
  PostgreSQL 16. 13 Nov, the user's Tiger Cloud service (0.5 CPU, AWS eu-central-1, TimescaleDB): after one
  bikecrash run -> 2 hypertables, 2 continuous aggregates, rows 3 traffic / 9 signals / 1 incident (schema works).
- 13 Nov, demo-safety pass: Qwen 4B described accident.mp4 with an "overturned" car and "debris" not in the frames
  (verified, 0.95). The user wants Ollama first and Gemini only when needed (cost), so `gemini.when: unsure` stays
  the default; `when: always` turns on `check_local_yes()`: local yes + Gemini
  yes -> verified, `decided_by: both`, Gemini's result/description; Gemini clearly no (>= reject_conf) -> needs_review
  ("the two AIs disagree"); Gemini unsure / unavailable -> local yes stands. `scripts/check_all.py`: one health check
  (python/venv, packages, CUDA, YOLO models, ffmpeg, port 8080 free, Ollama + timed test on the newest dossier,
  Gemini + the same dossier, Tiger connection / extension / hypertables / caggs / rows / history(), git). Windows:
  `_DashboardServer` uses SO_EXCLUSIVEADDRUSE (no SO_REUSEADDR), and run.py exits with a clear "port in use, another
  run is still open" message (a forgotten live run in another VS Code terminal kept answering on 8080).
  First real Gemini test on images (check_all, accident.mp4 dossier): gemini-3.8-flash HTTP 503 after 47 s,
  gemini-3.5-flash-lite verified in 7.8 s (8,425 prompt tokens), "two vehicles have collided ... debris flying" (no
  invented overturned car). Defaults now Flash-Lite first, then 3.8-flash; timeout 30 s.
  eval_vlm on 34 dossiers (30 crash reports of 6 clips + 4 Giroc false alarms, `data/vlm_labels.yaml`): Qwen 4B
  22/30 yes (4 unsure, 4 no = the truck), FA 0/4 yes; Gemini 3.5 Flash-Lite 23/30 yes (7 no: truck x4, KJdY x2, one
  accident.mp4), FA 0/4 yes, 5.6 s avg. Combined `unsure` = 24/30 verified (Gemini rescues 2 old OJkI dossiers), 0 FA;
  `always` = 23/30 (Gemini's 'no' demotes one accident.mp4 report). So `when: unsure` stays the default. History:
  `incidents_live` / `incidents_clips` (dashboard: "N on live cameras · M from test clips").
- Community alerts (CivicCore track, a mentor's idea, 13 Nov; user approved: radius 1 km default, RO + EN):
  `community/volunteers.py` (`VolunteerRegistry`, JSON in `community/` - gitignored; location rounded to 3 decimals,
  radius snapped to 500/1000/2000, private ntfy topic `vs-<hex>`, unsubscribe token, max 3 alerts / 10 min),
  `community/texts.py` (pre-written first-aid steps per incident_type + flags, RO/EN; the AI never writes medical
  advice), `community/alerts.py` (`CommunityAlerter`: alerts only on `incident.verified` status verified or the
  operator's confirm; reject -> "alert cancelled" push; live camera = volunteers whose radius covers cam lat/lng;
  clips alert nobody unless `--community-demo` (everyone, marked DEMO; the cloud demo loop must not spam); ntfy JSON
  publish with click + actions (help page, tel:112 when `dispatch_connected` is false); help page info; answers
  going/arrived/declined deduped per volunteer). Web: `/volunteer`, `/help/<token>`, `/qr/volunteer.png` (OpenCV's
  QRCodeEncoder, no extra package), `/api/community`, `/api/help/<token>`, public POSTs exempt from the operator
  lock. Dashboard: Community panel (QR, count) + case-file "volunteers" block + journal lines. Tiger:
  `vs_incidents.volunteers_notified/going/arrived` (ALTER ... IF NOT EXISTS). `VS_PUBLIC_URL` (setup.sh fills it with
  the HTTPS domain; laptop default = its LAN address; browsers only give the phone's location on HTTPS, so the sign-up
  page also offers places). E2E-checked in the container with a fake ntfy + Playwright (sign-up, push, help page,
  "on my way", case-file counts). Not yet tried with real phones / the real ntfy.sh.
- AI alone + volunteers' map (13 Nov, user: "the confirm / not-an-accident part is not used"): the dashboard's
  Confirm / Not an accident buttons, `POST /api/incidents/<id>/review`, `hub.review`, run.py `_operator_review`,
  `incident.reviewed`, Tiger's `review` column / UPDATE, `CommunityAlerter.on_review` / `cancel` and the
  "alert cancelled" push are gone. `VS_OPERATOR_PASSWORD` now only locks the zone editor. Wording: needs_review =
  "AI unsure: check the images" (STATUS_TEXT, overlay "AI UNSURE", dashboard amber "Possible accident · AI unsure").
  Community: no emoji in pushes (no 🚑 in the title, no ntfy emoji tags); buttons Directions (Google Maps dir URL,
  walking <= 1.5 km else driving) / What to do / Call 112; a clip with `--community-demo` and no camera lat/lng is
  placed at `community.demo_place/demo_lat/demo_lng` (Timișoara centre by default; set the venue) so distances,
  map and directions work; `help_info(token, lang, vid)` gives that volunteer's distance / inside_radius (never
  their place) + maps/route/waze URLs. `static/minimap.js`: our own small tile map (OSM tiles, pan, +/- / pinch /
  wheel zoom, pins, radius circle, tap -> lat/lng, labels flip/cut at the edge) - npm / CDNs were unreachable from
  the container and the laptop VM, so no Leaflet. Sign-up page: tap the map, camera pin + your circle + "the camera is
  X from you: inside / outside your radius"; help page: accident pin (+ the phone's position on HTTPS), Get
  directions / Waze. E2E-checked with Playwright and fake tiles (phone viewport). `/join` (static/join.html): the
  sign-up QR full screen for the projector (always light, fits 1920x1080 and 1366x768 without scrolling, RO + EN,
  live volunteer count polling /api/community every 3 s, DEMO and same-Wi-Fi notes); linked from the Community panel.
  Main page (13 Nov, user: "for the presentation, a main page with the QR people can scan and some details, then the
  detection"): `/` = static/home.html (dashboard look; English, the QR card RO + EN; hero, live status line from
  /api/state every 4 s, "Open live detection" -> `/dashboard`, 4 steps watch/detect/verify/help, white QR card with
  the live count; one screen at 1920x1080 and 1366x768, scrolls on a phone). The dashboard moved to `/dashboard`
  (`/index.html` still works) and got a "Home" nav link; zones.html links back to `/dashboard`.
  Then (user): the dashboard's Community panel (QR + count) removed - the QR lives on the main page; the dashboard
  keeps one "Volunteers: N signed up · mode" row in the System panel (+ the case-file volunteers block). Main page
  and /join are English only (the phone pages stay RO + EN). `.node-row[hidden]` now really hides unused rows.
  Skin (13 Nov, user's mobile-card template: "only the looks, don't change how it works"): one look everywhere -
  bg #0d1214, cards #151d20 / lines #232c2f / radius 16, tinted status cards (green #14211b/#26402f, amber
  #211a10/#4a3a1c, red #251916/#5c2f27), pills r6, buttons r12 (primary #b9d89e on #13241b, danger #251a18/#6e3329),
  nav as pills. style.css: new tokens + a "skin" block at the end (CSS only); home.html: status card tinted via
  `:has(.dot.x)`, QR on a white tile inside a dark card (decodes from screenshots); community.css rewritten (always
  dark, app bar, status card, dot/step lists, sticky action bar Directions / Waze / Call 112, dark OSM tiles via
  `filter: invert hue-rotate`, map legend); help.html / volunteer.html re-laid out with the same ids and handlers
  (help: "what" as a dot list, HH:MM time, #INC id from help_info's new `incident_id`); join.html dark.
  Demo order (13 Nov, user: the clip started before the jury could subscribe; a run without --community-demo
  alerted nobody; repeated runs stopped ringing): `--wait-start` (implied by --community-demo, clips + --web only):
  run.py `_wait_for_start(hub)` before the frame loop (hub.camera["waiting"], events run.waiting / run.started,
  `hub.start_event`, Enter in the terminal works too; the realtime clock starts with the first frame, so nothing is
  skipped), `POST /api/start` (operator-locked like the zones), "Start the demo" on the main page (then opens
  /dashboard) and "Start the clip" in the dashboard banner. Demo alerts skip the 3-per-10-min limit (it is kept on
  disk across runs: the 4th run in 10 min rang nobody); live cameras keep it.
  Tried and reverted the same evening (user: "go back, not the video and the live camera together"): a launcher
  `visionsentinel.present` running the demo clip (GPU, 8080) and the Giroc camera (CPU onnx yolo26s, 8081) side by
  side with cross-links and a process-safe volunteer file. Back to one source per run; `models/yolo26s.onnx` stayed
  on the laptop (unused, harmless). If it comes back: two runs on one `community/volunteers.json` need a cross-process
  safe registry (re-read on change + lock file), else one run's save drops the other's sign-ups.
- Chosen with the team for the sponsor challenges: Vultr cloud GPU as the main setup (detection + Qwen on the server,
  laptops only open the dashboard), Gemini API as a second opinion when Qwen is unsure or says no, Tiger Data
  (TimescaleDB) for the traffic/incident history. Auth0: NOT wanted (user, 13 Nov) - at most an optional operator
  password from `.env`. 14 Nov: the hackathon's Vultr credits give CPUs only, no GPU (see below).

## Vultr CPU-only server (14 Nov 2026)
The organisers: Vultr gives only CPU plans. The user creates a Shared/Dedicated CPU instance (Frankfurt, 4 vCPU / 8 GB
or 2 / 4, Ubuntu 24.04). Measured in the container (2 cores): YOLO26n ONNX 640 ~65 ms/frame, YOLO26s ~200 ms;
accident.mp4 at 10 fps in real time (--web): yolo26n confirmed at +3.4 s with 0 skipped frames, yolo26s skipped 74
frames and confirmed nothing. Qwen3-VL on a CPU = minutes per incident, so no Ollama there: Gemini is the only AI check.
- `deploy/vultr/setup.sh` finds the server kind (`nvidia-smi` works -> GPU as before; else CPU; `CPU=1` forces it; an
  NVIDIA card without a driver stops with a message): CPU = requirements.txt only (no PyTorch), `download_models.py
  --cpu` (yolo26n/s ONNX; the script now exits 1 if a download fails), no Ollama, `.env` defaults VS_MODEL
  yolo26n.onnx (yolo26s from 8 cores) / VS_IMGSZ 640 / VS_FPS 10 / VS_AI gemini / VS_HOST_LABEL "a Vultr cloud server
  (CPU)" (only replacing empty or GPU defaults). It asks for GEMINI_API_KEY, TIGER_DATABASE_URL and VS_OPERATOR_PASSWORD
  when empty, hidden (`read -s`, only on a terminal), and writes .env through Python (`env_set`, values with / & ? @).
  `.env` stays owned by `vs` (config.py reads it as that user). fonts-dejavu-core for the PDF.
- `start.sh`: VS_MODE `present` (VS_PRESENT_CLIP accident.mp4, VS_PRESENT_SECONDS 12.5, `--community-demo` = waits for
  Start, VS_PRESENT_LINGER 1800 s, then waits again), `live`, `demo`; VS_FPS -> --target-fps; VS_AI gemini (or auto
  without Ollama) -> --no-vlm. `deploy/vultr/mode.sh present|live|demo|restart` switches/restarts. update.sh skips
  requirements-gpu on a CPU server.
- Gemini alone (`--no-vlm` + key): `SecondOpinionVerifier(None, gemini)` returns Gemini's verdict with one opinion and
  `decided_by: gemini`, no "local AI could not run" note; `GeminiVerifier.alone` (run.py) -> "the only AI check";
  status_text "Verified by AI (Gemini)"; no "second opinion" line in the alert / PDF row "Gemini"; dashboard: "AI
  ASSESSMENT · GEMINI", banner/journal without "(the local AI was not sure)", System row shows Gemini, pill "CLOUD CPU
  PROCESSING" (from the host label); main page steps say "server's processor" / "Gemini checks". run.py warns when no
  AI check exists at all. E2E in the container (fake Gemini, Playwright): wait -> Start -> confirmed -> Gemini verified.
- Repo is private: the server clones with a read-only deploy key (README "Cloud"). Clips go by scp. Rehearse the
  presentation once on the server: Gemini's answer is cached per clip + impact time (runs/gemini_cache).
- First real install (14 Nov, user's server: Shared CPU vc2-4c-8gb, Frankfurt, Ubuntu 24.04.5, ONNX Runtime 1.32):
  the user copied the code with `git archive` + scp instead of the deploy key (no git on the server: update.sh's
  `git pull` won't work, re-copy instead). The user's Windows git has autocrlf, so the archive had CRLF in every text
  file without an eol=lf attribute: `.env` (from .env.example) ended each value in \r -> keys "already set", CPU
  defaults not applied, VS_DOMAIN "\r" -> broken Caddyfile -> `caddy` failed (set -e stopped setup before ufw and the
  service). 112 tests passed anyway (Python/YAML don't mind CRLF). Fix: `sed -i 's/\r$//' .env` + rerun with
  RUN_TESTS=0; setup.sh now strips \r from .env itself (and env_get), mode.sh too, and `.gitattributes` keeps
  .env.example LF.
- Then it ran (demo mode, Tiger connected, Gemini alone) but the user saw "a bit of lag" in the browser. The crisp
  stream sent the buffer's full-size JPEG (1280x720 q85 ~183 KB = ~13 Mbit/s at 10 fps; Giroc 1920 px ~260 KB) per
  long-poll over the internet. New `run.py --stream-width / --stream-quality` (LiveHub raw_max_width / raw_quality;
  the frame is then encoded on demand by the server thread instead of reusing the buffer JPEG): start.sh passes
  VS_STREAM_WIDTH 960 / VS_STREAM_QUALITY 70 by default -> ~67 KB per frame; the overlay keeps source pixels, so
  the boxes still land right (checked with Playwright). Laptop runs unchanged (default 0 = as before).
- Ollama on the server's CPU = minutes per check (no). User: "the laptop analyses, Vultr keeps the site on" ->
  `mode.sh laptop`: `systemctl disable --now visionsentinel` (port 8080 free, survives reboots) + prints the laptop
  commands; Caddy is unchanged and forwards to 127.0.0.1:8080, which an `ssh -N -R 8080:127.0.0.1:8080` tunnel from the
  laptop fills (sshd default: binds the server's loopback only). The laptop run sets `VS_PUBLIC_URL` (PowerShell
  `$env:`, environment beats .env) to the sslip URL so the QR / pushes / help links use public HTTPS (phones need no
  shared Wi-Fi; GPS on the help page works). Default host label "this laptop" -> pill "LOCAL PROCESSING" (true).
  The server's volunteer list is separate from the laptop's. `mode.sh present|live|demo` re-enables the service;
  `restart` in laptop mode only explains. Not tested end to end (no sshd in the container); the tunnel is plain
  OpenSSH (the Windows client supports -R).
- Hardening of laptop mode (user: "more solid, keep the local AI"; the laptop's Ollama has qwen3-vl:4b-instruct and
  qwen3-vl:4b, no custom model - "auto" picks the instruct one; Qwen is pre-trained, we only prompt/evaluate it):
  `deploy/vultr/laptop.ps1 -Server <ip> [-Live]` (VS_PUBLIC_URL from the IP, Ollama check, opens `tunnel.ps1` once in its
  own window - Win32_Process check -, runs the analysis with --stream-width 960 / --stream-quality 70 and
  --community-demo + --max-seconds 12.5 for the clip); `tunnel.ps1` (key check with BatchMode first, then a loop:
  ssh -N -T BatchMode ServerAlive 15x3 ExitOnForwardFailure, again 5 s after any exit); ssh key on the laptop
  (ssh-keygen + `type ... | ssh ... authorized_keys`). Server: `gateway.sh` (setup.sh step 7 and mode.sh laptop call
  it) renders the Caddyfile (now with `handle_errors 502 503 504` -> `deploy/vultr/offline.html`, a RO+EN
  "reconnecting" page that polls /api/state and reloads) after `caddy validate`, and sets sshd ClientAliveInterval 15 /
  CountMax 3 (sshd_config.d/60-visionsentinel.conf, checked with sshd -t) so a dead tunnel frees port 8080 in ~45 s.
  Checked: Caddy 2.10 validate + run (502 -> offline page; upstream back -> proxied; Playwright: the page reloads
  itself), both .ps1 parse clean in pwsh 7.4, tunnel.ps1 loop with a fake ssh (no key -> exit 1; drops -> retries).
  Not checked: a real ssh -R tunnel (no sshd in the container) and Windows PowerShell 5.1 itself.
- First real laptop-mode run (14 Nov evening): `mode.sh laptop` OK (gateway: the reconnecting page showed while the tunnel
  was down). The tunnel window launched by laptop.ps1 showed nothing and never connected; the server had nothing on
  8080. Fix: `ssh -n` (stdin from /dev/null) + no stderr redirect on the key check (Windows' ssh can wait on the
  console), and a "checking the ssh key" line; then tunnel.ps1 connected (try 1) and the public site worked.
  Then "horribly slow" through sslip: the laptop sent ~25 full frames/s (1280 px, ~180 KB = way over a home upload)
  per viewer up the tunnel and back. New `--remote-width/--remote-quality/--remote-fps` (LiveHub remote_*): requests
  with X-Forwarded-For (Caddy adds it; the tunnel keeps it) get `_encode_remote` (cached per frame id, made from the
  frame itself - run.py now always passes image=frame) and are rate-limited by the publish time of the `after` id;
  local browsers unchanged. laptop.ps1: 800 px / q60 / 10 fps (measured through a real Caddy: 40 KB at 10 fps vs 177 KB
  direct). Advice: the projector uses http://localhost:8080; sslip is for the phones.

## Nobody sent into danger: safety levels for volunteers (14 Nov 2026)
Jury feedback: "a burning car must not draw volunteers in; don't put more people in danger"; the user added: sign-up
with an own-responsibility agreement and a first-aid certificate declaration. Approved: "do all of it".
- `verify/vlm.py`: `HAZARDS` (fire, smoke, fuel_leak, vehicle_overturned, tanker_or_hazmat, moving_traffic), each
  yes / no / unsure, in SCHEMA (required) + the prompt (Qwen and Gemini share it); `normalize` maps booleans, fills a
  missing key with "unsure", drops `hazards` from older answers (cached Gemini answers, simplified requests).
- `community/safety.py` (`assess(result, unsure)` -> `SafetyDecision(level, reasons)`): hold = any of fire / smoke /
  fuel_leak / overturned / tanker "yes", or `fire_or_smoke` / the smoke_or_fire indicator (older answers); trained =
  severity severe, or a hold hazard "unsure" (`community.hazard_unsure`: trained default, hold, help);
  moving_traffic "yes" = a caution on the help level (first real run: Qwen said moving_traffic yes for accident.mp4,
  which made it trained-only - too strict, nearly every crash has traffic around), "unsure" changes nothing. `became_dangerous()` for STOP. RO/EN reason texts.
- `community/alerts.py`: only `accepted_terms` volunteers; trained -> first_aid only (title "First-aid help needed",
  body "Caution: ..."); hold -> `_hold_message` "do not go there" (no directions; only Call 112) to the volunteers in
  range, or nobody with `hold_notice: false`; `max_going` (3) -> one "enough people" push to those not going;
  `incident.rechecked` -> `recheck()` -> one STOP push to all recipients when a new hold danger appears; help_info
  gives level / level_reasons / stopped / enough, and `texts.hold_steps` for hold or stopped. Events
  community.alerted (+level, safety), community.stopped, community.enough.
- `incidents/manager.py`: `recheck_s` (run.py sets it when the community alerter is active) -> after a verified
  verdict, second looks at last_ts + 30 / 90 s: keyframes around now (impact_ts = ts - 2, `recheck: True`), the same
  verifier, `incident.rechecked` with the result. Clips: media time stops at the end, so no second looks there.
  `look_futures` kept apart from `ai_futures` (finish() cancels them).
- Sign-up (`static/volunteer.html`): card "3. Your safety and your responsibility" (5 points), required "I am at least
  18 and accept the terms, on my own responsibility", optional "I hold a valid first-aid certificate" (+ note: only
  they get the serious cases), the privacy consent; POST needs `accept_terms: true` (else 400); the registry stores
  `terms` (= community.terms_version) + `terms_at`.
- Help page: a red / amber / green notice (STOP, hold, trained, enough); hold / STOP hide "Can you help?", Directions
  and Waze and set the title "Do not go there". Dashboard case file: "VOLUNTEERS HELD BACK" (red) / "FIRST-AID
  VOLUNTEERS ONLY" (amber) / STOP line / enough line; journal lines for held / stopped / enough / second look.
  Tiger: `vs_incidents.volunteer_policy` text. Terminal lines for all of them.
- Tests: `tests/test_safety.py` (20: the rules incl. older answers and the unsure setting, terms required, legacy
  sign-ups not called, trained-only, hold notice / silence, enough once, STOP once, the manager's second look);
  test_community registrations now pass terms. 134 in total. Playwright: sign-up refuses without the terms, help pages
  for hold / trained / STOP look right on a phone. Not checked with the real Qwen / Gemini: whether they answer the
  hazards sensibly (a small model saying "unsure" often would send accident.mp4 to first-aiders only; the dashboard
  shows the reason, and `community.hazard_unsure: help` relaxes it).
- The volunteers counter (user: "goes up on subscribe, not down on unsubscribe"): unsubscribing in the ntfy app does
  not tell our server; only the sign-up page's "Unsubscribe me" removes a sign-up, and only from the registry it was
  made in (the laptop's and the server's lists are separate). Now the registry drops sign-ups without terms when it
  loads (`dropped`, printed by run.py), and `scripts/reset_volunteers.py` (app stopped) moves the list to
  `community/volunteers-<time>.bak.json` for a clean count before the presentation (no deletion).

## Too strict, and weaker detection in laptop mode (14 Nov 2026, late evening)
User: "detection and description got weaker since Vultr and the danger rules; I saw 66/100 and Gemini was not called;
the cyclist video said you can't go, but it wasn't that serious". Found on the laptop's runs:
- Frames skipped in real time: accident.mp4 136/376, bikecrash 313/810, KJdY (1080p) 577/962 -> KJdY peaked at 0.61
  (COLLISION + STOPPED_ABRUPT, expired; the 8 Nov benchmark at 15 fps: 0.92 with HARD_BRAKE + LEFT_AT_SCENE). Every
  stage was ~2x slower than on 13 Nov (detect 27-31 vs 19 ms, quality/events too: probably battery / power mode) and
  laptop.ps1 passed no --target-fps (30 fps clips) and wrote annotated.mp4 (libx264 per frame: 13 ms at 720p, 19 ms at
  1080p on 2 cores). laptop.ps1 now: `-Fps 15` -> --target-fps for clips, `--no-video`. Replay of KJdY in real time with
  the laptop's cached detections + an emulated cost: 62 ms/frame -> 0 skipped, 0.92 confirmed; 80 ms -> 74 skipped,
  confirmed (plus an extra 0.74 suspicion). The confirmation threshold is unchanged (0.70 + aftermath, or 0.90):
  below it no AI is asked at all; Gemini only after a confirmed incident that Qwen did not verify (or a danger, below).
- Hazards made it worse: the bicycle fall had `vehicle_overturned: yes` (the fallen bike) -> hold; accident.mp4 had
  "overturned" (21:18) and "smoke" (21:28) -> hold; the question also brought back "a white van and a black SUV are
  nearby, suggesting a collision" for the solo fall and "Other vehicles are still moving past the scene" everywhere.
  Fixes: `moving_traffic` no longer asked; hazards AFTER the description in SCHEMA (generated in schema order) and in
  the prompt, with tighter definitions (impact dust is not smoke, a fallen bike / a car at an angle is not overturned);
  `clean_description` drops passing-traffic sentences and "suggesting ..." guesses; `PROMPT_VERSION` in Gemini's cache
  key. `safety.py`: hold = fire / fuel_leak / tanker only (+ older answers' fire_or_smoke); smoke / overturned "yes" ->
  trained, "unsure" -> a caution at help level; a two_wheeler_fall ignores overturned (texts.what_happened too); STOP
  also when smoke appears in a later look. `gemini.check_hazards`: with `when: unsure`, a verified local answer that
  reports a danger "yes" is checked by Gemini: same answer stands, different -> "unsure", Gemini yes -> its description
  (decided_by both); Gemini unavailable / answer without hazards -> local stands + "dangers were not double-checked".
  The fire_or_smoke / smoke_or_fire flags follow the checked hazards. Tests: 147 (27 safety, 24 gemini).
  Not yet re-run with the real Qwen / Gemini: `scripts/eval_vlm.py --full` on the bikecrash / accident dossiers.
- Mobile networks in Romania block sslip.io (block page "Acces neautorizat ... în baza deciziei autorităților"; Safari
  shows "connection not private" for it). Own name: DuckDNS or a domain -> `gateway.sh "<domain>, <ip>.sslip.io"`
  (Caddy accepts both names, validated) + `laptop.ps1 -Domain <domain>` (public URL; the tunnel stays on the IP).
  User's DuckDNS name: visionsentinel.duckdns.org -> 80.240.29.128, gateway.sh run with it + sslip: works on mobile data.
- After the fixes (22:27 run): the cyclist's hazards all "no" -> help level, but Qwen still wrote "A white van and a
  black SUV are nearby, showing signs of contact and damage" for its own two_wheeler_fall: `solo_fall_description`
  drops its sentences about cars / vans (not "no ... involved") and vehicles_touching is false for a solo fall.
  Dashboard (user): the small "<model> · answered in N s · on <host>" lines under the AI assessment and the
  per-opinion model lines are gone (errors still shown when the verdict is not "verified").
- Colours (user: "a vibrant orange instead of the green, everything written in green"): every green in the static site
  (style.css, community.css, home/join.html, app.js, zones.js) converted by hue: accents / text / buttons / zone outlines
  -> #ff8c34-ish orange, light green tints -> warm off-white, dark green card / pill / border tints -> low-key warm
  neutrals (an orange-brown tint would look like the amber "attention" cards). Kept: vehicle boxes on the video
  (#c9fa89, a data colour; orange would read like the amber / red incident marks) and the traffic chart's teal series.

## One site, two analyses: the demo + the live Giroc camera (14 Nov 2026, night)
User: "a new section on the site where we always have the Giroc camera; run both at once, the demo and a page with the
Giroc live" -> "combine them, the Giroc live separate on another page, on the same site". Not the 13 Nov attempt (both
on the laptop, reverted): the live camera runs on the Vultr server, idle in laptop mode, so no GPU sharing with the
demo and no shared volunteer file.
- `deploy/vultr/visionsentinel-live.service` -> `start.sh live-page`: port 8081, `--camera` VS_CAMERA (Giroc), the same
  .env (yolo26n ONNX, VS_FPS, Gemini alone, Tiger), `--no-community` (the demo owns the volunteers), `--live-url ""`
  `--demo-url /dashboard`, restarted 30 s after the run stops. `mode.sh laptop` installs (cmp + daemon-reload) and starts
  it; `mode.sh live-page on|off`; `present|live|demo` stop it (CPU); `mode.sh` alone shows its state.
- `Caddyfile`: `redir /live(/) -> /live/dashboard`, `handle /live/* { uri strip_prefix /live; reverse_proxy :8081 }`,
  `handle { reverse_proxy :8080 }`, the same handle_errors page. `offline.html` checks `/live/api/state` under /live/
  and offers the other analysis when it answers ("Meanwhile: the live Giroc camera / the demo").
- `gateway.sh "a, b"` saves `VS_DOMAIN=a,b` + `VS_PUBLIC_URL=https://a` (Python env_set), a later call without names
  uses VS_DOMAIN (mode.sh laptop used to re-render with VS_PUBLIC_URL's name only = sslip only); setup.sh's default
  VS_PUBLIC_URL takes the first name. Checked with stubs + the real caddy validate.
- Pages: app.js / zones.js / index.html / zones.html use relative URLs only (`api/state`, `events`, `files/...`,
  `static/...`, `zones`, `dashboard`; Home stays `/`), so the dashboard works at /dashboard and /live/dashboard;
  web.py redirects `/dashboard/` to `../dashboard`. run.py `--live-url` / `--demo-url` (default env VS_LIVE_URL /
  VS_DEMO_URL; "" = none) -> `camera.links`; dashboard nav `#navOther` ("Giroc live camera" with a pulsing red dot, or
  "Demo"); home.html nav `#navLive` + button `#liveBtn`. laptop.ps1 sets `VS_LIVE_URL=<public>/live/dashboard`
  (`-NoLivePage` = no link) and prints the address. Favicons' URL-encoded green (%23b0dc87) -> orange too.
- Checked in the container: two runs (accident.mp4 on 8080 as the demo, bikecrash.mp4 on 8081 as the "live") behind a
  real Caddy with this Caddyfile; Playwright: home shows the link -> /live/dashboard shows the 8081 run with frames ->
  "Demo" back -> /dashboard = 8080; /live/zones loads; demo stopped -> the reconnecting page offers /live/dashboard.
  Not checked: the real Giroc stream from Frankfurt (the town hall's CDN), the server's CPU with Giroc's 2688x1520
  frames, systemd itself. Tests: test_web (no absolute URLs in the dashboard files, the redirect, links in the state).

## Box colours, approximate km/h (15 Nov 2026, night)
- User: "pedestrians green, two-wheelers orange, cars blue, the accident a darker red". app.js COL: vehicle #4da3ff,
  two_wheeler #ff9a2e, person #3ee07a, incident (accident) #c1121f, candidate / possible + impact markers #e5484d
  (dashed until confirmed); chips get white text on dark colours (`inkFor`, luminance < 0.2); style.css --veh/--two/
  --ped (legend); viz/overlay.py COLORS (BGR) the same. The old amber incident marks would read like two-wheelers.
- User: "where does L/s come from, could we approximate km/h?". L/s = box sizes per second, L = sqrt(w*h) of the box
  (depth-independent, no calibration): the rules keep it. Labels show `~N KM/H` = v x TYPICAL_SIZE_M[label] x 3.6
  (`analysis/kinematics.py`: car 2.5 m, truck 4.5, bus / tram 5, motorcycle 1.5, bicycle 1.4, person 0.9; same table
  in app.js SIZE_M); unknown labels keep L/s. Off by up to a third with the viewing angle; a homography (calibration
  tool, next stages) would make it exact. Journal / signal descriptions still say L/s. Tests: 149.
- Giroc live page "blocked" on the server (01:24). The user's journalctl: ~2 h fine (load avg 2.3, "camera ok", a few
  suspicions, `stream reconnected (#N, fresh link)` every ~8.5 min = signed links now live ~10 min), then at 23:12 UTC
  "Error reading HTTP response: End of file", two reconnects, and from 23:18 UTC only `Connection to
  tcp://100.116.5.97:8888 failed: Connection timed out` every ~35 s (load 0.01): the page the server got offered only
  the player's private LAN link (FALLBACK), the resolver took it as a "last resort" and dialled it forever; the
  dashboard kept the last frame as if live. The user's browser showed the camera live at the same time (cause on
  camvia's side unknown: rate limit / per-IP answer / a change; the container and the laptop VM can't reach giroc.ro).
  Fixes: `resolve.py` never returns a private / CGNAT link unless `VS_ALLOW_PRIVATE_STREAMS=1`; a public link in any
  player wins over a private one in the parent page; "only a private link" -> StreamNotFound "no public stream right
  now" (the source retries, the page is asked again each time); `resolver.found` lists every link seen and
  `scripts/check_stream.py` prints them (PRIVATE marked). `source.py` `down_since` / `stalled_for()`; run.py
  `_watch_stream` thread (live + dashboard): > 8 s without frames -> `stream.down` (hub `camera.stream_down`, reason) +
  a terminal line; `stream.reconnected` clears it. app.js: amber banner "The camera is not sending a picture right
  now" + reason, System row "offline, reconnecting", journal line. Tests: test_live (private-only page, allow env,
  public back; hub state). On the server after the copy (01:38): check_stream.py -> "no public stream", the only
  link on camvia.io/player/embed.php = http://100.116.5.97:8888/cam1/index.m3u8 (PRIVATE), while the user's browser
  played the camera. So camvia answers the server differently now (it worked from Frankfurt for 2 h: a per-address
  limit after ~20 link requests, or a block of data-centre addresses). The source now asks a page without a public
  stream again every 2 min (not 30 s), and start.sh live-page waits 120 s after a run that stopped within a minute.
  Next: the same check from the laptop (a home address in Romania) to tell "per address" from "changed page".

## The web report (15 Nov 2026, night)
User: "use this template for the report (13-sentinel-orange.html), mostly dark red instead of orange, only the logo
orange, and the speeds in km/h in 'why the alarm was raised'". The template was a design preview built from the
accident.mp4 dossier of 01:45 (8 embedded JPEGs, 2 MB). Now `incidents/report_html.py` writes `report.html` in every
dossier (DossierWriter._finish, after the PDF, before the manifest; rewritten with the AI's verdict; errors only go to
report_error.txt), CSS in `incidents/report_style.css` (the template's, recoloured: --accent #c1121f for lines / dots /
bars / the big type, --accent-text #e5484d for small text, the logo --brand #ff892c; amber / grey status variants;
AI cards). Content from incident.json: status (verified by both / local / Gemini, AI unsure, unverified, rejected,
pending), headline by incident_type ("Road traffic accident.", "Two-wheeler fall."...; "Possible ..." when not verified),
summary ("Two vehicles. One collision." with the count from the AI's own text - the tracker followed accident.mp4's two
cars as #9/#13/#15/#18 -; "One cyclist. One fall."), details (camera, GPS, road users involved by incident type, person
on the ground, dangers incl. "not ruled out", evidence score, impact time, confirmed after), key frames + close-ups
embedded with the template's viewer, AI opinions (no model ids), the signals timeline with `in_km_h()` (L/s ->
km/h and L/s² -> m/s² with the size of the first road user named, TYPICAL_SIZE_M; a hint says they are estimates),
integrity (clip SHA-256 + manifest). Dashboard "Report" opens report.html (report.pdf when there is none). PDF unchanged.
Checked: the laptop's accident (verified by both) and cyclist dossiers rendered in Chromium (no JS errors, phone width).
Tests: 152.
- Then (user): larger text in the dashboard's small parts (legend 11 px, timeline / history axes 10.5, traffic total 14 /
  11.5, composition 12.5, footers 10.5, Observe -> Assess -> Verify 12, journal 12.5 / 11 / 10.5) and km/h in the
  journal ("A transparent sequence"), the case file's "Why it raised the alarm" and the last-signal line: app.js
  `inKmH()` = the report's in_km_h (SIZE_M, first road user named). Integrity explained to the user: tamper evidence,
  not protection (the CAP alert carries the clip's SHA-1 out at once as an independent copy).
- Tiger panel (user: "replace 'Road user vanished mid-road' / 'Contact between road users' with something better";
  chose traffic figures): `#hSignals` now lists, from the hourly continuous aggregate rows (`h.traffic`), road users
  in 24 h, the busiest hour (HH:00 · total), hard brakes and abrupt stops (24 h total from vs_signals_hourly · per
  hour of recorded traffic; user: "instead of most in view, the abrupt stops / average hard brakes"), average
  visibility. The other signal kinds are still in /api/history (`signals`), just not shown.
- System panel (user: "hide normal traffic - design only -, easier to read, a bit bigger"): app.js `niceDetector()`
  ("YOLO26 medium · graphics card" / "YOLO26 nano · processor") and `niceAI()` ("Qwen3-VL 4B · ready", "Gemini 3.5
  Flash-Lite · when the local AI is unsure"); alert delivery "Not set up · alerts kept on this laptop"; the Normal
  traffic row is `hidden` in index.html (still filled by app.js); .node-row 12 px. Full ids stay in terminal / JSON / PDF.
  Then: parts separated by " — " instead of " · " in the System rows (`dash()`) and the Tiger figures ("18:00 — 247",
  "42 — 3.5 per hour"); Stream for a clip = just "Test clip <name>" (no "ended").
- Event reconstruction (user: "looks nice, but I don't understand what happens there"): `drawLane()` rewritten -
  a test clip fills the chart from its start (`laneSpan`: live = last 60 s, clip = 0..now, >= 10 s; axis labels in clip
  time), BEFORE / DURING (impact -> confirmation, dark-red band) / AFTER labels around the newest confirmed accident,
  the accident marker "Accident #1 · 0:04.9" (red chip), scales "N road users" / "100% visible" on backdrops, red impact
  dots and white after-impact dots, a hover / tap tooltip (`laneTip`: the sign's name + its text in km/h, the
  accident's confirmation delay + score, or "N road users in view · the camera sees X% clearly"), a help line under the
  title, a plainer legend; canvas 150 px.
- Journal panel: a flex column on wide layouts so the list fills the space next to traffic + system (was max-height
  560 px + an empty band), thin scrollbar without arrows.

## Giroc live from the laptop (15 Nov 2026, 03:00)
The laptop's check_stream (a home address in Romania) gets the public b-cdn link (+ the private one, ignored); the
Vultr server gets only the private one. So `laptop.ps1 -LiveHere` (`-LiveFps 8`): ssh `mode.sh live-page off` on the
server, a second `tunnel.ps1 -Port 8081` window (its own failure hint: live-page off), and `deploy/vultr/live_here.ps1`
in its own window: `--camera giroc_cam04.yaml`, yolo26s.pt (else yolo26m) at 960 px, 8 fps, 127.0.0.1:8081,
`--no-community` (so no second writer of community/volunteers.json - the 13 Nov problem), `--live-url=` /
`--demo-url=/dashboard` (with "=": Windows PowerShell drops empty "" arguments), remote frames 800 px / q60 / 10 fps,
loop: again 30 s after a stop, 120 s if it stopped within a minute. `-Live` and `-LiveHere` together = error.
Not run in the container (no pwsh); the GPU is shared with the demo (lower -LiveFps if the demo detects worse).

## Next stages (to discuss with the team)
4. FastAPI + WebSocket backend, SQLite, one process per camera; dashboard with all resources local and an offline
   map (.pmtiles); calibration tool (ROI, stop zones, homography -> km/h and GPS).
5. Offline demo: MediaMTX restreams the clips as RTSP; a dispatcher on a phone over LAN/hotspot.
6. Re-run the benchmark on the GPU (YOLO26s/m at 1280) and extend it with real CCTV clips.
7. Presentation site with a QR code (publicly hosted): a "see through the system's eyes" player with real
   pre-computed data, slide sync, a live alert on the jury's phones, the benchmark results.
