# VisionSentinel 2.0

**Autonomous road-accident detection from traffic cameras. Runs 100% locally, with no API keys and no internet.**

Ordinary traffic cameras become sensors that notice an accident on their own and send the alert with a clip, the
location and an explanation, within seconds. The system does not look at "how many pixels move". It follows every
vehicle over time, the way a person watching the camera would, and **knows when it cannot see**: rain, a bird in
front of the lens, a covered camera.

## How it works

```
video (file / RTSP / HLS)
  └─> image quality: visibility map, occlusions, frozen frame, scene cuts, moving camera
  └─> YOLO26 detection (cars, trucks, buses, trams, bicycles, motorcycles, pedestrians, birds)
  └─> a tracker that remembers objects through occlusions + re-linking (ByteTrack + adaptive memory)
  └─> kinematics: speed/heading/deceleration normalized by object size (no calibration needed)
  └─> event engine: signals -> incident -> CONFIRMED (with a plain-English explanation)
```

**Impact signals:** hard brake, abrupt change of direction, contact between road users (with closing speed, so two
cars in adjacent lanes are not mistaken for a collision), *anomaly inferred through occlusion* (it entered an unseen
area at speed and came out stopped or deflected), a road user vanishing in plain view in the middle of the road
(a fall).

**Aftermath signals:** a vehicle left stopped on the road after an abrupt stop, a car that touched another road user
still standing at the impact spot a few seconds later (where no car stood before; it catches crashes whose stop is
gradual or badly measured, e.g. a box jumping between two cars stuck together at night), a person down, people
appearing next to the involved vehicles, something motionless left where a cyclist vanished.

An incident is confirmed only when there is **both an impact and an aftermath** (or very strong evidence). A hard
brake alone raises no alarm. A hard brake followed by contact and a vehicle left standing does.

## What happens after confirmation (stage 2)

```
incident confirmed locally
  └─> +8 s (so the clip also contains the aftermath)
  └─> key frames: the CLEAREST ones around before / impact / after (skipping the bird/rain)
      + zoomed crops of the incident area
  └─> dossier RIGHT AWAY: H.264 clip, frames, incident.json, report.html + report.pdf, alert.cap.xml, manifest.sha256
      (AI check marked "in progress")
  └─> verification with Qwen3-VL (Ollama): a JSON answer with a fixed schema, not free text;
      its verdict is then written into the same dossier (JSON, PDF, CAP, hashes)
  └─> send queue (ntfy / Telegram / webhook) - goes out by itself when there is internet
```

**Gemini as a second opinion.** With `GEMINI_API_KEY` in `.env` (a free key from Google AI Studio), every incident the
local model does **not** confirm (it is unsure, says "no", or could not run) is sent to Gemini with the same frames,
the same question, the same JSON schema and the same tracker facts. Gemini is a much larger model and reads small or
distant details the local one misses:

| Local AI | Gemini | Result |
|---|---|---|
| yes | not asked (`when: unsure`, the default) | **VERIFIED** (local) |
| yes | yes (`when: always`) | **VERIFIED by both AIs**, Gemini's description goes into the alert |
| yes | clearly no (`when: always`) | **NEEDS REVIEW**: the two AIs disagree, a human decides |
| yes | unsure / unavailable (`when: always`) | **VERIFIED** (local) |
| unsure / no | yes, with visible evidence | **VERIFIED** by Gemini, its description goes into the alert |
| unsure / no | unsure / no / unavailable | the local verdict stands: the report says "AI unsure" |
| unavailable | anything | Gemini's verdict stands in |

**Measured on 13 Nov** (`eval_vlm.py` on the 34 saved dossiers: 30 from 6 real crash clips, 4 Giroc false alarms):

| | Real crash reports confirmed | Sent to a human | False alarms let through | Avg. time |
|---|---|---|---|---|
| Qwen3-VL 4B (local) | 22 / 30 | 8 | 0 / 4 | 8.4 s |
| Gemini 3.5 Flash-Lite | 23 / 30 | 7 | 0 / 4 | 5.6 s |
| **Both, `when: unsure`** (Gemini only when Qwen is not sure) | **24 / 30** | 6 | **0 / 4** | |
| Both, `when: always` | 23 / 30 | 7 | 0 / 4 | |

Nothing is ever dropped: what the AIs do not confirm still goes out, marked "AI unsure". The 6 left unsure are the
truck under the low bridge (the damage is out of sight, both AIs say "no") and two old dossiers of a night head-on.
By default the local AI does the work and Gemini is only asked when it is needed (`gemini.when: unsure`). With
`when: always` Gemini also checks the local "yes": on accident.mp4 (13 Nov) the 4B local model described an
"overturned" car and "debris" that are not in the frames; when both agree, Gemini's more careful description is the
one the dispatcher reads. It costs one Gemini request per incident.

The dashboard, the PDF report and the CAP alert show both opinions. `gemini.models` is tried in order
(`gemini-3.5-flash-lite`, then `gemini-3.8-flash`): a quota error, a timeout or a busy server moves to the next one. The
free tier is small (about 20 requests a day on Flash, 500 on Flash-Lite), so a test clip that the cloud demo replays
reuses Gemini's answer for the same clip and moment (`runs/gemini_cache/`; never for a live camera).
`gemini.when` in `configs/default.yaml`: `unsure` (default) or `always`; `--no-gemini` switches it off for one run. Score it on saved
dossiers: `python scripts\eval_vlm.py runs --labels data\vlm_labels.yaml --models auto,gemini-3.8-flash`.

**The report never waits for the AI.** The dossier is written as soon as the incident is confirmed, and the AI check
runs in a second lane behind it, so a slow graphics card can delay the AI's verdict but never the report. The alert
waits for the AI at most `dispatch.wait_for_ai_s` seconds (45 by default); after that it goes out as "not verified"
("the AI check is still running"), and if the AI then confirms the accident, one "Update:" message follows. When a
clip ends, every confirmed incident has its report; an AI check that never got its turn is marked so in the dossier.
With `--web` the dashboard stays open after the clip and the late AI verdicts still arrive there.

| Verification result | What it means | What we do |
|---|---|---|
| **VERIFIED** | the model clearly sees the accident (confidence ≥ 0.6) **and names visible evidence**: damage, debris, a vehicle in an odd position, a person or a two-wheeler on the ground, smoke, or people helping at vehicles that touch | alert |
| **NOT VERIFIED** | Ollama stopped / model missing / timeout | alert marked "not verified": better one extra alarm than a missed accident |
| **AI UNSURE** (`needs_review`) | the model is unsure, says "yes" without naming visible evidence, says "no" (by default), or its answer was cut off | the report goes out marked "AI unsure: check the images"; no volunteers are asked |
| **REJECTED** | only with `verifier.can_dismiss: true`: the model clearly says it is not an accident, with confidence ≥ 0.75 | not sent; stays in the history |

By default the AI may confirm an alert but never dismiss it on its own. Measured on 8 alerts (5 real crashes,
3 Giroc false alarms), `qwen3-vl:4b-instruct` said "no, 0.98" to a truck that hit a low bridge (the damage is out of
sight) and dismissed none of the false alarms, so a "no" goes to a human instead of burying the alert.

The dossier lands in `runs\<name>\incidents\` (for clips) or in `incidents\` (for live cameras). For test clips the
CAP alert has `status=Exercise`, so it is never mistaken for a real alert.

**Which Qwen3-VL model?** Use an **instruct** variant: `ollama pull qwen3-vl:4b-instruct` (or `qwen3-vl:8b-instruct`,
more accurate, slower). The plain `qwen3-vl:4b` is a "thinking" model: it spends its whole answer reasoning and often
never writes the JSON (the "only thinking, no JSON" error). With `verifier.model: auto` (the default) the app picks the
best installed model, prefers instruct variants, and retries a thinking model once with a bigger budget.
`python scripts\check_ollama.py` shows what your Ollama accepts and which model the app would use.

The prompt is deliberately skeptical: it tells the model that most alerts are normal traffic, gives it the camera's
scene description (`scene:` in the camera file: what is normal there), a **reference frame** of the same view ~15 s
earlier (so a car that was already parked is not "the crash"), and warns that magnified close-ups are blurry
(blur is not damage). The model fills an evidence checklist (`indicators`) before its verdict.

## Occlusions (the differentiator)

An accident lasts a fraction of a second, but its traces remain for minutes.
1. **We know what we cannot see.** For every area of the image we learn how sharp it usually is. A large, new blob
   not explained by any detection (a bird, a leaf, drops, a hand) is marked as an occlusion.
2. **We remember** unseen vehicles: 1.5 s normally, 6 s if the area is occluded, 12 s if they were standing still.
3. **Geometric re-linking.** An unseen vehicle is somewhere between its last position and its predicted position (if
   it stopped during the occlusion, it is short of the end). Sideways the tolerance is small, so we do not confuse
   it with a car in another lane.
4. **Before vs after.** If the difference between before and after is impossible with normal driving, the incident is
   marked **inferred**. The report states explicitly that the impact was not seen.

## Results (robustness benchmark)

Perturbations are added artificially over real clips, exactly at the moment of impact
(`python -m visionsentinel.eval.benchmark`). Run on a CPU, YOLO26n ONNX at 640 px, 10 fps (7 Nov 2026, after
the Giroc false-alarm fixes):

| Clip | Scenario | Result | Time to alert |
|---|---|---|---|
| bikecrash | clean image | ✅ | 2.8 s |
| bikecrash | bird in front of the camera at the impact | ✅ | 2.8 s |
| bikecrash | impact fully covered for 1.6 s | ✅ | 3.7 s |
| bikecrash | rain + drops on the lens | ❌ | - |
| bikecrash | fog | ✅ | 7.2 s |
| bikecrash | night | ✅ | 3.8 s |
| bikecrash | camera shaking | ✅ | 2.8 s |
| bikecrash | stream interrupted 0.6 s at the impact | ✅ (inferred) | 3.8 s |
| intersection | clean image | ✅ | 3.3 s |
| intersection | bird at the impact | ✅ | 3.4 s |
| intersection | impact fully covered for 1.6 s | ✅ (inferred) | 3.8 s |
| intersection | rain / fog / night / shaking | ✅ | 3.3-3.4 s |
| intersection | stream interrupted at the impact | ✅ (inferred) | 4.8 s |
| 3 clips with a moving camera / montage | no accident to report | ✅ 0 false alarms | - |

**15/16 detected, 0 false alarms, ~3.7 s on average from impact to alert** (before the fixes: 14/16). The one miss is
the small fallen bicycle in heavy rain, which YOLO26n at 640 px no longer sees. On the GPU (RTX 4060, YOLO26m at
1280 px, ~26 fps) the bicycle fall is confirmed ~2.8 s after it happens. The benchmark should be re-run there.
**Real CCTV crashes (the ACCIDENT benchmark).** `scripts/get_accident_clips.py` downloads a mix of real
traffic-camera crash clips (impact time, place and collision type annotated) from the ACCIDENT dataset
(Picek et al., CVPR 2026 Workshops, [Kaggle](https://www.kaggle.com/datasets/picekl/accident), CC BY-NC-SA 4.0;
a free Kaggle account and `pip install kaggle`) and writes `data/accident_clips.yaml`:

```powershell
python scripts\get_accident_clips.py --count 40
python -m visionsentinel.eval.benchmark --annotations data\accident_clips.yaml --scenarios clean --target-fps 15 --backend ultralytics --model models\yolo26m.pt --imgsz 1280 --det-cache-dir runs\detcache --out runs\benchmark_accident
```

The report adds the detection rate, how many alerts were at the annotated place and the median time to alert.

**Results on 40 real urban crash clips (8 Nov 2026, YOLO26m at 1280 px on the RTX 4060, 15 fps):** first run 13/40
detected (12 at the right place), 3 false alarms, median 4.3 s to alert. After the fixes below: **15/40 detected
(13 at the annotated place), 2 false alarms, median 4.3 s**; the crash benchmark above and the Giroc recording are
unchanged (15/16, 0 false alarms). What was fixed:
- a car that touched another road user and is still standing at the impact spot 4-6 s later counts as aftermath
  (`LEFT_AT_SCENE`): a night head-on was missed because the crashed car's box kept jumping between the two cars stuck
  together, so no clean "stopped" was ever measured;
- dense motorbike traffic: a rider sitting on a two-wheeler raises no motion signals of its own and is never "in
  contact" with its own bike; a bicycle/motorcycle needs real speed for an "abrupt change of direction" (weaving at
  walking pace is normal); a person track that just appeared (box still growing) has no reliable speed yet.

What is still missed, honestly: 9 clips are night/snow/rain footage where YOLO sees less than one road user per frame
(nothing to reason about), several crashes happen behind trees or at the very edge of the picture, and slow
intersection crashes where no car brakes or swerves sharply (a t-bone at 15 km/h) give no impact signal.

**Held-out check: 40 other clips the rules were never tuned on: 4/40 detected (all 4 at the right place), 0 false
alarms.** The fixes above changed nothing there (one more clip "detected" with the previous rules was a motorbike and
its own rider counted as a collision, at the wrong place). This set is harder: crashes a block away where cars are 40 px
wide, crashes half out of the picture, a driverless van rolling into a parked car on a home camera, many at night.
Over all 80 real crashes: **19 detected, 17 at the right place, 2 false alarms** (in 35 minutes of footage).

The price of few false alarms, measured on the same 80 clips: the rules from before the Giroc false-alarm work (5 Nov)
catch 24 (19 at the right place) but raise **11** false alarms (and 12/h on the Giroc evening). The current rules
give up 2 correct detections out of 80 to remove 9 of those 11 false alarms.

```powershell
python scripts\get_accident_clips.py --from-folder archive --count 40 --exclude data\accident_clips.yaml --out data\accident_clips_b.yaml
python -m visionsentinel.eval.benchmark --annotations data\accident_clips_b.yaml --scenarios clean --target-fps 15 --backend ultralytics --model models\yolo26m.pt --imgsz 1280 --det-cache-dir runs\detcache --out runs\benchmark_accident_b
```

**Real Giroc traffic at dusk (15 min, YOLO26m on the RTX 4060):** 3 false alarms before the fixes of 7 Nov
(12 per hour), **0 after** (7 weak suspicions, none shown as an alert). The fixes were tuned on that same footage,
so the honest figure comes from scoring a new recording (see *Teaching it a camera*).

## Setup (Windows, RTX 4060)

The easiest way is one script that does everything (CUDA PyTorch, YOLO26 models, ffmpeg, Ollama + Qwen3-VL instruct,
tests, a trial run on the graphics card):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The manual steps, if you want to do them one by one:

```powershell
cd "C:\Users\pluga\Desktop\VISION SENTINEL FINAL"
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# GPU: CUDA PyTorch (check pytorch.org -> Get Started for an index newer than cu128)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

python scripts\download_models.py       # YOLO26 into models\ (once, with internet)
winget install Gyan.FFmpeg              # for H.264 clips that play in the browser
winget install Ollama.Ollama            # the local server for the verification model
ollama pull qwen3-vl:4b-instruct        # ~3.3 GB; more accurate: qwen3-vl:8b-instruct (~6 GB)
python scripts\check_ollama.py          # checks the model answers with JSON
```

**The test clips** are not in git (they are big). Copy them from the old repo (`accidente\*.mp4`, `au*.mp4`) into
`data\videos\`, then run `python scripts\prepare_videos.py data\videos`. Some are AV1 and OpenCV can't read them.
The names used in `data/annotations.yaml`: `accident.mp4`, `bikecrash.mp4`, `crash4.mp4`, `crash7.mp4`, `au2.mp4`.

## Check that everything works

```powershell
python scripts\check_all.py            # Python, GPU, models, ffmpeg, port, Ollama, Gemini, Tiger Data, git
python scripts\check_all.py --quick    # without the real AI test
```

It sends the newest saved accident (or `--dossier <folder>`) to Qwen and to Gemini and prints both answers with
their times, checks the Tiger Data tables, hourly summaries and the dashboard's history query, warns when port 8080 is
still taken by another run, and ends with what to fix. Keys and passwords are never printed.

## Live dashboard (local site)

```powershell
.\.venv\Scripts\python.exe -m visionsentinel.run --source data\videos\bikecrash.mp4 --model models\yolo26m.pt --imgsz 1280 --web
```

Open **http://localhost:8080**: the **main page** (made for the presentation: what VisionSentinel does, the live
status of the detection, the volunteer QR code with a live count of sign-ups) and its **Open live detection** button
lead to the dashboard at **http://localhost:8080/dashboard**. The "Command Cinema" layout (dark slate, sage accent)
puts the camera first:
- **Camera workspace**: the live video with what the system sees (boxes, labels, trails, covered areas). The browser
  draws these as vectors on top of the clean camera frame, at your screen's full resolution, so they stay sharp at any
  size. Toggle each layer under the video (Boxes, Labels, Trails, Occlusion map); the choice is remembered;
- **status banner**: all clear / a movement needs a closer look / possible accident / accident, plus camera problems
  (obstruction, low visibility, moving or frozen camera). It turns **red ("Accident") only when the AI verified it**
  (the local model, or Gemini when the local one was not sure), or when AI checks are off; until then it is amber
  ("Possible accident · AI checking"), and the siren only sounds for red. The AI alone decides: the dashboard has no
  confirm / dismiss buttons (removed 13 Nov: nobody watched a screen to press them);
- **case file** next to the video: the incident type, when it happened, the evidence score, the AI's verdict, the
  volunteers asked to help, the before / impact / after frames, the PDF report and the clip, why it raised the alarm,
  and the other incidents;
- **Before. During. After.**: the last minute (road users, visibility, signals, accidents);
- **traffic composition**: distinct cars, two-wheelers, heavy vehicles and pedestrians in the last 15 minutes;
- **system journal**: every signal, incident, AI verdict and volunteer answer, in order;
- **edge infrastructure**: the detector, the AI model, alert channels, video and stream status.

It works without internet and without extra packages (Python standard library only). From a **phone**: connect it to
the laptop's hotspot or the same Wi-Fi and open the `http://192.168...:8080` address printed in the terminal. If
Windows asks on the first start, allow access on the private network. With `--web`, clips play in real time, like a
real camera (`--fast` = as fast as possible). For another port: `--port 8081`.

**A weaker graphics card.** If the computer is slower than the video, late frames are skipped (like a live camera
does) instead of the view falling further and further behind; the end of the run says how many. `--lite` sets
lighter defaults: `yolo26s` at 960 px, ~10 frames/s, the smallest installed Qwen3-VL instruct model
(`ollama pull qwen3-vl:2b-instruct`) and 5 images of 640 px for the AI check. `--vlm-url http://host:11434` sends the
AI check to Ollama on another machine (e.g. a GPU server through an SSH tunnel).

```powershell
.\.venv\Scripts\python.exe -m visionsentinel.run --source data\videos\bikecrash.mp4 --lite --web
```

## Community alerts: people nearby can help first (CivicCore)

Besides the authorities, the system can ask **volunteers near the camera** to help in the first minutes:

1. A volunteer opens **`/volunteer`** (in real life: a link on the city's site, posters with a QR code near the
   cameras, first-aid courses; here: the QR code on the main page `/`, full screen on `/join`, or
   `/qr/volunteer.png` for a poster or a slide). They **tap the map** where they usually are (or use the phone's location on HTTPS, or pick a
   place from the list), choose how far they would go (500 m / 1 km / 2 km) and whether they have first-aid
   training. The map shows the camera, their circle and the answer to "will I get this camera's alerts?"
   ("the camera is 1.2 km from you: inside your radius"). Then they subscribe to their **private channel in the free
   ntfy app** (no account; or in a browser): that is where the notifications come from.
2. When the **AI verifies** an accident, the volunteers whose radius covers the camera get a push (no emoji):
   *"Help needed 350 m from you · Giroc, Semenic × Trandafirilor. A cyclist has fallen on the road. An injured person
   is visible. Can you help?"* with three buttons: **Directions** (Google Maps from where the phone is, on foot up to
   1.5 km, by car beyond), **What to do** and **Call 112**. Suspicions and "AI unsure" incidents never send anyone.
3. A tap opens the **help page**: a **map with the accident**, the distance from the volunteer's place, **Get
   directions** (Google Maps) / **Waze**, what is visible (in words: never photos, never plates), **first-aid steps
   written in advance** for that kind of accident (safety first, call 112, do not move the injured person, breathing
   check with the 112 dispatcher, keep warm, do not remove a rider's helmet...), a **Call 112** button with the exact
   sentence to say, and **On my way / On scene / I can't**. The map (`static/minimap.js`) is ~200 lines of our own
   code on OpenStreetMap tiles: no library, no API key.
4. The answers appear in the dashboard's **case file** ("3 notified · 1 on the way · 1 on scene") and in Tiger Data
   (`vs_incidents.volunteers_*`).

**Nobody is sent into danger** (`community/safety.py`, a jury member's question: "a burning car must not draw people
in"). The AI only describes what it sees (`hazards`: fire, smoke, fuel_leak, vehicle_overturned, tanker_or_hazmat,
each yes / no / **unsure**, asked after the description); fixed rules decide who is called, leaning towards caution:

| Level | When | Who gets what |
|---|---|---|
| help | an ordinary crash, no danger seen; smoke or an overturned vehicle that cannot be ruled out adds a "Caution: ..." | everyone in range: "Help needed", directions, what to do, 112 |
| trained | serious injuries, smoke from a vehicle, a vehicle on its side or roof, or a fire / leak / tanker the AI could not rule out (`hazard_unsure`) | only volunteers who declared a **valid first-aid certificate**: "First-aid help needed. Caution: ... look from a safe distance first" |
| hold | fire, a fuel leak, a tanker / dangerous goods | **nobody is called**; the volunteers in range get "Accident near you: do not go there" (no directions; call 112 if already nearby and safe) |

The small local model sometimes sees dangers that are not there (14 Nov: "overturned" for the cyclist's fallen bicycle,
which held everyone back from a fall that was not serious; "smoke" for the dust of an impact). So a fallen bicycle or
motorcycle never counts as an overturned vehicle, and when the local model reports a danger, **Gemini looks too**
(`gemini.check_hazards`): the same answer stands, a different one becomes "unsure" (Gemini unavailable: the local
answer stands, and the report says the dangers were not double-checked).

- **Sign-up terms:** nobody signs up without ticking "I am at least 18 and accept the terms, on my own
  responsibility" (voluntary, own safety first, 112 first, no medical advice, no calls to dangerous scenes; stored with
  its version and time). Sign-ups from before the terms are never called. A first-aid certificate is a separate,
  optional declaration. (These terms show understanding of the risks; they are not a legal waiver: a real deployment
  would have them checked by a lawyer.)
- **No crowd at the scene:** after `max_going` (3) "on my way" answers, the others get "Enough people are on the way".
- **The scene can change:** `recheck_s` (30 s and 90 s after the verdict, live cameras) the AI looks at the newest
  frames again; a new danger (the car caught fire, or started smoking) sends **STOP: do not go near** to everyone who was called, and their
  help page switches to the keep-away steps (no "on my way", no directions).
- The decision and its reason are shown in the dashboard's case file and journal ("Volunteers held back: fire is
  visible"), printed in the terminal and stored in Tiger Data (`vs_incidents.volunteer_policy`).

VisionSentinel is not connected to 112, so the messages ask the first person on the scene to call 112: they can say
what a camera cannot see (is the person conscious, breathing, trapped). With a real dispatch centre connected,
`community.dispatch_connected: true` changes the text to "the dispatch centre has been alerted". Messages are in
Romanian or English (the volunteer chooses). A volunteer gets at most 3 alerts in 10 minutes.

**Where it alerts:** a live camera alerts the volunteers within their radius of its `lat`/`lng` (the server measures
the distance from the camera to each volunteer's place). A test clip has no real place, so it alerts nobody, unless
the run has `--community-demo`: then **every** registered volunteer gets the push, marked DEMO, and the clip is shown
at `community.demo_place` (`demo_lat` / `demo_lng`, by default Timișoara city centre: put the venue there) so the
distance, the map and the directions work too. For the presentation:

```powershell
python -m visionsentinel.run --source data\videos\bikecrash.mp4 --model models\yolo26m.pt --imgsz 1280 --web --community-demo
```

**The order of the demo.** With `--community-demo` (or `--wait-start`) the clip does **not** start by itself: the
dashboard opens and waits, so the audience has time to subscribe before the accident happens.
1. Put the **main page** (`/`) on the projector (or **`/join`**, the QR code full screen). The count of volunteers
   goes up as people sign up.
2. The jury scans the QR code, taps the map, installs ntfy and subscribes (phones on the same Wi-Fi / hotspot as the
   laptop, or the cloud server's address; a venue Wi-Fi that isolates its clients blocks phone -> laptop: use the
   cloud server then). *Send me a test notification* shows that their phone rings.
3. Press **Start the demo** on the main page (or *Start the clip* on the dashboard, or Enter in the terminal): the
   page switches to the detection and the clip plays. ~25 s after the cyclist falls, their phones ring.
Sign-ups are kept between runs: subscribe once, then every run with `--community-demo` alerts everyone again (the
3-alerts-in-10-minutes limit only protects real volunteers of live cameras). Sign-ups are kept in
`community/volunteers.json` (approximate locations, never in git). On a laptop the pages use its Wi-Fi address; set
`VS_PUBLIC_URL` in `.env` to use another one (the cloud setup sets it to the HTTPS address).

## Cloud (Vultr server)

Everything heavy runs on one Vultr server, and the laptops and phones only open the pages at
`https://<server-ip-with-dashes>.sslip.io` (main page `/`, detection `/dashboard`, the QR code full screen `/join`).
The dashboard is behind Caddy (HTTPS, automatic certificate), so phones on mobile data reach the volunteer pages and
the browser can give the help page the phone's position. `setup.sh` finds the kind of server by itself:

| | CPU server (Shared / Dedicated CPU) | Cloud GPU |
|---|---|---|
| Detection | YOLO26n ONNX at 640 px, 10 frames/s (YOLO26s from 8 cores) | YOLO26m at 1280 px (CUDA PyTorch) |
| AI check | **Gemini only** (`GEMINI_API_KEY` is required) | Qwen3-VL through Ollama on the server, Gemini when it is unsure |
| Measured | accident.mp4 on 2 cores: confirmed at +3.4 s, no frame skipped | as on the laptop |

On the CPU, YOLO26s takes ~200 ms a frame on 2 cores (it falls behind the video and misses the accident.mp4 crash),
YOLO26n ~65 ms. Qwen3-VL on a processor would take minutes per incident, so the CPU setup installs no Ollama.

**1. The server.** Vultr → Compute → Instances → **Create Instance**: **Shared CPU** (or Dedicated CPU), location
**Frankfurt**, **4 vCPU / 8 GB** (2 vCPU / 4 GB also works), **Ubuntu 24.04 LTS x64**, Auto Backups off, hostname
`visionsentinel`. With a Cloud GPU plan instead: at least 16 GB of GPU memory and an image with the NVIDIA driver.
**A stopped server is still billed: destroy it after the presentation.**

**2. The code** (the repository is private: give the server a read-only deploy key):

```bash
ssh root@SERVER_IP
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 && cat ~/.ssh/id_ed25519.pub
# GitHub → the repository → Settings → Deploy keys → Add deploy key: paste it, leave "write access" off
git clone git@github.com:plugarviorel13-a11y/Vision-Sentinal-versions.git /opt/visionsentinel
```

**3. The clips** (not in git), from the laptop's PowerShell, in the project folder:

```powershell
ssh root@SERVER_IP "mkdir -p /opt/visionsentinel/data/videos"
scp data\videos\accident.mp4 data\videos\bikecrash.mp4 root@SERVER_IP:/opt/visionsentinel/data/videos/
```

**4. Install and start** (~5 minutes on a CPU server, ~10 on a GPU): `bash /opt/visionsentinel/deploy/vultr/setup.sh`.
It asks for the Gemini key, the Tiger Data URL and an operator password (typed hidden in the server's terminal, kept
in `/opt/visionsentinel/.env`, never in git; Enter skips one), runs the tests and prints the address at the end.

**What the server plays**, one source at a time (`bash /opt/visionsentinel/deploy/vultr/mode.sh <mode>` switches and
restarts):
- `present`: the presentation clip (`VS_PRESENT_CLIP`, accident.mp4, the first `VS_PRESENT_SECONDS` = 12.5 s) waits
  for **Start** on the main page (the operator password is asked once), alerts every signed-up volunteer (DEMO), keeps
  the result on screen for `VS_PRESENT_LINGER` seconds (30 min), then waits for Start again. `mode.sh restart` gives
  a fresh demo at once (for the next jury);
- `live`: the Giroc camera; while it is offline, one round of the clips, then it tries again;
- `demo` (default): all the clips in `data/videos`, one after another, each result on screen for `VS_DEMO_LINGER` s.

The dashboard gets a lighter picture than the analysis uses (`--stream-width 960 --stream-quality 70`, set by
`VS_STREAM_WIDTH` / `VS_STREAM_QUALITY`): accident.mp4 frames go from ~183 KB to ~67 KB, so the video stays smooth over
the internet; the boxes are still drawn sharp by the browser at the right spots.
**The laptop analyses, the server hosts the site** (`mode.sh laptop`): the server's own analysis stops, Caddy keeps
`https://<server>.sslip.io`, and the laptop (RTX 4060: YOLO26m + Qwen3-VL through Ollama, Gemini when Qwen is unsure)
is reached through an ssh tunnel, so phones still use the public HTTPS address on any network.

Once, on the laptop: an ssh key, so the tunnel never stops at a password prompt and can reconnect by itself
(`ssh-keygen -t ed25519`, Enter three times; then copy it to the server, the last time the password is asked):

```powershell
type $HOME\.ssh\id_ed25519.pub | ssh root@SERVER_IP "mkdir -p ~/.ssh && tr -d '\r' >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys"
```

Then, on the server `bash /opt/visionsentinel/deploy/vultr/mode.sh laptop`, and on the laptop (project folder):

```powershell
powershell -ExecutionPolicy Bypass -File deploy\vultr\laptop.ps1 -Server SERVER_IP           # the demo clip
powershell -ExecutionPolicy Bypass -File deploy\vultr\laptop.ps1 -Server SERVER_IP -Live     # the Giroc camera
```

`laptop.ps1` sets `VS_PUBLIC_URL` (QR code, pushes and help pages on the public address), checks that Ollama answers,
gives browsers that come through the public address a lighter picture (`--remote-width 800 --remote-quality 60
--remote-fps 10`, ~40 KB a frame; the laptop's own browser and the projector at `localhost` keep the full one),
opens `tunnel.ps1` in its own window (it reconnects after a network drop; `gateway.sh` makes the server drop a dead
tunnel within ~45 s so the new one gets the port) and runs the analysis. While nothing answers on the server's port
(a restart, the tunnel reconnecting), Caddy serves `offline.html`, a "reconnecting" page that reopens by itself. The
projector can show `http://localhost:8080`. Volunteers who signed up on the server are in the server's list, not the
laptop's. Back to the server's own analysis: `mode.sh present`.

A clip plays in real time, and frames the laptop cannot keep up with are skipped: on 14 Nov (laptop slower than on
13 Nov, every frame also encoded into annotated.mp4) 577 of 962 frames of a 1080p clip were skipped and its crash was
missed (score 0.61; 0.93 with every 15 fps frame). So `laptop.ps1` analyses clips at `-Fps 15` (the benchmark's rate)
without annotated.mp4 (`--no-video`). Replayed with the laptop's own detections: 0 frames skipped at 62 ms a frame,
confirmed at 0.92; at 80 ms a frame 74 skipped, still confirmed. Keep the laptop on its charger, power mode "Best
performance". The terminal's last lines show `skipped_late_frames` (in `runs/<clip>/summary.json`).

**Mobile networks in Romania block `sslip.io`** (14 Nov: "Acces neautorizat ... restricționat în baza deciziei
autorităților" on mobile data, and on an iPhone "This connection is not private" for the same block page). On Wi-Fi it
works. For the phones, give the server a name of its own: a free one at duckdns.org (sign in, add e.g.
`visionsentinel`, IP = the server's) or any domain with an A record to the server. Then on the server
`bash /opt/visionsentinel/deploy/vultr/gateway.sh "visionsentinel.duckdns.org, SERVER-IP-WITH-DASHES.sslip.io"`
(Caddy gets the certificate for both names) and on the laptop `laptop.ps1 -Server SERVER_IP -Domain
visionsentinel.duckdns.org` (the QR code and the pushes use the domain; the tunnel still goes to the IP).

**One site, two analyses: the demo and the live Giroc camera.** In laptop mode the server's processor is free, so
`mode.sh laptop` also starts `visionsentinel-live.service`: the server analyses the live Giroc camera itself (YOLO26n
on its processor, Gemini as the AI check, history in Tiger, **no volunteer alerts**: the volunteers belong to the demo)
on 127.0.0.1:8081, and Caddy shows it at **`https://<address>/live/`** next to the laptop's demo at `/`. The main
page and the dashboard link to it ("Giroc live camera", `laptop.ps1` sets `VS_LIVE_URL`), the live page links back
("Demo"). It stays on when the laptop is off; the "reconnecting" page of the main address then offers the live camera.
The dashboard and the zone editor use relative links only, so the same pages work under `/live/`.

```bash
bash /opt/visionsentinel/deploy/vultr/mode.sh live-page off    # stop it (the camera's stream is tens of GB a day)
bash /opt/visionsentinel/deploy/vultr/mode.sh live-page on     # start it again
journalctl -u visionsentinel-live -f                           # its log
```

If the camera stops sending a picture, the live page says so ("The camera is not sending a picture right now", with
the reason) and keeps asking for the stream every 30 s. A link inside the town hall's own network (100.x, 10.x,
192.168.x), which the player also contains, is never used from outside (`VS_ALLOW_PRIVATE_STREAMS=1` on a computer
inside that network). To see what the camera page offers from the server:
`cd /opt/visionsentinel && sudo -u vs .venv/bin/python scripts/check_stream.py configs/cameras/giroc_cam04.yaml`.

`mode.sh present | live | demo` stop the live page (the processor goes to the server's own analysis). `gateway.sh`
remembers the site's names (`VS_DOMAIN` in `.env`), so `mode.sh` keeps both the DuckDNS name and the sslip one.

Gemini's answers for test clips are kept in `runs/gemini_cache` (same clip, same moment), so after one rehearsal of
the presentation the demo no longer depends on the free quota. Logs: `journalctl -u visionsentinel -f`. New code from
GitHub: `bash /opt/visionsentinel/deploy/vultr/update.sh`. The laptop setup stays the offline backup: the same
command as before runs everything locally, on its GPU.

## History in Tiger Data (TimescaleDB)

With `TIGER_DATABASE_URL` in `.env` (a Tiger Cloud service; the MLH link gives free credits) and the PostgreSQL
driver (`pip install -r requirements-cloud.txt`; the cloud setup installs it), every run also keeps a history:

| Table | What | TimescaleDB |
|---|---|---|
| `vs_traffic` | one row a minute per camera: cars, two-wheelers, heavy vehicles, pedestrians that appeared; how many were in view; visibility; speed | hypertable, 90-day retention |
| `vs_signals` | every signal of the rules (hard brake, collision, person down...) with its place | hypertable, 90-day retention |
| `vs_incidents` | every confirmed incident: score, kinds, both AI verdicts (local + Gemini), the volunteers asked / on the way / on scene, the dossier | upserted as it evolves |
| `vs_traffic_hourly`, `vs_signals_hourly` | hourly summaries | continuous aggregates (real-time), refreshed every 10 min |

The tables are created on the first connection. Writing happens in a background thread, in batches; if the database
is unreachable the rows wait in memory and are written when it is back, so the video never waits. The dashboard
shows a **"Time-series history · Tiger Data"** panel (road users per hour over the last 24 h, incidents of the last
7 days across all cameras, the most frequent signals), read from the continuous aggregates through `/api/history`.
Without the setting nothing changes. Try it in SQL (Tiger console → SQL editor):

```sql
SELECT bucket, cars, two_wheelers, heavy, pedestrians FROM vs_traffic_hourly WHERE camera_id = 'giroc_cam04' ORDER BY bucket DESC LIMIT 24;
SELECT camera_id, impact_time, verification, decided_by, ai_local, ai_gemini, description FROM vs_incidents ORDER BY impact_time DESC;
```

## The live Giroc camera

```powershell
.\.venv\Scripts\python.exe -m visionsentinel.run --camera configs\cameras\giroc_cam04.yaml --model models\yolo26m.pt --imgsz 1280 --web
```

The public camera of Giroc town hall at the Semenic × Trandafirilor roundabout (2688×1520, 25 fps). It is published
as a web page with a player, and the player's link is signed and expires after ~4 hours, so the config names the
**page** (`source: "page:https://www.giroc.ro/camera-live-giroc"`). On start, the app opens the page, follows the
player (camvia.io) and takes the current HLS link; it fetches a fresh one whenever the stream drops and shortly
before the link expires. Nothing to paste, nothing in `.env`.

- HLS arrives in 8-10 s chunks. The reader releases frames at the pace of their own timestamps, so the system sees a
  steady 25 fps instead of bursts (otherwise the camera would look frozen between chunks). The picture is ~15-20 s
  behind real time, like on the town hall's site.
- Frames are downscaled to 1920 px wide on arrival (`processing.max_width`), and ~15 frames/s are processed
  (`processing.target_fps` in the camera file). For a live camera, `annotated.mp4` is off (it would grow forever);
  add `--save-video` to record it anyway. Incident dossiers go to `incidents\`.
- The dashboard shows a red **LIVE** badge; if the stream drops and reconnects, the log says so.
- Any other public camera page with an HLS player works the same way: `source: "page:<page URL>"`. A direct RTSP/HLS
  URL works too (`source: "rtsp://..."`, or `"env:NAME"` to keep a tokenized link in `.env`).

## Teaching it a camera (fewer false alarms)

A busy roundabout is full of things that look like trouble to simple rules: queues at the give-way lines, cars
pulling into parking spots, drivers getting out, a scooter rider waiting, a bush that looks like a person. Three
tools make a camera quiet without making it blind.

**1. Zones** (dashboard → *Edit zones*, or `http://localhost:8080/zones`). Click points on the live image,
double-click to finish; *Save and apply* takes effect immediately and is saved to
`configs\cameras\<camera>.zones.json`. The *Zones* layer under the video shows them.

| Zone | What changes there |
|---|---|
| **Roadway** | people outside it (pavements, gardens) are ignored. A vehicle that *leaves* the roadway still counts (a car that runs off the road and hits something) |
| **Give-way line / Parking / Bus stop / Other stop area** | stopping is normal: "stopped after an abrupt stop" only counts right after that vehicle braked hard, swerved or touched someone (a rear-end in the queue is still caught); people around a car parked there are normal |
| **No people here** | a traffic island, signs, bushes or statues the detector mistakes for people: people detected there are ignored. Vehicles still count (a car on the island is news) |

The Giroc camera ships with its zones pre-drawn (the roadway, the queues at three entries, two parking strips, the
island). Check them over the live picture and adjust.

**2. Learning normal traffic** (`--learn`). Run it on footage *without accidents* (live, or a recording): it notes
where the rules fire in everyday traffic (16×9 grid, per kind of signal) and saves `<camera>.normal.json`. Every
`--learn` run adds to it. From 10 minutes of learned traffic on, a signal that is common at that spot counts for
less (down to half, never zero: a real crash raises several strong signals at once). Alerts and AI checks are off
while learning; the dashboard says *Learning normal traffic*.

```powershell
# record normal traffic (ffmpeg if installed, 1920 px wide)
python scripts\record_stream.py configs\cameras\giroc_cam04.yaml --minutes 45
# learn from it on the GPU (keep the detections, to re-run the rules later in seconds)
python -m visionsentinel.run --camera configs\cameras\giroc_cam04.yaml --source data\videos\<recording>.mp4 --model models\yolo26m.pt --imgsz 1280 --learn --no-video --det-cache runs\detcache\<recording>.npz
```

**3. Honest numbers.** Clips with `kind: normal` in `data/annotations.yaml` give **false alarms per hour** (with the
camera's zones and learned model). Never score on footage the camera learned from.

```powershell
python -m visionsentinel.eval.benchmark --clips giroc_normal_1 --backend ultralytics --model models\yolo26m.pt --imgsz 1280 --det-cache-dir runs\detcache
# the AI check on saved dossiers, per model (truth = a labels file, or operator.json in older dossiers)
python scripts\eval_vlm.py incidents --models qwen3-vl:4b-instruct,qwen3-vl:8b-instruct
```

## Running

If `python` is not found, use `.\.venv\Scripts\python.exe` instead of `python`, or activate the environment with
`.\.venv\Scripts\Activate.ps1`.

```powershell
# one clip, with a live window
python -m visionsentinel.run --source data\videos\bikecrash.mp4 --show

# on the GPU, high resolution (small/distant objects)
python -m visionsentinel.run --source data\videos\bikecrash.mp4 --model models\yolo26m.pt --imgsz 1280

# occlusion test: a bird flies in front of the camera right at the impact
python -m visionsentinel.run --source data\videos\bikecrash.mp4 --perturb bird@11.15:0.9:y=0.4

# with the larger verification model / without verification
python -m visionsentinel.run --source data\videos\accident.mp4 --vlm-model qwen3-vl:8b-instruct
python -m visionsentinel.run --source data\videos\accident.mp4 --no-vlm

# the live Giroc camera (the link is found on the town hall page automatically)
python -m visionsentinel.run --camera configs\cameras\giroc_cam04.yaml --model models\yolo26m.pt --imgsz 1280 --web

# full benchmark + tests
python -m visionsentinel.eval.benchmark
python -m pytest
```

Every run writes to `runs\<name>\`: `annotated.mp4` (what the system sees), `events.jsonl`, `incidents.json`
(incidents with score and explanation) and `summary.json`.

## Structure

```
visionsentinel/
  config.py              every threshold (in seconds, not frames), overridden from configs/*.yaml
  ingest/source.py       file / RTSP / HLS, real-time pacing for live streams, automatic reconnection
  ingest/resolve.py      finds the signed stream link behind a public camera page (page: sources)
  ingest/buffer.py       the last 30 s in memory (JPEG), for the incident clip
  perception/detector.py YOLO26: ultralytics backend (GPU) or onnx (CPU), + tiled detection
  perception/tracker.py  tracker with adaptive memory, re-linking and gap records
  perception/quality.py  visibility map, occlusions, frozen, cuts, moving camera
  analysis/kinematics.py robust speed/heading/deceleration (regression over time windows)
  analysis/events.py     signals + fusion into incidents + plain-English explanations
  analysis/geometry.py   polygons and image -> GPS calibration
  analysis/zones.py      the zones drawn in the zone editor (roadway, stop zones, no-people areas)
  analysis/normal.py     what normal traffic looks like at a camera (--learn)
  incidents/keyframes.py choosing the clear frames + crops of the incident area
  incidents/manager.py   after confirmation: frames -> AI check -> dossier -> queue (in the background)
  incidents/dossier.py   clip, incident.json, report.pdf, alert.cap.xml (CAP 1.2), manifest.sha256
  incidents/report_html.py  report.html: the incident report as one web page (key frames embedded, Print / Save
                         PDF; dark red, the logo orange; motion values in km/h and m/s²) - the dashboard's Report
  verify/vlm.py          Qwen3-VL through Ollama: fixed-schema JSON + the decision (verified/rejected/...)
  dispatch/outbox.py     the offline queue + ntfy / Telegram / webhook channels
  server/hub.py          live state (frames + overlay, events, stats) shared with the dashboard
  server/web.py          the local server: crisp frame stream, MJPEG, Server-Sent Events, API, files, volunteers
  server/static/         the dashboard (HTML/CSS/JS, no CDN)
  media.py               H.264 video writing
  eval/perturb.py        bird, obstacle, rain, fog, night, shaking, dropouts
  eval/benchmark.py      clips x perturbations -> results table, false alarms per hour
  viz/overlay.py         what the system sees: a vector description (dashboard) + OpenCV drawing (video)
  run.py                 the command line
scripts/                 download_models.py, prepare_videos.py, check_ollama.py, check_stream.py,
                         record_stream.py (record a live camera), eval_vlm.py (score the AI check per model)
tests/                   60 tests: synthetic scenarios, falls, zones, riders, normal traffic, stage 2
                         (fake Ollama/webhook), dashboard, live stream
configs/                 default.yaml + cameras
data/annotations.yaml    where and when the accident happens in each test clip
source-review/           the old code (reference)
```

## Licences

The Ultralytics YOLO26 models and package are under AGPL-3.0, which is fine for an open-source project or a hackathon.
