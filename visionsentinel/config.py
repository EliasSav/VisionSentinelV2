"""VisionSentinel configuration.

Every threshold of the system lives here, with sensible defaults. The YAML files in `configs/`
only override what they need. All times are in seconds (not frames), so the system behaves the
same at 15, 25 or 30 fps.

The default speed unit is "L/s" = object lengths per second, where L = sqrt(w*h) of the bounding
box. This way the thresholds work the same for a car close to the camera and one far in the
background, without any calibration. If a camera is calibrated (homography), speeds are also
reported in km/h.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class DetectorConfig(BaseModel):
    backend: Literal["auto", "ultralytics", "onnx"] = "auto"
    # Model for the ultralytics backend (.pt or a TensorRT .engine). Downloaded automatically if missing.
    model: str = "models/yolo26s.pt"
    # Model for the onnx backend (onnxruntime). Works without PyTorch.
    onnx_model: str = "models/yolo26n.onnx"
    imgsz: int = 960
    conf: float = 0.20  # low threshold: weak detections are only used to keep existing tracks alive
    device: str = "auto"  # auto | cpu | 0 | cuda:0
    half: bool = True
    # Extra detection on overlapping tiles (columns, rows) for small/distant objects. (1, 1) = off.
    tiles: tuple[int, int] = (1, 1)


class TrackerConfig(BaseModel):
    high_conf: float = 0.45  # confident detections (first association, may start new tracks)
    new_track_conf: float = 0.50
    match_cost: float = 0.80  # max accepted association cost (1 - similarity)
    low_match_cost: float = 0.65
    min_hits: int = 3  # matches needed before a track is confirmed
    tentative_max_s: float = 0.6
    max_lost_s: float = 1.5  # how long we remember an unseen vehicle, normally
    max_lost_occluded_s: float = 6.0  # ... if its area is occluded (bird, rain, covered lens)
    max_lost_stationary_s: float = 12.0  # ... if it was standing still (e.g. a wrecked car hidden by a bus)
    relink_max_dist: float = 2.5  # max re-link distance, in object sizes (grows with occlusion length)
    relink_min_appearance: float = 0.45
    history_s: float = 20.0


class QualityConfig(BaseModel):
    width: int = 320  # analysis resolution (cheap)
    grid: tuple[int, int] = (16, 9)  # cells (columns, rows)
    baseline_tau_s: float = 20.0  # how slowly the normal sharpness of each cell is learned
    background_tau_s: float = 3.0
    occluded_sharpness_ratio: float = 0.40  # a cell much blurrier than usual...
    occluded_diff: float = 22.0  # ...that changed suddenly => something in front of the lens
    blob_diff: float = 35.0  # difference from the background (0-255) for "something new in the image"
    blob_min_area: float = 0.012  # fraction of the image: larger blobs not explained by a detection => occlusion
    frozen_after_s: float = 1.5
    scene_cut_corr: float = 0.55  # histogram correlation below which we call it a scene cut
    moving_camera_px_s: float = 25.0  # global motion (px/s at `width`) above which the camera is not fixed
    low_light_luma: float = 35.0


class EventConfig(BaseModel):
    v_moving: float = 1.2  # L/s: above this the vehicle is "moving"
    v_stationary: float = 0.20  # L/s: below this it is "standing still"
    hard_brake_ratio: float = 0.35  # speed after <= 35% of the speed before
    hard_decel: float = 2.5  # L/s^2 (normal braking is ~0.5-1 L/s^2)
    abrupt_turn_deg: float = 55.0
    contact_window_s: float = 1.5
    stop_dwell_s: float = 2.5
    person_down_aspect: float = 1.15  # w/h above which a person looks fallen
    person_down_s: float = 2.0  # it must stay like that (a person bending into a car looks wide for a moment)
    # --- guards against the false alarms seen on the live Giroc camera (parking, passers-by, box swaps)
    max_vehicle_decel: float = 15.0  # L/s^2: a car "stopping" faster than this, in plain view, is a tracking glitch
    slow_stop_speed: float = 2.4  # L/s: stops from below this speed (parking, creeping in a queue) count much less
    gap_min_speed: float = 2.0  # L/s: a car must enter an unseen area at least this fast to infer an anomaly
    person_contact_closing: float = 2.0  # L/s: car-pedestrian contact needs this closing speed (walking is ~1)
    people_linger_s: float = 1.5  # a person must stay next to the stopped vehicle this long (not walk past)
    people_linger_speed: float = 0.6  # L/s: ... and be (almost) standing still
    gap_min_s: float = 0.15
    gap_after_s: float = 0.6
    incident_merge_s: float = 10.0
    incident_merge_dist: float = 0.18  # fraction of the image diagonal
    # ...and within this many road-user sizes (far from the camera 0.18 of the image is a whole street)
    incident_merge_sizes: float = 5.0
    incident_expire_s: float = 12.0
    confirm_score: float = 0.70
    confirm_score_no_aftermath: float = 0.90
    signal_cooldown_s: float = 3.0


class CameraConfig(BaseModel):
    id: str = "cam"
    name: str = "Camera"
    source: str = ""
    # A few sentences about the scene for the AI check: what is normal here (parking, give-way lines, a bus stop).
    scene: str = ""
    lat: Optional[float] = None
    lng: Optional[float] = None
    # Polygons in normalized coordinates (0..1). Empty = the whole image.
    roi: list[tuple[float, float]] = Field(default_factory=list)
    # Areas where stopping is normal (stop line at a light, parking) -> no "vehicle stopped" signal there.
    stop_zones: list[list[tuple[float, float]]] = Field(default_factory=list)
    # Areas where "people" are really signs, bushes or statues (a traffic island): people detected there are ignored.
    no_people_zones: list[list[tuple[float, float]]] = Field(default_factory=list)
    # Optional calibration: >= 4 image points (normalized) <-> map points (lat, lng).
    calib_image: list[tuple[float, float]] = Field(default_factory=list)
    calib_geo: list[tuple[float, float]] = Field(default_factory=list)


class ProcessingConfig(BaseModel):
    target_fps: float = 0.0  # 0 = every frame; otherwise skip frames to process ~target_fps
    realtime: bool = False  # for files: play back in real time (like a stream) or as fast as possible
    # Frames wider than this are downscaled on arrival (the Giroc camera is 2688x1520). Detection runs at
    # `detector.imgsz` anyway; everything after it (quality map, JPEG buffer, dashboard) gets cheaper. 0 = off.
    max_width: int = 1920


class VerifierConfig(BaseModel):
    """Incident verification with a local vision-language model (Ollama). No internet, no API keys."""

    enabled: bool = True
    url: str = "http://localhost:11434"
    # "auto" = the best installed Qwen3-VL, preferring the *instruct* variants. "Thinking" variants
    # spend their whole answer reasoning and often never write the JSON we ask for.
    model: str = "auto"
    preferred_models: list[str] = Field(default_factory=lambda: [
        "qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct", "qwen3-vl:2b-instruct", "qwen3-vl:8b", "qwen3-vl:4b"])
    timeout_s: float = 120.0
    keep_alive: str = "30m"  # keeps the model loaded on the GPU (no 5-10 s load time during the demo)
    max_side: int = 768  # images are downscaled keeping their aspect ratio (never squashed)
    # 7 images at 768 px take ~7,800 tokens in Qwen3-VL (measured 9 Nov); with the camera's scene text the prompt
    # passed 8,192 and the answer was cut after a few words. 12,288 leaves room for the prompt + a full answer.
    num_ctx: int = 12288
    num_predict: int = 1024
    thinking_num_predict: int = 4096  # second attempt budget if a thinking model ran out of tokens
    max_images: int = 7  # a reference frame + 4 full frames + 2 close-ups: enough to decide, faster than 8
    accept_conf: float = 0.60  # "yes, accident" with confidence >= this => VERIFIED
    reject_conf: float = 0.75  # "no accident" with confidence >= this => REJECTED (only if can_dismiss)
    # May the AI dismiss an alert on its own? Off: its "no" leaves the alert marked unsure. Measured on 8 Nov
    # (qwen3-vl:4b-instruct): it said "no" to 2 of 5 real crashes and filtered none of 3 false alarms.
    can_dismiss: bool = False
    warmup: bool = True


class GeminiConfig(BaseModel):
    """A second opinion from Google's Gemini API, for the incidents the local model does not confirm.

    Used only when the API key is set (GEMINI_API_KEY in the environment or .env; free from Google AI Studio).
    The frames leave the server only in that case, and only for incidents the local model did not confirm."""

    enabled: bool = True
    api_key: str = "env:GEMINI_API_KEY"
    url: str = "https://generativelanguage.googleapis.com/v1beta"
    # tried in order: a quota error (429), no answer in time, a busy server (5xx) or an unknown model moves on to
    # the next one. Free tier (Oct 2026): Flash-Lite ~500 requests/day, Flash ~20/day. Flash-Lite first: on 13 Nov
    # gemini-3.8-flash answered "503 busy" after 47 s (and timed out once at 30 s) while Flash-Lite read the 7 frames
    # of accident.mp4 correctly in 7.8 s. (gemini-2.5-flash: "no longer available to new users".)
    models: list[str] = Field(default_factory=lambda: ["gemini-3.5-flash-lite", "gemini-3.8-flash"])
    # "unsure": only when the local model did not verify the incident (unsure, "no", or it could not run);
    # "always": every confirmed incident gets both opinions
    when: Literal["unsure", "always"] = "unsure"
    timeout_s: float = 30.0  # a model that does not answer in time rests 5 minutes; the next one is asked
    max_images: int = 7
    max_side: int = 1024  # Gemini reads detail better than the small local model; 7 x 1024 px is ~1.5 MB
    thinking_level: str = "low"  # Gemini 3: low / medium / high. Low = a few seconds
    # A test clip replays the same accident on every loop: reuse Gemini's answer for the same clip + moment
    # (saves the daily free quota for the moments that matter). Never used for live cameras.
    cache_clips: bool = True


class CommunityConfig(BaseModel):
    """People near a camera who signed up as volunteers are asked to help at a sure accident (CivicCore).

    A volunteer signs up on the dashboard's /volunteer page (a place on the map, a radius, first-aid training) and
    gets a private ntfy topic (free push notifications, no account). When the AI verifies an accident, the volunteers
    whose radius covers the camera get a push with directions and a link to a help page: where (map, directions),
    what is visible (no images), pre-written first-aid steps, a call-112 button, "on my way / on scene"."""

    enabled: bool = True
    ntfy_url: str = "https://ntfy.sh"  # or a self-hosted ntfy server
    radii_m: list[int] = Field(default_factory=lambda: [500, 1000, 2000])
    default_radius_m: int = 1000
    # True only when a real emergency dispatch centre receives our alerts; the messages then say "112 was alerted".
    # Until then they ask the first person on the scene to call 112 (VisionSentinel is not connected to 112).
    dispatch_connected: bool = False
    # a volunteer gets at most this many alerts in 10 minutes (no storm of pushes on a bad day)
    max_alerts_per_10min: int = 3
    store: str = "community/volunteers.json"  # personal data (approximate location): not in git
    # A test clip has no real place. With --community-demo it is shown here (map, distance, directions); a camera
    # with lat / lng in its config keeps its own place. Put the venue of the presentation here for the jury.
    demo_place: str = "Timișoara, city centre"
    demo_lat: float = 45.7537
    demo_lng: float = 21.2257
    # Safety (community/safety.py): a danger the AI could not rule out (smoke "unsure"...) calls only the volunteers
    # with first-aid training ("trained"); "hold" calls nobody, "help" ignores the doubt
    hazard_unsure: str = "trained"
    # when nobody is called because of a danger (fire, smoke...), the volunteers in range get "keep away" instead
    hold_notice: bool = True
    # this many "on my way" answers are enough: the others are told they need not come (no crowd at the scene)
    max_going: int = 3
    # after people were called, look at the scene again this many seconds later (media time): a car that catches
    # fire afterwards sends a STOP to everyone called. Empty = never
    recheck_s: list[float] = Field(default_factory=lambda: [30.0, 90.0])
    # the sign-up terms a volunteer accepted (shown on /volunteer); people who did not accept them are never called
    terms_version: str = "2026-11-14"


class TimeSeriesConfig(BaseModel):
    """History in Tiger Data (TimescaleDB on Tiger Cloud): traffic every minute, every signal, every incident.

    Used only when the connection string is set (TIGER_DATABASE_URL in the environment or .env, e.g.
    postgres://tsdbadmin:...@xxxx.tsdb.cloud.timescale.com:34567/tsdb?sslmode=require) and a PostgreSQL driver is
    installed (pip install -r requirements-cloud.txt). Writing never slows the video: it happens in a thread."""

    enabled: bool = True
    url: str = "env:TIGER_DATABASE_URL"
    sample_s: float = 60.0  # one traffic row per camera every N seconds of video
    flush_s: float = 2.0
    retention_days: int = 90  # raw rows older than this are dropped (the hourly summaries stay)


class DossierConfig(BaseModel):
    enabled: bool = True
    pre_s: float = 10.0  # seconds of video before the impact in the clip
    post_s: float = 8.0  # seconds after confirmation
    buffer_s: float = 30.0
    jpeg_quality: int = 85


class ChannelConfig(BaseModel):
    type: Literal["webhook", "ntfy", "telegram"]
    url: str = ""  # webhook: full URL; ntfy: server (default https://ntfy.sh)
    topic: str = ""  # ntfy
    token: str = ""  # telegram: "env:TELEGRAM_BOT_TOKEN"
    chat_id: str = ""  # telegram
    send: list[str] = Field(default_factory=lambda: ["verified", "unverified"])  # which statuses to send


class DispatchConfig(BaseModel):
    channels: list[ChannelConfig] = Field(default_factory=list)
    # The report is written as soon as the incident is confirmed; the alert waits for the AI check at most this
    # long (wall-clock seconds), then goes out as "unverified". A slow graphics card must not delay help.
    wait_for_ai_s: float = 45.0
    retry_s: float = 10.0
    max_retry_s: float = 300.0


class Settings(BaseModel):
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    events: EventConfig = Field(default_factory=EventConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    timeseries: TimeSeriesConfig = Field(default_factory=TimeSeriesConfig)
    community: CommunityConfig = Field(default_factory=CommunityConfig)
    dossier: DossierConfig = Field(default_factory=DossierConfig)
    dispatch: DispatchConfig = Field(default_factory=DispatchConfig)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_dotenv(path: Path) -> None:
    """Reads a simple .env file (KEY=value) into os.environ, without extra dependencies."""
    import os

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env_value(name: str, default: str = "") -> str:
    """A setting from the environment or the project's .env file (secrets stay out of configs and git)."""
    import os

    _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    return os.environ.get(name, default)


def resolve_source(src: str) -> str:
    """`env:NAME` -> the value of variable NAME (environment or .env). Keeps tokenized URLs out of configs.
    `page:URL` sources are returned unchanged: run.py resolves them with ingest.resolve.make_resolver."""
    import os

    if isinstance(src, str) and src.startswith("env:"):
        _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        name = src[4:]
        val = os.environ.get(name, "")
        if not val:
            raise ValueError(f"Variable {name} is not set (put it in .env, see .env.example)")
        return val
    return src


def load_settings(*paths: str | Path, overrides: dict | None = None) -> Settings:
    """Loads settings: defaults <- each YAML in order <- overrides."""
    data: dict = {}
    for p in paths:
        if p is None:
            continue
        p = Path(p)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = _deep_merge(data, yaml.safe_load(f) or {})
    if overrides:
        data = _deep_merge(data, overrides)
    return Settings.model_validate(data)
