"""Robustness benchmark: every clip x every perturbation -> detected? how fast? false alarms?

Rulare:
  python -m visionsentinel.eval.benchmark                      # all clips in data/annotations.yaml
  python -m visionsentinel.eval.benchmark --clips bikecrash --scenarios clean,bird,blot
  python -m visionsentinel.eval.benchmark --clips giroc_normal_1 --det-cache-dir runs/detcache   # hours of
      normal traffic -> false alarms per hour (detect once on the GPU, re-run the rules in seconds)

The annotations (data/annotations.yaml) say where and when the accident happens in each clip. Scenarios
can use {t}, {x}, {y} = the time and place of the impact (x, y normalized), so the perturbation hits
exactly the critical moment (e.g. a bird flying in front of the camera right at the impact).

A clip can name its camera config (`camera: configs/cameras/giroc_cam04.yaml`): its zones and what it learned
about normal traffic (<camera>.normal.json) are used, like in a live run (--no-normal to leave that out; never
score on the same footage it learned from).

Results: runs/benchmark/results.json and results.md (a table ready for a slide / the site).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import yaml

from ..config import load_settings
from ..eval.perturb import Perturber
from ..ingest.source import VideoSource
from ..pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]

SCENARIOS = {
    "clean": [],
    "bird": ["bird@{t-0.35}:0.9:y={y},size=0.45,x0={x-0.35},x1={x+0.45}"],
    "blot": ["blot@{t-0.6}:1.6:x={x},y={y},r=0.16"],
    "rain": ["rain@0:9999:intensity=0.8"],
    "fog": ["fog@0:9999:strength=0.45"],
    "night": ["night@0:9999:gamma=2.2,noise=6"],
    "shake": ["shake@{t-2}:5:px=5"],
    "dropout": ["drop@{t-0.2}:0.6"],
}

SCENARIO_TEXT = {
    "clean": "clean image",
    "bird": "bird in front of the camera at the impact",
    "blot": "impact fully covered for 1.6 s",
    "rain": "rain + drops on the lens",
    "fog": "fog",
    "night": "night (dark + noise)",
    "shake": "camera shaking",
    "dropout": "stream interrupted 0.6 s at the impact",
}


def _fill(spec: str, t: float, x: float, y: float) -> str:
    out = spec
    while "{" in out:
        a = out.index("{")
        b = out.index("}", a)
        expr = out[a + 1:b]
        val = eval(expr, {"__builtins__": {}}, {"t": t, "x": x, "y": y})  # simple expressions from the config
        out = out[:a] + f"{val:.3f}" + out[b + 1:]
    return out


def run_clip(path: Path, settings, perturb: list[str], max_seconds: float = 0.0, normal=None,
             det_cache: Optional[Path] = None) -> dict:
    src = VideoSource(str(path), target_fps=settings.processing.target_fps, max_width=settings.processing.max_width)
    pipe = Pipeline(settings)
    pipe.events.normal = normal
    if det_cache is not None:
        from ..perception.detector import CachedDetector

        pipe.detector = CachedDetector(pipe.detector, det_cache)
    pert = Perturber(perturb)
    n = 0
    last_ts = 0.0
    flags_seen: set[str] = set()
    t0 = time.perf_counter()
    for pkt in src:
        if max_seconds and pkt.ts > max_seconds:
            break
        if pert and pert.should_drop(pkt.ts):
            continue
        frame = pert.apply(pkt.image, pkt.ts) if pert else pkt.image
        res = pipe.process(frame, pkt.ts, pkt.index)
        flags_seen |= set(res.quality.flags)
        n += 1
        last_ts = pkt.ts
    src.close()
    if det_cache is not None:
        pipe.detector.save()
    return {"frames": n, "wall_s": time.perf_counter() - t0, "duration_s": last_ts if n else 0.0,
            "incidents": [i.to_dict() for i in pipe.events.incidents], "flags": sorted(flags_seen),
            "detector": pipe.detector.name, "size": list(src.size)}


def evaluate(result: dict, gt: list[dict]) -> dict:
    confirmed = [i for i in result["incidents"] if i["state"] == "confirmed"]
    matched, lags, used, located = [], [], set(), 0
    for g in gt:
        lo, hi = g["t"] - g.get("before", 2.0), g["t"] + g.get("after", 4.0)
        hit = None
        for i in confirmed:
            if i["id"] in used:
                continue
            if lo <= i["impact_ts"] <= hi or (g["t"] <= i["confirmed_ts"] <= g["t"] + 15 and i["impact_ts"] >= lo):
                hit = i
                break
        if hit:
            used.add(hit["id"])
            matched.append(hit)
            lags.append(hit["confirmed_ts"] - g["t"])
            # at the right place? (the annotated impact point vs. where the system put the incident)
            size = result.get("size")
            if size and "x" in g and "y" in g and hit.get("location"):
                dx = hit["location"][0] / size[0] - g["x"]
                dy = hit["location"][1] / size[1] - g["y"]
                located += (dx * dx + dy * dy) ** 0.5 <= 0.2
    false_alarms = [i for i in confirmed if i["id"] not in used]
    return {"gt": len(gt), "detected": len(matched), "located": located, "false_alarms": len(false_alarms),
            "time_to_alert_s": round(sum(lags) / len(lags), 2) if lags else None,
            "inferred": any(m["inferred"] for m in matched)}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=str(ROOT / "data" / "annotations.yaml"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--clips", help="clip names, comma separated (default: all)")
    ap.add_argument("--scenarios", help="e.g. clean,bird,blot (default: all for the accident clips)")
    ap.add_argument("--target-fps", type=float, default=10.0)
    ap.add_argument("--backend", choices=["auto", "ultralytics", "onnx"])
    ap.add_argument("--model", help="e.g. models/yolo26m.pt or models/yolo26n.onnx")
    ap.add_argument("--imgsz", type=int, help="e.g. 1280")
    ap.add_argument("--out", default=str(ROOT / "runs" / "benchmark"))
    ap.add_argument("--det-cache-dir", help="keep the detections of every run here (.npz) and replay them next time")
    ap.add_argument("--no-normal", action="store_true", help="ignore what the cameras learned about normal traffic")
    args = ap.parse_args(argv)

    ann = yaml.safe_load(open(args.annotations, encoding="utf-8"))
    clips = ann["clips"]
    if args.clips:
        want = set(args.clips.split(","))
        clips = [c for c in clips if c["name"] in want]
    scen_names = args.scenarios.split(",") if args.scenarios else list(SCENARIOS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in clips:
        path = ROOT / clip["file"]
        if not path.exists():
            print(f"[benchmark] skipping {clip['name']}: {clip['file']} is not on this computer", flush=True)
            continue
        gt = clip.get("incidents", [])
        names = scen_names if gt else ["clean"]  # clips without an accident: false alarms only
        for sc in names:
            over = {"processing": {"target_fps": args.target_fps}, "detector": {}}
            if args.backend:
                over["detector"]["backend"] = args.backend
            if args.model:
                over["detector"]["onnx_model" if args.model.endswith(".onnx") else "model"] = args.model
                over["detector"].setdefault("backend", "onnx" if args.model.endswith(".onnx") else "ultralytics")
            if args.imgsz:
                over["detector"]["imgsz"] = args.imgsz
            for k, v in (clip.get("overrides") or {}).items():
                v = dict(v)
                if k == "detector" and over["detector"].get("backend") == "ultralytics":
                    v.pop("tiles", None)  # on the GPU we use a high resolution instead of tiles
                over.setdefault(k, {}).update(v)
            cam_cfg = ROOT / clip["camera"] if clip.get("camera") else None
            settings = load_settings(args.config, *([cam_cfg] if cam_cfg else []), overrides=over)
            normal = _camera_extras(settings, cam_cfg, use_normal=not args.no_normal)
            cache = None
            if args.det_cache_dir:
                cache = Path(args.det_cache_dir) / f"{clip['name']}_{sc}.npz"
                cache.parent.mkdir(parents=True, exist_ok=True)
            ref = gt[0] if gt else {"t": 0, "x": 0.5, "y": 0.5}
            specs = [_fill(s, ref["t"], ref.get("x", 0.5), ref.get("y", 0.5)) for s in SCENARIOS[sc]]
            print(f"[benchmark] {clip['name']:<14} {sc:<8} {' '.join(specs)}", flush=True)
            res = run_clip(path, settings, specs, clip.get("max_seconds", 0.0), normal, cache)
            ev = evaluate(res, gt)
            row = {"clip": clip["name"], "kind": clip.get("kind", "crash"), "scenario": sc, **ev,
                   "duration_s": round(res["duration_s"], 1), "learned_normal": normal is not None,
                   "suspected": sum(1 for i in res["incidents"] if i["state"] != "confirmed"),
                   "frames": res["frames"], "wall_s": round(res["wall_s"], 1), "detector": res["detector"],
                   "camera_flags": res["flags"], "perturb": specs,
                   "incidents": [{k: i[k] for k in ("id", "state", "score", "impact_ts", "confirmed_ts", "kinds",
                                                    "inferred")} for i in res["incidents"]]}
            rows.append(row)
            status = (f"detected in {ev['time_to_alert_s']} s" + (" (inferred)" if ev["inferred"] else "")
                      if ev["detected"] else ("missed" if gt else "ok"))
            print(f"           -> {status}; false alarms: {ev['false_alarms']}", flush=True)
            (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(rows, out / "results.md")
    print(f"\n[benchmark] results: {out / 'results.md'}")
    return 0


def _camera_extras(settings, cam_cfg: Optional[Path], use_normal: bool = True):
    """The camera's zones (applied to `settings`) and its learned normal-traffic model (returned, or None)."""
    if cam_cfg is None:
        return None
    from ..analysis import zones as zmod
    from ..analysis.normal import NormalModel, normal_file

    z = zmod.load(zmod.zones_file(cam_cfg, settings.camera.id, ROOT))
    if z is not None:
        settings.camera.roi, settings.camera.stop_zones, settings.camera.no_people_zones = zmod.split(z)
    if not use_normal:
        return None
    m = NormalModel.load(normal_file(cam_cfg, settings.camera.id, ROOT))
    return m if m is not None and m.ready else None


def false_alarm_rate(rows: list[dict]) -> Optional[dict]:
    """False alarms per hour of normal traffic (clips without accidents, clean scenario only)."""
    neg = [r for r in rows if not r["gt"] and r["scenario"] == "clean" and r["kind"] == "normal"]
    hours = sum(r.get("duration_s", 0.0) for r in neg) / 3600.0
    if hours <= 0:
        return None
    fa = sum(r["false_alarms"] for r in neg)
    return {"hours": round(hours, 2), "false_alarms": fa, "per_hour": round(fa / hours, 2),
            "suspected_per_hour": round(sum(r.get("suspected", 0) for r in neg) / hours, 1)}


def write_markdown(rows: list[dict], path: Path) -> None:
    lines = ["# VisionSentinel - robustness benchmark", "",
             "| Clip | Scenario | Result | Time to alert | False alarms |",
             "|---|---|---|---|---|"]
    for r in rows:
        if r["gt"]:
            res = "✅ detected" + (" (inferred through occlusion)" if r["inferred"] else "") if r["detected"] else "❌ missed"
            tta = f"{r['time_to_alert_s']:.1f} s" if r["time_to_alert_s"] is not None else "-"
        else:
            res = "✅ no alarm" if r["false_alarms"] == 0 else "⚠️ false alarm"
            tta = "-"
        lines.append(f"| {r['clip']} | {SCENARIO_TEXT.get(r['scenario'], r['scenario'])} | {res} | {tta} | {r['false_alarms']} |")
    crash = [r for r in rows if r["gt"]]
    if crash:
        det = sum(r["detected"] for r in crash)
        fa = sum(r["false_alarms"] for r in rows)
        lags = [r["time_to_alert_s"] for r in crash if r["time_to_alert_s"] is not None]
        lines += ["", f"**Detected: {det}/{len(crash)}** · false alarms: {fa} · mean time to alert: "
                      f"{sum(lags) / len(lags):.1f} s" if lags else ""]
        loc = sum(r.get("located", 0) for r in crash)
        if any("located" in r for r in crash) and det:
            med = sorted(lags)[len(lags) // 2] if lags else None
            lines += ["", f"Detection rate {det / len(crash):.0%} · at the annotated place {loc}/{det} of the detected"
                          + (f" · median time to alert {med:.1f} s" if med is not None else "")]
    rate = false_alarm_rate(rows)
    if rate:
        lines += ["", f"**Normal traffic: {rate['hours']:.2f} h watched · {rate['false_alarms']} confirmed false alarm(s) = "
                      f"{rate['per_hour']:.2f} per hour** (before the AI check; {rate['suspected_per_hour']} suspicions "
                      f"per hour that never became alerts)"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
