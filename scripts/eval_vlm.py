"""Runs saved incident dossiers through the local vision models and scores them against the truth.

    python scripts/eval_vlm.py incidents                                   # the model the app would use
    python scripts/eval_vlm.py incidents --models qwen3-vl:4b-instruct,qwen3-vl:8b-instruct
    python scripts/eval_vlm.py incidents --labels data/vlm_labels.yaml --camera configs/cameras/giroc_cam04.yaml
    python scripts/eval_vlm.py runs --labels data/vlm_labels.yaml --models auto,gemini-3.8-flash   # + Gemini

Each dossier (a folder with incident.json + keyframes/) is sent again, with the same frames and the same prompt
as in the live system, to every model. The truth for a dossier comes from:
  1. --labels: a YAML file, folder name -> accident | normal, e.g.  giroc_cam04_20261107-165022_5: normal
     (a key can also be the start of the folder names, e.g. a test clip's name: every dossier of that clip)
  2. operator.json in the folder (older dossiers: the dashboard's former Confirm -> accident, Reject -> normal)
Dossiers with neither are run but not scored. A model name starting with "gemini" is asked through the Gemini API
(GEMINI_API_KEY in .env; mind the free daily quota: ~20 requests on Flash, ~500 on Flash-Lite).

What counts:
  accident -> verified = caught · needs review = a human decides · rejected / unverified = MISSED
  normal   -> rejected = filtered out · needs review = a human decides · verified = FALSE ALARM let through
By default the app never lets the AI dismiss an alert (verifier.can_dismiss: false), so its "no" shows up as "needs
review". The "AI said" columns show the model's own verdict (yes / unsure / no), whatever the app then does with it.
Results: a table per model, and runs/eval_vlm/<date-time>.json with every answer.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visionsentinel.config import load_settings  # noqa: E402
from visionsentinel.incidents.keyframes import Keyframe  # noqa: E402
from visionsentinel.verify.gemini import GeminiVerifier  # noqa: E402
from visionsentinel.verify.vlm import OllamaVerifier  # noqa: E402
from visionsentinel.community import safety  # noqa: E402


class _GeminiOnly:
    """Gemini with the same interface as OllamaVerifier, to score it on the same dossiers."""

    def __init__(self, settings, model: str):
        cfg = settings.gemini.model_copy(update={"models": [model], "cache_clips": False})
        self.g = GeminiVerifier.from_settings(cfg, settings.verifier)
        self.model = model
        self.scene = ""

    def available(self):
        return (True, "ok") if self.g is not None else (False, "GEMINI_API_KEY is not set (.env)")

    def verify(self, kfs, incident):
        self.g.scene = self.scene
        return self.g.verify(kfs, incident)


def find_dossiers(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if (p / "incident.json").exists():
            out.append(p)
        elif p.is_dir():
            out += sorted(d.parent for d in p.rglob("incident.json"))
    return out


def truth(folder: Path, labels: dict) -> str | None:
    lab = labels.get(folder.name)
    if lab is None:  # a prefix: e.g. the test clip's name covers every dossier made from it
        keys = [k for k in labels if folder.name.startswith(f"{k}_")]
        lab = labels[max(keys, key=len)] if keys else None
    if lab is not None:
        lab = str(lab).strip().lower()
        return "accident" if lab in ("accident", "yes", "crash", "true", "1") else "normal"
    op = folder / "operator.json"
    if op.exists():
        d = json.loads(op.read_text(encoding="utf-8"))
        return {"confirm": "accident", "reject": "normal"}.get(d.get("decision"))
    return None


def load_keyframes(folder: Path, record: dict) -> list[Keyframe]:
    """The key frames exactly as saved (the incident area is already marked on the full frames)."""
    kfs = []
    for k in record.get("media", {}).get("keyframes", []):
        f = folder / k["file"]
        img = cv2.imread(str(f)) if f.exists() else None
        if img is None:
            continue
        kfs.append(Keyframe(label=k["label"], rel_t=float(k["rel_t"]), ts=float(k["ts"]), image=img,
                            visibility=float(k.get("visibility", 1.0)), is_crop=bool(k.get("crop")),
                            zoom=float(k.get("zoom", 2.0 if k.get("crop") else 1.0))))
    return kfs


def outcome(status: str, gt: str | None) -> str:
    if gt is None:
        return "unlabelled"
    if gt == "accident":
        return {"verified": "caught", "needs_review": "human"}.get(status, "MISSED")
    return {"rejected": "filtered", "needs_review": "human", "verified": "FALSE ALARM"}.get(status, "not judged")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="dossier folders, or folders that contain them (e.g. incidents)")
    ap.add_argument("--models", default="auto", help="comma separated Ollama models (default: what the app uses)")
    ap.add_argument("--labels", help="YAML: dossier folder name -> accident | normal")
    ap.add_argument("--camera", help="camera config, for the scene description (default: from each dossier)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval_vlm"))
    ap.add_argument("--full", action="store_true", help="also print the AI's full description of each alert")
    args = ap.parse_args()

    dossiers = find_dossiers(args.paths)
    if not dossiers:
        print("no dossiers found (folders with incident.json)")
        return 1
    labels = yaml.safe_load(open(args.labels, encoding="utf-8")) if args.labels else {}
    labels = labels or {}
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = []
    for model in models:
        settings = load_settings(args.config, *([args.camera] if args.camera else []),
                                 overrides={"verifier": {"model": model, "warmup": False}})
        ver = _GeminiOnly(settings, model) if model.startswith("gemini") else OllamaVerifier(settings.verifier)
        ok, msg = ver.available()
        name = ver.model or model
        if not ok:
            print(f"\n== {model}: not available ({msg})")
            continue
        print(f"\n== {name}" + (f" ({msg})" if msg != "ok" else ""))
        scenes: dict[str, str] = {}
        for folder in dossiers:
            rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
            cam_id = (rec.get("camera") or {}).get("id", "")
            if args.camera:
                ver.scene = settings.camera.scene
            else:  # the dossier's own camera config, if it is in configs/cameras
                if cam_id not in scenes:
                    p = ROOT / "configs" / "cameras" / f"{cam_id}.yaml"
                    scenes[cam_id] = load_settings(args.config, p).camera.scene if p.exists() else ""
                ver.scene = scenes[cam_id]
            kfs = load_keyframes(folder, rec)
            gt = truth(folder, labels)
            v = ver.verify(kfs, rec["incident"])
            r = v.result or {}
            res = outcome(v.status, gt)
            rows.append({"model": name, "dossier": folder.name, "truth": gt, "status": v.status, "outcome": res,
                         "latency_s": round(v.latency_s or 0.0, 1), "images": v.images,
                         "accident": r.get("accident"), "confidence": r.get("confidence"),
                         "indicators": r.get("indicators_text"), "description": r.get("description"),
                         "error": v.error, "attempts": v.attempts, "raw_answer": r.get("raw_answer")})
            said = {"yes": "yes", "no": "no", "uncertain": "unsure"}.get(r.get("accident"), "-")
            print(f"  {folder.name:<40} truth {gt or '?':<9} AI said {said:<6} -> {v.status:<13} {res:<12} "
                  f"{(v.latency_s or 0):5.1f} s  {(r.get('description') or v.error or '')[:80]}")
            if args.full and r.get("description"):
                print(f"      {r.get('incident_type_text') or ''}: {r['description']}")
                hz = r.get("hazards") if isinstance(r.get("hazards"), dict) else {}
                seen = ", ".join(f"{k} {x}" for k, x in hz.items() if x != "no") or "none"
                d = safety.assess(r, settings.community.hazard_unsure)
                print(f"      dangers: {seen} -> volunteers: {d.level}" + (f" ({d.text('en')})" if d.reasons else ""))

    if not rows:
        return 1
    print("\nSummary")
    print(f"  {'model':<28} {'accidents caught':>17} {'to a human':>11} {'missed':>7} "
          f"{'false alarms filtered':>22} {'let through':>12} {'avg time':>9}")
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]
        acc = [r for r in rs if r["truth"] == "accident"]
        neg = [r for r in rs if r["truth"] == "normal"]
        c = lambda xs, o: sum(1 for r in xs if r["outcome"] == o)  # noqa: E731
        avg = sum(r["latency_s"] for r in rs) / len(rs)
        print(f"  {name:<28} {c(acc, 'caught'):>8}/{len(acc):<8} {c(acc, 'human') + c(neg, 'human'):>11} "
              f"{c(acc, 'MISSED'):>7} {c(neg, 'filtered'):>13}/{len(neg):<8} {c(neg, 'FALSE ALARM'):>12} {avg:>8.1f}s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nWhat the AI itself said (yes / unsure / no)")
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]

        def said(xs):
            return " / ".join(str(sum(1 for r in xs if r["accident"] == a)) for a in ("yes", "uncertain", "no"))
        acc = [r for r in rs if r["truth"] == "accident"]
        neg = [r for r in rs if r["truth"] == "normal"]
        bad = sum(1 for r in rs if r["accident"] is None)
        print(f"  {name:<28} on real crashes: {said(acc)}   on false alarms: {said(neg)}"
              + (f"   no usable answer: {bad}" if bad else ""))
    print(f"\nevery answer: {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
