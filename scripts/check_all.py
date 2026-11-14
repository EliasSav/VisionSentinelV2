"""One command that checks everything the demo needs, and says what to fix.

    python scripts\\check_all.py                 # the checks + a real AI test on the newest saved dossier
    python scripts\\check_all.py --quick         # the checks only (no AI requests)
    python scripts\\check_all.py --dossier runs\\accident\\incidents\\accident_20261113-160433_1

Checks: Python and packages, the graphics card (CUDA), the YOLO models, ffmpeg, Ollama + the Qwen3-VL model (and a
real check of a saved accident, timed), Gemini (key, models, the same accident), Tiger Data (connection, tables,
hourly summaries, rows, the dashboard's history query), the dashboard port, and unsaved work in git.
Keys and passwords are never printed.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from visionsentinel.config import env_value, load_settings  # noqa: E402

RESULTS: list[tuple[str, str, str, str]] = []  # (area, status, what, fix)


def report(area: str, status: str, what: str, fix: str = "") -> None:
    RESULTS.append((area, status, what, fix))
    mark = {"OK": "  OK ", "WARN": " WARN", "FAIL": " FAIL", "INFO": "     "}[status]
    print(f"[{mark}] {area:<12} {what}" + (f"\n{'':20}-> {fix}" if fix else ""))


def newest_dossier() -> Path | None:
    found = [p.parent for p in list((ROOT / "runs").glob("*/incidents/*/incident.json"))
             + list((ROOT / "incidents").glob("*/incident.json"))]
    return max(found, key=lambda p: (p / "incident.json").stat().st_mtime) if found else None


def short(text: str, n: int = 150) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ---------------------------------------------------------------------- the checks
def check_python() -> None:
    v = sys.version_info
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    report("Python", ("OK" if in_venv else "WARN") if v >= (3, 10) else "FAIL",
           f"{v.major}.{v.minor}.{v.micro}" + (" (.venv)" if in_venv else " (not the project's .venv)"),
           "" if in_venv else "activate the project's environment first: .\\.venv\\Scripts\\Activate.ps1")
    missing = [m for m in ("cv2", "numpy", "pydantic", "yaml", "requests", "reportlab", "ultralytics")
               if importlib.util.find_spec(m) is None]
    report("Packages", "FAIL" if missing else "OK", "missing: " + ", ".join(missing) if missing else "all installed",
           "pip install -r requirements.txt -r requirements-gpu.txt" if missing else "")


def check_gpu() -> None:
    try:
        import torch
    except ImportError:
        report("GPU", "WARN", "PyTorch is not installed: detection runs on the CPU (slower)",
               "powershell -ExecutionPolicy Bypass -File .\\setup.ps1")
        return
    if not torch.cuda.is_available():
        report("GPU", "FAIL", f"PyTorch {torch.__version__} does not see the graphics card",
               "reinstall CUDA PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
        return
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    report("GPU", "OK", f"{p.name}, {total / 2**30:.1f} GB ({free / 2**30:.1f} GB free right now)")


def check_models(settings) -> None:
    need = [ROOT / "models" / "yolo26m.pt", ROOT / settings.detector.model]
    missing = sorted({str(m.relative_to(ROOT)) for m in need if not m.exists()})
    report("YOLO", "FAIL" if missing else "OK", "missing: " + ", ".join(missing) if missing else
           "yolo26m.pt" + (f" + {Path(settings.detector.model).name}" if Path(settings.detector.model).name != "yolo26m.pt" else ""),
           "python scripts\\download_models.py" if missing else "")
    ff = shutil.which("ffmpeg")
    report("ffmpeg", "OK" if ff else "WARN", "found" if ff else "not found: clips are saved with OpenCV's codec, "
           "which some browsers cannot play", "" if ff else "winget install Gyan.FFmpeg (then reopen the terminal)")


def check_port(port: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        s.bind(("0.0.0.0", port))
        report("Dashboard", "OK", f"port {port} is free")
    except OSError:
        report("Dashboard", "WARN", f"port {port} is in use: a VisionSentinel run is probably still open",
               "stop it with Ctrl+C in its terminal (or close that terminal) before starting a new run")
    finally:
        s.close()


def check_ollama(settings, kfs, inc, scene: str) -> None:
    from visionsentinel.verify.vlm import OllamaVerifier

    v = OllamaVerifier(settings.verifier)
    ok, msg = v.available()
    if not ok:
        report("Ollama", "FAIL", msg, "start the Ollama app, then: ollama pull qwen3-vl:4b-instruct")
        return
    report("Ollama", "OK" if msg == "ok" else "WARN", f"model {v.model}" + ("" if msg == "ok" else f": {msg}"),
           "" if msg == "ok" else "ollama pull qwen3-vl:4b-instruct")
    if kfs is None:
        return
    v.scene = scene
    t0 = time.perf_counter()
    ver = v.verify(kfs, inc)
    dt = time.perf_counter() - t0
    r = ver.result or {}
    status = "OK" if ver.status in ("verified", "needs_review") and not (ver.error and "timed out" in ver.error) else "WARN"
    if ver.status == "unverified":
        status = "FAIL"
    report("Ollama test", status, f"{ver.status_text} in {dt:.1f} s, said {r.get('accident')} "
           f"({r.get('confidence', 0):.0%})" + (f" - {short(ver.error, 120)}" if ver.error else ""),
           "the first check after starting Ollama loads the model (~10-20 s); run again" if dt > 45 else "")
    if r.get("description"):
        report("", "INFO", "Qwen says: " + short(r["description"], 300))


def check_gemini(settings, kfs, inc, scene: str) -> None:
    from visionsentinel.verify.gemini import GeminiVerifier

    cfg = settings.gemini.model_copy(update={"cache_clips": False})
    g = GeminiVerifier.from_settings(cfg, settings.verifier)
    if g is None:
        report("Gemini", "WARN", "off (no GEMINI_API_KEY in .env): only the local AI checks incidents",
               "add GEMINI_API_KEY=... to .env (free key: aistudio.google.com -> Get API key)")
        return
    report("Gemini", "INFO", f"key set; asked {'on every incident' if cfg.when == 'always' else 'when the local AI is not sure'}; "
           f"models in order: {', '.join(cfg.models)}")
    if kfs is None:
        return
    g.scene = scene
    t0 = time.perf_counter()
    ver = g.verify(kfs, inc)
    dt = time.perf_counter() - t0
    r = ver.result or {}
    if ver.status == "unverified":
        report("Gemini test", "FAIL", short(ver.error, 220),
               "a quota or busy model clears in minutes; a refused key: create a new one in AI Studio")
    else:
        report("Gemini test", "OK", f"{ver.model}: {ver.status_text} in {dt:.1f} s, said {r.get('accident')} "
               f"({r.get('confidence', 0):.0%})" + (f" - {short(ver.error, 100)}" if ver.error else ""))
        if r.get("description"):
            report("", "INFO", "Gemini says: " + short(r["description"], 300))
    for a in ver.attempts:
        report("", "INFO", "  " + short(a, 160))


def check_tiger(settings) -> None:
    from visionsentinel.storage.timescale import TimescaleStore

    if not env_value("TIGER_DATABASE_URL"):
        report("Tiger Data", "WARN", "off (no TIGER_DATABASE_URL in .env): no history panel",
               "add TIGER_DATABASE_URL=postgres://tsdbadmin:...?sslmode=require to .env")
        return
    store = TimescaleStore.from_settings(settings.timeseries, "giroc_cam04", time.time(), True)
    if store is None:
        report("Tiger Data", "FAIL", "TIGER_DATABASE_URL is set but the PostgreSQL driver is missing",
               "pip install -r requirements-cloud.txt")
        return
    try:
        t0 = time.perf_counter()
        store.flush()  # connects and prepares the tables
        cur = store._conn.cursor()
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
        ext = (cur.fetchone() or ["missing"])[0]
        cur.execute("SELECT hypertable_name FROM timescaledb_information.hypertables")
        hyper = sorted(r[0] for r in cur.fetchall())
        cur.execute("SELECT view_name FROM timescaledb_information.continuous_aggregates")
        views = sorted(r[0] for r in cur.fetchall())
        counts = {}
        for t in ("vs_traffic", "vs_signals", "vs_incidents"):
            cur.execute(f"SELECT count(*) FROM {t}")
            counts[t] = cur.fetchone()[0]
        cur.close()
        dt = time.perf_counter() - t0
        good = ext != "missing" and len(hyper) >= 2 and len(views) >= 2
        report("Tiger Data", "OK" if good else "FAIL",
               f"connected in {dt:.1f} s, TimescaleDB {ext}, {len(hyper)} hypertables, {len(views)} hourly summaries; "
               f"rows: {counts['vs_traffic']} traffic, {counts['vs_signals']} signals, {counts['vs_incidents']} incidents",
               "" if good else "the service must be a TimescaleDB one (not plain PostgreSQL); notes: "
               + "; ".join(store.schema_notes)[:200])
        h = store.history()
        report("History", "FAIL" if h.get("error") else "OK",
               short(h.get("error"), 200) if h.get("error") else
               f"dashboard query works: {len(h['traffic'])} hours of Giroc traffic, {sum(h['incidents'].values())} "
               f"incidents in 7 days ({h['incidents_live']} live, {h['incidents_clips']} test clips)")
    except Exception as e:  # noqa: BLE001
        report("Tiger Data", "FAIL", f"{type(e).__name__}: {short(e, 200)}",
               "check the TIGER_DATABASE_URL line in .env (one line, ends with ?sslmode=require) and that the "
               "service is running in the Tiger console")
    finally:
        store.close(wait_s=1.0)


def check_git() -> None:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=20)
        ahead = subprocess.run(["git", "rev-list", "--count", "@{u}..HEAD"], cwd=ROOT, capture_output=True, text=True,
                               timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        report("Git", "INFO", "git not found")
        return
    if out.returncode != 0:
        report("Git", "INFO", "not a git repository here")
        return
    changed = len([ln for ln in out.stdout.splitlines() if ln.strip()])
    unpushed = int(ahead.stdout.strip() or 0) if ahead.returncode == 0 else 0
    if changed or unpushed:
        report("Git", "WARN", f"{changed} changed files not committed, {unpushed} commits not pushed",
               'save it on GitHub: git add -A ; git commit -m "..." ; git push')
    else:
        report("Git", "OK", "everything is committed and pushed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="no AI requests (Ollama / Gemini only checked for setup)")
    ap.add_argument("--dossier", help="the saved incident to test the AI on (default: the newest one)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    settings = load_settings(ROOT / "configs" / "default.yaml")
    print("VisionSentinel health check\n")
    check_python()
    check_gpu()
    check_models(settings)
    check_port(args.port)

    kfs = inc = None
    scene = ""
    if not args.quick:
        folder = Path(args.dossier) if args.dossier else newest_dossier()
        if folder is None or not (folder / "incident.json").exists():
            report("Test case", "WARN", "no saved incident to test the AI on",
                   "run a clip first, e.g. python -m visionsentinel.run --source data\\videos\\bikecrash.mp4 --web")
        else:
            from eval_vlm import load_keyframes

            rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
            kfs, inc = load_keyframes(folder, rec), rec["incident"]
            cam = ROOT / "configs" / "cameras" / f"{(rec.get('camera') or {}).get('id', '')}.yaml"
            scene = load_settings(ROOT / "configs" / "default.yaml", cam).camera.scene if cam.exists() else ""
            report("Test case", "INFO", f"{folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder} "
                   f"({len(kfs)} frames)")
    check_ollama(settings, kfs, inc, scene)
    check_gemini(settings, kfs, inc, scene)
    check_tiger(settings)
    check_git()

    fails = [r for r in RESULTS if r[1] == "FAIL"]
    warns = [r for r in RESULTS if r[1] == "WARN"]
    print("\n" + ("Everything needed for the demo works." if not fails else
                  f"{len(fails)} problem(s) to fix first: " + ", ".join(r[0] for r in fails))
          + (f"  ({len(warns)} warning(s): " + ", ".join(r[0] for r in warns) + ")" if warns else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
