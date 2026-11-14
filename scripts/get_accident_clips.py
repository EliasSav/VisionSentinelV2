"""Downloads real CCTV crash clips from the ACCIDENT benchmark and makes them a benchmark for this system.

ACCIDENT (Picek et al., CVPR 2026 Workshops) has 2,027 real accident clips from fixed traffic cameras, each
~30 s around the impact, with the impact time, the impact location in the image and the collision type
annotated. Licence CC BY-NC-SA 4.0 (non-commercial use with attribution) - fine for a hackathon/research demo.
    https://www.kaggle.com/datasets/picekl/accident   ·   https://github.com/accidentbench/ACCIDENT

Only the clips you pick are downloaded (not the whole dataset), with a free Kaggle account:
    pip install kaggle
    kaggle auth login          (or put the kaggle.json API token from kaggle.com > Settings > API in
                                C:\\Users\\<you>\\.kaggle\\)
    python scripts\\get_accident_clips.py --count 40

If you downloaded the dataset yourself (the "Download" button on Kaggle, then unzip), point at that folder:
    python scripts\\get_accident_clips.py --from-folder D:\\datasets\\accident --count 40

It picks clips with enough footage before the impact (the system has to see the road users move first) and
after it (to confirm), by default at urban junctions like ours (intersections, city streets, roundabouts; not
highways) and not in "Very_Poor" quality, mixes the collision types and day/night, writes
data/accident_clips.yaml and prints the benchmark command. Clips go to data/videos/accident/ (not in git).
    --layout all            every scene (also highways, tunnels, parking lots)
    --layout highway        only highways
    --min-quality Fine      only clearer footage (Very_Poor < Poor < Fine < Good < Excellent)

A second, held-out set (none of the clips already picked; to check that a fix found on the first set also works on
clips it was not tuned on):
    python scripts\\get_accident_clips.py --from-folder archive --count 40 --exclude data\\accident_clips.yaml --out data\\accident_clips_b.yaml
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = "picekl/accident"
META = "metadata-real.csv"
URBAN = ("signalized_intersection", "simple_intersection", "city_street", "roundabout")
QUALITY = ["very_poor", "poor", "fine", "good", "excellent"]
CITATION = ("ACCIDENT: A Benchmark Dataset for Vehicle Accident Detection from Traffic Surveillance Videos "
            "(Picek et al., CVPR 2026 Workshops), CC BY-NC-SA 4.0")


def kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("The Kaggle client is missing: pip install kaggle")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:  # noqa: BLE001 - its message says what is missing
        sys.exit(f"Kaggle login missing ({e}).\n  Run: kaggle auth login\n  or save the API token from "
                 f"kaggle.com > Settings > API as C:\\Users\\<you>\\.kaggle\\kaggle.json, then try again.")
    return api


def fetch(api, name: str, dest: Path) -> Path | None:
    """Downloads one file of the dataset into `dest` (Kaggle sometimes sends it zipped)."""
    dest.mkdir(parents=True, exist_ok=True)
    base = Path(name).name
    try:
        api.dataset_download_file(DATASET, file_name=name, path=str(dest), force=False, quiet=True)
    except Exception:  # noqa: BLE001 - not under this name
        return None
    out, zipped = dest / base, dest / (base + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(dest)
        zipped.unlink()
    return out if out.exists() else None


def num(row: dict, *keys: str, default: float | None = None) -> float | None:
    for k in keys:
        try:
            return float(row[k])
        except (KeyError, TypeError, ValueError):
            continue
    return default


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=40, help="how many clips (default 40)")
    ap.add_argument("--seed", type=int, default=7, help="change it for a different random pick")
    ap.add_argument("--from-folder", help="an already downloaded + unzipped ACCIDENT folder (with metadata-real.csv)")
    ap.add_argument("--where", action="append", default=[],
                    help="keep rows whose column contains a value, e.g. --where type=rear (repeatable)")
    ap.add_argument("--layout", default="urban",
                    help="urban (default: intersections, city streets, roundabouts), all, or one scene_layout value")
    ap.add_argument("--min-quality", default="Poor", help="lowest video quality kept (default Poor; Very_Poor = all)")
    ap.add_argument("--min-before", type=float, default=5.0, help="seconds of footage before the impact (default 5)")
    ap.add_argument("--min-after", type=float, default=6.0, help="seconds after the impact (default 6)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="a clips YAML written before: none of its clips is picked again (repeatable)")
    ap.add_argument("--out", default=str(ROOT / "data" / "accident_clips.yaml"))
    args = ap.parse_args()

    videos = ROOT / "data" / "videos" / "accident"
    folder = Path(args.from_folder) if args.from_folder else None
    api = None
    if folder:
        meta = next((p for p in [folder / META, *folder.rglob(META)] if p.exists()), None)
        if meta is None:
            sys.exit(f"{META} not found in {folder}")
    else:
        api = kaggle_api()
        meta = fetch(api, META, ROOT / "data" / "accident")
        if meta is None:
            sys.exit(f"Could not download {META} from kaggle.com/datasets/{DATASET}")
    rows = list(csv.DictReader(open(meta, encoding="utf-8-sig", newline="")))
    if not rows:
        sys.exit(f"{meta} is empty")
    cols = list(rows[0].keys())
    print(f"{len(rows)} real clips in {meta.name}; columns: {', '.join(cols)}")

    def keep(r: dict) -> bool:
        t, d = num(r, "accident_time"), num(r, "duration")
        if t is None or d is None or t < args.min_before or d - t < args.min_after:
            return False
        h = num(r, "height")
        if h is not None and h < 360:
            return False  # too small to see anything
        lay = str(r.get("scene_layout", "")).lower()
        if lay and args.layout != "all":
            if args.layout == "urban" and lay not in URBAN:
                return False
            if args.layout not in ("urban", lay):
                return False
        q = str(r.get("quality", "")).lower()
        if q in QUALITY and args.min_quality.lower() in QUALITY and QUALITY.index(q) < QUALITY.index(args.min_quality.lower()):
            return False
        for cond in args.where:
            k, _, v = cond.partition("=")
            if v.lower() not in str(r.get(k, "")).lower():
                return False
        return True

    taken: set[str] = set()
    for f in args.exclude:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("file:"):
                taken.add(Path(line.split(":", 1)[1].strip()).name)
    cand = [r for r in rows if keep(r) and Path(r["path"].replace("\\", "/")).name not in taken]
    if taken:
        print(f"{len(taken)} clips already used in {', '.join(args.exclude)} are left out")
    print(f"{len(cand)} with >= {args.min_before:g} s before and >= {args.min_after:g} s after the impact, layout "
          f"{args.layout}, quality >= {args.min_quality}" + (f", {args.where}" if args.where else ""))
    # a mix of collision types (and of day and night): shuffle each group, then take one of each in turn
    rng = random.Random(args.seed)
    by_type: dict[str, list] = defaultdict(list)
    for r in cand:
        by_type[f"{r.get('type', '?')}/{r.get('day_time', '')}"].append(r)
    for v in by_type.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < args.count and any(by_type.values()):
        for k in sorted(by_type):
            if by_type[k] and len(picked) < args.count:
                picked.append(by_type[k].pop())

    clips = []
    for i, r in enumerate(picked, 1):
        rel = r["path"].replace("\\", "/")
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(rel).stem)[:40]
        dst = videos / Path(rel).name
        if not dst.exists():
            if folder:
                src = next((p for p in [folder / rel, folder / "real_videos" / rel,
                                        folder / "real_videos" / Path(rel).name] if p.exists()), None)
                if src:
                    videos.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            else:
                for cand_name in (rel, f"real_videos/{rel}", f"real_videos/{Path(rel).name}"):
                    if fetch(api, cand_name, videos):
                        break
        if not dst.exists():
            print(f"  [{i}/{len(picked)}] {rel}: not found, skipped")
            continue
        t = num(r, "accident_time")
        x = num(r, "center_x", default=0.5)
        y = num(r, "center_y", default=0.5)
        tags = [str(r.get(k)) for k in ("type", "scene_layout", "day_time", "weather", "quality", "region")
                if r.get(k) not in (None, "")]
        if str(r.get("rollover", "0")) == "1":
            tags.insert(1, "rollover")
        clips.append({"name": f"acc_{name}", "file": dst.relative_to(ROOT).as_posix(), "kind": "crash",
                      "note": " · ".join(tags)[:120], "incidents": [{"t": round(t, 2), "x": round(x, 3), "y": round(y, 3)}]})
        print(f"  [{i}/{len(picked)}] {Path(rel).name}  impact at {t:.1f} s  ({', '.join(tags[:4])})")

    if not clips:
        sys.exit("no clips downloaded")
    out = Path(args.out)
    lines = [f"# Real CCTV crash clips from the ACCIDENT benchmark - generated by scripts/get_accident_clips.py",
             f"# {CITATION}", f"# https://www.kaggle.com/datasets/picekl/accident",
             "# t = the annotated impact time (s); x, y = the annotated impact point (0..1)", "", "clips:"]
    for c in clips:
        g = c["incidents"][0]
        lines += [f"  - name: {c['name']}", f"    file: {c['file']}", "    kind: crash",
                  f"    note: \"{c['note']}\"", "    incidents:", f"      - {{t: {g['t']}, x: {g['x']}, y: {g['y']}}}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    full = out.resolve()
    shown = full.relative_to(ROOT) if full.is_relative_to(ROOT) else full
    print(f"\n{len(clips)} clips -> {shown}\nRun the benchmark on them (GPU):\n"
          f"  python -m visionsentinel.eval.benchmark --annotations {shown} --scenarios clean "
          f"--target-fps 15 --backend ultralytics --model models\\yolo26m.pt --imgsz 1280 "
          f"--det-cache-dir runs\\detcache --out runs\\benchmark_accident")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
