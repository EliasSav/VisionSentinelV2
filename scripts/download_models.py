"""Downloads the official YOLO26 models (Ultralytics) into models/.

  python scripts/download_models.py            # yolo26n.onnx + yolo26s.pt + yolo26m.pt
  python scripts/download_models.py --all      # plus the s/m ONNX variants
  python scripts/download_models.py --cpu      # only what a computer without a graphics card uses: n/s ONNX

ultralytics also downloads the .pt models by itself on the first run; this script is useful to have
everything local before the presentation (no internet needed at the demo).
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
ROOT = Path(__file__).resolve().parent.parent


def fetch(name: str) -> None:
    dst = ROOT / "models" / name
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  {name}: already there")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  {name}: downloading...", end="", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(BASE + name, tmp)
    tmp.replace(dst)
    print(f" {dst.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="only the ONNX models a CPU server runs (no PyTorch needed)")
    args = ap.parse_args()
    names = ["yolo26n.onnx", "yolo26s.pt", "yolo26m.pt"]
    if args.cpu:
        names = ["yolo26n.onnx", "yolo26s.onnx"]
    elif args.all:
        names += ["yolo26s.onnx", "yolo26m.onnx", "yolo26n.pt"]
    print("Downloading the YOLO26 models into models/ ...")
    failed = 0
    for n in names:
        try:
            fetch(n)
        except Exception as e:  # noqa: BLE001
            print(f" failed: {e}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
