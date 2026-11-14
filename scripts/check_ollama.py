"""Diagnostics for the AI verification: what the installed Ollama accepts and what it refuses.

  python scripts\\check_ollama.py                          # the model the app would pick (auto)
  python scripts\\check_ollama.py qwen3-vl:8b-instruct     # a specific model

Sends increasingly complete requests (text, image, think, JSON, schema, 6 images) and prints for each:
HTTP code, time, the start of the answer (and of the "thinking", if any) or the server's error message.
"""
from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import cv2
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from visionsentinel.config import VerifierConfig  # noqa: E402
from visionsentinel.verify.vlm import INSTALL_HINT, SCHEMA, SYSTEM, OllamaVerifier  # noqa: E402

URL = "http://localhost:11434"


def frame_b64() -> str:
    cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / "bikecrash.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 12 * 30)
    ok, img = cap.read()
    if not ok:
        img = (255 * __import__("numpy").ones((432, 768, 3), "uint8"))
    h, w = img.shape[:2]
    s = 768 / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


def main() -> int:
    print(f"Ollama: {URL}")
    try:
        r = requests.get(f"{URL}/api/version", timeout=3)
        print("  version:", r.json().get("version"))
        tags = [m["name"] for m in requests.get(f"{URL}/api/tags", timeout=3).json().get("models", [])]
        print("  installed models:", ", ".join(tags) or "(none)")
    except Exception as e:  # noqa: BLE001
        print("  Ollama is not answering:", e, "- start the Ollama app.")
        return 1
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        v = OllamaVerifier(VerifierConfig(url=URL))
        ok, msg = v.available()
        if not ok:
            print("  ", msg)
            return 1
        model = v.model
        print(f"  the app would use: {model}" + ("" if msg == "ok" else f"  ({msg})"))
    show = requests.post(f"{URL}/api/show", json={"model": model}, timeout=5)
    caps = show.json().get("capabilities") if show.ok else None
    print(f"  model: {model}   capabilities: {caps if show.ok else f'HTTP {show.status_code}'}")
    if caps and "thinking" in caps and "instruct" not in model:
        print(f"  NOTE: a 'thinking' model - slow and may never write the JSON. Better: {INSTALL_HINT}")

    img = frame_b64()
    q = "Is there a traffic accident in this image? Answer in one short sentence."
    base = {"model": model, "stream": False, "keep_alive": "30m", "options": {"temperature": 0}}
    tests = [
        ("1 plain text", {"messages": [{"role": "user", "content": "Say OK."}]}),
        ("2 one image", {"messages": [{"role": "user", "content": q, "images": [img]}]}),
        ("3 + think=false", {"think": False, "messages": [{"role": "user", "content": q, "images": [img]}]}),
        ("4 + format=json", {"format": "json", "messages": [{"role": "user", "content": q + " Reply as JSON.",
                                                              "images": [img]}]}),
        ("5 + JSON schema", {"format": SCHEMA, "messages": [{"role": "user", "content": q, "images": [img]}]}),
        ("6 like the app (system + schema + 6 images)", {
            "format": SCHEMA, "think": False,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q, "images": [img] * 6}]}),
    ]
    for name, extra in tests:
        body = {**base, **extra}
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{URL}/api/chat", json=body, timeout=180)
            dt_ = time.perf_counter() - t0
            if r.ok:
                msg = r.json().get("message", {})
                content = msg.get("content", "")
                think = msg.get("thinking", "")
                print(f"\n[{name}] OK {r.status_code} in {dt_:.1f} s\n  {content[:300]!r}"
                      + (f"\n  (thinking: {len(think)} characters)" if think else "")
                      + ("\n  EMPTY ANSWER: the model spent its budget thinking" if not content.strip() else ""))
            else:
                print(f"\n[{name}] ERROR {r.status_code} in {dt_:.1f} s\n  {r.text[:500]}")
        except Exception as e:  # noqa: BLE001
            print(f"\n[{name}] EXCEPTION after {time.perf_counter() - t0:.1f} s: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
