"""Checks the Gemini second opinion: is the key set and accepted, which models answer, and (optionally) what Gemini
says about one saved incident dossier.

    python scripts/check_gemini.py                                   # the key + every model in gemini.models
    python scripts/check_gemini.py runs\\bikecrash\\incidents\\bikecrash_20261113-141449_1   # + one dossier

The key comes from GEMINI_API_KEY (environment or .env) and is never printed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from visionsentinel.config import load_settings  # noqa: E402
from visionsentinel.verify.gemini import GeminiVerifier  # noqa: E402


def main() -> int:
    settings = load_settings(ROOT / "configs" / "default.yaml")
    cfg = settings.gemini.model_copy(update={"cache_clips": False})
    g = GeminiVerifier.from_settings(cfg, settings.verifier)
    if g is None:
        print("GEMINI_API_KEY is not set. Get a free key at aistudio.google.com -> Get API key, then add a line\n"
              "GEMINI_API_KEY=... to the .env file in the project folder (never to the code or a chat).")
        return 1
    print(f"key: set ({len(g.api_key)} characters)")
    ok_models = []
    for model in cfg.models:
        t0 = time.perf_counter()
        gen = {"responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": cfg.thinking_level}}
        r = None
        for attempt in range(2):  # the same settings as the app; without thinkingConfig if the model refuses it
            try:
                r = requests.post(f"{cfg.url}/models/{model}:generateContent", timeout=cfg.timeout_s,
                                  headers={"x-goog-api-key": g.api_key, "Content-Type": "application/json"},
                                  json={"contents": [{"parts": [{"text": 'Reply with the JSON {"ok": true}'}]}],
                                        "generationConfig": gen})
            except requests.Timeout:
                print(f"  {model:24} no answer within {cfg.timeout_s:.0f} s (busy or slow right now; the app then "
                      "asks the next model). Try again in a few minutes.")
                r = None
                break
            except requests.RequestException as e:
                print(f"  {model:24} no connection: {type(e).__name__}")
                r = None
                break
            if r.status_code == 400 and attempt == 0:
                gen = {"responseMimeType": "application/json"}
                continue
            break
        if r is None:
            continue
        dt = time.perf_counter() - t0
        if r.ok:
            ok_models.append(model)
            print(f"  {model:24} OK in {dt:.1f} s")
        else:
            try:
                msg = r.json().get("error", {}).get("message", "")
            except ValueError:
                msg = r.text
            hint = {400: "the request or the key was refused", 403: "the key is not accepted",
                    404: "no such model (check the name in AI Studio)", 429: "quota used up for today/minute"}
            print(f"  {model:24} HTTP {r.status_code} - {hint.get(r.status_code, '')}: {msg[:140]}")
    if not ok_models:
        return 1
    if len(sys.argv) > 1:
        from eval_vlm import load_keyframes

        folder = Path(sys.argv[1])
        rec = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
        kfs = load_keyframes(folder, rec)
        print(f"\nasking Gemini about {folder.name} ({len(kfs)} frames)...")
        v = g.verify(kfs, rec["incident"])
        r = v.result or {}
        print(f"  {v.status_text} · {v.model} · {v.latency_s:.1f} s")
        print(f"  said: {r.get('accident')} ({r.get('confidence', 0):.0%}) · {r.get('incident_type_text', '')}")
        print(f"  description: {r.get('description', '')}")
        if v.error:
            print(f"  note: {v.error}")
        for a in v.attempts:
            print(f"    {a}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
