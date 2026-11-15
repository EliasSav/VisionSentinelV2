"""The alert send queue, which also works without internet.

Every alert is first written to disk (outbox/pending/<id>.json), then a thread tries to send it
on the configured channels. If there is no connection, it retries with growing pauses
(10 s, 20 s, 40 s... max 5 min). Alerts survive a restart of the program. When sending
succeeds, the file moves to outbox/sent/.

Channels:
- webhook   POST JSON + the key image (any server: dispatch centre, dashboard, n8n...)
- ntfy      push notification on a phone (ntfy.sh or a local ntfy server on the laptop -> also works
            offline, over a hotspot). No account needed.
- telegram  message + photo + PDF report to a chat (free bot token, from .env)
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import requests

from ..config import ChannelConfig, DispatchConfig, resolve_source


class Channel:
    name = "channel"

    def __init__(self, cfg: ChannelConfig):
        self.cfg = cfg

    def wants(self, status: str) -> bool:
        return status in self.cfg.send

    def send(self, msg: dict, folder: Path) -> None:
        raise NotImplementedError


class WebhookChannel(Channel):
    name = "webhook"

    def send(self, msg: dict, folder: Path) -> None:
        files = {}
        img = folder / msg["image"] if msg.get("image") else None
        if img and img.exists():
            files["image"] = (img.name, open(img, "rb"), "image/jpeg")
        try:
            r = requests.post(self.cfg.url, data={"payload": json.dumps(msg, ensure_ascii=False)},
                              files=files or None, timeout=15)
        finally:
            for f in files.values():
                f[1].close()
        r.raise_for_status()


class NtfyChannel(Channel):
    name = "ntfy"

    def send(self, msg: dict, folder: Path) -> None:
        server = (self.cfg.url or "https://ntfy.sh").rstrip("/")
        prio = {"verified": "urgent", "unverified": "high"}.get(msg["status"], "default")
        headers = {"Title": msg["title"].encode("utf-8"), "Priority": prio, "Tags": "rotating_light,car"}
        img = folder / msg["image"] if msg.get("image") else None
        if img and img.exists():
            headers["Filename"] = img.name
            headers["Message"] = msg["text"].replace("\n", " ").encode("utf-8")
            with open(img, "rb") as f:
                r = requests.put(f"{server}/{self.cfg.topic}", data=f, headers=headers, timeout=20)
        else:
            r = requests.post(f"{server}/{self.cfg.topic}", data=msg["text"].encode("utf-8"), headers=headers,
                              timeout=15)
        r.raise_for_status()


class TelegramChannel(Channel):
    name = "telegram"

    def send(self, msg: dict, folder: Path) -> None:
        token = resolve_source(self.cfg.token) if self.cfg.token.startswith("env:") else self.cfg.token
        base = f"https://api.telegram.org/bot{token}"
        img = folder / msg["image"] if msg.get("image") else None
        if img and img.exists():
            with open(img, "rb") as f:
                r = requests.post(f"{base}/sendPhoto", data={"chat_id": self.cfg.chat_id,
                                                              "caption": msg["text"][:1000]},
                                  files={"photo": f}, timeout=20)
        else:
            r = requests.post(f"{base}/sendMessage", data={"chat_id": self.cfg.chat_id, "text": msg["text"]},
                              timeout=15)
        r.raise_for_status()
        pdf = folder / "report.pdf"
        if pdf.exists():
            with open(pdf, "rb") as f:
                requests.post(f"{base}/sendDocument", data={"chat_id": self.cfg.chat_id}, files={"document": f},
                              timeout=30)


CHANNELS = {"webhook": WebhookChannel, "ntfy": NtfyChannel, "telegram": TelegramChannel}


class Outbox:
    def __init__(self, root: Path, cfg: DispatchConfig, start: bool = True):
        self.root = Path(root)
        self.cfg = cfg
        self.pending = self.root / "pending"
        self.sent = self.root / "sent"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.sent.mkdir(parents=True, exist_ok=True)
        self.channels = [CHANNELS[c.type](c) for c in cfg.channels]
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self.log: list[str] = []
        self._thread: Optional[threading.Thread] = None
        if start and self.channels:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def enqueue(self, msg: dict, folder: Path) -> Optional[Path]:
        """Queues the alert for the channels that want this status. Returns the queue file."""
        targets = [c.name for c in self.channels if c.wants(msg["status"])]
        if not targets:
            return None
        item = {"id": msg.get("id") or uuid.uuid4().hex[:12], "msg": msg, "folder": str(folder),
                "remaining": targets, "attempts": 0, "next_try": 0.0, "created": time.time(), "errors": []}
        p = self.pending / f"{item['id']}.json"
        p.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
        self._wake.set()
        return p

    def flush_once(self) -> int:
        """One pass through the queue. Returns how many alerts were fully sent."""
        done = 0
        now = time.time()
        with self._lock:
            for p in sorted(self.pending.glob("*.json")):
                try:
                    item = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if item.get("next_try", 0) > now:
                    continue
                remaining = []
                for name in item["remaining"]:
                    ch = next((c for c in self.channels if c.name == name), None)
                    if ch is None:
                        continue
                    try:
                        ch.send(item["msg"], Path(item["folder"]))
                        self.log.append(f"sent {item['id']} via {name}")
                    except Exception as e:  # noqa: BLE001
                        remaining.append(name)
                        item["errors"] = (item.get("errors", []) + [f"{name}: {type(e).__name__}: {e}"[:200]])[-5:]
                item["attempts"] += 1
                if remaining:
                    item["remaining"] = remaining
                    delay = min(self.cfg.retry_s * 2 ** (item["attempts"] - 1), self.cfg.max_retry_s)
                    item["next_try"] = now + delay
                    p.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    item["sent_at"] = time.time()
                    (self.sent / p.name).write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
                    p.unlink()
                    done += 1
        return done

    def pending_count(self) -> int:
        return len(list(self.pending.glob("*.json")))

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.flush_once()
            self._wake.wait(timeout=2.0)
            self._wake.clear()

    def close(self, wait_s: float = 5.0) -> None:
        end = time.time() + wait_s
        while self.pending_count() and time.time() < end:
            self.flush_once()
            time.sleep(0.2)
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def build_message(record: dict, folder: Path) -> dict:
    inc, ver = record["incident"], record.get("verification") or {}
    vr = ver.get("result") or {}
    status = ver.get("status", "unverified")
    title = f"ACCIDENT - {record['camera']['name']}" if status == "verified" else \
        f"Possible accident - {record['camera']['name']}"
    geo = record.get("geo")
    lines = [ver.get("status_text", "Not verified")]
    if status == "pending":  # the AI did not answer in time: the alert goes out without it
        status = "unverified"
        lines = ["Confirmed by the camera analysis. The AI check is still running; this alert did not wait for it."]
    if vr.get("description"):
        lines.append(vr["description"])
    alone = [o.get("by") for o in ver.get("opinions") or []] == ["gemini"]  # no local model (a CPU server)
    if ver.get("decided_by") == "gemini" and ver.get("status") == "verified" and not alone:
        lines.append("Second opinion: the local AI was not sure; Gemini confirmed the accident.")
    elif ver.get("decided_by") == "both" and ver.get("status") == "verified":
        lines.append("Confirmed by two AIs: the local model and Gemini.")
    if vr.get("severity_text"):
        lines.append(f"Severity: {vr['severity_text']}. Type: {vr.get('incident_type_text', '-')}.")
    if inc.get("inferred"):
        lines.append("Impact not seen directly (occlusion) - inferred from the trajectories.")
    if geo:
        lines.append(f"GPS: {geo[0]:.5f},{geo[1]:.5f}  https://maps.google.com/?q={geo[0]:.5f},{geo[1]:.5f}")
    when = record.get("impact_time") or "t={:.1f}s".format(inc["impact_ts"])
    lines.append(f"Local score {inc['score']:.2f} · time: {when}")
    kf = next((k for k in record["media"]["keyframes"] if k["label"] == "after" and not k["crop"]), None) \
        or next(iter(record["media"]["keyframes"]), None)
    return {"id": f"{folder.name}", "status": status, "title": title, "text": "\n".join(lines),
            "image": kf["file"] if kf else None, "geo": geo, "camera": record["camera"],
            "incident_id": inc["id"], "score": inc["score"], "verification": ver.get("status"),
            "folder": folder.name}
