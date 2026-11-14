"""Fake servers (Ollama, webhook) for the tests - no network, no GPU."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Server:
    def __init__(self, handler_cls):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.httpd.owner = self  # type: ignore[attr-defined]
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeOllama(_Server):
    """Answers like Ollama: /api/tags, /api/chat (with a prepared JSON reply), /api/generate."""

    def __init__(self, reply: dict | str, models=("qwen3-vl:4b",)):
        self.reply = reply
        self.models = list(models)
        self.requests: list[dict] = []
        self.thinking_replies = 0  # the first N chat answers contain only "thinking" (like a thinking model)
        super().__init__(_OllamaHandler)


class _OllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet in tests
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        owner = self.server.owner
        if self.path == "/api/tags":
            self._json({"models": [{"name": m} for m in owner.models]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        owner = self.server.owner
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/show":
            caps = getattr(owner, "capabilities", None)
            if caps is None:
                self._json({"error": "not found"}, 404)
            else:
                self._json({"capabilities": caps})
            return
        if self.path == "/api/chat":
            owner.requests.append(body)
            content = owner.reply if isinstance(owner.reply, str) else json.dumps(owner.reply)
            msg = {"role": "assistant", "content": content}
            if owner.thinking_replies > 0:
                owner.thinking_replies -= 1
                msg = {"role": "assistant", "content": "", "thinking": "Let me look at each frame carefully..."}
            self._json({"model": body.get("model"), "message": msg, "done": True})
        elif self.path == "/api/generate":
            self._json({"done": True})
        else:
            self._json({"error": "not found"}, 404)


class FakeWebhook(_Server):
    """A webhook that fails the first `fail_first` requests (simulates no internet), then accepts."""

    def __init__(self, fail_first: int = 0):
        self.fail_first = fail_first
        self.received: list[bytes] = []
        self.calls = 0
        super().__init__(_WebhookHandler)


class _WebhookHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        owner = self.server.owner
        owner.calls += 1
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if owner.calls <= owner.fail_first:
            self.send_response(503)
            self.end_headers()
            return
        owner.received.append(data)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


class FakeGemini(_Server):
    """Answers like the Gemini API's generateContent. `replies[model]` = a dict (the JSON answer), a status code
    (an error), or a list of these used in turn. `reject_fields` = generationConfig keys answered with HTTP 400."""

    def __init__(self, replies: dict, reject_fields=()):
        self.replies = {k: (list(v) if isinstance(v, list) else v) for k, v in replies.items()}
        self.reject_fields = set(reject_fields)
        self.requests: list[tuple[str, dict, dict]] = []  # (model, headers, body)
        super().__init__(_GeminiHandler)


class _GeminiHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        owner = self.server.owner
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not (self.path.startswith("/models/") and self.path.endswith(":generateContent")):
            self._json({"error": {"code": 404, "message": "not found"}}, 404)
            return
        model = self.path[len("/models/"):-len(":generateContent")]
        owner.requests.append((model, dict(self.headers), body))
        bad = owner.reject_fields & set(body.get("generationConfig", {}))
        if bad:
            self._json({"error": {"code": 400, "message": f"Unknown field {sorted(bad)[0]}"}}, 400)
            return
        reply = owner.replies.get(model, 404)
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        if reply == "drop":  # the connection is closed without an answer
            self.close_connection = True
            self.connection.close()
            return
        if isinstance(reply, int):
            self._json({"error": {"code": reply, "message": "fake error"}}, reply)
            return
        self._json({"candidates": [{"content": {"role": "model", "parts": [
            {"text": "Looking at the frames...", "thought": True}, {"text": json.dumps(reply)}]},
            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2100, "candidatesTokenCount": 180, "thoughtsTokenCount": 40}})
