"""A stand-in model endpoint that lives inside the scorer and keeps GAME time (evaluation side only).

    mock = mock_coach.start("local_eval/mock_scripts/lambda_coach.py", 8017, lambda: current_game)

It answers GET /health and /v1/models, and POST /v1/chat/completions in the OpenAI shape the agent's
client expects. The reply text and its latency come from a script:

    def reply(req) -> (text, latency_s)        # latency in seconds of GAME time

`req` is {"kind": "coach" | "quick" | "actor", "n": calls of that kind so far in this game,
"text": the user text, "system": the system text, "images": how many pictures came, "t": game seconds}.
The reply is held back until the game clock has advanced by latency_s, so a 9 s coach is 9 s of play
on a machine that renders at 0.2x as on one that renders at 1x.

This tests the code AROUND the model: request format, threading, parsing, the controller sandbox and
trial, hand-over and tournament logic. It says nothing about how well a real model plays.
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _kind(system: str) -> str:
    if system.startswith("You play a browser game in real time"):
        return "actor"
    if "executing the coach's plan" in system:
        return "quick"
    return "coach"


class Mock:
    def __init__(self, script_path: str, port: int, get_game):
        spec = importlib.util.spec_from_file_location("kestrel_mock_script", script_path)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.get_game = get_game
        self.lock = threading.Lock()
        self.game_ref = None
        self.counts: dict[str, int] = {}
        self.total: dict[str, int] = {}
        self.log: list[dict] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            def do_GET(self):
                if self.path in ("/health", "/v1/models"):
                    self._send(200, {"data": [{"id": "mock"}]})
                else:
                    self._send(404, {})

            def do_POST(self):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    text, finish = mock.answer(body)
                    self._send(200, {"choices": [{"message": {"content": text, "reasoning_content": ""},
                                                  "finish_reason": finish}]})
                except Exception as exc:  # noqa: BLE001
                    self._send(500, {"error": repr(exc)[:200]})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, body: dict):
        msgs = body.get("messages") or []
        system = next((m.get("content") for m in msgs if m.get("role") == "system"), "") or ""
        user = msgs[-1].get("content") if msgs else ""
        images = 0
        if isinstance(user, list):
            images = sum(1 for p in user if p.get("type") == "image_url")
            user = "\n".join(p.get("text", "") for p in user if p.get("type") == "text")
        kind = _kind(system)
        game = self.get_game()
        with self.lock:
            if game is not self.game_ref:
                self.game_ref, self.counts = game, {}
            n = self.counts.get(kind, 0)
            self.counts[kind] = n + 1
            self.total[kind] = self.total.get(kind, 0) + 1
        t0 = game.elapsed_s if game is not None else 0.0
        out = self.script.reply({"kind": kind, "n": n, "text": user or "", "system": system, "images": images, "t": t0})
        text, latency = out if isinstance(out, tuple) else (out, 1.0)
        wall_end = time.monotonic() + max(5.0, latency * 60.0)
        while game is not None and time.monotonic() < wall_end:
            if self.get_game() is not game:
                break                                   # that game is over: the agent drops the reply
            try:
                if game.elapsed_s - t0 >= latency:
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.02)
        if len(self.log) < 400:
            self.log.append({"kind": kind, "n": n, "t": t0, "latency": latency, "reply": str(text)[:60]})
        return str(text), "stop"

    def stats(self) -> dict:
        return {"calls": dict(self.total)}

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def start(script_path: str, port: int, get_game) -> Mock:
    return Mock(script_path, port, get_game)
