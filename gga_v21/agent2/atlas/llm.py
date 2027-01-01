"""Score reader: asks the local model server for the score number on a screenshot, in a background thread.

Never on the step path: ask() only queues the newest frame, poll() returns finished readings. One request at
a time, 12 output tokens, no thinking. A dead or slow server just means no readings (the meter falls back
to screen novelty).
"""
from __future__ import annotations

import base64
import io
import json
import queue
import re
import threading
import time
import urllib.request

from PIL import Image

PROMPT = ("Screenshot of a video game. Brief: {brief}\nFind the number that measures the player's progress as the brief "
          "defines the score (points, money, distance, level, kills, time survived...). Reply with that number only, "
          "digits only. If no such number is visible, reply NONE.")
PROMPT_CROP = ("Enlarged cut-out of a video game screen: the part where a counter changes. Brief: {brief}\nIf it shows the "
               "number that measures the player's progress as the brief defines the score, reply with that number only, "
               "digits only. Otherwise reply NONE.")


def parse_number(text: str):
    t = (text or "").strip().replace(",", "")
    if not t or t.upper().startswith("NONE"):
        return None
    m = re.search(r"(\d+):(\d{2})(?::(\d{2}))?", t)
    if m:                                                   # a clock: mm:ss or hh:mm:ss -> seconds
        parts = [int(x) for x in m.groups() if x is not None]
        return float(sum(v * 60 ** i for i, v in enumerate(reversed(parts))))
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    return float(m.group(0)) if m else None


class ScoreReader:
    def __init__(self, url: str, model: str, log=lambda *a: None, timeout: float = 6.0, side: int = 1024):
        self.url, self.model, self.log, self.timeout, self.side = url.rstrip("/"), model, log, timeout, side
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.out: list[tuple[float, float]] = []
        self.lock = threading.Lock()
        self.brief = ""
        self.prev = None
        self.candidate = None
        self.down_until = 0.0
        self.asked = self.read = self.failed = 0
        threading.Thread(target=self._run, daemon=True).start()

    def new_game(self, brief: str):
        self.brief = (brief or "")[:500]
        self.prev = self.candidate = None
        with self.lock:
            self.out.clear()
        try:
            self.q.get_nowait()
        except queue.Empty:
            pass

    def ask(self, jpeg: bytes, t: float, box=None):
        """box: (x0, y0, x1, y1) as fractions of the frame: read that cut-out, enlarged, instead of the whole frame."""
        if time.time() < self.down_until:
            return
        try:
            self.q.get_nowait()                                 # the newest frame replaces a waiting one
        except queue.Empty:
            pass
        try:
            self.q.put_nowait((jpeg, t, self.brief, box))
            self.asked += 1
        except queue.Full:
            pass

    def poll(self) -> list[tuple[float, float, str]]:
        with self.lock:
            out, self.out = self.out, []
        return out

    def _accept(self, v: float) -> bool:
        """One misread must not set the scale: a jump of more than 20x (+1000) needs a second reading near it."""
        if self.prev is None or v <= self.prev * 20 + 1000:
            self.prev, self.candidate = v, None
            return True
        if self.candidate is not None and abs(v - self.candidate) <= 0.3 * max(1.0, abs(self.candidate)):
            self.prev, self.candidate = v, None
            return True
        self.candidate = v
        return False

    def _run(self):
        while True:
            jpeg, t, brief, box = self.q.get()
            try:
                im = Image.open(io.BytesIO(jpeg)).convert("RGB")
                if box:
                    w, h = im.size
                    im = im.crop((int(box[0] * w), int(box[1] * h), max(int(box[0] * w) + 8, int(box[2] * w)), max(int(box[1] * h) + 8, int(box[3] * h))))
                    z = min(4.0, 768 / max(im.size))
                    if z > 1.2:
                        im = im.resize((round(im.size[0] * z), round(im.size[1] * z)), Image.LANCZOS)
                k = max(im.size) / self.side
                if k > 1.0:
                    im = im.resize((round(im.size[0] / k), round(im.size[1] / k)), Image.BILINEAR)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=88)
                url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                body = {"model": self.model, "temperature": 0.0, "top_p": 1.0, "top_k": 1, "max_tokens": 12,
                        "skip_special_tokens": True, "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                                   {"type": "text", "text": (PROMPT_CROP if box else PROMPT).format(brief=brief)}]}]}
                req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    text = json.loads(r.read())["choices"][0]["message"]["content"]
                v = parse_number(text)
                if v is not None and self._accept(v):
                    with self.lock:
                        self.out.append((t, v, "c" if box else "w"))
                    self.read += 1
            except Exception as e:  # noqa: BLE001
                self.failed += 1
                self.down_until = time.time() + min(30.0, 2.0 * self.failed)
                if self.failed <= 3:
                    self.log("atlas score reader: " + repr(e)[:120])
