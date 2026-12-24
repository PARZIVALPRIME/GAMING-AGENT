"""Evaluator-side progress reading for Cavebots, from the screen (never used by the agent).

Cavebots is a Go/WASM build: its page exposes no counter, so the harness's page Reader mechanism has
nothing to hook. The metric is "whole seconds the Core survives in the best single battle" (games.json:
reference 600; a won battle counts as 600). This reader watches the frames the evaluator hands to the
agent and times the battles:

  battle   the resource bar (Energy / Iron / Stone) is at the bottom and the picture is not black
  result   a black screen right after a battle: "Defeat!" (or a victory) with the game's own summary
  menu     any other black screen (title, settings, credits)

Calibration (measured 23 Dec 2026 on the dataset build, idle after PLAY): the battle picture first
shows at 0.8 s of episode time, the game reports "Game duration 00:01:30", and the Defeat screen first
shows between 95 and 96 s. So the Defeat screen comes about 5 s after the Core dies; a finished battle
is scored as (first Defeat frame - first battle frame - RESULT_DELAY_S). The digits of the summary are
not read: the game's font defeats the OCR at hand ("00:01:30" reads as "66:81:30"), only its words are.
Expect an error of about +-1 s (0.002 of the score).
"""
from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image, ImageOps

RESULT_DELAY_S = 5.0
WIN_VALUE = 600.0


def _ocr(jpeg: bytes) -> str | None:
    try:
        import pytesseract
        import shutil
        cmd = shutil.which("tesseract")
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        im = Image.open(io.BytesIO(jpeg))
        w, h = im.size
        crop = im.crop((int(w * 0.26), int(h * 0.26), int(w * 0.74), int(h * 0.74)))
        g = ImageOps.invert(ImageOps.grayscale(crop)).resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
        g = g.point(lambda v: 0 if v < 150 else 255)
        return pytesseract.image_to_string(g, config="--psm 6")
    except Exception:  # noqa: BLE001 - no OCR on this machine: timing alone decides
        return None


class CaveReader:
    def __init__(self) -> None:
        self.state = "menu"
        self.start = None                    # episode time the running battle was first seen
        self.battles: list[dict] = []
        self.last_t = 0.0

    @staticmethod
    def classify(jpeg: bytes) -> str:
        im = Image.open(io.BytesIO(jpeg))
        im.draft("RGB", (im.width // 4, im.height // 4))
        a = np.asarray(im.convert("RGB")).astype(np.int16)
        h = a.shape[0]
        black = float((a.max(-1) < 30).mean())
        bar = a[int(h * 0.945):].reshape(-1, 3).mean(0)
        if black < 0.6 and 12 <= bar.mean() <= 60 and abs(float(bar[0]) - float(bar[2])) < 25:
            return "battle"
        return "black" if black > 0.8 else "other"

    def see(self, t: float, jpeg: bytes) -> None:
        self.last_t = t
        kind = self.classify(jpeg)
        if kind == "battle":
            if self.state != "battle":
                self.state, self.start = "battle", t
            return
        if kind == "black" and self.state == "battle":
            text = _ocr(jpeg)
            low = (text or "").lower()
            if re.search(r"victor|you win|won", low):
                self.battles.append({"start": self.start, "end": t, "value": WIN_VALUE, "how": "victory"})
            elif text is None or "defeat" in low or "duration" in low:
                self.battles.append({"start": self.start, "end": t, "how": "defeat" if text else "defeat (no OCR)",
                                     "value": max(0.0, t - self.start - RESULT_DELAY_S)})
            else:                              # left the battle some other way (a menu): alive until then
                self.battles.append({"start": self.start, "end": t, "value": max(0.0, t - self.start), "how": "left"})
            self.state, self.start = "result", None
        elif kind == "black" and self.state != "result":
            self.state = "menu"
        # "other" (a dialog over the battle, a loading frame) changes nothing

    def best(self, elapsed: float | None = None) -> float:
        vals = [b["value"] for b in self.battles]
        if self.state == "battle" and self.start is not None:
            vals.append(max(0.0, (elapsed if elapsed is not None else self.last_t) - self.start))
        return float(int(max(vals))) if vals else 0.0

    def detail(self) -> dict:
        return {"battles": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()} for b in self.battles],
                "running_since": self.start, "state": self.state}
