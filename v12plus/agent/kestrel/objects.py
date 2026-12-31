"""Objects the coach names (cfg use_objects): `OBJECTS: player x1 y1 x2 y2; enemy x1 y1 x2 y2` on the NOW
screenshot. Each box becomes a colour likelihood model (the box's colours against its surroundings) that a
controller queries every step: s.see(name) -> the best match or None, s.all(name) -> every match, best first.

Ported from the public "looks" idea (gga-many-versions: the only change that cleared its 12-run margin bar;
hand-marked jam frames: exact box 147/158 by appearance vs 56/158 by one colour) and the 0.411 team notebook's
numpy implementation.
"""
from __future__ import annotations

import re

import numpy as np

from .vis import Blob

MAX_OBJECTS = 4
STANDOUT = 0.12          # a box whose colours look like its surroundings teaches nothing
KEEP = 0.50              # match strength (relative to the box itself) kept
NEAR_KEEP = 0.36         # ... when it was seen within the last second near there

_FIELD = re.compile(r"(?i)^\s*[*#\-\s]*OBJECTS\s*\**\s*:\s*\**\s*(.*)$")


def parse(text: str) -> dict:
    """OBJECTS line(s) -> {name: (cx, cy, w, h)} on the 0..999 grid; accepts x1 y1 x2 y2 or cx cy w h."""
    out: dict = {}
    for line in str(text or "").splitlines():
        m = _FIELD.match(line)
        if not m:
            continue
        for seg in re.split(r"[;\n]+", m.group(1)):
            seg = re.sub(r"[=:,\[\]()<>\"'`*]", " ", seg).strip()
            toks = seg.split()
            nums = []
            while toks and re.fullmatch(r"-?\d+(?:\.\d+)?", toks[-1]):
                nums.insert(0, float(toks.pop()))
            if len(nums) < 4 or not toks:
                continue
            name = re.sub(r"[^a-z0-9_]+", "_", "_".join(toks).lower()).strip("_")[:24]
            if not name or name in ("none", "objects"):
                continue
            a, b, c, d = nums[-4:]
            cx, cy, w, h = ((a + c) / 2, (b + d) / 2, c - a, d - b) if c > a and d > b else (a, b, c, d)
            if 3 <= w <= 500 and 3 <= h <= 500 and -100 <= cx <= 1100 and -100 <= cy <= 1100:
                out[name] = (cx, cy, w, h)
    return out


def _codes(view):
    q = view.astype(np.int32) >> 4
    return (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]


class Look:
    """One named object: which colours make the box different from what surrounds it, and its size."""

    def __init__(self, view, box):
        H, W = view.shape[:2]
        cx, cy, bw, bh = box
        self.w = max(3, min(int(0.45 * W), int(round(bw * W / 1000.0))))
        self.h = max(3, min(int(0.45 * H), int(round(bh * H / 1000.0))))
        x0 = max(0, min(W - self.w, int(round(cx * W / 1000.0 - self.w / 2))))
        y0 = max(0, min(H - self.h, int(round(cy * H / 1000.0 - self.h / 2))))
        code = _codes(view)
        inside = np.zeros((H, W), bool)
        inside[y0:y0 + self.h, x0:x0 + self.w] = True
        m = max(2, min(self.w, self.h) // 2)
        outside = np.ones((H, W), bool)
        outside[max(0, y0 - m):y0 + self.h + m, max(0, x0 - m):x0 + self.w + m] = False
        if not outside.any():
            outside = ~inside
        fg = np.bincount(code[inside], minlength=4096).astype(np.float32)
        bg = np.bincount(code[outside], minlength=4096).astype(np.float32)
        fg /= max(1.0, float(fg.sum()))
        bg /= max(1.0, float(bg.sum()))
        self.stands_out = float(1.0 - np.minimum(fg, bg).sum())
        self.lut = fg / (fg + 4.0 * bg + 1e-7)
        px = view[inside].reshape(-1, 3)
        self.rgb = tuple(int(v) for v in px.mean(0)) if len(px) else (0, 0, 0)
        s = self._scores(code)
        self.ref = max(0.08, float(s[y0, x0])) if s is not None else 1.0

    def _scores(self, code):
        """Mean likelihood of every w x h window (top-left indexed), by an integral image."""
        p = self.lut[code]
        H, W = p.shape
        if H < self.h or W < self.w:
            return None
        I = np.zeros((H + 1, W + 1), np.float32)
        I[1:, 1:] = p.cumsum(0).cumsum(1)
        h, w = self.h, self.w
        return (I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w]) / float(w * h)

    def find(self, code, limit, near=None, leash=0.0, keep=KEEP):
        S = self._scores(code)
        if S is None:
            return []
        H, W = code.shape
        s = np.clip(S / self.ref, 0.0, 1.2)
        if near is not None and leash:
            dy = (np.arange(s.shape[0], dtype=np.float32) + self.h / 2.0 - near[1]) / H
            dx = (np.arange(s.shape[1], dtype=np.float32) + self.w / 2.0 - near[0]) / W
            s = s - leash * np.minimum(1.0, np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2) / 0.3)
        out = []
        ry, rx = max(2, int(self.h * 0.66)), max(2, int(self.w * 0.66))
        while len(out) < limit:
            i = int(s.argmax())
            ty, tx = divmod(i, s.shape[1])
            v = float(s[ty, tx])
            if v < keep:
                break
            s[max(0, ty - ry):ty + ry + 1, max(0, tx - rx):tx + rx + 1] = -1.0
            out.append((tx + self.w / 2.0, ty + self.h / 2.0, v))
        return out


class Looks:
    """The named objects of this game, followed from step to step."""

    def __init__(self):
        self.items: dict = {}
        self.pos: dict = {}              # name -> (x px, y px, t seen)
        self.prev: dict = {}             # name -> (t, [(gx, gy)])  for velocities
        self.seen: dict = {}             # name -> recent found / not found
        self.said: dict = {}             # name -> what the last box taught
        self.view = None
        self.code = None
        self.t = 0.0
        self.memo: dict = {}

    def update(self, view, t, scene_change=False):
        if self.view is not None and view.shape != self.view.shape:
            self.pos, self.prev = {}, {}
        self.view, self.code, self.t, self.memo = view, None, float(t), {}
        if scene_change:
            self.pos, self.prev = {}, {}

    def learn(self, objs: dict, view) -> list[str]:
        out = []
        for name, box in list(objs.items())[:MAX_OBJECTS]:
            k = Look(view, box)
            if k.stands_out < STANDOUT or k.ref < 0.06:
                self.said[name] = "empty"
                out.append(f"{name}: background only")
                continue
            self.items.pop(name, None)
            while len(self.items) >= MAX_OBJECTS:
                old = next(iter(self.items))
                for d in (self.items, self.pos, self.prev, self.seen):
                    d.pop(old, None)
            self.items[name] = k
            H, W = view.shape[:2]
            self.pos[name] = (box[0] * W / 1000.0, box[1] * H / 1000.0, self.t)
            self.seen[name] = []
            self.said[name] = "learned"
            out.append(f"{name}: learned")
        self.memo = {}
        return out

    def _get(self, name, every):
        name = re.sub(r"[^a-z0-9_]+", "_", str(name).strip().lower()).strip("_")
        key = (name, every)
        if key in self.memo:
            return self.memo[key]
        k = self.items.get(name)
        if k is None or self.view is None:
            return []
        if self.code is None:
            self.code = _codes(self.view)
        if every:
            found = k.find(self.code, 10, keep=0.48)
        else:
            p = self.pos.get(name)
            gone = self.t - p[2] if p else 9.0
            near = (p[0], p[1]) if gone < 3.0 else None
            keep = NEAR_KEEP if gone < 1.0 else (0.44 if near else KEEP)
            leash = 0.45 if gone < 1.0 else (0.22 if near else 0.0)
            found = k.find(self.code, 1, near, leash, keep)
            hist = self.seen.setdefault(name, [])
            hist.append(bool(found))
            del hist[:-50]
            if found:
                self.pos[name] = (found[0][0], found[0][1], self.t)
        H, W = self.code.shape
        gw, gh = max(1, int(k.w * 1000 / W)), max(1, int(k.h * 1000 / H))
        now = [(int(x * 1000 / W), int(y * 1000 / H)) for x, y, _ in found]
        t0, before = self.prev.get(key, (None, []))
        out = []
        for gx, gy in now:
            b = Blob(gx, gy, gw, gh, gw * gh, k.rgb)
            if before and t0 is not None and 0.08 < self.t - t0 < 0.85:
                q = min(before, key=lambda q: (q[0] - gx) ** 2 + (q[1] - gy) ** 2)
                if abs(q[0] - gx) + abs(q[1] - gy) < 180:
                    frames = (self.t - t0) * 20.0
                    b.vx, b.vy = (gx - q[0]) / frames, (gy - q[1]) / frames
            out.append(b)
        self.prev[key] = (self.t, now)
        self.memo[key] = out
        return out

    def see(self, name):
        found = self._get(name, False)
        return found[0] if found else None

    def all(self, name):
        return self._get(name, True)

    def describe(self) -> str:
        rows = []
        for name in self.items:
            hist = self.seen.get(name) or []
            one = self.see(name)
            rows.append(f"  {name}: s.see('{name}') " + (f"finds it in {sum(hist)} of the last {len(hist)} looks"
                                                         if len(hist) >= 5 else ("finds it now" if one else "does not find it now"))
                        + f"; s.all('{name}') finds {len(self.all(name))} now")
        rows += [f"  {n}: your last box showed only background; box it again tightly" for n, v in self.said.items()
                 if v == "empty" and n not in self.items]
        return "\n".join(rows)
