"""Named-object tracker (cfg use_looks): the coach names things once with boxes, the CPU finds them every step.

The coach reads a screenshot well ("the player is the green frog at 590 640 650 700") but a controller that
looks for the player by one colour often finds the background, and agency (what moves with the keys) needs
movement first. Here each named kind learns its LOOKS from the pixels in the coach's box: the colours it has
and the rest of the picture lacks (a 512-bin likelihood ratio), its size, and a small grey template. Every step
`see(name)` returns the best match near where it was, `all(name)` every match. A few ms per name per step.

A new box for a known name is checked against the tracker first: if they agree the learned looks are blended,
if not the new box replaces them (the coach is the authority; the tracker is the fast hand).
"""
from __future__ import annotations

import math
import re
import time

import numpy as np

from . import vis

MAX_NAMES = 8
_TEMPLATE = 12
WARM_MS = 12.0                                  # per-step budget of warm(): lab 7 lost 8% of decisions to the tracker
_PLAYER_WORDS = ("player", "me", "you", "hero", "avatar", "character", "ship", "car", "paddle")
# one object per ';' / newline / '|' segment: a name, an optional index ("enemy 1:"), then four numbers in any
# punctuation ("590 640 650 700", "[590,640,650,700]", "x0=590 y0=640 ...", "at 590,640 to 650,700")
_SEG_RE = re.compile(r"^\s*(?:the |a |an )?([A-Za-z][A-Za-z_\- ]{0,24}?)\s*(?:#?\d{1,2}\s*(?=[:=(\[]))?[:=(\[]*\s*(?:at\s+)?"
                     r"(\d{1,4})\D{1,12}?(\d{1,4})\D{1,12}?(\d{1,4})\D{1,12}?(\d{1,4})", re.I)


def parse_objects(text) -> list[tuple[str, tuple[int, int, int, int]]]:
    """'player 590 640 650 700; enemy 300 180 340 230' -> [(name, box)], boxes on the 0..999 grid.
    A box whose second pair is not right of and below the first is read as x y w h."""
    out, seen = [], set()
    for seg in re.split(r"[;\n|]+|,\s*(?=(?:the |a |an )?[A-Za-z]{2,}\b(?!\s*=))", str(text or "")):
        seg = re.sub(r"\b[xy][01]\s*=\s*", "", seg)
        m = _SEG_RE.search(seg)
        if not m:
            continue
        name = re.sub(r"[^a-z0-9_]+", "_", m.group(1).strip().lower()).strip("_")
        if not name or name in ("none", "x", "box", "keep"):
            continue
        a, b, c, d = (int(v) for v in m.groups()[1:])
        if c <= a or d <= b:
            c, d = a + c, b + d                          # x y w h
        x0, y0, x1, y1 = (min(999, v) for v in (a, b, c, d))
        if x1 - x0 < 3 or y1 - y0 < 3 or (x1 - x0) * (y1 - y0) > 0.25 * 1e6:
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append((name, (x0, y0, x1, y1)))
    return out[:MAX_NAMES]


def _stem(name: str) -> str:
    if name.endswith("ies") and len(name) > 4:
        return name[:-3] + "y"
    if name.endswith(("ses", "xes", "ches", "shes")):
        return name[:-2]
    return name[:-1] if name.endswith("s") and not name.endswith("ss") else name


def _quant(view: np.ndarray) -> np.ndarray:
    v = view.astype(np.uint16) >> 5
    return (v[..., 0] << 6) | (v[..., 1] << 3) | v[..., 2]


def _grey_patch(view: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
    sub = view[y0:y1, x0:x1]
    if sub.shape[0] < 2 or sub.shape[1] < 2:
        return None
    g = sub.astype(np.float32).mean(-1)
    yi = (np.arange(_TEMPLATE) * g.shape[0] / _TEMPLATE).astype(int)
    xi = (np.arange(_TEMPLATE) * g.shape[1] / _TEMPLATE).astype(int)
    p = g[yi][:, xi]
    p = p - p.mean()
    n = float(np.sqrt((p * p).sum()))
    return p / n if n > 1e-3 else None


def snap(view: np.ndarray, box: tuple) -> tuple:
    """A model's box on a small sprite is often off by about a sprite width. Look in the box grown 1.5x for the
    largest blob that differs from the local background (the colour of the grown box's rim) and use its box when its
    size is plausible; else the box as given."""
    h, w = view.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    gx0, gy0 = max(0, x0 - bw // 2), max(0, y0 - bh // 2)
    gx1, gy1 = min(999, x1 + bw // 2), min(999, y1 + bh // 2)
    px0, py0 = int(gx0 * w / 1000), int(gy0 * h / 1000)
    px1, py1 = max(px0 + 3, int(math.ceil(gx1 * w / 1000))), max(py0 + 3, int(math.ceil(gy1 * h / 1000)))
    sub = view[py0:py1, px0:px1].astype(np.int16)
    if sub.shape[0] < 3 or sub.shape[1] < 3:
        return box
    rim = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]])
    bg = np.median(rim, axis=0)
    mask = np.abs(sub - bg).max(-1) > 40
    if not mask.any():
        return box
    ix0, iy0 = int(x0 * w / 1000) - px0, int(y0 * h / 1000) - py0
    ix1, iy1 = int(math.ceil(x1 * w / 1000)) - px0, int(math.ceil(y1 * h / 1000)) - py0
    inner = mask[max(0, iy0):max(iy0 + 1, iy1), max(0, ix0):max(ix0 + 1, ix1)]
    if inner.size and inner.mean() >= 0.3:
        return box                                      # the box holds its sprite: leave a good box alone
    found = vis.blobs(mask, None, limit=6, min_px=2)
    if not found:
        return box
    b = found[0]
    gw, gh = gx1 - gx0, gy1 - gy0
    cx, cy = gx0 + b.x * gw / 1000.0, gy0 + b.y * gh / 1000.0
    nw, nh = b.w * gw / 1000.0, b.h * gh / 1000.0
    if not (0.25 * bw <= nw <= 1.5 * bw + 4 and 0.25 * bh <= nh <= 1.5 * bh + 4):
        return box
    return (int(cx - nw / 2), int(cy - nh / 2), int(math.ceil(cx + nw / 2)), int(math.ceil(cy + nh / 2)))


class Look:
    """What one named kind of thing looks like, and where the last one was."""

    def __init__(self, name: str):
        self.name = name
        self.lut = np.zeros(512, np.float32)       # colour bin -> how much it says "this thing"
        self.n0 = 1.0                             # its pixels (view pixels) in the box it was taught with
        self.wh = (10.0, 10.0)                    # its size on the 0..999 grid
        self.tpl = None                           # 12x12 normalised grey template
        self.xy = None                            # last place seen (grid)
        self.v = (0.0, 0.0)                       # grid units per frame (50 ms)
        self.t_seen = -1e9
        self.taught = 0
        self.weak = False                         # no colour sets it apart: found by place and template only

    def learn(self, view: np.ndarray, q: np.ndarray, box: tuple, blend: float) -> None:
        h, w = q.shape
        x0, y0, x1, y1 = box
        px0, px1 = int(x0 * w / 1000), max(int(x0 * w / 1000) + 1, int(math.ceil(x1 * w / 1000)))
        py0, py1 = int(y0 * h / 1000), max(int(y0 * h / 1000) + 1, int(math.ceil(y1 * h / 1000)))
        inside = q[py0:py1, px0:px1].ravel()
        # the colours are learned from the middle of the box: its rim holds background and JPEG ringing
        mx, my = (px1 - px0) // 6, (py1 - py0) // 6
        core = q[py0 + my:max(py0 + my + 1, py1 - my), px0 + mx:max(px0 + mx + 1, px1 - mx)].ravel()
        h_in = np.bincount(core, minlength=512).astype(np.float32)
        h_all = np.bincount(q.ravel(), minlength=512).astype(np.float32)
        h_box = np.bincount(inside, minlength=512).astype(np.float32)
        h_out = np.maximum(h_all - h_box, 0.0)
        p_in = h_in / max(1.0, h_in.sum())
        p_out = h_out / max(1.0, h_out.sum())
        ratio = p_in / (p_in + p_out + 1e-6)
        lut = np.where((p_in >= 0.08) & (ratio >= 0.6), ratio, 0.0).astype(np.float32)
        self.weak = not lut.any()
        self.lut = lut if blend >= 1.0 or not self.lut.any() else (1 - blend) * self.lut + blend * lut
        mine = float((lut[inside] > 0).sum())
        n0 = mine if mine >= 3 else float(len(inside))
        self.n0 = n0 if blend >= 1.0 else (1 - blend) * self.n0 + blend * n0
        wh = (float(x1 - x0), float(y1 - y0))
        self.wh = wh if blend >= 1.0 else tuple((1 - blend) * a + blend * b for a, b in zip(self.wh, wh))
        tpl = _grey_patch(view, px0, py0, px1, py1)
        if tpl is not None:
            self.tpl = tpl if blend >= 1.0 or self.tpl is None else self.tpl * (1 - blend) + tpl * blend
        self.xy = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        self.taught += 1


class Looks:
    """All named kinds of one game. frame() once per step; see()/all() on demand (cached per step)."""

    def __init__(self):
        self.kinds: dict[str, Look] = {}
        self.player_hint = None                   # the game card's first object (cards list the player first)
        self.view = None
        self.t = 0.0
        self._q = None
        self._grey = None
        self._cache: dict = {}
        self._last: dict = {}
        self._order: list = []

    # -- teaching ----------------------------------------------------------------
    def teach(self, name: str, box: tuple, view: np.ndarray, t_view: float | None = None) -> str:
        """Learn a kind from a box on `view`, the frame the coach saw at `t_view`. Returns what was done."""
        if view is None or view.ndim != 3:
            return "no frame"
        box = snap(view, box)
        q = _quant(view)
        look = self.kinds.get(name)
        if look is None:
            if len(self.kinds) >= MAX_NAMES:
                oldest = min(self.kinds.values(), key=lambda k: k.t_seen)
                del self.kinds[oldest.name]
            look = self.kinds[name] = Look(name)
            look.learn(view, q, box, 1.0)
            how = "learned"
        else:
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            hit = self._locate(look, view, q, None)
            agree = any(abs(b.x - cx) <= max(25.0, 0.75 * (box[2] - box[0])) and
                        abs(b.y - cy) <= max(25.0, 0.75 * (box[3] - box[1])) for b in hit[:6])
            look.learn(view, q, box, 0.3 if agree else 1.0)
            how = "confirmed" if agree else "relearned"
        look.t_seen, look.v = (self.t if t_view is None else t_view), (0.0, 0.0)
        self._cache.pop(name, None)
        return how + (" (weak: no colour of its own)" if look.weak else "")

    def forget(self) -> None:
        """A new game: nothing named yet."""
        self.kinds.clear()
        self._cache.clear()
        self._last.clear()
        self._order = []

    # -- per step ----------------------------------------------------------------
    def frame(self, view: np.ndarray, t: float) -> None:
        self.view, self.t = view, t
        self._q = None
        self._grey = None
        self._cache = {}

    def names(self) -> list[str]:
        return list(self.kinds)

    def warm(self, budget_ms: float = WARM_MS) -> None:
        """Locate every kind now (called outside the controller sandbox, whose tracer slows Python ~10x). Past the
        budget the remaining kinds keep last step's matches, moved on by their velocity, and go first next step."""
        self._order = [k for k in self._order if k in self.kinds] + [k for k in self.kinds if k not in self._order]
        t0 = time.perf_counter()
        done = 0
        for k in list(self._order):
            if done and (time.perf_counter() - t0) * 1000.0 > budget_ms:
                self._cache.setdefault(k, self._stale(k))
                continue
            self._run(k)
            done += 1
            self._order.remove(k)
            self._order.append(k)

    def _stale(self, name: str) -> list:
        look, found = self.kinds.get(name), self._last.get(name)
        if look is None or not found:
            return []
        dt = max(0.0, self.t - look.t_seen) * 20.0
        if dt > 20.0:
            return []
        out = []
        for b in found:
            c = vis.Blob(int(b.x + look.v[0] * dt), int(b.y + look.v[1] * dt), b.w, b.h, b.n)
            c.vx, c.vy = look.v
            out.append(c)
        return out

    def _grey_view(self) -> np.ndarray:
        if self._grey is None:
            self._grey = self.view.astype(np.float32).mean(-1)
        return self._grey

    def player_name(self):
        """The kind that is the player: 'player' or a usual synonym, else the card's first object if it was named."""
        for w in _PLAYER_WORDS:
            if w in self.kinds:
                return w
        return self.player_hint if self.player_hint in self.kinds else None

    def _template_search(self, look: Look, view, expect) -> list:
        """A kind with no colour of its own: the best template match in a window around where it should be."""
        if look.tpl is None or expect is None:
            return []
        h, w = view.shape[:2]
        pw, ph = max(3, int(look.wh[0] * w / 1000)), max(3, int(look.wh[1] * h / 1000))
        cx, cy = int(expect[0] * w / 1000), int(expect[1] * h / 1000)
        r = max(pw, ph) * 2
        step = max(1, min(pw, ph) // 4)
        ys = np.arange(max(0, cy - r - ph // 2), min(h - ph, cy + r - ph // 2) + 1, step)
        xs = np.arange(max(0, cx - r - pw // 2), min(w - pw, cx + r - pw // 2) + 1, step)
        if not len(ys) or not len(xs):
            return []
        g = self._grey_view() if view is self.view else view.astype(np.float32).mean(-1)
        yi = (np.arange(_TEMPLATE) * ph / _TEMPLATE).astype(int)
        xi = (np.arange(_TEMPLATE) * pw / _TEMPLATE).astype(int)
        p = g[(ys[:, None] + yi[None, :])[:, :, None, None], (xs[:, None] + xi[None, :])[None, None, :, :]]
        p = p - p.mean(axis=(1, 3), keepdims=True)    # (ny, 12, nx, 12): every patch, as _grey_patch samples it
        n = np.sqrt((p * p).sum(axis=(1, 3)))
        s = np.einsum("aibj,ij->ab", p, look.tpl) / np.maximum(n, 1e-3)
        s[n <= 1e-3] = 0.0
        a, b = np.unravel_index(int(np.argmax(s)), s.shape)
        if s[a, b] <= 0.5:
            return []
        x, y = int(xs[b]), int(ys[a])
        return [vis.Blob(int((x + pw / 2) * 1000 / w), int((y + ph / 2) * 1000 / h), int(look.wh[0]), int(look.wh[1]),
                         int(look.n0))]

    def _locate(self, look: Look, view, q, expect) -> list:
        """Candidates for one kind on one frame, best first (vis.Blob, grid units)."""
        h, w = q.shape
        if look.weak:
            return self._template_search(look, view, expect if expect is not None else look.xy)
        mask = look.lut[q] > 0
        if not mask.any():
            return []
        if mask.mean() > 0.25 and look.n0 < 0.05 * mask.size and look.tpl is not None:
            return self._template_search(look, view, expect if expect is not None else look.xy)  # its colour is everywhere
        cands = vis.blobs(mask, view, limit=30, min_px=max(2, int(0.15 * look.n0)), dilate=True)
        out = []
        for b in cands:
            if not (0.2 * look.n0 <= b.n <= 5.0 * look.n0):
                continue
            if b.w > 3.0 * look.wh[0] + 30 or b.h > 3.0 * look.wh[1] + 30:
                continue
            size = 1.0 - min(1.0, abs(math.log((b.n + 1.0) / (look.n0 + 1.0))) / 1.6)
            sim = 0.0
            if look.tpl is not None:
                bx0 = int((b.x - look.wh[0] / 2) * w / 1000)
                by0 = int((b.y - look.wh[1] / 2) * h / 1000)
                bx1 = int((b.x + look.wh[0] / 2) * w / 1000) + 1
                by1 = int((b.y + look.wh[1] / 2) * h / 1000) + 1
                p = _grey_patch(view, max(0, bx0), max(0, by0), min(w, bx1), min(h, by1))
                if p is not None:
                    sim = max(0.0, float((p * look.tpl).sum()))
            near = 0.0
            if expect is not None:
                d = math.hypot(b.x - expect[0], b.y - expect[1])
                near = max(0.0, 1.0 - d / (150.0 + 2.0 * max(look.wh)))
            score = 0.4 * size + 0.35 * sim + 0.25 * near
            out.append((score, b))
        out.sort(key=lambda sb: -sb[0])
        return [b for s, b in out]

    def _run(self, name: str):
        if name in self._cache:
            return self._cache[name]
        look = self.kinds.get(name)
        if look is None or self.view is None:
            self._cache[name] = []
            return []
        if self._q is None:
            self._q = _quant(self.view)
        expect = None
        if look.xy is not None and self.t - look.t_seen < 3.0:
            dt = max(0.0, self.t - look.t_seen) * 20.0
            expect = (look.xy[0] + look.v[0] * dt, look.xy[1] + look.v[1] * dt)
        found = self._locate(look, self.view, self._q, expect)
        if found:
            b = found[0]
            if look.xy is not None and 0.0 < self.t - look.t_seen < 1.0:
                dt = (self.t - look.t_seen) * 20.0
                look.v = ((b.x - look.xy[0]) / dt, (b.y - look.xy[1]) / dt)
            b.vx, b.vy = look.v
            look.xy, look.t_seen = (b.x, b.y), self.t
        self._cache[name] = found
        self._last[name] = found[:8]
        return found

    # -- what controllers call -----------------------------------------------------
    def see(self, name: str):
        """The named thing now (vis.Blob on the 0..999 grid, with velocity), or None."""
        found = self._run(self._name(name))
        return found[0] if found else None

    def all(self, name: str) -> list:
        """Every thing that looks like the named kind, best match first."""
        return list(self._run(self._name(name)))

    def _name(self, name) -> str:
        n = re.sub(r"[^a-z0-9_]+", "_", str(name).strip().lower()).strip("_")
        if n in self.kinds:
            return n
        for k in self.kinds:                       # 'enemies' -> 'enemy', 'coin' -> 'coins'
            if _stem(k) == _stem(n):
                return k
        return n

    def summary(self) -> str:
        """For the coach: which named kinds are found now (no positions: it must look for itself)."""
        if not self.kinds:
            return ""
        rows = []
        for k in self.kinds:
            n = len(self._run(k))
            rows.append(f"{k}: {'not found' if n == 0 else ('found' if n == 1 else f'{n} found')}")
        return "; ".join(rows)
