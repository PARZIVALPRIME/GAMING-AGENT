"""Fast pixel perception (CPU, a few ms per frame). No model in this path.

Coordinates: everything the controllers see is on a 0..999 grid over the GAME AREA (the
viewport minus a flat page border, when there is one). Pixels are only used at the edges
(decode here, clamp in act.py).
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

try:  # OpenCV is in the Kaggle image; everything degrades to numpy without it
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None

VIEW_LONG = 400          # decode target for the long side (JPEG DCT-domain downscale: 1/2, 1/4, 1/8)

COLOUR_NAMES = {          # name -> (hue lo, hue hi) in degrees; greys handled separately
    "red": (345, 15), "orange": (15, 45), "yellow": (45, 70), "green": (70, 165), "cyan": (165, 195),
    "blue": (195, 255), "purple": (255, 290), "pink": (290, 345),
}
ALIASES = {"violet": "purple", "magenta": "pink", "teal": "cyan", "turquoise": "cyan", "lime": "green",
           "gold": "yellow", "golden": "yellow", "grey": "gray", "silver": "gray", "dark": "black"}
# More colour words a model uses, as RGB: each is filed under the word above that names that RGB.
_CSS = {"navy": (0, 0, 128), "royalblue": (65, 105, 225), "skyblue": (135, 206, 235), "azure": (0, 127, 255),
        "aqua": (0, 255, 255), "indigo": (75, 0, 130), "lavender": (181, 126, 220), "fuchsia": (255, 0, 255),
        "maroon": (128, 0, 0), "crimson": (220, 20, 60), "scarlet": (255, 36, 0), "salmon": (250, 128, 114),
        "coral": (255, 127, 80), "amber": (255, 191, 0), "tan": (210, 180, 140), "beige": (222, 202, 150),
        "khaki": (240, 230, 140), "cream": (255, 240, 170), "sand": (220, 190, 130), "olive": (128, 128, 0),
        "mint": (152, 255, 152), "emerald": (80, 200, 120), "rose": (255, 0, 127), "peach": (255, 180, 130),
        "mustard": (225, 173, 1), "rust": (183, 65, 14), "chocolate": (123, 63, 0), "charcoal": (54, 69, 79)}
_SHADES = ("light", "dark", "bright", "pale", "deep", "neon", "hot", "dull", "pastel", "ish")


def canon(spec):
    """A colour as the detectors take it: one of NAMES, or an (r, g, b) triple. Accepts 'Light Blue',
    'dark-green', 'navy', '#ff8800', 'greenish'. An unknown word comes back unchanged (it matches nothing)."""
    if not isinstance(spec, str):
        return spec
    name = spec.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if len(name) == 7 and name[0] == "#":
        try:
            return tuple(int(name[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            return name
    for _ in range(3):
        name = ALIASES.get(name, name)
        if name in NAME_ID:
            return name
        if name in _CSS:
            return colour_name(_CSS[name])
        for shade in _SHADES:
            if name.startswith(shade) and len(name) > len(shade) + 2:
                name = name[len(shade):]
                break
            if name.endswith(shade) and len(name) > len(shade) + 2:
                name = name[:-len(shade)]
                break
        else:
            break
    return ALIASES.get(name, name)


def decode(jpeg: bytes, long_side: int = VIEW_LONG) -> np.ndarray:
    """JPEG -> small RGB uint8 array. draft() makes libjpeg decode at 1/2, 1/4 or 1/8 scale directly,
    which is several times cheaper than a full decode + resize on a 1600x1000 frame."""
    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    k = 1
    while k < 8 and max(w, h) // (k * 2) >= long_side * 0.75:
        k *= 2
    if k > 1:
        im.draft("RGB", (w // k, h // k))
    return np.asarray(im.convert("RGB"))


def full(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


def colour_name(rgb) -> str:
    r, g, b = (float(c) for c in rgb[:3])
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 50:
        return "black"
    if mx - mn < 28:
        return "white" if mx > 200 else "gray"
    if mx == r:
        hue = (60 * ((g - b) / (mx - mn))) % 360
    elif mx == g:
        hue = 60 * ((b - r) / (mx - mn)) + 120
    else:
        hue = 60 * ((r - g) / (mx - mn)) + 240
    if hue < 45 and mx < 170 and (mx - mn) / mx < 0.75 and hue >= 10:
        return "brown"
    for name, (lo, hi) in COLOUR_NAMES.items():
        if (lo <= hue < hi) if lo < hi else (hue >= lo or hue < hi):
            return name
    return "red"


def name_mask(a: np.ndarray, name: str) -> np.ndarray:
    """Boolean mask of the pixels a person would call `name` (a colour word)."""
    name = ALIASES.get(name, name)
    x = a.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    sat = mx - mn
    if name == "black":
        return mx < 50
    if name == "white":
        return (mx > 200) & (sat < 28)
    if name == "gray":
        return (mx >= 50) & (mx <= 200) & (sat < 28)
    d = np.maximum(sat, 1).astype(np.float32)
    hue = np.where(mx == r, (60 * ((g - b) / d)) % 360,
                   np.where(mx == g, 60 * ((b - r) / d) + 120, 60 * ((r - g) / d) + 240))
    coloured = sat >= 28
    brown = coloured & (hue >= 10) & (hue < 45) & (mx < 170) & (sat * 4 < mx * 3)
    if name == "brown":
        return brown
    if name not in COLOUR_NAMES:
        return np.zeros(a.shape[:2], bool)
    lo, hi = COLOUR_NAMES[name]
    m = ((hue >= lo) & (hue < hi)) if lo < hi else ((hue >= lo) | (hue < hi))
    return coloured & m & ~brown & (mx >= 50)


NAMES = ("black", "white", "gray", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "brown")
NAME_ID = {n: i for i, n in enumerate(NAMES)}


def _hue_lut() -> np.ndarray:
    lut = np.full(360, NAME_ID["red"], np.uint8)
    for name, (lo, hi) in COLOUR_NAMES.items():
        if lo < hi:
            lut[lo:hi] = NAME_ID[name]
    return lut


_HUE_LUT = _hue_lut()


def name_index(a: np.ndarray) -> np.ndarray:
    """Per pixel, the index in NAMES of the colour word a person would use (uint8 map). One pass per frame;
    every colour-word query then is a comparison. ~1 ms with OpenCV, ~15 ms without."""
    if cv2 is not None:
        hsv = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0].astype(np.uint16) * 2            # OpenCV halves the hue
        mx = hsv[..., 2]
        sat = ((hsv[..., 1].astype(np.uint16) * mx) // 255).astype(np.uint8)   # chroma = max - min
    else:
        x = a.astype(np.int16)
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        mx16, mn = x.max(-1), x.min(-1)
        d = np.maximum(mx16 - mn, 1).astype(np.float32)
        hue = np.where(mx16 == r, (60 * ((g - b) / d)) % 360,
                       np.where(mx16 == g, 60 * ((b - r) / d) + 120, 60 * ((r - g) / d) + 240)).astype(np.uint16) % 360
        mx, sat = mx16.astype(np.uint8), (mx16 - mn).astype(np.uint8)
    out = _HUE_LUT[np.minimum(hue, 359)]
    out[(hue >= 10) & (hue < 45) & (mx < 170) & (sat.astype(np.uint16) * 4 < mx.astype(np.uint16) * 3)] = NAME_ID["brown"]
    grey = sat < 28
    out[grey & (mx > 200)] = NAME_ID["white"]
    out[grey & (mx <= 200)] = NAME_ID["gray"]
    out[mx < 50] = NAME_ID["black"]
    return out


def not_background(a: np.ndarray, bg, tol: int = 30) -> np.ndarray:
    """Pixels further than tol from the background colour in any channel."""
    if cv2 is not None:
        c = np.asarray(bg, np.float32)
        lo, hi = np.clip(c - tol, 0, 255).astype(np.uint8), np.clip(c + tol, 0, 255).astype(np.uint8)
        return cv2.inRange(np.ascontiguousarray(a), lo, hi) == 0
    return np.abs(a.astype(np.int16) - np.asarray(bg, np.int16)).max(-1) > tol


def rgb_mask(a: np.ndarray, rgb, tol: int = 40) -> np.ndarray:
    return np.abs(a.astype(np.int16) - np.asarray(rgb, np.int16)).max(-1) <= tol


def colour_mask(a: np.ndarray, spec, tol: int = 40) -> np.ndarray:
    """spec: a colour word ("orange") or an (r, g, b) triple."""
    if isinstance(spec, str):
        return name_mask(a, spec.strip().lower())
    return rgb_mask(a, spec, tol)


def background(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Dominant colour (4-bit quantized mode) and its share of the picture."""
    s = a[::2, ::2].reshape(-1, 3)
    q = (s >> 4).astype(np.int32)
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    cnt = np.bincount(code, minlength=4096)
    top = int(cnt.argmax())
    return s[code == top].mean(0), float(cnt[top]) / max(1, len(code))


def content_box(a: np.ndarray, tol: int = 18) -> tuple[int, int, int, int]:
    """The game area inside a flat page border, as (x0, y0, x1, y1) in view pixels; the whole view when
    the border is not one flat colour. Many jam games draw a fixed canvas on a plain page."""
    h, w = a.shape[:2]
    corner = a[0, 0].astype(np.int16)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).astype(np.int16)
    if (np.abs(edge - corner).max(-1) > tol).mean() > 0.08:
        return 0, 0, w, h
    diff = np.abs(a.astype(np.int16) - corner).max(-1) > tol
    cols, rows = diff.mean(0) > 0.02, diff.mean(1) > 0.02
    if not cols.any() or not rows.any():
        return 0, 0, w, h
    x0, x1 = int(cols.argmax()), int(w - cols[::-1].argmax())
    y0, y1 = int(rows.argmax()), int(h - rows[::-1].argmax())
    if (x1 - x0) < 0.2 * w or (y1 - y0) < 0.2 * h or ((x1 - x0) * (y1 - y0)) > 0.97 * w * h:
        return 0, 0, w, h
    return x0, y0, x1, y1


def change(a: np.ndarray, b: np.ndarray, tol: int = 24) -> float:
    """Share of pixels that differ between two views (0..1)."""
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    if cv2 is not None:
        d = cv2.absdiff(np.ascontiguousarray(a), np.ascontiguousarray(b))
        return float(np.count_nonzero((d > tol).any(-1))) / d[..., 0].size
    return float((np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > tol).mean())


def sig(a: np.ndarray) -> np.ndarray:
    """A 16x16 grayscale signature for cheap screen identity / novelty."""
    g = a.mean(-1)
    h, w = g.shape
    g = g[: h - h % 16, : w - w % 16]
    return g.reshape(16, g.shape[0] // 16, 16, g.shape[1] // 16).mean((1, 3)).astype(np.float32)


class Blob:
    __slots__ = ("x", "y", "w", "h", "n", "rgb", "vx", "vy", "name")

    def __init__(self, x, y, w, h, n, rgb=(0, 0, 0)):
        self.x, self.y, self.w, self.h, self.n, self.rgb = x, y, w, h, n, rgb
        self.vx = self.vy = 0.0          # grid units per frame (50 ms), filled by link()
        self.name = colour_name(rgb)

    def __iter__(self):
        return iter((self.x, self.y))

    def __repr__(self):
        return f"<{self.name} {self.x},{self.y} {self.w}x{self.h}>"

    # Other spellings a coach-written controller may use for the same things (a controller that dies on
    # `blob.width` costs a whole coach round trip, 10-30 s of play). Read-only views of the slots above.
    cx = property(lambda self: self.x)
    cy = property(lambda self: self.y)
    width = property(lambda self: self.w)
    height = property(lambda self: self.h)
    area = property(lambda self: self.n)
    size = property(lambda self: self.n)
    pixels = property(lambda self: self.n)
    center = property(lambda self: (self.x, self.y))
    centre = center
    pos = center
    colour = property(lambda self: self.name)
    color = colour
    left = property(lambda self: self.x - self.w / 2.0)
    right = property(lambda self: self.x + self.w / 2.0)
    top = property(lambda self: self.y - self.h / 2.0)
    bottom = property(lambda self: self.y + self.h / 2.0)
    speed = property(lambda self: math.hypot(self.vx, self.vy))

    def __getitem__(self, key):
        if isinstance(key, int):
            return (self.x, self.y)[key]
        if isinstance(key, str) and not key.startswith("_"):
            return getattr(self, key)
        raise KeyError(key)


def blobs(mask: np.ndarray, img: np.ndarray | None = None, limit: int = 40, min_px: int = 3,
          dilate: bool = False) -> list[Blob]:
    """Connected components of a mask as Blobs on the 0..999 grid, largest first."""
    h, w = mask.shape
    if not mask.any():
        return []
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    if cv2 is not None:
        m8 = mask.astype(np.uint8)
        if dilate and min(h, w) >= 64:           # join fragments of one sprite
            m8 = cv2.dilate(m8, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m8, connectivity=8)
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:limit] + 1
        for i in order:
            x0, y0, bw, bh, area = stats[i]
            if area < min_px:
                break
            rgb = (0, 0, 0)
            if img is not None:
                sub = lab[y0:y0 + bh, x0:x0 + bw] == i
                sub &= mask[y0:y0 + bh, x0:x0 + bw]
                px = img[y0:y0 + bh, x0:x0 + bw][sub]
                if len(px):
                    rgb = tuple(int(v) for v in px.mean(0))
            out.append(Blob(int((cent[i][0] + 0.5) * gx), int((cent[i][1] + 0.5) * gy),
                            max(1, int(bw * gx)), max(1, int(bh * gy)), int(area), rgb))
        return out
    # numpy fallback: label 4x4 cells by flood fill (slower; fine for the sizes used here)
    C = 4
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    on = set(zip(*[v.tolist() for v in np.nonzero(cm)]))
    comps = []
    while on:
        stack, cells = [on.pop()], []
        while stack:
            cy, cx = stack.pop()
            cells.append((cy, cx))
            for nb in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1),
                       (cy - 1, cx - 1), (cy - 1, cx + 1), (cy + 1, cx - 1), (cy + 1, cx + 1)):
                if nb in on:
                    on.discard(nb)
                    stack.append(nb)
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    for cells in comps[:limit]:
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        x0, x1, y0, y1 = min(xs) * C, (max(xs) + 1) * C, min(ys) * C, (max(ys) + 1) * C
        sub = mask[y0:y1, x0:x1]
        area = int(sub.sum())
        if area < min_px:
            continue
        yy, xx = np.nonzero(sub)
        rgb = tuple(int(v) for v in img[y0:y1, x0:x1][sub].mean(0)) if img is not None else (0, 0, 0)
        out.append(Blob(int((x0 + xx.mean() + 0.5) * gx), int((y0 + yy.mean() + 0.5) * gy),
                        max(1, int((x1 - x0) * gx)), max(1, int((y1 - y0) * gy)), area, rgb))
    return out


def link(old: list[Blob], new: list[Blob], frames: int, max_d: float = 140.0) -> None:
    """Give each new blob a velocity (grid units per frame) from its nearest similar old blob. A blob with no
    match (it just appeared, or it merged or split) takes the velocity its kind agrees on, if they agree:
    things of one kind usually move alike (falling blocks, a wave of enemies, a scrolling road)."""
    if not old or frames <= 0:
        return
    lone, vs = [], []
    for b in new:
        best, bd = None, max_d
        for o in old:
            if o.name != b.name or not (0.5 <= (o.n + 1) / (b.n + 1) <= 2.0):
                continue
            d = math.hypot(o.x - b.x, o.y - b.y)
            if d < bd:
                best, bd = o, d
        if best is not None:
            b.vx, b.vy = (b.x - best.x) / frames, (b.y - best.y) / frames
            if abs(b.vx) + abs(b.vy) > 0.5:
                vs.append((b.vx, b.vy))
        else:
            lone.append(b)
    if lone and len(vs) >= 2:
        mx = sorted(v[0] for v in vs)[len(vs) // 2]
        my = sorted(v[1] for v in vs)[len(vs) // 2]
        if sum(abs(v[0] - mx) + abs(v[1] - my) < 3.0 for v in vs) >= 0.7 * len(vs):
            for b in lone:
                b.vx, b.vy = mx, my
