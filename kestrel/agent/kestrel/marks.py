"""v19 numbered marks (cfg use_marks, default off): Set-of-Mark prompting for the simple lane.

req_1 showed the model knows what to do in click and card games but misses the spot (Klondike drags to guessed
coordinates). Here the CPU finds the things on screen (cards, tiles, buttons, words), draws a numbered box on
each, and the model writes "#N" instead of coordinates; the lane turns "#N" back into the box centre.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageDraw

from . import vis

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None

SMALL = 480                     # detection width in pixels
_TOKEN = re.compile(r"#\s*(\d{1,3})")


def _components(a: np.ndarray, x0: int, y0: int, depth: int, out: list, tot: float):
    """Things in region a (offset x0, y0 in the small picture): parts that differ from the region's own
    background, letters joined into words; a part that covers most of the region is searched again inside."""
    h, w = a.shape[:2]
    if h < 6 or w < 6:
        return
    bg, _ = vis.background(a)
    m = vis.not_background(a, bg, 30).astype(np.uint8)
    if cv2 is None:
        for b in vis.blobs(m.astype(bool), None, limit=60, min_px=4, dilate=True):
            bw, bh = b.w * w / 1000.0, b.h * h / 1000.0
            bx, by = b.x * w / 1000.0 - bw / 2, b.y * h / 1000.0 - bh / 2
            out.append((x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh))
        return
    seen = set()
    # filled things (cards, tiles, bars: thin frame lines removed) and words / outlined buttons (letters joined)
    for mm in (cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.dilate(m, np.ones((3, 3), np.uint8))):
        n, _, stats, _ = cv2.connectedComponentsWithStats(mm, connectivity=8)
        for i in range(1, n):
            bx, by, bw, bh, area = (int(v) for v in stats[i])
            if area < 12 or (bx, by, bw, bh) in seen:
                continue
            seen.add((bx, by, bw, bh))
            big = bw * bh > 0.35 * w * h
            if bw * bh > 0.08 * w * h and depth < 3 and (bw < w - 2 or bh < h - 2 or depth == 0):
                _components(a[by:by + bh, bx:bx + bw], x0 + bx, y0 + by, depth + 1, out, tot)
            if not big:
                out.append((x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh))


def find(img: Image.Image, max_n: int = 40) -> list[tuple[int, int, int, int]]:
    """Numbered things as (x0, y0, x1, y1) on the 0..999 grid of img, in reading order."""
    W, H = img.size
    if W < 8 or H < 8:
        return []
    sw = SMALL
    sh = max(8, int(round(H * sw / W)))
    a = np.asarray(img.convert("RGB").resize((sw, sh), Image.BILINEAR))
    raw: list = []
    tot = float(sw * sh)
    _components(a, 0, 0, 0, raw, tot)
    # tall stacks (a solitaire column): also mark the bottom card, the one that moves
    extra = []
    for (x0, y0, x1, y1) in raw:
        bw, bh = x1 - x0, y1 - y0
        if bh > 1.8 * bw and bw >= 8:
            extra.append((x0, max(y0, y1 - 1.3 * bw), x1, y1))
    boxes = raw + extra
    min_side = 0.012 * max(sw, sh)
    boxes = [b for b in boxes if (b[2] - b[0]) >= min_side and (b[3] - b[1]) >= min_side]
    # a box inside a kept thing (a symbol on a card, the text in a button) is dropped; inside a kept container
    # (a panel, a table: 4% of the screen or more) it stays. The stack's bottom card always stays.
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept: list = []
    for b in boxes:
        ab = (b[2] - b[0]) * (b[3] - b[1])
        inside = any(b[0] >= k[0] - 1 and b[1] >= k[1] - 1 and b[2] <= k[2] + 1 and b[3] <= k[3] + 1
                     and ((k[2] - k[0]) * (k[3] - k[1]) < 0.04 * tot or (k[2] - k[0]) * (k[3] - k[1]) < 1.3 * ab)
                     and b not in extra
                     for k in kept)
        if not inside:
            kept.append(b)
        if len(kept) >= max_n:
            break
    row = max(4.0, 0.04 * sh)
    kept.sort(key=lambda b: (int(((b[1] + b[3]) / 2) // row), (b[0] + b[2]) / 2))
    gx, gy = 1000.0 / sw, 1000.0 / sh
    return [(int(b[0] * gx), int(b[1] * gy), int(min(999, b[2] * gx)), int(min(999, b[3] * gy))) for b in kept]


def draw(img: Image.Image, marks: list) -> Image.Image:
    """A copy of img with each mark's box and number."""
    out = img.convert("RGB").copy()
    W, H = out.size
    d = ImageDraw.Draw(out)
    for i, (x0, y0, x1, y1) in enumerate(marks, 1):
        px0, py0, px1, py1 = x0 * W / 1000.0, y0 * H / 1000.0, x1 * W / 1000.0, y1 * H / 1000.0
        d.rectangle([px0, py0, px1, py1], outline=(0, 255, 255), width=max(1, W // 600))
        label = str(i)
        tw, th = 7 * len(label) + 4, 13
        lx = min(max(0, px0), W - tw)          # bottom-left corner: card ranks and titles sit top-left
        ly = min(max(0, py1 - th), H - th)
        d.rectangle([lx, ly, lx + tw, ly + th], fill=(0, 0, 0))
        d.text((lx + 2, ly), label, fill=(255, 255, 0))
    return out


def centre(marks: list, n: int):
    if 1 <= n <= len(marks):
        x0, y0, x1, y1 = marks[n - 1]
        return (x0 + x1) // 2, (y0 + y1) // 2
    return None


def resolve(text: str, marks: list) -> tuple[str, int]:
    """Replace '#N' with the box centre 'X Y' in each ';'-separated command; a command naming an unknown box is
    dropped. Returns (text, number of dropped commands)."""
    if "#" not in str(text or ""):
        return text, 0
    keep, bad = [], 0
    for part in re.split(r"[;\n]+", text):
        ok = True

        def sub(m):
            nonlocal ok
            c = centre(marks, int(m.group(1)))
            if c is None:
                ok = False
                return m.group(0)
            return f"{c[0]} {c[1]}"
        p = _TOKEN.sub(sub, part)
        if ok:
            if p.strip():
                keep.append(p.strip())
        else:
            bad += 1
    return "; ".join(keep), bad


MARKS_NOTE = ("Numbered cyan boxes mark the things on screen. To click or drag a marked thing write its number "
              "with '#' instead of coordinates: 'click #4', 'drag #2 #7', 'clicks #3 5', LOOP: click #5. Use "
              "coordinates only for a spot without a box.")
