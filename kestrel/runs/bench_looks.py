"""Per-step CPU cost of looks.frame + warm on a view of the real size, with 8 kinds (strong and weak)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from kestrel import looks, vis  # noqa: E402

rng = np.random.default_rng(0)
W = vis.VIEW_LONG
H = int(W * 0.625)
base = (rng.integers(0, 40, (H, W, 3))).astype(np.uint8)


def scene(t):
    v = base.copy()
    for i in range(30):
        x = int((50 + 37 * i + 5 * t) % (W - 20))
        y = int((20 + 23 * i) % (H - 20))
        v[y:y + 12, x:x + 12] = (200, 60 + 5 * (i % 4), 60) if i % 3 else (60, 200, 60)
    v[H // 2:H // 2 + 16, W // 2 + t:W // 2 + t + 16] = (240, 240, 40)
    v[100:116, 100 + t:116 + t] = (30, 30, 30)   # weak: no colour of its own
    return v


L = looks.Looks()
v0 = scene(0)
boxes = {"player": (W // 2, H // 2, W // 2 + 16, H // 2 + 16), "enemy": (50, 20, 62, 32), "coin": (87, 43, 99, 55),
         "rock": (100, 100, 116, 116)}
for name, (x0, y0, x1, y1) in boxes.items():
    g = (int(x0 * 1000 / W), int(y0 * 1000 / H), int(x1 * 1000 / W), int(y1 * 1000 / H))
    print(name, L.teach(name, g, v0, 0.0))
for i in range(4):
    L.teach(f"extra{i}", (100 * i + 50, 600, 100 * i + 90, 640), v0, 0.0)

parts = {}
for t in range(1, 60):
    v = scene(t)
    t0 = time.perf_counter()
    L.frame(v, t * 0.2)
    L._q = looks._quant(v)
    t1 = time.perf_counter()
    for k in list(L.kinds):
        a = time.perf_counter()
        L._run(k)
        parts[k] = parts.get(k, 0.0) + time.perf_counter() - a
    parts["_quant"] = parts.get("_quant", 0.0) + t1 - t0
n = 59
print(f"view {W}x{H}")
for k, s in sorted(parts.items(), key=lambda kv: -kv[1]):
    print(f"{k:10s} {1000 * s / n:6.2f} ms/step  weak={getattr(L.kinds.get(k), 'weak', '-')}")
print(f"total {1000 * sum(parts.values()) / n:6.2f} ms/step")

ws = []
for t in range(60, 120):
    v = scene(t)
    a = time.perf_counter()
    L.frame(v, t * 0.2)
    L.warm()
    ws.append(1000 * (time.perf_counter() - a))
print(f"warm(): p50 {np.median(ws):.1f} ms, max {max(ws):.1f} ms (budget {looks.WARM_MS} ms)")


def old_search(look, view, expect):
    h, w = view.shape[:2]
    pw, ph = max(3, int(look.wh[0] * w / 1000)), max(3, int(look.wh[1] * h / 1000))
    cx, cy = int(expect[0] * w / 1000), int(expect[1] * h / 1000)
    r = max(pw, ph) * 2
    best, at = 0.5, None
    step = max(1, min(pw, ph) // 4)
    for y in range(max(0, cy - r - ph // 2), min(h - ph, cy + r - ph // 2) + 1, step):
        for x in range(max(0, cx - r - pw // 2), min(w - pw, cx + r - pw // 2) + 1, step):
            p = looks._grey_patch(view, x, y, x + pw, y + ph)
            if p is not None:
                s = float((p * look.tpl).sum())
                if s > best:
                    best, at = s, (x, y)
    return at


same = 0
for i in range(40):
    v = scene(i)
    L.frame(v, 0.0)
    look = L.kinds["extra%d" % (i % 4)] if L.kinds["extra%d" % (i % 4)].weak else L.kinds["extra0"]
    exp = (rng.integers(50, 950), rng.integers(50, 950))
    new = L._template_search(look, v, exp)
    at = old_search(look, v, exp)
    if at is None:
        same += not new
    elif new:
        pw, ph = max(3, int(look.wh[0] * v.shape[1] / 1000)), max(3, int(look.wh[1] * v.shape[0] / 1000))
        same += new[0].x == int((at[0] + pw / 2) * 1000 / v.shape[1]) and new[0].y == int((at[1] + ph / 2) * 1000 / v.shape[0])
print(f"template search: new == old on {same}/40")
