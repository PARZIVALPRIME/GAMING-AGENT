"""Checks for the named-object tracker (looks.py, cfg use_looks) on synthetic jam-like scenes. CPU only.

    python runs/check_looks.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from kestrel import coach as C  # noqa: E402
from kestrel.kernels import S  # noqa: E402
from kestrel.looks import Looks, parse_objects  # noqa: E402

W, H = 400, 250
rng = np.random.default_rng(7)


def background():
    a = np.zeros((H, W, 3), np.uint8)
    a[:] = (40, 60, 90)                                          # sky-ish blue
    a[180:] = (90, 70, 40)                                       # ground
    for _ in range(25):                                          # clutter: bushes in the player's green, rocks
        x, y = rng.integers(0, W - 30), rng.integers(150, H - 12)
        a[y:y + 14, x:x + 30] = (60, 170, 70) if rng.random() < 0.4 else (120, 120, 120)
    return a


BG = background()


def sprite(a, cx, cy, body, eye, s=8):
    x0, y0 = int(cx) - s, int(cy) - s
    a[max(0, y0):y0 + 2 * s, max(0, x0):x0 + 2 * s] = body
    a[max(0, y0 + 3):y0 + 7, max(0, x0 + 3):x0 + 7] = eye        # eyes: a colour the bushes do not have
    a[max(0, y0 + 3):y0 + 7, max(0, x0 + 9):x0 + 13] = eye


def scene(t):
    a = BG.copy()
    px, py = 60 + 4.0 * t, 120 + 30 * math.sin(t / 6.0)          # player wanders right
    sprite(a, px, py, (70, 180, 80), (250, 250, 250))
    foes = []
    for i in range(4):
        fx, fy = (330 - 3.0 * t + 70 * i) % W, 40 + 30 * i
        sprite(a, fx, fy, (200, 50, 50), (20, 20, 20), s=7)
        foes.append((fx, fy))
    return a, (px * 1000 / W, py * 1000 / H), [(x * 1000 / W, y * 1000 / H) for x, y in foes]


def box_of(xy, half):
    x, y = xy
    return (int(x - half * 1000 / W), int(y - half * 1000 / H), int(x + half * 1000 / W), int(y + half * 1000 / H))


def main():
    # 1. parsing
    got = parse_objects("player 590 640 650 700; Enemy: 300 180 340 230, coin (10, 10, 40, 40); none; big 0 0 999 999")
    assert [n for n, _ in got] == ["player", "enemy", "coin"], got
    assert parse_objects("keep") == [] and parse_objects("") == []
    print("1. parse_objects:", got)

    # 2. tracking the player against same-coloured clutter, and all enemies
    lk = Looks()
    a0, p0, f0 = scene(0)
    lk.frame(a0, 0.0)
    print("2. teach:", lk.teach("player", box_of(p0, 9), a0, 0.0), "|", lk.teach("enemy", box_of(f0[0], 8), a0, 0.0))
    hits = colour_hits = foe_hits = 0
    s = S()
    n = 60
    t_cost = 0.0
    for k in range(1, n + 1):
        a, p, foes = scene(k)
        lk.frame(a, k * 0.2)
        t0 = time.perf_counter()
        b = lk.see("player")
        es = lk.all("enemy")
        t_cost += time.perf_counter() - t0
        hits += b is not None and math.hypot(b.x - p[0], b.y - p[1]) < 30
        foe_hits += sum(any(math.hypot(e.x - fx, e.y - fy) < 30 for e in es) for fx, fy in foes if 0 < fx < 999)
        s.update(a, None, 1, k * 0.2, [], (0.0, 0.0), 0)
        greens = s.find("green")                                  # what coach CODE usually writes: the colour's largest blob
        c = greens[0] if greens else None
        colour_hits += c is not None and math.hypot(c.x - p[0], c.y - p[1]) < 30
    vis_foes = sum(sum(0 < scene(k)[2][i][0] < 999 for i in range(4)) for k in range(1, n + 1))
    print(f"   player found {hits}/{n} (colour search: {colour_hits}/{n}); enemies found {foe_hits}/{vis_foes}; "
          f"{1000 * t_cost / n:.1f} ms per step for both")
    assert hits >= 0.9 * n and hits > colour_hits and foe_hits >= 0.85 * vis_foes

    # 3. a box drawn on an older frame (the coach replied 8 s late): the thing moved, it is still found
    lk2 = Looks()
    old, p_old, _ = scene(10)
    lk2.teach("player", box_of(p_old, 9), old, 2.0)
    now, p_now, _ = scene(50)
    lk2.frame(now, 10.0)
    b = lk2.see("player")
    print(f"3. late box: player moved {math.hypot(p_now[0] - p_old[0], p_now[1] - p_old[1]):.0f} grid units; "
          f"found at {b and (b.x, b.y)} vs true {tuple(int(v) for v in p_now)}")
    assert b is not None and math.hypot(b.x - p_now[0], b.y - p_now[1]) < 30

    # 4. a second box: on the tracked thing it confirms, elsewhere it relearns
    a, p, foes = scene(55)
    lk2.frame(a, 11.0)
    assert lk2.teach("player", box_of(p, 9), a, 11.0) == "confirmed"
    assert lk2.teach("player", box_of(foes[1], 8), a, 11.0) == "relearned"
    print("4. re-teach: confirmed on the tracked player, relearned when the coach boxed something else")

    # 5. names: plural/singular, unknown names, summary without positions
    assert lk.see("enemies") is not None and lk.see("dragon") is None and lk.all("nothing") == []
    print("5. names:", lk.summary())

    # 6. S: see/all, me() falls back to the named player; nothing changes without looks
    s2 = S()
    s2.looks = lk
    a, p, _ = scene(61)
    lk.frame(a, 61 * 0.2)
    s2.update(a, None, 1, 0.0, [], (0.0, 0.0), 0)
    m = s2.me()
    assert m is not None and math.hypot(m.x - p[0], m.y - p[1]) < 30 and len(s2.all("enemy")) >= 3
    s3 = S()
    s3.update(a, None, 1, 0.0, [], (0.0, 0.0), 0)
    assert s3.see("player") is None and s3.all("enemy") == [] and s3.me() is None
    print("6. S.me() uses the named player; without looks see/all are empty and me() is unchanged")

    # 7. prompt: unchanged with the switch off; OBJECTS and the API with it on
    off, on = C.build_system({}), C.build_system({"use_looks": True})
    assert "OBJECTS:" not in off and "s.see(" not in off
    assert on.count("\nOBJECTS: ") == 1 and "s.see(name)" in on
    assert C.parse_reply("STATE: playing\nOBJECTS: player 1 2 30 40\nMODE: live")["OBJECTS"] == "player 1 2 30 40"
    print("7. prompt: off = unchanged, on = OBJECTS line + s.see/s.all; reply field parsed")
    print("all looks checks passed")


if __name__ == "__main__":
    main()
