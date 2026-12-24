#!/usr/bin/env python3
"""nav.py on a synthetic board (no browser, no model): python local_eval/test_nav.py --harness <dataset root>

Checks the mechanism and its negative controls. It does NOT show that goto helps in a real game: on Blarglike
with a pointing stand-in for the coach it did not (see HANDOFF_2026-12-23.md), which is why use_nav is off."""
import argparse, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--harness", required=True); a = ap.parse_args()
sys.path.insert(0, str(Path(a.harness).resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
import numpy as np
from kestrel.nav import Nav, DIRS

T, W, H = 40, 16, 10
rng = np.random.default_rng(0)
walls = {(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)} | {(6, y) for y in range(1, 7)}

def draw(player, shift=0, palette=((30, 40, 60), (150, 170, 200), (250, 220, 40))):
    img = np.zeros((H * T, W * T, 3), np.uint8); img[:] = palette[0]
    for (x, y) in walls:
        img[y * T:(y + 1) * T, x * T:(x + 1) * T] = palette[1]
        img[y * T + 4:y * T + 8, x * T + 4:(x + 1) * T - 4] = (90, 100, 120)
    px, py = player
    img[py * T + 6:(py + 1) * T - 6, px * T + 6:(px + 1) * T - 6] = palette[2]
    return np.roll(img, shift, axis=1) if shift else img

def walk(nav, start, goal, palette=None, limit=60):
    kw = {} if palette is None else {"palette": palette}
    p, presses, bumps = start, 0, 0
    gpx = ((goal[0] + .5) * T, (goal[1] + .5) * T)
    nav.new_goal()
    while presses < limit:
        img = draw(p, **kw)
        d, status = nav.next_move(img, gpx)
        if d is None:
            return p, presses, bumps, status
        q = (p[0] + DIRS[d][0], p[1] + DIRS[d][1])
        if q in walls:
            q, bumps = p, bumps + 1
        nav.observe(img, draw(q, **kw), d); p = q; presses += 1
    return p, presses, bumps, "limit"

keys = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
# 1. finds the player and the tile size from one press, then goes round a wall it has never touched after
#    learning what a wall looks like from at most a few bumps
nav = Nav(keys)
p, n, bumps, status = walk(nav, (2, 2), (10, 2))
assert status == "reached" and p == (10, 2) and nav.tile == T, (status, p, nav.tile)
shortest = 8 + 2 * 5                                     # round the bottom of the wall at x = 6
print(f"1. reached behind a wall in {n} presses ({bumps} bumps; shortest route {shortest}); tile size read as {nav.tile}px")
assert n <= shortest + 8 and bumps <= 6
# 2. a second walk on the same map wastes nothing
p, n2, bumps2, status = walk(nav, (10, 2), (2, 5))
assert status == "reached" and bumps2 == 0, (status, bumps2)
print(f"2. second walk: {n2} presses, {bumps2} bumps")
# 3. changed appearance: same mechanism on inverted colours
nav = Nav(keys); pal = ((225, 215, 195), (105, 85, 55), (5, 35, 215))
p, n, bumps, status = walk(nav, (2, 2), (10, 2), palette=pal)
assert status == "reached", status
print(f"3. other colours: reached in {n} presses, {bumps} bumps")
# 4. negative control: a camera that scrolls with the keys -> switches itself off
nav = Nav(keys); world = rng.integers(0, 255, (H * T, W * T, 3), dtype=np.uint8)   # a textured world
for i in range(4):
    nav.observe(np.roll(world, 40 * i, axis=1), np.roll(world, 40 * (i + 1), axis=1), "right")
assert nav.dead and "scroll" in nav.why_dead, nav.why_dead
print("4. scrolling camera: off (" + nav.why_dead + ")")
# 5. negative control: presses that change nothing (menu, game over) -> gives the turn back after one round
nav = Nav(keys); nav.new_goal(); img = draw((8, 5)); n = 0
while True:
    d, status = nav.next_move(img, (100, 100))
    if d is None: break
    nav.observe(img, img, d); n += 1
assert n <= 6 and "nothing" in status, (n, status)
print(f"5. dead screen: stopped after {n} presses ({status})")
# 6. negative control: fewer than three direction keys -> never active
assert Nav({"left": "a", "right": "d"}).dead
print("6. two-key games: never active\nall nav checks passed")
