"""Checks for cfg use_xgraph (xgraph.XGraph) and for wm.py. CPU only, no model, no browser; Python 3.10+.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_xgraph.py

1. Parity: with the switch off the agent has no graph and nothing changes.
2. Screens: two looks at one board through noise are one node; one changed tile is another node; a blinking
   cursor stops splitting nodes once it was seen to blink while nothing was sent; click spellings are joined.
3. Getting in: a menu tree with dead ends (settings, credits, a difficulty screen). Inputs needed to reach play:
   a guesser that does not remember (a stand-in for a stateless model) against XGraph.suggest().
4. Blocked moves: a grid maze and a proposer that prefers the move toward the goal even into a wall (the
   Blarglike pattern in the logs). Wasted inputs with and without the no-op veto.
5. World model: rules written as code are checked against logged transitions (a wrong rule is caught with
   counterexamples) and then searched; the plan is played on the real game.
6. Whole agent: KestrelAgent._send refuses an input that did nothing twice on this board, and the coach's
   prompt lists the fact.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
os.environ["KESTREL_SET"] = "log=false"
from kestrel import wm                                         # noqa: E402
from kestrel.cfg import DEFAULTS                               # noqa: E402
from kestrel.core import KestrelAgent, Game                    # noqa: E402
from kestrel.xgraph import XGraph, canon                       # noqa: E402

W, H = 800, 500
PAL = {".": (30, 30, 40), "#": (110, 110, 120), "@": (240, 200, 40), "o": (40, 160, 240), "x": (220, 60, 60),
       "1": (250, 250, 250), "0": (60, 60, 70), "$": (90, 200, 90), "+": (200, 120, 230)}


_NOISE = [np.random.default_rng(100 + i).normal(0, 2.0, (H, W, 3)).astype(np.float32) for i in range(8)]
_BASE: dict = {}


def draw(rows, rng=None, extra=None) -> np.ndarray:
    """A board of characters as an RGB picture with JPEG-like noise (a different noise field on every look)."""
    key = tuple(rows)
    if key not in _BASE:
        a = np.zeros((H, W, 3), np.float32) + 18
        n, m = len(rows), len(rows[0])
        ch, cw = (H - 40) // n, (W - 40) // m
        for r, row in enumerate(rows):
            for c, k in enumerate(row):
                a[20 + r * ch + 2:20 + (r + 1) * ch - 2, 20 + c * cw + 2:20 + (c + 1) * cw - 2] = PAL[k]
        if len(_BASE) > 4000:
            _BASE.clear()
        _BASE[key] = a
    a = _BASE[key].copy()
    if extra is not None:
        extra(a)
    if rng is not None:
        a += _NOISE[int(rng.integers(8))]
    return np.clip(a, 0, 255).astype(np.uint8)


def drive(xg: XGraph, picture, cmd: str | None, t: float, changed: bool) -> float:
    """Send `cmd` (or nothing) and step the clock as the agent does: a moving picture for two looks when the
    board changed, then still looks until the graph has read the settled screen."""
    if cmd is not None:
        xg.act(cmd, t)
    pic = picture()
    for i in range(4 if changed else 2):
        t += 0.2
        xg.observe(pic, t, moving=changed and i < 2)
    return t


# ---- 1. parity ------------------------------------------------------------------------------------------
assert DEFAULTS["use_xgraph"] is False
assert Game({"description": "x", "controls": "y"}, dict(DEFAULTS), (1600, 1000)).xg is None
print("1. parity: switch off -> no graph object, no hook runs")

# ---- 2. screens -----------------------------------------------------------------------------------------
rng = np.random.default_rng(0)
A = ["........", "..#..o..", "..#.....", "...@....", "........", "....x...", "........", "........"]
B = [r for r in A]
B[3] = "....@..."
xg, t = XGraph(), 0.0
t = drive(xg, lambda: draw(A, rng), None, t, False)
a0 = xg.cur
t = drive(xg, lambda: draw(A, rng), "tap ArrowUp", t, False)        # a no-op: the same board through new noise
assert xg.cur == a0 and len(xg.sigs) == 1, "noise split one board into two nodes"
t = drive(xg, lambda: draw(B, rng), "tap ArrowRight", t, True)
assert xg.cur != a0 and len(xg.sigs) == 2, "a moved tile was not seen as another board"
blink = [0]


def cursor(a):
    blink[0] += 1
    if (blink[0] // 3) % 2:
        a[470:482, 700:724] = 255                                   # a 24x12 cursor that blinks


xg2, t2 = XGraph(), 0.0
for _ in range(12):
    t2 = drive(xg2, lambda: draw(A, rng, cursor), None, t2, False)
n_before = len(xg2.sigs)
for _ in range(12):
    t2 = drive(xg2, lambda: draw(A, rng, cursor), None, t2, False)
assert len(xg2.sigs) == n_before <= 2, (n_before, len(xg2.sigs))
assert canon("click 463 322; wait 400") == canon("Click 465 320") and canon("tap ArrowUp") != canon("tap ArrowDown")
big = draw(A, rng).repeat(2, 0).repeat(2, 1)                 # 1600 x 1000
probe = XGraph()
probe.still = 5
t0 = time.perf_counter()
for i in range(50):
    probe.fresh = False
    probe.observe(big, 1.0 + i, False)
ms = (time.perf_counter() - t0) * 1000 / 50
print(f"2. screens: noise joins, one tile splits, a blinking cursor is learnt ({n_before} node(s)); "
      f"click spellings joined; {ms:.1f} ms per read of a 1600x1000 screen (one read per settled screen)")

# ---- 3. getting in: a menu tree with dead ends --------------------------------------------------------------
MENU = {  # screen -> {input: next screen}; every other input changes nothing
    "title": {"click 500 400": "difficulty", "click 500 520": "settings", "click 500 640": "credits",
              "click 500 760": "howto"},
    "settings": {"click 120 900": "title"}, "credits": {"click 120 900": "title"}, "howto": {"tap Escape": "title"},
    "difficulty": {"click 300 500": "play", "click 700 500": "play", "click 120 900": "title"},
}
INPUTS = ["tap Space", "tap Enter", "click 500 400", "click 500 520", "click 500 640", "click 500 760",
          "click 120 900", "click 300 500", "click 700 500", "tap Escape"]
PIC = {name: ["".join("#@ox$+10."[(i * 7 + r * 3 + c) % 9] for c in range(8)) for r in range(8)]
       for i, name in enumerate(["title", "settings", "credits", "howto", "difficulty", "play"])}


def menu_run(seed: int, use_graph: bool, limit: int = 200) -> int:
    r = random.Random(seed)
    order = INPUTS[:]
    r.shuffle(order)                                # the same prior ranking of inputs for both players
    noise = np.random.default_rng(seed)
    screen, g, tt = "title", XGraph(), 0.0
    tt = drive(g, lambda: draw(PIC[screen], noise), None, tt, False)
    for n in range(1, limit + 1):
        if use_graph:
            if not g.cands[g.cur]:
                g.set_candidates(order)
            cmd = (g.suggest() or (r.choice(order), ""))[0]
        else:
            cmd = r.choice(order)                   # no memory: any input, again and again
        nxt = {canon(k): v for k, v in MENU[screen].items()}.get(canon(cmd), screen)
        changed = nxt != screen
        screen = nxt
        if screen == "play":
            return n
        tt = drive(g, lambda: draw(PIC[screen], noise), cmd, tt, changed)
    return limit


guess = [menu_run(s, False) for s in range(60)]
graph = [menu_run(s, True) for s in range(60)]

print(f"3. menu tree: inputs to reach play, mean / worst of 60: no memory {np.mean(guess):.1f} / {max(guess)}, "
      f"graph {np.mean(graph):.1f} / {max(graph)}")
assert np.mean(graph) < 0.6 * np.mean(guess) and max(graph) <= 60    # at most screens x inputs, plus the walks back

# ---- 4. blocked moves in a grid maze -----------------------------------------------------------------------
MAZE = ["..........", "....#.....", "....#.....", ".####.....", "......#...", "......#...", "...####...",
        "..........", "..........", ".........."]          # two pockets that face the goal
DIRS = {"tap ArrowUp": (-1, 0), "tap ArrowDown": (1, 0), "tap ArrowLeft": (0, -1), "tap ArrowRight": (0, 1)}


def maze_run(seed: int, veto: bool, limit: int = 120):
    r = random.Random(seed)
    noise = np.random.default_rng(seed)
    pos, goal = (2, 2), (8, 8)
    g, tt, wasted = XGraph(), 0.0, 0

    def pic():
        rows = [list(x) for x in MAZE]
        rows[goal[0]][goal[1]] = "$"
        rows[pos[0]][pos[1]] = "@"
        return draw(["".join(x) for x in rows], noise)

    tt = drive(g, pic, None, tt, False)
    for n in range(1, limit + 1):
        # the proposer: 75% the move that shortens the straight-line distance (walls ignored), else any move
        want = sorted(DIRS, key=lambda k: abs(pos[0] + DIRS[k][0] - goal[0]) + abs(pos[1] + DIRS[k][1] - goal[1]))
        cmd = want[0] if r.random() < 0.75 else r.choice(want)
        if veto and (g.is_noop(cmd) or g.loops(cmd)):
            free = [k for k in want if not g.is_noop(k) and not g.loops(k)] or [k for k in want if not g.is_noop(k)]
            cmd = r.choice(free) if free else cmd
        y, x = pos[0] + DIRS[cmd][0], pos[1] + DIRS[cmd][1]
        ok = 0 <= y < 10 and 0 <= x < 10 and MAZE[y][x] != "#"
        wasted += not ok
        if ok:
            pos = (y, x)
        if pos == goal:
            return n, wasted, True
        tt = drive(g, pic, cmd, tt, ok)
    return limit, wasted, False


plain = [maze_run(s, False) for s in range(30)]
vet = [maze_run(s, True) for s in range(30)]
print("4. maze, 30 seeds, 120 inputs at most: reached the goal "
      f"{sum(x[2] for x in plain)}/30 without the graph, {sum(x[2] for x in vet)}/30 with it; "
      f"inputs into walls {np.mean([x[1] for x in plain]):.0f} vs {np.mean([x[1] for x in vet]):.0f}; "
      f"inputs used {np.mean([x[0] for x in plain]):.0f} vs {np.mean([x[0] for x in vet]):.0f}")
assert sum(x[2] for x in vet) >= sum(x[2] for x in plain) and np.mean([x[1] for x in vet]) < 0.5 * np.mean([x[1] for x in plain])

# ---- 5. world model as code: verify against the log, then search ----------------------------------------------
N = 4


def lights_real(board, action):
    _, rr, cc = action.split()
    rr, cc = int(rr), int(cc)
    b = [list(x) for x in board]
    for y, x in ((rr, cc), (rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)):
        if 0 <= y < N and 0 <= x < N:
            b[y][x] = "0" if b[y][x] == "1" else "1"
    return tuple("".join(x) for x in b)


GOOD = '''
def step(board, action):
    parts = action.split()
    r, c = int(parts[1]), int(parts[2])
    b = [list(row) for row in board]
    for y, x in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        if 0 <= y < len(b) and 0 <= x < len(b[0]):
            b[y][x] = '0' if b[y][x] == '1' else '1'
    return [''.join(row) for row in b]

def done(board):
    return all('1' not in row for row in board)

def score(board):
    return -sum(row.count('1') for row in board)
'''
WRONG = GOOD.replace("for y, x in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):", "for y, x in ((r, c),):")
r = random.Random(3)
ACTIONS = [f"click {y} {x}" for y in range(N) for x in range(N)]
board = tuple("0" * N for _ in range(N))
log = []
for _ in range(30):                                          # 30 real inputs, as xgraph + a grid reader would log them
    a = r.choice(ACTIONS)
    nb = lights_real(board, a)
    log.append((board, a, nb))
    board = nb
good, wrong = wm.compile_model(GOOD), wm.compile_model(WRONG)
ok_g, n_g, bad_g = wm.verify(good, log)
ok_w, n_w, bad_w = wm.verify(wrong, log)
assert ok_g == n_g == 30 and not bad_g and ok_w < 30 and bad_w, (ok_g, ok_w)
solved, lens, ms = 0, [], []
for seed in range(20):
    rr = random.Random(seed)
    b = tuple("0" * N for _ in range(N))
    while all("1" not in row for row in b):
        for _ in range(8):
            b = lights_real(b, rr.choice(ACTIONS))           # a scrambled 4x4 puzzle (65,536 boards)
    t0 = time.perf_counter()
    moves, how = wm.plan(good, b, ACTIONS, budget_s=30.0, max_nodes=70000)
    ms.append((time.perf_counter() - t0) * 1000)
    for a in moves:
        b = lights_real(b, a)                                # played on the real game
    solved += how == "done" and all("1" not in row for row in b)
    lens.append(len(moves))
print(f"5. lights-out 4x4: right rule {ok_g}/{n_g} on the log, wrong rule {ok_w}/{n_w} (caught, with "
      f"{len(bad_w)} counterexamples); search solved {solved}/20 real puzzles in {np.mean(lens):.1f} inputs, "
      f"median {np.median(ms):.0f} ms of search each (off the step path)")
assert solved >= 18
try:
    wm.compile_model("import os\ndef step(board, action):\n    return board")
    raise AssertionError("an import got through the sandbox")
except ValueError:
    pass

# ---- 6. whole agent: the veto and the prompt -----------------------------------------------------------------
class Obs:
    frame, program_left_s, image, frames, held = 0, 0.0, b"", [], {}
    info = {"remaining_s": 500.0}


ag = KestrelAgent()
ag.cfg.update(DEFAULTS)
ag.cfg.update(use_xgraph=True, log=False)
ag.g = g = Game({"description": "A puzzle. Score is levels solved.", "controls": "Arrow keys move."}, ag.cfg, (W, H))
g.mode, g.phase = "turns", "play"
g.view = draw(A, rng)
g.sig = np.zeros((16, 16), np.float32)
g.s.update(g.view, None, 3, 0.0, [], (0.0, 0.0), 5)
tt, tools = 0.0, []
out = []
for k in range(3):
    for i in range(3):                                       # the screen is still: the graph reads it
        tt += 0.2
        g.t = tt
        g.xg.observe(draw(A, rng), tt, moving=False)
    Obs.frame += 24
    action = ag._send(Obs, "tap ArrowUp", "coach", time.perf_counter())
    out.append((action.tool, (action.meta or {}).get("why")))
text = ag._coach_text(Obs, "your move")
print(f"6. agent: the same input on an unchanged board -> {out}; prompt lists it: {'changed NOTHING' in text}")
assert out[0][0] == out[1][0] == "sequence" and out[2] == ("skip", "known no-op") and "changed NOTHING" in text
print("all xgraph checks passed")
