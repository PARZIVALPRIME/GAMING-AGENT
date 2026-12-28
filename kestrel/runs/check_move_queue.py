"""Checks for cfg use_move_queue (turnq.MoveQueue), CPU only, no model, no browser.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_move_queue.py

1. split_moves reads ACT lines as single moves.
2. The prompt is v13's word for word with the switch off, and carries the queue line with it on.
3. Unit: on a simulated grid game whose steps animate for 300 ms and ignore presses meanwhile (the Blarglike
   rule), a 6-move plan sent as one timed program lands about half its presses; the queue lands all six.
4. Unit: a wall stops the queue after one retry, with a report; a new screen stops it; constant background
   animation does not stall it.
5. Whole agent (KestrelAgent.step on JPEG frames, harness timing: a reply takes effect at the next grid point,
   skip keeps the program): a stand-in coach that sees the board and answers in 5 s of game time with the
   shortest route (up to 8 taps) to a goal tile. Goals reached in 180 s, switch off vs on.
"""
from __future__ import annotations

import io
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
from kestrel import act, coach as C, vis                       # noqa: E402
from kestrel.cfg import DEFAULTS                               # noqa: E402
from kestrel.core import KestrelAgent                          # noqa: E402
from kestrel.turnq import MoveQueue, split_moves               # noqa: E402

DIRS = {"ArrowUp": (-1, 0), "ArrowDown": (1, 0), "ArrowLeft": (0, -1), "ArrowRight": (0, 1)}


# ------------------------------------------------------------------ a small grid game, frame by frame
class Grid:
    """12 x 8 tiles of 20 px. A press starts a 6-frame (300 ms) slide; presses during a slide are ignored;
    a press into a wall changes nothing. Reaching the goal scores and moves the goal."""
    TILE, COLS, ROWS, ANIM = 20, 12, 8, 6

    def __init__(self, seed=1, ambient=False, title=False):
        self.rng = np.random.default_rng(seed)
        self.walls = set()
        for _ in range(10):
            self.walls.add((int(self.rng.integers(1, self.ROWS - 1)), int(self.rng.integers(1, self.COLS - 1))))
        self.pos = (0, 0)
        self.walls.discard(self.pos)
        self.goal = self._free()
        self.anim = 0
        self.src = self.pos
        self.score = 0
        self.accepted = 0
        self.ignored = 0
        self.ambient = ambient
        self.title = title
        self.frame = 0
        self.down: set[str] = set()

    def _free(self):
        while True:
            p = (int(self.rng.integers(0, self.ROWS)), int(self.rng.integers(0, self.COLS)))
            if p not in self.walls and p != self.pos:
                return p

    def keys(self, held: set[str]):
        for k in held - self.down:                    # key-down edges
            if self.title:
                self.title = False
                continue
            d = DIRS.get(k)
            if d is None:
                continue
            if self.anim > 0:
                self.ignored += 1
                continue
            r, c = self.pos[0] + d[0], self.pos[1] + d[1]
            if 0 <= r < self.ROWS and 0 <= c < self.COLS and (r, c) not in self.walls:
                self.src, self.pos, self.anim = self.pos, (r, c), self.ANIM
                self.accepted += 1
        self.down = set(held)

    def tick(self):
        self.frame += 1
        if self.anim > 0:
            self.anim -= 1
            if self.anim == 0 and self.pos == self.goal:
                self.score += 1
                self.goal = self._free()

    def render(self) -> np.ndarray:
        T = self.TILE
        img = np.full((self.ROWS * T, self.COLS * T, 3), 25, np.uint8)
        if self.title:
            img[40:120, 40:200] = (200, 200, 60)
            return img
        for (r, c) in self.walls:
            img[r * T:(r + 1) * T, c * T:(c + 1) * T] = (120, 120, 120)
        gr, gc = self.goal
        img[gr * T + 4:(gr + 1) * T - 4, gc * T + 4:(gc + 1) * T - 4] = (60, 200, 60)
        f = self.anim / self.ANIM
        y = (self.pos[0] * (1 - f) + self.src[0] * f) * T
        x = (self.pos[1] * (1 - f) + self.src[1] * f) * T
        img[int(y) + 2:int(y) + T - 2, int(x) + 2:int(x) + T - 2] = (240, 140, 30)
        if self.ambient and (self.frame // 2) % 2:
            img[0:30, 200:240] = (90, 30, 90)               # a blinking HUD corner: 0.03 of the screen
        return img

    def route(self, limit=8) -> list[str]:
        """Shortest route to the goal (what a coach reading the screenshot would plan)."""
        prev = {self.pos: None}
        q = deque([self.pos])
        while q:
            p = q.popleft()
            if p == self.goal:
                break
            for k, (dr, dc) in DIRS.items():
                n = (p[0] + dr, p[1] + dc)
                if 0 <= n[0] < self.ROWS and 0 <= n[1] < self.COLS and n not in self.walls and n not in prev:
                    prev[n] = (p, k)
                    q.append(n)
        if self.goal not in prev:
            return []
        out, p = [], self.goal
        while prev[p] is not None:
            p, k = prev[p]
            out.append(k)
        return out[::-1][:limit]


def jpeg(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def presses(steps):
    """(frame offset, key) of every key-down edge in a compiled program."""
    out, f, held = [], 0, set()
    for st in steps:
        ks = set(st.get("keys", []))
        out += [(f, k) for k in ks - held]
        held = ks
        f += int(st.get("duration_frames", 0))
    return out


# ------------------------------------------------------------------ 1. split_moves
assert split_moves("tap ArrowUp 3; wait 300; click 10 20") == ["tap ArrowUp"] * 3 + ["click 10 20"]
assert split_moves("tap ArrowLeft") == ["tap ArrowLeft"]
assert split_moves("tap Up; ; nonsense; tap Down") == ["tap Up", "tap Down"]
assert len(split_moves("tap ArrowUp 20", 8)) == 8
print("1. split_moves: 4 cases")

# ------------------------------------------------------------------ 2. prompt parity
off = dict(DEFAULTS)
on = dict(DEFAULTS, use_move_queue=True)
assert C._TURNS_V13 in C.build_system(off) and C._TURNS_QUEUE not in C.build_system(off)
assert C._TURNS_QUEUE in C.build_system(on) and C._TURNS_V13 not in C.build_system(on)
assert C.build_system(dict(DEFAULTS)) == C.build_system(dict(DEFAULTS, mq_max_moves=3))
print("2. prompt: v13 turn line with the switch off, queue line with it on")


# ------------------------------------------------------------------ 3./4. unit runs of the queue
def run_queue(game: Grid, plan: list[str], lag=4, limit_s=20.0):
    """Harness timing at 20 fps, a grid point every 4 frames; a reply takes effect `lag` frames later."""
    q = MoveQueue([f"tap {k}" for k in plan], DEFAULTS)
    prog, prog_start = [], None
    prev_view = view = game.render()
    while game.frame < limit_s * 20:
        if game.frame % 4 == 0:
            view = game.render()
            delta = vis.change(view, prev_view)
            prev_view = view
            running = prog_start is not None and game.frame < prog_start + act.frames_of(prog)
            if not running:
                cmd = q.step(game.frame / 20, view, vis.sig(view), delta, lag)
                if cmd is None:
                    break
                if cmd:
                    prog, _ = act.compile_ops(act.parse(cmd), act.Mapper(240, 160))
                    prog_start = game.frame + lag
        held = set()
        if prog_start is not None:
            f = game.frame - prog_start
            acc = 0
            for st in prog:
                d = int(st.get("duration_frames", 0))
                if acc <= f < acc + max(1, d):
                    held = set(st.get("keys", []))
                    break
                acc += d
        game.keys(held)
        game.tick()
    return q


plan = ["ArrowRight", "ArrowRight", "ArrowDown", "ArrowDown", "ArrowRight", "ArrowDown"]
g0 = Grid(seed=3)
g0.walls.clear()
steps, _ = act.compile_ops(act.parse("; ".join(f"tap {k}" for k in plan)), act.Mapper(240, 160))
for f in range(act.frames_of(steps) + 20):
    g0.keys({k for off_, k in presses(steps) if off_ <= f < off_ + 2})
    g0.tick()
g1 = Grid(seed=3)
g1.walls.clear()
q = run_queue(g1, plan)
print(f"3. 6-move plan, 300 ms animation: one timed program lands {g0.accepted}/6 (ignored {g0.ignored}); "
      f"the queue lands {g1.accepted}/6 in {(g1.frame) / 20:.1f} s. Report: {q.report()}")
assert g0.accepted <= 4 and g1.accepted == 6 and g1.pos == (3, 3)

gw = Grid(seed=3)
gw.walls = {(0, 2)}
q = run_queue(gw, ["ArrowRight", "ArrowRight", "ArrowRight"])
print(f"4a. wall: {q.report()}")
assert gw.accepted == 1 and "changed nothing" in q.report()

ga = Grid(seed=3, ambient=True)
ga.walls.clear()
q = run_queue(ga, plan)
print(f"4b. blinking HUD: {ga.accepted}/6 in {ga.frame / 20:.1f} s. {q.report()}")
assert ga.accepted == 6

gs = Grid(seed=3)
gs.walls.clear()
gs.goal = (0, 1)                                    # reached by the first move: the game shows a new screen


def new_screen(orig=gs.render):
    a = orig()
    if gs.score:
        a[:] = (230, 230, 230)
    return a


gs.render = new_screen
q = run_queue(gs, plan)
print(f"4c. new screen after move 1: {q.report()}")
assert len(q.made) == 1 and "changed a lot" in q.report()


# ------------------------------------------------------------------ 5. whole agent
class StubCoach:
    """Answers `delay_s` of game time after it is asked, with the shortest route to the goal from where the
    player is when it is asked (the screenshot it was given)."""
    ready = True

    def __init__(self, game: Grid, delay_s=5.0, limit=8):
        self.game, self.delay, self.limit = game, delay_s, limit
        self.busy, self.due, self.reply, self.texts, self.asked = False, None, None, [], 0

    def available(self):
        return True

    def new_game(self, *_a):
        pass

    def ask(self, imgs, text, meta):
        self.asked += 1
        self.texts.append(text)
        route = self.game.route(self.limit)
        state = "menu" if self.game.title else "playing"
        actline = "tap Space" if self.game.title else "; ".join(f"tap {k}" for k in route) or "wait 200"
        self.reply = {"fields": {"STATE": state, "MODE": "turns", "ACT": actline, "SCORE_NUM": None,
                                 "SCORE": str(self.game.score)},
                      "raw": "", "error": None, "took_s": self.delay, "meta": dict(meta)}
        self.due = meta["t"] + self.delay
        self.busy = True
        return True

    def poll(self):
        if self.busy and self.now >= self.due:
            self.busy = False
            return self.reply
        return None


def play(use_queue: bool, seconds=180.0, seed=5):
    import os
    os.environ["KESTREL_SET"] = f"use_move_queue={'true' if use_queue else 'false'},log=false"
    ag = KestrelAgent()
    ag.cfg.update(use_move_queue=use_queue, log=False, use_actor=False, use_score_sensor=False)
    ag.actor = ag.sensor = None
    game = Grid(seed=seed, title=True)
    stub = StubCoach(game)
    ag.coach = stub
    info = {"description": "Walk the orange square to the green goals. Score is the number of goals reached.",
            "controls": "Press any key to begin; use the arrow keys for one grid step per press (presses made "
                        "while a step is still animating are ignored).",
            "width": 240, "height": 160, "fps": 20, "grid_frames": 4}
    from gga.protocol import Observation
    prog, prog_start, la, last_frames = [], None, {}, deque(maxlen=4)
    sent = 0
    while game.frame < seconds * 20:
        img = game.render()
        last_frames.append((game.frame / 20, jpeg(img)))
        if game.frame % 4 == 0:
            left = 0.0
            if prog_start is not None:
                left = max(0, prog_start + act.frames_of(prog) - game.frame) / 20
            stub.now = game.frame / 20
            obs = Observation(image=last_frames[-1][1], elapsed_s=game.frame / 20,
                              info=dict(info, remaining_s=seconds - game.frame / 20),
                              frames=list(last_frames), held={"keys": [], "buttons": [], "pointer": None},
                              program_left_s=left, last_action=la, frame=game.frame)
            a = ag.step(obs, [])
            la = {"tool": a.tool, "ok": True}
            if a.tool == "sequence":
                prog, prog_start = a.params["steps"], game.frame + 4      # next grid point
                sent += 1
        held = set()
        if prog_start is not None and game.frame >= prog_start:
            f, acc = game.frame - prog_start, 0
            for st in prog:
                d = int(st.get("duration_frames", 0))
                if acc <= f < acc + max(1, d) or (d == 0 and st is prog[-1] and f >= acc):
                    held = set(st.get("keys", []))
                    break
                acc += d
        game.keys(held)
        game.tick()
    return game, stub, ag


for on_ in (False, True):
    game, stub, ag = play(on_)
    extra = f"; queue {ag.g.mq_stats}" if on_ else ""
    print(f"5. queue {'on ' if on_ else 'off'}: goals {game.score}, presses landed {game.accepted}, ignored "
          f"{game.ignored}, coach asked {stub.asked} times{extra}")
    if on_:
        on_score = game.score
        assert any("YOUR LAST MOVE LIST" in t for t in stub.texts), "the coach is told how its plan went"
    else:
        off_score = game.score
assert on_score > off_score, (on_score, off_score)
print(f"all move-queue checks passed (goals {off_score} -> {on_score})")
