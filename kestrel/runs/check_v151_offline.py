"""Why v15 can lose a survival game that v14 wins (lab 7: Off Line 0.114 vs 0.222). CPU only, no model.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_v151_offline.py [--seconds 240] [--seeds 3]

An Off-Line-like game (stay on a scrolling green line, blue heals, orange hurts, score per attempt = frames on the
line) played by the whole agent. The stand-in coach never sends CODE or KERNEL, so the brief-bound field planner
plays every attempt in every arm: any difference comes from what v15 changes UNDER that planner.
Arms: v14 (all v15 switches off); v15 with the coach boxing the player correctly; v15 with the coach's player box on
a blue square (a plausible model mistake on a busy frame); v15 + use_looks_seed_guard (the fix in this package).
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
os.environ["KESTREL_SET"] = "log=false"
from kestrel import act, card as card_mod  # noqa: E402
from kestrel.core import KestrelAgent  # noqa: E402
from gga.protocol import Observation  # noqa: E402

V15 = dict(use_card=True, use_looks=True, use_skills=True, use_code_gate=True, use_judge=True, use_judge_fix2=True,
           use_move_queue=True)
V14 = {k: False for k in V15}


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


class Line:
    """240x240. A white player square at y=190 moved left/right (3 px/frame). A green line winds down the screen
    (scrolls 2 px/frame). Off the line health drains, on it the score counts; orange squares hurt, blue heal."""
    W = H = 240

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.title, self.frame, self.best, self.attempts, self.lens = True, 0, 0, 0, []
        self.phase = self.rng.uniform(0, 6.28, 3)
        self._reset()

    def _reset(self):
        self.scroll, self.hp, self.score, self.x = 0.0, 100.0, 0, 120.0
        self.items = []

    def line_x(self, y):
        s = (self.scroll - y) / 90.0
        p = self.phase
        return 120 + 45 * np.sin(s + p[0]) + 25 * np.sin(0.37 * s + p[1])

    def keys(self, held):
        if self.title:
            if "Space" in held:
                self.title = False
                self.attempts += 1
                self._reset()
            return
        self.x = float(np.clip(self.x + 3.0 * (("ArrowRight" in held) - ("ArrowLeft" in held)), 8, 232))

    def tick(self):
        self.frame += 1
        if self.title:
            return
        self.scroll += 2.0
        if self.rng.random() < 0.03:
            self.items.append([float(self.rng.uniform(15, 225)), -8.0, "bad" if self.rng.random() < 0.6 else "good"])
        for it in self.items:
            it[1] += 2.0
        on = abs(self.x - self.line_x(190)) < 9
        if on:
            self.score += 1
        else:
            self.hp -= 0.8
        keep = []
        for it in self.items:
            if abs(it[0] - self.x) < 10 and abs(it[1] - 190) < 10:
                self.hp += 25 if it[2] == "good" else -40
            elif it[1] < 250:
                keep.append(it)
        self.items = keep
        self.hp = min(100.0, self.hp)
        self.best = max(self.best, self.score)
        if self.hp <= 0:
            self.title = True
            self.lens.append(self.score)

    def render(self):
        a = np.full((self.H, self.W, 3), (20, 20, 30), np.uint8)
        if self.title:
            a[90:150, 50:190] = (200, 200, 200)
            return a
        for y in range(0, self.H, 2):
            x = int(self.line_x(y))
            a[y:y + 2, max(0, x - 5):x + 5] = (40, 200, 60)
        for x, y, kind in self.items:
            a[max(0, int(y) - 5):int(y) + 5, max(0, int(x) - 5):int(x) + 5] = (240, 140, 30) if kind == "bad" else (40, 90, 240)
        x = int(self.x)
        a[184:196, x - 6:x + 6] = (240, 240, 240)
        a[184:187, x - 6:x - 6 + int(12 * max(0.0, self.hp) / 100)] = (10, 10, 10)   # health bar inside the player
        return a

    def box(self, xy, half):
        k = 1000 / self.W
        return (int((xy[0] - half) * k), int((xy[1] - half) * k), int((xy[0] + half) * k), int((xy[1] + half) * k))


class StubCoach:
    """Answers 6 s after it is asked. On the title screen: Space. In play: OBJECTS only (no CODE, no KERNEL)."""
    ready = True

    def __init__(self, game, wrong):
        self.game, self.wrong, self.busy, self.due, self.reply, self.asked, self.system = game, wrong, False, 0, None, 0, ""

    def available(self):
        return True

    def new_game(self, *_a):
        pass

    def ask(self, imgs, text, meta):
        gm = self.game
        self.asked += 1
        if gm.title:
            f = {"STATE": "menu", "MODE": "live", "ACT": "tap Space", "SCORE": "?", "SCORE_NUM": None}
        else:
            good = [it for it in gm.items if it[2] == "good" and 20 < it[1] < 220]
            if self.wrong and good:
                xy = good[0][:2]                       # the model boxed a blue square as the player
            else:
                xy = (gm.x, 190)
            objs = f"player {' '.join(map(str, gm.box(xy, 6)))}"
            bad = [it for it in gm.items if it[2] == "bad"]
            if bad:
                objs += f"; hazard {' '.join(map(str, gm.box(bad[0][:2], 5)))}"
            f = {"STATE": "playing", "MODE": "live", "OBJECTS": objs, "SCORE": str(gm.score),
                 "SCORE_NUM": float(gm.score), "CODE": "none", "KERNEL": "none", "ACT": ""}
        self.reply = {"fields": f, "raw": "", "error": None, "took_s": 6.0, "meta": dict(meta)}
        self.due, self.busy = meta["t"] + 6.0, True
        return True

    def poll(self):
        if self.busy and self.now >= self.due:
            self.busy = False
            return self.reply
        return None


class StubCard:
    def __init__(self, text):
        self.text, self.busy, self._r = text, False, None

    def available(self):
        return True

    def new_game(self):
        self._r = None

    def ask(self, imgs, text, meta):
        self._r = {"fields": {"CARD": card_mod.parse_card(self.text)}, "raw": self.text, "error": None,
                   "took_s": 1.0, "meta": meta}
        return True

    def poll(self):
        r, self._r = self._r, None
        return r


INFO = {"description": "Stay on the green line to preserve health, collect blue healing squares, and avoid orange "
                       "squares. Score is time spent on the line.",
        "controls": "Press Space to start, and again after dying; use the arrow keys to steer.", "width": 240, "height": 240}
CARD = ('{"family":"runner","turn_based":false,"score":{"what":"time on the line","direction":"max","per_attempt":true,'
        '"survival":true},"start":["tap Space"],"restart":["tap Space"],"move":{"left":"ArrowLeft","right":"ArrowRight"},'
        '"objects":["player","line","hazard"]}')


def play(seed, seconds, wrong=False, **over):
    ag = KestrelAgent()
    ag.cfg.update(log=False, use_actor=False, use_score_sensor=False, **over)
    ag.actor = ag.sensor = None
    game = Line(seed)
    stub = StubCoach(game, wrong)
    ag.coach = stub
    ag.carder = StubCard(CARD) if over.get("use_card") else None
    prog, prog_start, la, frames = [], None, {}, deque(maxlen=4)
    me_ok = me_n = 0
    while game.frame < seconds * 20:
        img = game.render()
        frames.append((game.frame / 20, jpeg(img)))
        if game.frame % 4 == 0:
            left = max(0, prog_start + act.frames_of(prog) - game.frame) / 20 if prog_start is not None else 0.0
            stub.now = game.frame / 20
            o = Observation(image=frames[-1][1], elapsed_s=game.frame / 20, info=dict(INFO, remaining_s=seconds),
                            frames=list(frames), held={"keys": [], "buttons": [], "pointer": None},
                            program_left_s=left, last_action=la, frame=game.frame)
            a = ag.step(o, [])
            la = {"tool": a.tool, "ok": True, "frame": game.frame + 4}
            if a.tool == "sequence":
                prog, prog_start = a.params["steps"], game.frame + 4
            if not game.title and ag.g is not None:
                me = ag.g.s._cache.get("me")
                me_n += 1
                me_ok += bool(me is not None and abs(me.x - game.x * 1000 / 240) < 60 and abs(me.y - 792) < 60)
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
    lens = game.lens or [game.score]
    return {"best": game.best, "attempts": game.attempts, "mean": float(np.mean(lens)),
            "me_ok": me_ok / max(1, me_n), "errors": ag.errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ablate", action="store_true", help="v15 minus one part at a time (right box)")
    ap.add_argument("--arm", default=None, help="run only this arm")
    a = ap.parse_args()
    if a.ablate:
        arms = {"v14": (False, V14), "v15": (False, V15),
                "v15 - looks": (False, dict(V15, use_looks=False)), "v15 - card": (False, dict(V15, use_card=False)),
                "v15 + seed guard": (False, dict(V15, use_looks_seed_guard=True)),
                "v15 wrong box": (True, V15), "v15 wrong box + seed guard": (True, dict(V15, use_looks_seed_guard=True)),
                "v15 - judge": (False, dict(V15, use_judge=False, use_judge_fix2=False)),
                "v14 + looks": (False, dict(V14, use_looks=True)), "v14 + card": (False, dict(V14, use_card=True))}
        if a.arm:
            arms = {a.arm: arms[a.arm]}
        for name, (wrong, over) in arms.items():
            rs = [play(s, a.seconds, wrong, **over) for s in range(a.seeds)]
            print(f"{name:14s} best {np.mean([r['best'] for r in rs]):6.1f} mean attempt {np.mean([r['mean'] for r in rs]):6.1f} "
                  f"per seed {[r['best'] for r in rs]}", flush=True)
        return
    arms = {"v14": (False, V14), "v15 right box": (False, V15), "v15 wrong box": (True, V15),
            "v15 wrong box + seed guard": (True, dict(V15, use_looks_seed_guard=True))}
    rows = {}
    for name, (wrong, over) in arms.items():
        rs = [play(s, a.seconds, wrong, **over) for s in range(a.seeds)]
        rows[name] = rs
        print(f"{name:28s} best {np.mean([r['best'] for r in rs]):6.1f}  mean attempt {np.mean([r['mean'] for r in rs]):6.1f}"
              f"  attempts {np.mean([r['attempts'] for r in rs]):5.1f}  player tracked {100 * np.mean([r['me_ok'] for r in rs]):3.0f}%"
              f"  errors {sum(r['errors'] for r in rs)}  per seed best {[r['best'] for r in rs]}")
    v14 = np.mean([r["best"] for r in rows["v14"]])
    wrong = np.mean([r["best"] for r in rows["v15 wrong box"]])
    guard = np.mean([r["best"] for r in rows["v15 wrong box + seed guard"]])
    print(f"L1 looks seed hijacks the planner's player: {'CONFIRMED' if wrong < 0.8 * v14 else 'not reproduced'} "
          f"(best {wrong:.0f} vs v14 {v14:.0f}); with use_looks_seed_guard {guard:.0f} "
          f"({'fixed' if guard >= 0.9 * v14 else 'NOT fixed'})")


if __name__ == "__main__":
    main()
