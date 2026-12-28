"""Checks for the v15 architecture switches, CPU only, no model, no browser.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_v15.py

1. card: parse_card reads clean, messy and broken replies; a flappy brief's card opens the jump prompt line, sets
   survival, start inputs and the judge's mode (use_card + use_tactic_gate).
2. judge (unit): per-attempt marks, misread filter (the lab 6 T-Rex "gained 600155" case), rate marks, record run.
3. judge (agent): a worse new controller is tried, then the better one comes back and the coach is told.
4. code gate: a controller that crashes on recent frames is rejected by the dry run; a young error-free controller
   is not replaced by the next CODE.
5. skills: toward / away / steer / aim / both give command lines the harness accepts.
6. prompt: every new switch off = the v14 prompt; on = its lines.
7. whole agent, all switches on, on a real-time collect-and-dodge game with restarts: a stand-in coach answers
   with OBJECTS and skill CODE; no step errors, looks taught, judge has marks, coins collected.
"""
from __future__ import annotations

import io
import math
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
os.environ["KESTREL_SET"] = "log=false"
from kestrel import act, card as card_mod, coach as C  # noqa: E402
from kestrel.cfg import DEFAULTS  # noqa: E402
from kestrel.core import KestrelAgent  # noqa: E402
from kestrel.judge import Judge  # noqa: E402
from kestrel.kernels import CodeController, S  # noqa: E402
from kestrel.looks import Looks  # noqa: E402

from gga.protocol import Observation  # noqa: E402

V15 = dict(use_looks=True, use_card=True, use_judge=True, use_code_gate=True, use_skills=True, use_move_queue=True)


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def agent(**over):
    ag = KestrelAgent()
    ag.cfg.update(log=False, use_actor=False, use_score_sensor=False, **over)
    ag.actor = ag.sensor = None
    return ag


def obs_for(img, t, info, frame=None, la=None, frames=None):
    return Observation(image=jpeg(img), elapsed_s=t, info=info, frames=frames or [(t, jpeg(img))],
                       held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0,
                       last_action=la or {}, frame=frame if frame is not None else int(t * 20))


# ------------------------------------------------------------------ 1. card
c = card_mod.parse_card('```json\n{"family":"Flappy","turn_based":false,"score":{"what":"pipes passed","direction":"max",'
                        '"per_attempt":true,"survival":false},"start":["tap Space","jump!"],"restart":["tap Space"],'
                        '"move":{},"action":["Space"],"mouse":"none","objects":["Bird","pipe","pipe"],"avoid":["pipe"],'
                        '"collect":[],"tactic":"flap to stay in the gap",}\n```')
assert c and c["family"] == "flappy" and c["start"] == ["tap Space"] and c["objects"] == ["bird", "pipe"], c
assert card_mod.parse_card("no json here") is None and card_mod.parse_card("{broken") is None
c2 = card_mod.parse_card("{'family': 'racing', 'score': {'direction': 'minimum', 'per_attempt': 'yes'}}")
assert c2 and c2["score"]["direction"] == "min" and c2["score"]["per_attempt"] is None
print("1a. parse_card: clean/messy/broken replies;", card_mod.summary(c))


class StubCard:
    def __init__(self, text):
        self.text, self.busy, self.asked, self._r = text, False, 0, None

    def available(self):
        return True

    def new_game(self):
        self._r = None

    def ask(self, imgs, text, meta):
        self.asked += 1
        self._r = {"fields": {"CARD": card_mod.parse_card(self.text)}, "raw": self.text, "error": None,
                   "took_s": 1.0, "meta": meta}
        return True

    def poll(self):
        r, self._r = self._r, None
        return r


ag = agent(**V15, use_tactic_gate=True, use_wide_gate=False)   # v14's wider word list also fixes this brief
ag.coach = C.Coach(ag.cfg)
flappy = {"description": "Tap to fly through the gaps between pipes.", "controls": "Click or press a key.",
          "width": 240, "height": 160}
ag.carder = StubCard('{"family":"flappy","score":{"what":"pipes","direction":"max","per_attempt":true,"survival":false},'
                     '"start":["tap Space"],"objects":["bird","pipe"]}')
img0 = np.full((160, 240, 3), 30, np.uint8)
o = obs_for(img0, 0.0, flappy)
ag._new_game(o, [])
ag.coach.new_game(flappy["description"] + " " + flappy["controls"])
assert C._JUMP_LINE not in ag.coach.system, "the regex gate misses this brief (bug H21)"
ag.g.t = 0.2
ag._card_tick(o)
assert ag.g.card["family"] == "flappy" and C._JUMP_LINE in ag.coach.system
assert "tap Space" in ag.g.start_list[:2] and ag.g.judge.per_attempt is True
print("1b. card on 'Tap to fly through the gaps between pipes.': jump line offered, start 'tap Space' first, judge per attempt")

# ------------------------------------------------------------------ 2. judge, unit
j = Judge()
j.play(0, "A")
for t, v in enumerate([0, 10, 20, 35, 50]):
    j.reading(t, v)
j.attempt_over(5)
assert j.mode() == "rate", "one game-over screen does not decide the mode"
j.play(6, "B")
for t, v in zip(range(6, 12), [0, 30, 60, 90, 120, 130]):
    j.reading(t, v)
j.attempt_over(12)
assert j.mode() == "attempt" and j.mark("B", 12) == 130 and j.mark("A", 12) == 50 and j.best(12) == "B"
# equal-count verdicts: a 1.5x better challenger with 2 attempts against an incumbent with 5
import random  # noqa: E402
rng = random.Random(1)
kept = {1.5: 0, 0.67: 0}
for ratio in kept:
    for _ in range(2000):
        jj = Judge(per_attempt=True)
        tt = 0.0
        for key, n, mean in (("A", 5, 100.0), ("B", 2, 100.0 * ratio)):
            jj.play(tt, key)
            for _a in range(n):
                peak = rng.expovariate(1 / mean)
                for frac in (0.5, 1.0):
                    tt += 1.0
                    jj.reading(tt, max(1.0, peak * frac))
                tt += 1.0
                jj.attempt_over(tt)
        kept[ratio] += not jj.worse_arm("B", "A", tt, 0.9)
print(f"   judge verdicts: 1.5x better challenger kept {kept[1.5] / 2000:.0%}, 0.67x one kept {kept[0.67] / 2000:.0%}")
assert kept[1.5] / 2000 >= 0.55 and kept[0.67] / 2000 <= 0.5
jt = Judge()
jt.play(0, "kernel")
for t, v in enumerate([14, 35, 205, 13500054, 54, 65, 35, 14, 37, 205, 35]):
    jt.reading(t, v)
assert max(v for _, v in jt.vals) <= 205 and jt.arms["kernel"]["best"] <= 205, jt.vals   # 13500054 never counts
jr = Judge(per_attempt=False)
jr.play(0, "A")
for t in range(0, 31, 2):
    jr.reading(t, 100 + 10 * t)
assert abs(jr.mark("A", 30) - 600.0) < 50, jr.mark("A", 30)
jrr = Judge(per_attempt=True)
jrr.play(0, "A")
for t, v in enumerate([5, 10, 15]):
    jrr.reading(t, v)
jrr.attempt_over(3)
for t, v in zip(range(4, 8), [5, 10, 20, 30]):
    jrr.reading(t, v)
assert jrr.record_run()
print(f"2. judge: attempt marks A 50 / B 130; misread 13500054 held back (best {jt.arms['kernel']['best']:g}); "
      f"rate {jr.mark('A', 30):.0f}/min; record run")

# ------------------------------------------------------------------ 3. judge in the agent
ag = agent(use_judge=True)
info = {"description": "Collect coins. Score is coins collected.", "controls": "Arrow keys move.", "width": 240,
        "height": 160}
o = obs_for(img0, 0.0, info)
ag._new_game(o, [])
ag._step(o, [], 0)
g = ag.g
A = CodeController("def control(s):\n    return 'hold ArrowLeft'")
B = CodeController("def control(s):\n    return 'hold ArrowRight'")
ag._offer(A)
assert g.ctl is A and g.judge_trial is None
for k in range(60):
    g.t = 1.0 + k
    g.scores.append((g.t, 10.0 * k))
    ag._judge_tick()
ag._offer(B)
assert g.ctl is B and g.judge_trial is not None
for k in range(45):
    g.t = 61.0 + k
    g.scores.append((g.t, 600.0 + k))
    ag._judge_tick()
assert g.ctl is A and "did worse" in g.hold_note, (g.ctl, g.hold_note)
rep = g.judge.report(g.t, lambda k: k[:9])
print(f"3. judge in the agent: B tried for 40 s, A came back; coach told. {rep}")

# ------------------------------------------------------------------ 4. code gate
ag = agent(use_code_gate=True)
o = obs_for(img0, 0.0, info)
ag._new_game(o, [])
ag._step(o, [], 0)
g = ag.g
red = img0.copy()
red[40:60, 40:60] = (220, 40, 40)
for k in range(6):
    v = red if k % 2 == 0 else img0
    g.rec.append((k * 0.4, v, None, 3, [], (0.0, 0.0), 5, (0.0, 0.0), None))
crashy = "def control(s):\n    r = s.find('red')\n    if r:\n        return r[5].x\n    return 'hold ArrowLeft'"
assert ag._try(lambda: CodeController(crashy), "code") is None and "dry run" in g.ctl_error, g.ctl_error
ok = ag._try(lambda: CodeController("def control(s):\n    return 'hold ArrowLeft'"), "code")
assert ok is not None
ag._install(ok, "coach")


class OneReply:
    def __init__(self, fields):
        self.r = {"fields": fields, "raw": "", "error": None, "took_s": 1.0,
                  "meta": {"t": g.t, "why": "routine", "sig": g.sig, "game": ag.games}}
        self.busy = False

    def poll(self):
        r, self.r = self.r, None
        return r

    def available(self):
        return False


g.t += 5.0
g.ctl_log = ["hold ArrowLeft"] * 6              # it has been playing (an idle one would not be protected)
ag.coach = OneReply({"STATE": "playing", "MODE": "live", "CODE": "def control(s):\n    return 'hold ArrowRight'"})
ag._poll_coach(o)
assert g.ctl is ok and "gets 30 s" in g.hold_note
print("4. code gate: crash on recent frames rejected (", g.ctl_error[:70], "...); young controller kept")

# ------------------------------------------------------------------ 5. skills
s = S()
s.keys = {"left": "a", "right": "d", "up": "w", "down": "s"}
lk = Looks()
v = img0.copy()
v[70:90, 100:120] = (60, 200, 80)
v[20:35, 200:215] = (220, 40, 40)
lk.frame(v, 0.0)
lk.teach("player", (416, 437, 500, 562), v, 0.0)
s.looks = lk
s.update(v, None, 3, 0.0, [], (0.0, 0.0), 0)
assert s.toward((900, 500)) == "hold d" and s.toward((100, 100)) == "hold a+w"
assert s.away([(450, 400)], radius=300) == "hold s" and s.away([(0, 0)], radius=50) == ""
assert s.steer((900, 500), [(450, 400)], 300) == "hold s" and s.steer((900, 500), [], 300) == "hold d"
assert s.aim((875, 180)) == "hold Mouse 875 180"
both = s.both(s.toward((900, 500)), s.aim((875, 180)))
assert both == "hold d+Mouse 875 180" and act.parse(both), both
assert S.both("hold ArrowLeft", "hold ArrowRight+Space", "tap Space") == "hold ArrowLeft+Space; tap Space"
for cmd in (both, s.toward((100, 100), extra="Space")):
    steps, _ = act.compile_ops(act.parse(cmd), act.Mapper(240, 160))
    assert steps, cmd
sm = S()
sm.mouse, sm.looks = True, lk
sm.update(v, None, 3, 0.0, [], (0.0, 0.0), 0)
assert sm.toward((900, 500)) == "move 900 500" and S().toward((900, 500)) == ""
print("5. skills:", s.toward((100, 100)), "|", s.away([(450, 400)], radius=300), "|", both, "| mouse game:",
      sm.toward((900, 500)))

# ------------------------------------------------------------------ 5b. card turn-based needs the screen to agree
for moving in (True, False):
    ag = agent(use_card=True)
    o = obs_for(img0, 0.0, info)
    ag._new_game(o, [])
    ag.carder = StubCard('{"family":"puzzle","turn_based":true,"score":{"direction":"max"}}')
    for k in range(150):
        frame = img0.copy()
        if moving:
            frame[(k * 3) % 150:(k * 3) % 150 + 8, 100:110] = (200, 200, 60)   # something falls all the time
        o = obs_for(frame, 0.2 * k, info, frame=4 * k)
        ag._step(o, [], 0)
        g = ag.g
        g.phase = "play"
    if moving:
        assert not g.brief.turn_based, "a real-time game must not be switched to turns by the card"
    else:
        assert g.brief.turn_based, "a still game: the card's turn-based is confirmed"
print("5b. card turn-based: not taken for a moving game; confirmed for a still one")

# ------------------------------------------------------------------ 6. prompt
base = C.build_system(dict(DEFAULTS))
on = C.build_system(dict(DEFAULTS, **V15))
assert "SKILLS" not in base and "OBJECTS:" not in base and "SKILLS" in on and "OBJECTS:" in on
assert C.build_system(dict(DEFAULTS, use_card=True, use_judge=True, use_code_gate=True)) == base
print("6. prompt: switches off = v14 prompt; on = OBJECTS + s.see/s.all + SKILLS")


# ------------------------------------------------------------------ 7. whole agent on a real-time game
class Dodge:
    """240x160. Green player moved by held arrow keys (3 px/frame); yellow coins (+1); red enemies bounce;
    touching one ends the attempt: a title screen until Space. Score per attempt = coins."""

    def __init__(self, seed=2):
        self.rng = np.random.default_rng(seed)
        self.title, self.frame, self.best, self.attempts = True, 0, 0, 0
        self._reset()

    def _reset(self):
        self.p = np.array([120.0, 120.0])
        self.coins = [self.rng.uniform([10, 10], [230, 150]) for _ in range(3)]
        self.foes = [(self.rng.uniform([10, 10], [230, 60]), self.rng.choice([-1.5, 1.5], 2)) for _ in range(3)]
        self.score = 0

    def keys(self, held):
        if self.title:
            if "Space" in held:
                self.title = False
                self.attempts += 1
                self._reset()
            return
        d = np.array([("ArrowRight" in held) - ("ArrowLeft" in held), ("ArrowDown" in held) - ("ArrowUp" in held)], float)
        self.p = np.clip(self.p + 3.0 * d, 6, [234, 154])

    def tick(self):
        self.frame += 1
        if self.title:
            return
        for i, (q, v) in enumerate(self.foes):
            q = q + v
            v = np.where((q < 5) | (q > [235, 155]), -v, v)
            self.foes[i] = (np.clip(q, 5, [235, 155]), v)
            if np.abs(q - self.p).max() < 10:
                self.title = True
                self.best = max(self.best, self.score)
        for i, cc in enumerate(self.coins):
            if np.abs(cc - self.p).max() < 9:
                self.score += 1
                self.best = max(self.best, self.score)
                self.coins[i] = self.rng.uniform([10, 10], [230, 150])

    def render(self):
        a = np.full((160, 240, 3), (30, 30, 50), np.uint8)
        if self.title:
            a[60:100, 60:180] = (200, 200, 200)
            return a
        for cc in self.coins:
            a[int(cc[1]) - 4:int(cc[1]) + 4, int(cc[0]) - 4:int(cc[0]) + 4] = (240, 220, 40)
        for q, _ in self.foes:
            a[int(q[1]) - 5:int(q[1]) + 5, int(q[0]) - 5:int(q[0]) + 5] = (220, 40, 40)
        a[int(self.p[1]) - 6:int(self.p[1]) + 6, int(self.p[0]) - 6:int(self.p[0]) + 6] = (60, 200, 80)
        return a

    def box(self, xy, half, area=None):
        x0, y0, x1, y1 = area or (0, 0, 240, 160)          # the game area the coach is shown (view pixels)
        sx, sy = 1000 / max(1, x1 - x0), 1000 / max(1, y1 - y0)
        return (int((xy[0] - half - x0) * sx), int((xy[1] - half - y0) * sy),
                int((xy[0] + half - x0) * sx), int((xy[1] + half - y0) * sy))


SKILL_CODE = ("def control(s):\n    t = s.nearest(s.all('coin'), s.me()) if s.me() else None\n"
              "    return s.steer(t, s.all('enemy'), 150) or 'hold ArrowLeft'")


class StubCoach:
    """Replies 4 s of game time after it is asked: on the title screen Space; in play OBJECTS (boxes from the
    true game state at the time it was asked) and the skill controller."""
    ready = True

    def __init__(self, game):
        self.game, self.busy, self.due, self.reply, self.asked, self.texts, self.system = game, False, 0, None, 0, [], ""

    def available(self):
        return True

    def new_game(self, *_a):
        pass

    def ask(self, imgs, text, meta):
        gm = self.game
        self.asked += 1
        self.texts.append(text)
        if gm.title:
            f = {"STATE": "menu", "MODE": "live", "ACT": "tap Space", "SCORE": "?", "SCORE_NUM": None}
        else:
            area = self.agent.g.box_view
            objs = "; ".join([f"player {' '.join(map(str, gm.box(gm.p, 6, area)))}",
                              f"coin {' '.join(map(str, gm.box(gm.coins[0], 4, area)))}",
                              f"enemy {' '.join(map(str, gm.box(gm.foes[0][0], 5, area)))}"])
            f = {"STATE": "playing", "MODE": "live", "OBJECTS": objs, "SCORE": str(gm.score),
                 "SCORE_NUM": float(gm.score), "CODE": SKILL_CODE if self.asked % 3 else "keep", "KERNEL": "none"}
        self.reply = {"fields": f, "raw": "", "error": None, "took_s": 4.0, "meta": dict(meta)}
        self.due, self.busy = meta["t"] + 4.0, True
        return True

    def poll(self):
        if self.busy and self.now >= self.due:
            self.busy = False
            return self.reply
        return None


def play(seconds=150.0, **over):
    ag = agent(**over)
    game = Dodge()
    stub = StubCoach(game)
    stub.agent = ag
    ag.coach = stub
    ag.carder = StubCard('{"family":"dodge","score":{"what":"coins","direction":"max","per_attempt":true},'
                         '"start":["tap Space"],"restart":["tap Space"],"objects":["player","coin","enemy"]}') \
        if over.get("use_card") else None
    info = {"description": "Collect the yellow coins and avoid the red enemies. Score is coins collected.",
            "controls": "Press Space to start and again after dying; arrow keys move.", "width": 240, "height": 160}
    prog, prog_start, la, frames = [], None, {}, deque(maxlen=4)
    while game.frame < seconds * 20:
        img = game.render()
        frames.append((game.frame / 20, jpeg(img)))
        if game.frame % 4 == 0:
            left = max(0, prog_start + act.frames_of(prog) - game.frame) / 20 if prog_start is not None else 0.0
            stub.now = game.frame / 20
            o = Observation(image=frames[-1][1], elapsed_s=game.frame / 20, info=dict(info, remaining_s=seconds),
                            frames=list(frames), held={"keys": [], "buttons": [], "pointer": None},
                            program_left_s=left, last_action=la, frame=game.frame)
            a = ag.step(o, [])
            la = {"tool": a.tool, "ok": True, "frame": game.frame + 4}
            if a.tool == "sequence":
                prog, prog_start = a.params["steps"], game.frame + 4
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


game, stub, ag = play(**V15)
g = ag.g
print(f"7. all on: best {game.best} coins, {game.attempts} attempts, coach asked {stub.asked}, step errors {ag.errors}; "
      f"card {g.card and g.card['family']}; looks {g.looks.summary()}; judge: "
      f"{g.judge.report(g.t, lambda k: k[:9]) or '-'}")
assert ag.errors == 0 and g.card is not None and g.looks.kinds and game.best >= 1
assert any("MEASURED RESULTS" in t or "OBJECT TRACKER" in t for t in stub.texts)
print("all v15 checks passed")
