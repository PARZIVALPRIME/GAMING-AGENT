"""Red-team checks for v15, CPU only. Each check reproduces one suspected failure and prints CONFIRMED or not.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_v15_breaks.py

A check that prints CONFIRMED is a bug or a design hole in the current code; after the fix it should print
'fixed'. Nothing here needs the model or a browser.
"""
from __future__ import annotations

import io
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
os.environ["KESTREL_SET"] = "log=false"
from kestrel import act  # noqa: E402
from kestrel.core import KestrelAgent  # noqa: E402
from kestrel.judge import Judge  # noqa: E402
from kestrel.kernels import CodeController, S  # noqa: E402
from kestrel.looks import Looks, parse_objects  # noqa: E402
from gga.protocol import Observation  # noqa: E402

RESULTS = []


def report(tag, confirmed, detail):
    RESULTS.append((tag, confirmed))
    print(f"{tag}: {'CONFIRMED' if confirmed else 'not reproduced / fixed'} - {detail}")


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def agent(**over):
    ag = KestrelAgent()
    ag.cfg.update(log=False, use_actor=False, use_score_sensor=False, **over)
    ag.actor = ag.sensor = None
    return ag


def obs_for(img, t, info):
    return Observation(image=jpeg(img), elapsed_s=t, info=info, frames=[(t, jpeg(img))],
                       held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0,
                       last_action={}, frame=int(t * 20))


IMG0 = np.full((160, 240, 3), 30, np.uint8)
INFO = {"description": "Collect coins. Score is coins collected.", "controls": "Arrow keys move.",
        "width": 240, "height": 160}


def fresh(**over):
    ag = agent(**over)
    o = obs_for(IMG0, 0.0, INFO)
    ag._new_game(o, [])
    ag._step(o, [], 0)
    return ag, ag.g


def code(src_key):
    return CodeController(f"def control(s):\n    return 'hold {src_key}'")


# ---------------------------------------------------------------- J1 late credit
# _poll_coach appends the coach's SCORE (taken from the screenshot at meta t) to g.scores, then _offer installs the
# new controller from the SAME reply; _judge_tick then credits that old reading to the NEW arm (Judge.reading uses
# self.key, not the arm that played at t).
ag, g = fresh(use_judge=True)
A, B = code("ArrowLeft"), code("ArrowRight")
ag._offer(A)
for k in range(30):
    g.t = 1.0 + k
    ag._judge_tick()
shot_t = g.t - 15.0                     # the reply's screenshot is 15 s old (coach latency)
g.t += 0.2
g.scores.append((shot_t, 480.0))       # what A reached, read from the old screenshot
ag._offer(B)                           # installed from the same reply
ag._judge_tick()
b = g.judge.arms.get(ag._key_of(B), {})
report("J1 late credit", b.get("n", 0) >= 1 and b.get("best") == 480.0,
       f"reading taken at t={shot_t:.0f} while A played is credited to B: B best={b.get('best')}, n={b.get('n')}")

# ---------------------------------------------------------------- J2 first reading is a misread
j = Judge(per_attempt=True)
j.play(0, "A")
for t, v in enumerate([600155, 14, 15, 30, 45, 60]):
    j.reading(float(t), float(v))
report("J2 first-reading misread", j.arms["A"]["best"] >= 600155,
       f"misread as the very first reading is never filtered (no median yet): A best={j.arms['A']['best']:g}")

# ---------------------------------------------------------------- J3 small scores are never filtered
j = Judge(per_attempt=True)
j.play(0, "A")
for t, v in enumerate([3, 4, 5, 50, 5, 6]):
    j.reading(float(t), float(v))
report("J3 small-score misread", j.arms["A"]["best"] >= 50,
       f"filter needs |median| > 10; scores 3-6 with one misread '50' (dropped decimal / extra digit): best={j.arms['A']['best']:g}")

# ---------------------------------------------------------------- J4 one dropped leading digit = 'new attempt'
j = Judge()
j.play(0, "A")
for t, v in enumerate([1000, 1100, 1250, 250, 1300, 1350]):
    j.reading(float(t), float(v))
report("J4 one misread flips mode", j.mode() == "attempt" and j.resets >= 1,
       f"cumulative score 1000->1350 with one misread 250 (=1250 without its first digit): resets={j.resets}, "
       f"mode={j.mode()} for the rest of the game")

# ---------------------------------------------------------------- J5 spending in a cumulative game
# Idle / strategy games: money drops when you buy. One drop -> attempt mode -> marks are 'best reading ever', so a
# new controller that earns 3x faster after the purchase is reverted.
ag, g = fresh(use_judge=True)
A, B = code("ArrowLeft"), code("ArrowRight")
ag._offer(A)
money = 0.0
for k in range(60):                    # A earns 10/s up to 600, then buys something for 500
    g.t = 1.0 + k
    money += 10.0
    g.scores.append((g.t, money))
    ag._judge_tick()
money -= 580.0
for k in range(2):
    g.t += 1.0
    g.scores.append((g.t, money))
    ag._judge_tick()
ag._offer(B)
for k in range(41):                    # B earns 12/s (better) but cannot pass A's old peak 600 in 40 s
    g.t += 1.0
    money += 12.0
    g.scores.append((g.t, money))
    ag._judge_tick()
report("J5 spending reverts a better earner", g.ctl is A,
       f"mode={g.judge.mode()}, A mark={g.judge.mark(ag._key_of(A), g.t)}, B mark={g.judge.mark(ag._key_of(B), g.t)}; "
       f"playing: {'A (B reverted)' if g.ctl is A else 'B'}")

# ---------------------------------------------------------------- J6 a death 2 s into the trial
ag, g = fresh(use_judge=True)
g.judge.per_attempt = True
A, B = code("ArrowLeft"), code("ArrowRight")
ag._offer(A)
for att in range(3):                   # A: three attempts of ~20 s, best 40
    for k in range(20):
        g.t += 1.0
        g.scores.append((g.t, 2.0 * k))
        ag._judge_tick()
    g.judge.attempt_over(g.t)
for k in range(8):
    g.t += 1.0
    g.scores.append((g.t, 2.0 * k))
    ag._judge_tick()
ag._offer(B)                           # B arrives late in A's attempt; that attempt ends 2 s later
g.t += 1.0
g.scores.append((g.t, 16.0))
ag._judge_tick()
g.t += 1.0
g.judge.attempt_over(g.t)
ag._judge_tick()
report("J6 trial decided by someone else's death", g.ctl is A,
       f"B played 2 s of A's attempt, one reading, then the attempt ended: verdict made, B "
       f"{'reverted' if g.ctl is A else 'kept'} with mark {g.judge.mark(ag._key_of(B), g.t)}")

# ---------------------------------------------------------------- J7 one attempt against a best-of-many
rng = random.Random(1)
kept = 0
N = 4000
for _ in range(N):
    inc = max(rng.expovariate(1 / 100.0) for _ in range(5))      # incumbent: best of its 5 attempts, mean 100
    new = rng.expovariate(1 / 150.0)                              # challenger: 1.5x better, one attempt
    kept += new >= 0.9 * inc
report("J7 better challenger kept", kept / N < 0.5,
       f"challenger with 1.5x the incumbent's mean attempt score is kept only {kept / N:.0%} of the time "
       "(one attempt vs the incumbent's best of 5)")

# ---------------------------------------------------------------- J8 the best controller never plays
# After a verdict, a controller waiting in ctl_next is installed in the same tick, so a reverted-to incumbent
# plays 0 s whenever the coach keeps sending code (59% of replies in lab 6).
ag, g = fresh(use_judge=True)
A, B, C = code("ArrowLeft"), code("ArrowRight"), code("ArrowUp")
ag._offer(A)
for k in range(60):
    g.t = 1.0 + k
    g.scores.append((g.t, 10.0 * k))
    ag._judge_tick()
ag._offer(B)
ag._offer(C)                           # the coach's next reply arrives during B's trial: it waits
for k in range(41):
    g.t += 1.0
    g.scores.append((g.t, 600.0 + k))  # B is bad
    ag._judge_tick()
report("J8 incumbent gets no play after a revert", g.ctl is C,
       f"after B's trial: playing {'C (the waiting one); A got 0 s' if g.ctl is C else 'A'}")

# ---------------------------------------------------------------- J9 survival deferral bypassed
# _offer defers a new controller to the next restart in survival games (ctl_next); _judge_tick sees ctl_next and
# installs it at once via _judge_offer, mid-attempt (also seen in runs/v15_smoke/agent.log lines 18-19).
ag, g = fresh(use_judge=True)
g.brief.survival = True
A, B = code("ArrowLeft"), code("ArrowRight")
ag._install(A, "coach")
g.attempts, g.att_start, g.phase, g.att_first = 3, 100, "play", [10.0, 12.0, 9.0]
assert ag._att_on()
ag._offer(B)
deferred = g.ctl is A and g.ctl_next is not None
ag._judge_tick()
report("J9 survival tournament deferral bypassed", deferred and g.ctl is B,
       f"deferred by _offer: {deferred}; after one _judge_tick playing: {'B (mid-attempt)' if g.ctl is B else 'A'}; "
       f"judge trial started: {g.judge_trial is not None}")

# ---------------------------------------------------------------- J10 minimize games: judge inert
j = Judge(direction="min", per_attempt=True)
j.play(0, "fast")
for t, v in enumerate([0.5, 5, 10, 20, 31]):     # finished in 31 s
    j.reading(float(t), v)
j.attempt_over(5)
j.play(6, "slow")
for t, v in zip(range(6, 12), [0.4, 10, 20, 40, 60, 75]):   # finished in 75 s
    j.reading(float(t), v)
mf, ms = j.mark("fast", 12), j.mark("slow", 12)
report("J10 minimize marks meaningless", mf != -31.0,
       f"running timer (smaller finish time is better): 'fast' (31 s) mark {mf}, 'slow' (75 s) mark {ms}; marks are <= 0 so 'worse' (m_old > 0) "
       "never fires: the judge never reverts in minimize games")

# ---------------------------------------------------------------- J11 rate mode, coach-only readings
ag, g = fresh(use_judge=True)
A, B = code("ArrowLeft"), code("ArrowRight")
ag._offer(A)
for k in range(0, 61, 20):
    g.t = 1.0 + k
    g.scores.append((g.t, 5.0 * k))
    ag._judge_tick()
    for _ in range(4):
        g.t += 4.9
        ag._judge_tick()
ag._offer(B)
t0 = g.t
while g.t - t0 < 41:                   # B is twice as good, but the coach reads the score once per 25 s
    g.t += 1.0
    if int(g.t - t0) == 25:
        g.scores.append((g.t, 5.0 * 60 + 10.0 * 25))
    ag._judge_tick()
report("J11 too few readings = revert", g.ctl is A,
       f"B read once in its 40 s trial (n<2 -> mark None -> 'worse'): {'reverted' if g.ctl is A else 'kept'}")

# ---------------------------------------------------------------- S1 '' keeps the last hold, refreshed for ever
ag, g = fresh()
o = obs_for(IMG0, 10.0, INFO)
g.t = 10.0
a1 = ag._send(o, "hold ArrowLeft", "ctl", time.perf_counter())
g.t = 10.0 + float(ag.cfg["hold_refresh_s"]) + 0.2
a2 = ag._send(o, "", "ctl", time.perf_counter())
held = a2.tool == "sequence" and "ArrowLeft" in str(a2.params)
report("S1 '' from a skill keeps the old hold", held,
       f"away()/toward() return '' when nothing applies; the agent re-sends the last hold ({a2.tool}): the player "
       "keeps fleeing into walls")

# ---------------------------------------------------------------- S2 no movement keys -> arrows
s = S()
s.keys = {}
lk = Looks()
v = IMG0.copy()
v[70:90, 100:120] = (60, 200, 80)
lk.frame(v, 0.0)
lk.teach("player", (416, 437, 500, 562), v, 0.0)
s.looks = lk
s.update(v, None, 3, 0.0, [], (0.0, 0.0), 0)
out = s.toward((900, 500))
report("S2 mouse-only game gets arrow keys", "ArrowRight" in out, f"brief has no movement keys: toward() -> {out!r}")

# ---------------------------------------------------------------- S3 both() merges opposite holds
s.keys = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
out = S.both("hold ArrowLeft", "hold ArrowRight+Space", "tap Space")
report("S3 both() holds opposite keys", "ArrowLeft" in out and "ArrowRight" in out,
       f"both(flee left, chase right, tap fire) -> {out!r} (opposites held together; the tap is dropped)")

# ---------------------------------------------------------------- L1 OBJECTS formats the parser misreads
cases = {
    "player [590,640,650,700]": "player",
    "player x0=590 y0=640 x1=650 y1=700": "player",
    "enemy 1: 300 180 340 230": ("enemy", (300, 180, 340, 230)),
    "player: 590 640 60 60": ("player", (590, 640, 650, 700)),     # x y w h
    "player at 590,640 to 650,700": "player",
    "the player 590 640 650 700": "player",
}
bad = []
for text, want in cases.items():
    got = parse_objects(text)
    if isinstance(want, tuple):
        ok = bool(got) and got[0] == want
    else:
        ok = bool(got) and got[0][0] == want
    if not ok:
        bad.append(f"{text!r} -> {got}")
report("L1 OBJECTS parser", bool(bad), f"{len(bad)} of {len(cases)} plausible formats lost or misread: " + " | ".join(bad))


# ---------------------------------------------------------------- L2/L3/L4 synthetic tracking
def scene(w, h, player, enemies, deco=(), bg=(40, 40, 60)):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    for (x, y, s, c) in list(deco) + list(enemies) + [player]:
        img[max(0, y - s):y + s, max(0, x - s):x + s] = c
    return img


def run_track(make, frames, box_of, name="player", truth=None):
    lk = Looks()
    hits = 0
    img = make(0)
    lk.frame(img, 0.0)
    lk.teach(name, box_of(0, img), img, 0.0)
    for f in range(1, frames):
        img = make(f)
        lk.frame(img, f * 0.2)
        b = lk.see(name)
        if b is not None and truth is not None:
            tx, ty = truth(f, img)
            if math.hypot(b.x - tx, b.y - ty) < 40:
                hits += 1
    return hits, lk.kinds[name].weak


W, H = 400, 250
GREEN = (60, 200, 80)


def grid_xy(x, y):
    return x * 1000 / W, y * 1000 / H


# L2 same palette: 4 enemies drawn exactly like the player, one passing close by
def same_pal(f):
    px, py = 100 + 2 * f, 125
    en = [(300 - 2 * f, 125 + int(20 * math.sin(f / 5)), 8, GREEN), (60, 40, 8, GREEN), (350, 210, 8, GREEN),
          (200, 60, 8, GREEN)]
    return scene(W, H, (px, py, 8, GREEN), en)


box_p = lambda f, img: tuple(int(v) for v in (*grid_xy(92 + 2 * f, 117), *grid_xy(108 + 2 * f, 133)))
truth_p = lambda f, img: grid_xy(100 + 2 * f, 125)
hits, weak = run_track(same_pal, 60, box_p, truth=truth_p)
report("L2 same palette", hits < 54, f"player found at its true place in {hits}/59 frames (enemies look the same); weak={weak}")


# L3 decorations in the player's colour (bushes, grass): background blobs crowd the 30-blob limit
def deco_scene(f):
    rng = np.random.default_rng(0)
    deco = [(int(x), int(y), 10, GREEN) for x, y in zip(rng.integers(10, W - 10, 45), rng.integers(10, H - 10, 45))]
    return scene(W, H, (60 + 3 * f, 200, 5, GREEN), [], deco)


box_d = lambda f, img: tuple(int(v) for v in (*grid_xy(55 + 3 * f, 195), *grid_xy(65 + 3 * f, 205)))
truth_d = lambda f, img: grid_xy(60 + 3 * f, 200)
hits, weak = run_track(deco_scene, 60, box_d, truth=truth_d)
report("L3 decorations share the player's colour", hits < 54,
       f"small player among 45 bigger same-coloured bushes: found {hits}/59; weak={weak}")


# L4 the coach's box is off by one sprite width (a typical VLM box error on a small sprite)
def small(f):
    return scene(W, H, (200, 125, 4, (230, 230, 60)), [(300, 60, 6, (220, 50, 50))])


box_off = lambda f, img: tuple(int(v) for v in (*grid_xy(204, 121), *grid_xy(214, 131)))
truth_s = lambda f, img: grid_xy(200, 125)
hits, weak = run_track(small, 30, box_off, truth=truth_s)
report("L4 box off by one sprite width", hits < 27 or weak,
       f"8 px sprite, box shifted 8 px: found {hits}/29; weak={weak} (weak kinds are never found: _locate returns [])")

# ---------------------------------------------------------------- L5 looks inside a controller, and the dry run
# A coach controller runs under sys.settrace (kernels._limited); every Python call inside looks/vis is then traced.
COLS = [(60, 200, 80), (220, 50, 50), (230, 230, 60), (80, 80, 230), (200, 200, 200), (250, 140, 0)]
NAMES = ["player", "enemy", "coin", "goal", "wall", "bullet"]


def level(seed):
    r = np.random.default_rng(seed)
    img = np.zeros((250, 400, 3), np.uint8)
    img[:] = (30, 30, 50)
    img[200:] = (90, 60, 30)
    spots = {}
    for i, c in enumerate(COLS):
        for k in range(1 if i == 0 else 3):
            x, y = int(r.integers(20, 380)), int(r.integers(20, 190))
            img[y - 6:y + 6, x - 6:x + 6] = c
            spots.setdefault(i, (x, y))
    return img, spots


img, spots = level(0)
lk = Looks()
lk.frame(img, 0.0)
for i, nm in enumerate(NAMES):
    x, y = spots[i]
    lk.teach(nm, (int((x - 7) * 2.5), int((y - 7) * 4), int((x + 7) * 2.5), int((y + 7) * 4)), img, 0.0)
ctl = CodeController("def control(s):\n    for n in ('player','enemy','coin','goal','wall','bullet'):\n        s.all(n)\n"
                     "    return s.steer(s.see('coin'), s.all('enemy'))")
s = S()
s.looks = lk
plain, traced = [], []
for k in range(20):
    im, _ = level(k % 3)
    lk.frame(im, k * 0.2)
    t0 = time.perf_counter()
    for nm in NAMES:
        lk.all(nm)
    plain.append(time.perf_counter() - t0)
    lk.frame(im, k * 0.2 + 0.01)
    s.update(im, None, 3, 0.0, [], (0.0, 0.0), 0)
    t0 = time.perf_counter()
    ctl.step(s)
    traced.append(time.perf_counter() - t0)
ag, g = fresh(use_code_gate=True, use_looks=True)
g.looks = lk
for k in range(8):
    g.rec.append((k * 0.4, level(k % 3)[0], None, 3, [], (0.0, 0.0), 5, (0.0, 0.0), None))
g.mapper = act.Mapper(400, 250)
t0 = time.perf_counter()
ok = ag._try(lambda: CodeController(ctl.source), "code") is not None
dry = (time.perf_counter() - t0) * 1000
budget = float(ag.cfg["step_budget_ms"])
report("L5 step time", float(np.median(traced)) * 1000 > budget or dry > 3 * budget,
       f"6 named kinds: looks {np.median(plain) * 1000:.1f} ms untraced, {np.median(traced) * 1000:.0f} ms "
       f"(max {max(traced) * 1000:.0f}) inside a coach controller; the code gate (_try + _dry_run) holds one step "
       f"for {dry:.0f} ms (accepted={ok}); step budget {budget:.0f} ms; CodeController.slow is counted, never used")

# ---------------------------------------------------------------- C1 card turn_based on a real-time game
ag, g = fresh()
g.brief.turn_based = True              # what _card_tick does when the card says turn_based
ag.cfg["use_turn_mode"] = True
ag.coach = type("Up", (), {"ready": True, "available": lambda self: True, "busy": True,
                           "poll": lambda self: None})()
g.phase = "play"
cmd, why = ag._decide(obs_for(IMG0, 5.0, INFO))
report("C1 card turn_based silences everything", cmd == "" and why == "turns",
       f"before the first coach reply (median 16.5 s): decide -> ({cmd!r}, {why}); brief kernel and actor are "
       "also off (_brief_kernel, _maybe_act check brief.turn_based)")

# ---------------------------------------------------------------- C2 card restart before the brief's
ag, g = fresh(use_card=True)
g.brief.restart = ["tap r"]


class StubCard:
    busy = False

    def available(self):
        return True

    def ask(self, *a):
        return True

    def poll(self):
        from kestrel import card as cm
        c = cm.parse_card('{"family":"other","turn_based":false,"score":{"direction":"max"},'
                          '"restart":["click 500 500"],"start":["click 500 600"]}')
        return {"fields": {"CARD": c}, "raw": "", "error": None, "took_s": 1.0, "meta": {"game": ag.games}}


ag.carder = StubCard()
ag._card_tick(obs_for(IMG0, 1.0, INFO))
report("C2 card overrides the brief's restart", g.brief.restart[0] != "tap r",
       f"restart order after the card: {g.brief.restart} (the card's guess, made without seeing the screen, "
       "goes before the brief's own)")

# ---------------------------------------------------------------- C3 card '@button' removes the repeated button tries
ag, g = fresh(use_card=True)
g.phase, g.start_i = "start", 0
before = list(g.start_list)


class StubCard2(StubCard):
    def poll(self):
        from kestrel import card as cm
        c = cm.parse_card('{"family":"other","turn_based":false,"score":{"direction":"max"},"start":["@button"]}')
        return {"fields": {"CARD": c}, "raw": "", "error": None, "took_s": 1.0, "meta": {"game": ag.games}}


ag.carder = StubCard2()
ag._card_tick(obs_for(IMG0, 1.0, INFO))
report("C3 card start '@button' drops the other button tries", g.start_list.count("@button") < before.count("@button"),
       f"start list {before} -> {g.start_list}")

# ---------------------------------------------------------------- Y1 an error-free controller that does nothing blocks a fix
ag, g = fresh(use_code_gate=True)
idle = CodeController("def control(s):\n    return ''")
ag._install(idle, "coach")
g.t += 12.0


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


ag.coach = OneReply({"STATE": "playing", "MODE": "live", "CODE": "def control(s):\n    return 'hold ArrowRight'"})
ag._poll_coach(obs_for(IMG0, g.t, INFO))
report("Y1 young-code protection blocks a fix", g.ctl is idle,
       "a controller that returns '' every step (no error) is 'young and error-free': the coach's fix 12 s later is refused")

print()
n = sum(c for _, c in RESULTS)
print(f"{n} of {len(RESULTS)} suspected failures confirmed")
