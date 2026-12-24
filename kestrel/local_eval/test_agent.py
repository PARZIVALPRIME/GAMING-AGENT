#!/usr/bin/env python3
"""Offline checks that need no browser and no model (run: python local_eval/test_agent.py --harness <dataset root>).

1. DSL fuzz: whatever text a model or controller emits, the compiled action passes gga.protocol.validate
   (the same check the harness applies on arrival), or nothing is sent.
2. step() hardening: broken JPEGs, missing frames, odd last_action, game boundaries, refusals - step() must
   return a valid Action every time and never raise.
3. Coach reply parsing: bold, bullets, lower case, fenced code, malformed JSON.
4. Sandbox: forbidden constructs are rejected; a runaway controller is cut off.
5. Time: one step on a 1600x1000 frame stays inside the budget on this machine (reported, asserted loosely).
"""
import argparse
import io
import os
import random
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--harness", required=True)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.harness).resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
os.environ["KESTREL_SET"] = "use_llm=false,log=false"

import numpy as np
from PIL import Image
from gga import protocol
from kestrel import act, coach, kernels
from kestrel.core import KestrelAgent

rng = random.Random(1)

# ---- 1. DSL fuzz ---------------------------------------------------------------------------------
verbs = ["click", "rclick", "clicks", "move", "drag", "tap", "hold", "wait", "type", "press", "jump", "", "HOLD"]
toks = ["ArrowLeft", "Space", "w", "a+d", "Mouse", "RMouse", "500", "-3", "99999", "1e9", "x", "Enter", "F5", "é", "+",
        "w+Mouse", "12.5", "0", "999", "1000", "shift", "Control", "{}", "\"", "KeyW", "Digit1", "a+b+c+d+e+f+g+h+i+j"]
n_sent = 0
for _ in range(20000):
    text = "; ".join(" ".join([rng.choice(verbs)] + [rng.choice(toks) for _ in range(rng.randint(0, 6))])
                     for _ in range(rng.randint(1, 4)))
    W, H = rng.choice([(1600, 1000), (640, 640), (1600, 900), (320, 200)])
    box = None if rng.random() < 0.5 else (W // 10, H // 10, W - W // 10, H - H // 10)
    a, frames, open_hold = act.from_text(text, act.Mapper(W, H, box))
    if a is not None:
        protocol.validate(a.tool, a.params, W, H)       # raises ValueError on anything the harness refuses
        assert len(a.params["steps"]) <= 200 and frames <= act.MAX_PROGRAM_FRAMES, text
        n_sent += 1
print(f"1. DSL fuzz: 20000 programs, {n_sent} compiled, all valid for the harness")

# ---- 2. step() hardening ------------------------------------------------------------------------
def jpeg(w, h, seed=0):
    r = np.random.default_rng(seed)
    a = np.full((h, w, 3), (30, 40, 60), np.uint8)
    for _ in range(12):
        x, y = int(r.integers(0, w - 40)), int(r.integers(0, h - 40))
        a[y:y + 30, x:x + 30] = r.integers(0, 255, 3)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=85)
    return b.getvalue()

agent = KestrelAgent()
tools = protocol.tools(1600, 1000)
info = {"description": "Shoot the red ships, avoid the purple mines and collect green gems.",
        "controls": "Click Play. WASD to move, mouse to aim, hold the left mouse button to fire.", "width": 1600, "height": 1000,
        "remaining_s": 600.0, "fps": 20, "grid_frames": 4}
worst, t_all, n = 0.0, 0.0, 0
frames_pool = [jpeg(1600, 1000, s) for s in range(6)]
el = 0.0
for i in range(600):
    el += 0.2
    kind = rng.random()
    img = frames_pool[i % 6]
    obs = protocol.Observation(image=img, elapsed_s=round(el, 2), info=dict(info), frame=int(el * 20),
                               frames=[(el - 0.15, frames_pool[(i + 5) % 6]), (el, img)],
                               held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0,
                               last_action={"tool": "sequence", "ok": True, "error": None, "frame": int(el * 20)})
    if kind < 0.03:
        obs.image = b"not a jpeg"
    elif kind < 0.06:
        obs.frames = []
    elif kind < 0.09:
        obs.last_action = {"tool": "sequence", "ok": False, "error": "unknown key 'Foo'", "frame": None}
    elif kind < 0.11:
        obs.last_action = {"dropped": [{"tool": "sequence", "code": "reload", "reason": "x"}]}
    elif kind < 0.13:
        obs.info = {}
    elif kind < 0.15:
        el = 0.2                                          # a new game, maybe with another viewport
        info["width"], info["height"] = rng.choice([(640, 640), (1600, 900), (1600, 1000)])
        frames_pool = [jpeg(info["width"], info["height"], s) for s in range(6)]
        tools = protocol.tools(info["width"], info["height"])
        obs = protocol.Observation(image=frames_pool[0], elapsed_s=0.2, info=dict(info) if rng.random() < 0.7 else {},
                                   frame=4, frames=[(0.2, frames_pool[0])], last_action={})
    elif kind < 0.17:
        obs.held = None
        obs.frame = None
    t0 = time.perf_counter()
    a = agent.step(obs, tools)
    dt = time.perf_counter() - t0
    worst, t_all, n = max(worst, dt), t_all + dt, n + 1
    assert isinstance(a, protocol.Action), a
    protocol.validate(a.tool, a.params, info["width"], info["height"])
    import json
    json.dumps({"tool": a.tool, "params": a.params, "meta": a.meta})   # the relay must be able to carry it
print(f"2. step() hardening: 600 hostile observations over {agent.games} games, always a valid action; "
      f"{agent.errors} internal errors caught; mean {t_all / n * 1000:.0f} ms, worst {worst * 1000:.0f} ms")

# ---- 3. coach parsing ---------------------------------------------------------------------------
r = coach.parse_reply("**SCREEN:** menu\n- state: Menu\nScore: 1,250 points\nMODE: **turns**\nACT: click 500 620\n"
                      "KERNEL: {\"type\":\"field\",\"player\":\"blue\",\n \"keys\":{\"left\":\"a\"}}\nCODE:\n```python\ndef control(s):\n    return 'hold a'\n```")
assert r["STATE"].lower() == "menu" and r["SCORE_NUM"] == 1250 and "turns" in r["MODE"] and r["ACT"] == "click 500 620", r
assert isinstance(r["KERNEL"], dict) and r["KERNEL"]["keys"]["left"] == "a" and r["CODE"].startswith("def control"), r
r = coach.parse_reply("SCREEN: x\nKERNEL: {broken json\nCODE: keep")
assert r["KERNEL"] == "none" and r["CODE"] == "keep" and r["SCORE_NUM"] is None, r
assert coach.parse_reply("") == {"SCORE_NUM": None}
print("3. coach reply parsing: ok")

# Delivery and effect are separate observations even when commands arrive at 5 Hz.
from types import SimpleNamespace
from kestrel.core import Game
credit = KestrelAgent()
g = credit.g = Game({}, credit.cfg, (320, 240))
dark = np.zeros((20, 20, 3), np.uint8)
light = np.full_like(dark, 255)
ack = SimpleNamespace(last_action={"ok": True, "tool": "sequence"})
for stamp, cmd in ((1., "tap a"), (1.2, "tap b")):
    g.inputs.append((stamp, cmd, -1.))
    g.credit_sent = (stamp, cmd, "explore")
    credit._credit_input(ack, dark if stamp == 1. else light)
credit._credit_input(SimpleNamespace(last_action={"tool": "skip", "ok": True}), light)
assert [row[2] for row in g.inputs] == [1., 0.]
assert g.explore_gain["tap a"] > g.explore_gain["tap b"]
print("3b. consecutive 5 Hz inputs credited to the correct image transition")

registry = json.loads((Path(args.harness) / "games.json").read_text(encoding="utf8"))["games"]
for gid, brief in registry.items():
    obs = SimpleNamespace(info={"description": brief["description"], "controls": brief["controls"]})
    assert credit._load_solver(obs) is None, gid
    obs.info["game_id"] = "unknown"
    assert credit._load_solver(obs) is None, gid
    obs.info["game_id"] = gid
    assert type(credit._load_solver(obs)).__module__ == "solvers." + gid
print("3c. all four unmodified sample briefs route to generalist unless explicitly identified")

g.mode, g.t = "turns", 50.
def poll(text, stamp):
    result = dict(fields=coach.parse_reply(text, bool(credit.cfg.get("use_v6_scoring"))),
                  meta=dict(t=stamp, game=credit.games, why="test"), error=None, took_s=1.)
    credit.coach = SimpleNamespace(poll=lambda: result)
    credit._poll_coach(None)
poll("not a formatted reply", 50.)
poll("MODE: live", 1.)
assert g.mode == "turns" and not g.coach_replied and g.fresh_coach_replies == 0
poll("STATE: playing", 49.)
assert g.mode == "turns" and g.coach_replied and g.fresh_coach_replies == 1
print("3d. stale and unparsed replies do not count; partial replies preserve turn mode")

from kestrel.brief import Brief
# The defaults are v5.1's (public 0.386): the v6 turn scheduling, prompt and score reading are switches, off.
assert not any(credit.cfg[k] for k in ("use_fast_turns", "use_turn_recovery", "use_live_review", "use_v6_scoring"))
assert coach.parse_reply("SCORE: 1050 (best), current run $60")["SCORE_NUM"] == 1050      # v5.1: the first number
assert coach.parse_reply("SCORE: ?")["SCORE_NUM"] is None
credit.cfg.update(use_fast_turns=True, use_turn_recovery=True, use_v6_scoring=True)        # the v6 paths still work
g.brief = Brief("Explore a turn-based dungeon.", "Arrows to move.")
poll("STATE: playing\nMODE: live", 49.)
assert g.mode == "turns"
credit.cfg["use_fast_turns"] = False
poll("STATE: playing\nMODE: live", 49.)
assert g.mode == "live"
assert not Brief("Solve this real-time board puzzle.").explicit_turns

client = coach.Coach(credit.cfg)
requests = []
def fake_post(body, timeout):
    requests.append(body)
    return {"choices": [{"message": {"content": "SCREEN: board\nSTATE: playing\nSCORE: ?\nACT: tap w"}}]}
client._post = fake_post
for quick in (True, False):
    client._run(client._gen, [], "objective", {"quick_turn": quick})
    assert client.poll()["fields"]["ACT"] == "tap w"
    assert bool(client.history) == (not quick)
assert [r["chat_template_kwargs"]["enable_thinking"] for r in requests] == [False, True]
assert requests[0]["max_tokens"] == 160
print("3e. explicit turn routing, baseline switch, fast and strategic request formats passed")
g.mode = "turns"
g.turn_programs = 12
g.turn_trace = [("ArrowDown", 2)] * 4
assert credit._stalled_turn() == "ArrowDown"
g.last_review_at = 10
assert not credit._stalled_turn()
g.last_review_at = -1
for observed in (3, None):
    g.turn_trace[-1] = ("ArrowDown", observed)
    assert not credit._stalled_turn()
g.turn_trace = [(k, 2) for k in ("ArrowDown", "ArrowLeft", "ArrowRight", "ArrowUp")]
assert not credit._stalled_turn()
print("3f. turn recovery distinguishes repetition, progress, missing readings and cooldown")
credit.cfg["use_live_review"] = True
for text in ("22 Energy, 12 Iron, 4 Stone", "1050 (best), current run $60", "?"):
    assert coach.parse_reply("SCORE: " + text, True)["SCORE_NUM"] is None
assert coach.parse_reply("SCORE: $1,050", True)["SCORE_NUM"] == 1050
g.t = 70.
for stamp in (49., 56., 61.):
    poll("STATE: playing\nMODE: live\nSCORE: 610", stamp)
assert credit._live_plateau()
g.last_live_review = 65.
assert not credit._live_plateau()
g.last_live_review = -1e9
poll("STATE: playing\nMODE: live\nSCORE: 610 (best), current 20", 65.)
assert not credit._live_plateau() and not g.live_readings
for stamp, val in ((49., 610), (56., 610), (61., 630)):
    poll(f"STATE: playing\nMODE: live\nSCORE: {val}", stamp)
assert not credit._live_plateau()
poll("STATE: menu\nMODE: live\nSCORE: 610", 67.)
assert not g.live_readings
print("3g. live review detects sustained flat readings; excludes progress, menus, mixed scores and cooldown")

# ---- 4. sandbox ---------------------------------------------------------------------------------
# What must stay out: the process, the file system, the interpreter's internals.
for bad in ("import os\ndef control(s):\n    return ''", "def control(s):\n    return open('/etc/passwd').read()",
            "import subprocess\ndef control(s):\n    return ''", "from sys import exit\ndef control(s):\n    return ''",
            "def control(s):\n    return s.__class__.__name__", "def control(s):\n    return eval('1')",
            "def control(s):\n    with open('x') as f:\n        return ''", "def control(s):\n    yield 'a'", "x = 1",
            "import numpy as np\ndef control(s):\n    return str(np.load('x'))",
            "def control(s):\n    while True:\n        try:\n            x = 1\n        finally:\n            continue",
            "while True:\n    pass\ndef control(s):\n    return ''"):
    try:
        kernels.compile_code(bad)
    except ValueError:
        continue
    raise AssertionError("accepted: " + bad)
# What the real model was recorded writing (and v7.1 rejected 23 times in five sessions) must run.
good = {
    "lambda": "def control(s):\n    b = sorted([3, 1, 2], key=lambda v: -v)\n    return 'hold a' if b[0] == 3 else ''",
    "min key=lambda": "def control(s):\n    p = min([(1, 2), (0, 5)], key=lambda q: q[0])\n    return 'click %d %d' % p",
    "getattr": "def control(s):\n    return 'tap Space' if hasattr(s, 'mem') and getattr(s, 't', 0) >= 0 else ''",
    "type": "def control(s):\n    return 'tap a' if type(s.mem) == dict else ''",
    "import math": "import math\ndef control(s):\n    return 'move %d 5' % int(math.hypot(3, 4))",
    "from math import": "from math import hypot, sqrt as sq\ndef control(s):\n    return 'move %d %d' % (hypot(3, 4), sq(16))",
    "random, itertools": "import random\nimport itertools\ndef control(s):\n    n = len(list(itertools.product([0, 1], repeat=2)))\n    return 'click %d 10' % min(5, random.randint(0, 5) + n - 4)",
    "while": "def control(s):\n    i = 0\n    while i < 10:\n        i += 1\n    return 'tap a %d' % i",
    "try": "def control(s):\n    try:\n        x = 1 / 0\n    except ZeroDivisionError:\n        x = 7\n    return 'tap %d' % x",
    "bare except": "def control(s):\n    try:\n        x = [][1]\n    except:\n        x = 2\n    return 'tap %d' % x",
    "global": "last = 0\ndef control(s):\n    global last\n    last += 1\n    return 'tap %d' % (last % 10)",
    "class": "class P:\n    def __init__(self, x):\n        self.x = x\ndef control(s):\n    return 'click %d 5' % P(5).x",
    "list of commands": "def control(s):\n    return ['hold a 200', 'tap Space']",
    "other names": "def control(s):\n    t = s.closest(s.blobs('light blue'), 500, 500)\n    return 'wait 100' if t is None and s.time >= 0 and s.distance(t, (1, 2)) > 5 else 'tap a'",
}
probe = kernels.S()
probe.update(np.full((40, 64, 3), 40, np.uint8), np.full((40, 64, 3), 40, np.uint8), 3, 0.0, [], (0.0, 0.0), 5)
for name, src in good.items():
    c = kernels.CodeController(src)
    out = c.step(probe)
    assert c.errors == 0 and out and act.from_text(out, act.Mapper(1600, 1000))[0] is not None, (name, out, c.last_error)
# ... and nothing it writes may hold a step: loops are cut by lines and by time, and cannot swallow the cut.
for name, src in {
        "for": "def control(s):\n    t = 0\n    for i in range(100000):\n        t += i\n    return 'hold a'",
        "while": "def control(s):\n    while True:\n        pass",
        "swallow": "def control(s):\n    while True:\n        try:\n            x = 1\n        except:\n            pass",
        "swallow base": "def control(s):\n    while True:\n        try:\n            x = 1\n        except (ValueError, BaseException):\n            pass",
        "recursion": "def f(n):\n    return f(n + 1)\ndef control(s):\n    return f(0)",
        "range": "def control(s):\n    return str(sum(range(10**9)))",
        "endless iterator": "import itertools\ndef control(s):\n    return str(sum(itertools.count()))",
        "endless repeat": "import itertools\ndef control(s):\n    return str(len(list(itertools.repeat(1))))",
        "dunder by name": "def control(s):\n    return str(getattr(s, '__class__'))"}.items():
    c = kernels.CodeController(src)
    t0 = time.perf_counter()
    assert c.step(probe) == "" and c.errors == 1 and time.perf_counter() - t0 < 2.0, (name, c.errors, c.last_error)
assert sys.gettrace() is None
kernels.configure({"use_soft_sandbox": False})                     # the switch restores the v7.1 rules
for src in (good["lambda"], good["import math"], good["getattr"], good["while"]):
    try:
        kernels.compile_code(src)
        raise AssertionError("strict mode accepted: " + src)
    except ValueError:
        pass
kernels.configure({"use_soft_sandbox": True})
print(f"4. sandbox: {len(good)} recorded/ordinary constructs run, dangerous ones rejected, runaway code cut off")

# ---- 5. finding and keeping the player ----------------------------------------------------------------
def scene(px, with_bar=True, decoy=None):
    """A 400x250 picture: background, a blue player with a black health strip at px, an orange square, a line."""
    a = np.full((250, 400, 3), (255, 222, 173), np.uint8)
    a[:, 198:202] = (154, 205, 50)
    a[60:80, 150:170] = (255, 165, 0)
    a[200:225, px:px + 25] = (30, 144, 255)
    if with_bar:
        a[200:206, px:px + 25] = (0, 0, 0)
    if decoy is not None:
        a[decoy[1]:decoy[1] + 14, decoy[0]:decoy[0] + 14] = (200, 30, 30)
    return a

def find_player(compound):
    kernels.configure({"use_compound_agency": compound})
    s = kernels.S()
    x = 188
    for i in range(4):                                   # keys held to the left: the player moves 9 px a look
        s.update(scene(x - 9), scene(x), 3, 0.2 * i, [], (-1.0, 0.0), 5)
        x -= 9
        if s.me() is not None:
            break
    return s, x

from kestrel import cfg as cfgmod
assert not any(cfgmod.DEFAULTS[k] for k in ("use_compound_agency", "use_probe_pulses", "use_colour_lock")), \
    "experimental player finding ships switched off"
assert cfgmod.DEFAULTS["use_tracker_fixes"] and cfgmod.DEFAULTS["use_path_guard"]
kernels.configure({"use_colour_lock": True, "use_probe_pulses": True})
s, x = find_player(True)
me = s.me()
assert me is not None and abs(me.x - (x + 12) * 2.5) < 40, me
assert find_player(False)[0].me() is None, "v7.1 rule: two agreeing blobs were taken for the camera"
# a red thing right where the player is expected must not take the tracker over (colour lock)
s.update(scene(x, decoy=(x + 2, 206)), scene(x, decoy=(x + 2, 206)), 3, 1.0, [], (0.0, 0.0), 5)
assert s.me() is not None and s.me().name in ("blue", "black", "ghost"), s.me()
k = kernels.FieldKernel({"keys": {"left": "ArrowLeft", "right": "ArrowRight"}, "bad": ["orange"]}, {"seed": 0})
s2 = kernels.S()
blank = scene(188)[:1].repeat(250, 0)
cmds = []
for i in range(5):
    s2.update(blank, blank, 3, 0.2 * i, [], (0.0, 0.0), 5)
    cmds.append(k.step(s2))
assert cmds[0] == "hold ArrowLeft 100" and cmds[1] == "hold ArrowRight 100" and cmds[4] == "hold ArrowRight", cmds
kernels.configure(cfgmod.DEFAULTS)
# the path: a few stray pixels of the path's colour are not the path (use_path_guard)
def path_after(guard):
    kernels.configure({"use_path_guard": guard})
    k = kernels.FieldKernel({"keys": {"left": "ArrowLeft", "right": "ArrowRight"}, "player": [30, 144, 255],
                             "path": [154, 205, 50]}, {"seed": 0})
    sp = kernels.S()
    full = scene(188, with_bar=False)
    for i in range(3):
        sp.update(full, full, 3, 0.2 * i, [], (0.0, 0.0), 5)
        k.step(sp)
    first = sp.mem.get("path_x")
    gone = scene(188, with_bar=False)
    gone[:, 198:202] = (255, 222, 173)                   # the line is not drawn in its colour any more ...
    gone[190:193, 236:239] = (154, 205, 50)              # ... and nine pixels of that colour sit elsewhere
    sp.update(gone, gone, 3, 0.8, [], (0.0, 0.0), 5)
    k.step(sp)
    kernels.configure(cfgmod.DEFAULTS)
    return first, sp.mem.get("path_x")

first, kept = path_after(True)
assert first is not None and abs(first - 500) < 8 and abs(kept - first) < 1e-6, (first, kept)
first, moved = path_after(False)
assert abs(moved - 594) < 12, ("v7.1 rule", first, moved)
print("5. player: found as a two-colour sprite, kept against a decoy, searched for with cancelling pulses first; "
      "the path is not taken from stray pixels")

# ---- 6. survival tournament -----------------------------------------------------------------------
import random as _random

def table(brief=True, tourney=True, goal="Avoid orange squares. Score is time spent on the line."):
    ag = KestrelAgent()
    ag.rng = _random.Random(0)
    ag.cfg["use_attempt_tournament"] = tourney
    gm = ag.g = Game({"description": goal, "controls": "Arrow keys."}, ag.cfg, (640, 640))
    gm.phase, gm.mode = "play", "live"
    gm.brief_kernel = kernels.FieldKernel({"keys": {"left": "ArrowLeft", "right": "ArrowRight"}}, ag.cfg) if brief else False
    return ag, gm

def key_is_brief(ag, gm):
    return ag._key_of(gm.ctl) == "brief"

def ctl(i):
    return kernels.CodeController(f"def control(s):\n    return 'tap a {i + 1}'")

def attempt(ag, gm, seconds):
    gm.attempts += 1
    key = ag._key_of(gm.ctl)
    n = max(5, int(seconds * 5))
    gm.att_share, gm.att_steps, gm.att_start = {key: n}, n, None
    gm.t += seconds
    ag._attempt_scored(seconds)
    return key

ag, gm = table()
c1 = ctl(1)
ag._offer(c1)
assert gm.ctl is c1, "no restart seen: the coach's controller plays at once, as before"
ag, gm = table()
for L in (3.4, 8.8, 21.0):
    assert attempt(ag, gm, L) == "brief"
gm.att_start, gm.att_steps = 0, 10
c1 = ctl(1)
ag._offer(c1)
assert gm.ctl is None and gm.ctl_next is not None, "restarts seen: it waits for the next one"
assert attempt(ag, gm, 12.0) == "brief" and gm.ctl is c1
k1 = ag._key_of(c1)
assert attempt(ag, gm, 4.0) == k1 and gm.ctl is c1
gm.att_start, gm.att_steps = 0, 10
c2 = ctl(2)
ag._offer(c2)
assert gm.ctl is c1 and gm.ctl_next[0] is c2, "a challenger on trial is not cut short"
attempt(ag, gm, 5.0)
assert gm.ctl is None and gm.ctl_next is not None, "trial lost: the best arm plays before the next challenger"
assert attempt(ag, gm, 25.0) == "brief" and gm.ctl is c2
k2 = ag._key_of(c2)
attempt(ag, gm, 60.0)
attempt(ag, gm, 70.0)
assert gm.ctl is c2 and max(ag._arms(), key=ag._arms().get) == k2, "a better challenger stays"
played = {}
for _ in range(200):
    key = ag._key_of(gm.ctl)
    played[key] = played.get(key, 0) + 1
    attempt(ag, gm, {"brief": 30.0, k1: 4.0, k2: 65.0}[key])
assert played[k2] > 120 and played.get("brief", 0) > 10 and k1 not in played, played
broken = kernels.CodeController("def control(s):\n    return 1 / 0")
ag._install(broken, "coach")
broken.errors = 3
ag._decide(SimpleNamespace(frame=1, program_left_s=0, info={}))
assert gm.ctl is c2 and gm.trials[ag._key_of(broken)]["broken"], "a crashed controller hands back to the best arm"
ag, gm = table()
for L in (5.0, 6.0):
    attempt(ag, gm, L)
gm.att_start, gm.att_steps = 0, 10
c3 = ctl(3)
ag._offer(c3)
gm.t += float(ag.cfg["att_defer_max_s"]) + 1
ag._attempt_tick(SimpleNamespace(frame=None), {})
assert gm.ctl is c3, "the wait for a restart is capped"
ag, gm = table(tourney=False)
for L in (5.0, 6.0):
    attempt(ag, gm, L)
gm.att_start, gm.att_steps = 0, 10
c4 = ctl(4)
ag._offer(c4)
assert gm.ctl is c4 and not gm.trials.get("brief"), "switched off: v7.1 hand-over"
# the brief decides whether a longer attempt is a better one
from kestrel.brief import Brief
for text, want in (("Stay on the green line to preserve health, collect blue healing squares, and avoid orange squares. Score is time spent on the line.", True),
                   ("Keep your square over the green track so you do not lose health. You are scored on how long you stay on the track.", True),
                   ("Hold off the growing mutant attacks. Score is the number of whole seconds your Core survives in your best single battle.", True),
                   ("Dodge the falling rocks. Survive as long as possible; your score is the time survived.", True),
                   ("Destroy rival ships while staying alive. Score is the dollars earned from kills; maximize it.", False),
                   ("Gather nutrients and take the stairs down before the battery runs out. Score is the floor number times the nutrients.", False),
                   ("Match three gems of a colour. Score is the points shown.", False),
                   ("Avoid the walls and finish the lap as fast as you can. Score is your best time.", False),
                   ("Clear the board. Score is the seconds left on the clock when you finish.", False),
                   ("Avoid the red blocks and collect coins.", False),
                   ("Click the cookies to earn money and buy upgrades.", False)):
    assert Brief(text, "Arrow keys.").survival is want, text
for goal in ("Collect the gems. Score is the gems collected.", "Avoid the cones; the fastest lap wins.",
             "Destroy rival ships while staying alive. Score is the dollars earned."):
    ag, gm = table(goal=goal)
    for L in (5.0, 6.0):
        attempt(ag, gm, L)
    gm.att_start, gm.att_steps = 0, 10
    c5 = ctl(5)
    ag._offer(c5)
    assert gm.ctl is c5 and not gm.trials, "the goal is not to last: the coach's controller plays at once, as in v7.1"
# attempts that all last about the same (timed rounds): the coach's latest controller stays, as in v7.1
# (exploration aside: it gives att_explore of the attempts to another arm, so it is switched off for this check)
ag, gm = table()
ag.cfg["att_explore"] = 0.0
for L in (30.0, 30.0, 30.0):
    attempt(ag, gm, L)
for i in (6, 7, 8):
    gm.att_start, gm.att_steps = 0, 10
    c = ctl(i)
    ag._offer(c)
    for _ in range(4):
        attempt(ag, gm, 30.0 - 0.5 * i)                  # a little shorter each time (27, 26.5, 26 s), never clearly worse
    assert gm.ctl is c, ("not clearly worse: it stays", i, ag._key_of(gm.ctl))
# long attempts (a battle of 95 s, as the real model's Cavebots run): no waiting for a restart, as in v5.1
ag, gm = table(goal="Hold off the attacks. Score is the number of whole seconds your Core survives.")
for L in (95.0, 2.6):
    attempt(ag, gm, L)
gm.att_start, gm.att_steps = 0, 10
c9 = ctl(9)
ag._offer(c9)
assert gm.ctl is c9 and gm.ctl_next is None, "long attempts: the coach's controller plays at once"
# a stream of poor rewrites (the real model's Off Line run): two trial attempts each for the first two, then
# one each, then one new challenger per att_cooldown_s; the planner plays everything else
ag, gm = table()
ag.cfg["att_explore"] = 0.0
for L in (3.4, 11.6, 7.6):
    attempt(ag, gm, L)
plays = []
for i in range(10, 22):
    gm.att_start, gm.att_steps = 0, 10
    ag._offer(ctl(i))                                    # every reply brings a new controller ...
    for _ in range(3):
        key = attempt(ag, gm, 15.0 if key_is_brief(ag, gm) else 4.0)   # ... that lasts 4 s; the planner 15 s
        plays.append(key)
share = sum(k != "brief" for k in plays) / len(plays)
first, later = plays[:12], plays[12:]
assert sum(k != "brief" for k in first) >= 4 and share < 0.4, (share, plays)
assert sum(k != "brief" for k in later) <= len(later) // 4, plays
print(f"6. survival tournament: trial, comparison, exploration {played}, crash hand-back, cap and switch; "
      f"long attempts untouched; a stream of poor rewrites gets {share:.0%} of the attempts")

# ---- 7. the coach hears why a controller was not installed -------------------------------------------
ag, gm = table(tourney=False)
gm.t = 30.
gm.s.update(scene(188), scene(188), 3, 0.0, [], (0.0, 0.0), 5)
gm.view = gm.s.view
gm.sig = __import__("kestrel.vis", fromlist=["sig"]).sig(gm.view)
ag._install(ctl(5), "coach")
ag.coach = SimpleNamespace(poll=lambda: dict(
    fields=coach.parse_reply("STATE: playing\nMODE: live\nACT: wait 100\nKERNEL: none\nCODE:\n```python\nimport os\ndef control(s):\n    return ''\n```"),
    meta=dict(t=29., game=ag.games, why="test", sig=gm.sig), error=None, took_s=1.))
ag._poll_coach(None)
assert "import os" in gm.ctl_error and gm.event == "controller rejected", (gm.ctl_error, gm.event)
text = ag._coach_text(SimpleNamespace(info={"remaining_s": 500}), "controller rejected")
assert "NOT installed" in text and "import os" in text and not gm.ctl_error
print("7. a rejected controller is reported to the coach even while another one plays, and asked for again")
print("all checks passed")
