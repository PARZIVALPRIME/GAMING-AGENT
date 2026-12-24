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
    result = dict(fields=coach.parse_reply(text), meta=dict(t=stamp, game=credit.games, why="test"),
                  error=None, took_s=1.)
    credit.coach = SimpleNamespace(poll=lambda: result)
    credit._poll_coach(None)
poll("not a formatted reply", 50.)
poll("MODE: live", 1.)
assert g.mode == "turns" and not g.coach_replied and g.fresh_coach_replies == 0
poll("STATE: playing", 49.)
assert g.mode == "turns" and g.coach_replied and g.fresh_coach_replies == 1
print("3d. stale and unparsed replies do not count; partial replies preserve turn mode")

from kestrel.brief import Brief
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
    assert coach.parse_reply("SCORE: " + text)["SCORE_NUM"] is None
assert coach.parse_reply("SCORE: $1,050")["SCORE_NUM"] == 1050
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
for bad in ("import os\ndef control(s):\n    return ''", "def control(s):\n    return open('/etc/passwd').read()",
            "def control(s):\n    while True:\n        pass", "def control(s):\n    return s.__class__.__name__",
            "def control(s):\n    return (lambda: 1)()", "x = 1"):
    try:
        kernels.compile_code(bad)
    except ValueError:
        continue
    raise AssertionError("accepted: " + bad)
c = kernels.CodeController("def control(s):\n    t = 0\n    for i in range(10**7):\n        t += i\n    return 'hold a'")
t0 = time.perf_counter()
assert c.step(kernels.S()) == "" and c.errors == 1 and time.perf_counter() - t0 < 1.0, (c.errors, c.last_error)
print("4. sandbox: forbidden code rejected, runaway loop cut off in "
      f"{(time.perf_counter() - t0) * 1000:.0f} ms")
print("all checks passed")
