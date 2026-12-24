#!/usr/bin/env python3
"""Does this agent, with its additions switched off, decide exactly as a reference version does?

    python local_eval/parity_v51.py --harness ../generalist-gaming-agent \
        --reference /path/to/extracted/v5.1 --candidate agent [--set key=value,...]

Both agents (each in its own process) are fed the same observations: synthetic pictures with moving
blobs, menus and game-over screens, over several games with different briefs. The model lanes are
replaced by a scripted stand-in that answers each request a fixed number of decisions later with the
next reply of a fixed list (controllers, kernels, turn moves, menu clicks, scores in many forms), so
nothing depends on the clock. Every reply goes through the agent's OWN parser. The two streams of
actions (tool and parameters) are then compared decision by decision.

It proves that the candidate, configured with --set, is the reference in everything this stream
exercises. It says nothing about how well either plays.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path

PARITY = ("use_lenient_code=false,use_soft_sandbox=false,use_reject_feedback=false,use_tracker_fixes=false,use_path_guard=false,"
          "use_menu_stack=false,use_attempt_tournament=false,use_compound_agency=false,use_probe_pulses=false,"
          "use_colour_lock=false,use_free_code_prompt=false,use_fast_turns=false,use_turn_recovery=false,"
          "use_live_review=false,use_v6_scoring=false,use_nav=false")

BRIEFS = [
    ("Stay on the green line to preserve health, collect blue healing squares, and avoid orange squares. Score is time spent on the line.",
     "Press Space to start, and again after dying; use the arrow keys to steer."),
    ("Shoot the red ships, avoid the purple mines and collect green gems.",
     "Click Play. WASD to move, mouse to aim, hold the left mouse button to fire."),
    ("Explore a turn-based dungeon and reach the stairs. Score is the floor number.",
     "Press any key to begin; use the arrow keys for one grid step per press."),
    ("Click the cookies to earn money and buy upgrades. Score is the money earned.", "Click Play. Left-click to act."),
    ("Jump over the red spikes and collect the yellow coins.", "Click Start. Arrow keys move, Space jumps."),
]

CODE_A = "def control(s):\n    p = s.me() or s.nearest(s.find('blue'), 500, 900)\n    foes = s.find('red')\n    if not p or not foes:\n        return 'hold Space'\n    f = s.nearest(foes, p.x, p.y)\n    return 'hold ArrowLeft' if f.x > p.x else 'hold ArrowRight'"
CODE_B = "def control(s):\n    s.mem['n'] = s.mem.get('n', 0) + 1\n    return 'hold ArrowUp 200' if s.mem['n'] % 2 else 'tap Space'"
CODE_LAMBDA = "def control(s):\n    b = sorted(s.things(), key=lambda q: -q.n)\n    return 'hold ArrowRight' if b else 'tap Space'"
CODE_CRASH = "def control(s):\n    return s.find('red')[99].x"


def fence(code):
    return "CODE:\n```python\n" + code + "\n```"


COACH = [
    "SCREEN: a menu\nSTATE: menu\nSCORE: ?\nMODE: live\nACT: click 500 620\nKERNEL: none\nCODE: none\nLEARNED: a menu\nPLAN: start",
    "SCREEN: play\nSTATE: playing\nSCORE: 12\nMODE: live\nACT: hold ArrowLeft 400\nKERNEL: none\n" + fence(CODE_A) + "\nLEARNED: x\nPLAN: y",
    "SCREEN: play\nSTATE: playing\nSCORE: 1,250 points\nMODE: live\nACT: wait 100\nKERNEL: keep\nCODE: keep\nLEARNED: x\nPLAN: y",
    "SCREEN: play\nSTATE: playing\nSCORE: 40\nMODE: live\nACT: wait 100\nKERNEL: none\n" + fence(CODE_LAMBDA),
    "SCREEN: play\nSTATE: playing\nSCORE: 1050 (best), current run $60\nMODE: live\nACT: wait 100\n"
    "KERNEL: {\"type\":\"field\",\"player\":\"blue\",\"bad\":[\"red\"],\"good\":[\"yellow\"],\"keys\":{\"left\":\"ArrowLeft\",\"right\":\"ArrowRight\"}}\nCODE: none",
    "SCREEN: over\nSTATE: gameover\nSCORE: 77\nMODE: live\nACT: tap Space\nKERNEL: keep\nCODE: keep",
    "SCREEN: play\nSTATE: playing\nSCORE: 90\nMODE: live\nACT: wait 100\nKERNEL: none\n" + fence(CODE_B),
    "SCREEN: board\nSTATE: playing\nSCORE: 3\nMODE: turns\nACT: tap ArrowDown; tap ArrowDown; tap ArrowLeft\nKERNEL: none\nCODE: none\nPLAN: go down",
    "SCREEN: board\nSTATE: playing\nSCORE: 3\nMODE: turns\nACT: tap ArrowDown\nKERNEL: none\nCODE: none",
    "SCREEN: board\nSTATE: playing\nSCORE: floor 2\nMODE: turns\nACT: tap ArrowRight; tap ArrowUp\nKERNEL: none\nCODE: none",
    "SCREEN: play\nSTATE: playing\nSCORE: 200\nMODE: live\nACT: click 300 400\nKERNEL: {\"type\":\"click\",\"targets\":[\"yellow\"],\"rate\":4}\nCODE: none",
    "SCREEN: play\nSTATE: playing\nSCORE: 150\nMODE: live\nACT: wait 100\nKERNEL: none\n" + fence(CODE_CRASH),
    "SCREEN: play\nSTATE: playing\nSCORE: 260\nMODE: live\nACT: wait 100\nKERNEL: none\n" + fence("import os\n" + CODE_B),
    "SCREEN: play\nSTATE: playing\nSCORE: ?\nMODE: live\nACT: hold ArrowRight+Space 300\nKERNEL: none\nCODE: none",
    "not a formatted reply at all",
    "SCREEN: play\nSTATE: playing\nSCORE: 300\nMODE: live\nACT: wait 100\nKERNEL: {broken json\nCODE: keep",
]
ACTOR = ["hold ArrowLeft 400", "click 512 640", "tap Space", "hold ArrowRight+ArrowUp 600", "wait 200", "ACT: tap Enter",
         "move 300 300; click 300 300", "hold d 500", "", "jump"]

CHILD = r'''
import io, json, os, random, sys
root, harness, shim, steps, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, harness); sys.path.insert(0, root)
try:
    import cv2  # noqa: F401
except ImportError:
    sys.path.insert(0, shim)
import numpy as np
from PIL import Image
from gga import protocol
from kestrel import coach as coachmod
from kestrel.core import KestrelAgent
spec = json.loads(os.environ["PARITY_SPEC"])
strict = "strict_score" in coachmod.parse_reply.__code__.co_varnames


class Lane:
    """Stand-in for Coach / Actor: the reply to a request comes `delay` decisions later, from a fixed list."""
    def __init__(self, replies, delay, actor, cfg):
        self.replies, self.delay, self.actor, self.cfg = replies, delay, actor, cfg
        self.ready, self.busy, self.n, self.wait, self.meta = True, False, 0, 0, None
        self.stats = {"calls": 0, "errors": 0, "fallbacks": 0, "seconds": 0.0}
        self.history = []
    def new_game(self):
        self.busy, self.meta = False, None
    def available(self):
        return True
    def ask(self, images, text, meta):
        if self.busy:
            return False
        self.busy, self.wait, self.meta = True, self.delay, meta
        return True
    def tick(self):
        if self.busy:
            self.wait -= 1
    def poll(self):
        if not self.busy or self.wait > 0:
            return None
        self.busy = False
        text = self.replies[self.n % len(self.replies)]
        self.n += 1
        if self.actor:
            line = text.replace("ACT:", "").strip()
            fields = {"ACT": line} if line else {}
        elif strict:
            fields = coachmod.parse_reply(text, bool(self.cfg.get("use_v6_scoring")),
                                          bool(self.cfg.get("use_lenient_code", True))) if text else {}
        else:
            fields = coachmod.parse_reply(text) if text else {}
        return {"fields": fields, "raw": text, "error": None, "took_s": 0.2 * self.delay, "meta": self.meta}


def picture(w, h, rng, i, kind):
    a = np.full((h, w, 3), (30, 40, 60), np.uint8)
    if kind == "menu":
        for k, y in enumerate((0.45, 0.58, 0.71)):
            a[int(h * y):int(h * y) + h // 14, w // 2 - w // 8:w // 2 + w // 8] = (200, 200, 210)
        return a
    if kind == "over":
        a[:] = (20, 20, 20)
        a[h // 2 - h // 12:h // 2 + h // 12, w // 2 - w // 5:w // 2 + w // 5] = (180, 30, 30)
        return a
    a[:, w // 2 - 3:w // 2 + 3] = (60, 200, 60)
    px = int(w * (0.5 + 0.3 * np.sin(i / 7.0)))
    a[int(h * 0.82):int(h * 0.82) + h // 16, px:px + w // 20] = (40, 120, 255)
    for k in range(5):
        x = int((k * 197 + i * (9 + 3 * k)) % (w - 60))
        y = int((k * 131 + i * (7 + 2 * k)) % int(h * 0.7))
        a[y:y + h // 18, x:x + w // 24] = [(220, 40, 40), (255, 165, 0), (240, 220, 40), (160, 60, 200), (40, 200, 220)][k]
    if rng.random() < 0.3:
        x, y = int(rng.integers(0, w - 30)), int(rng.integers(0, h - 30))
        a[y:y + 20, x:x + 20] = rng.integers(0, 255, 3)
    return a


def jpeg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=85); return b.getvalue()


agent = KestrelAgent()
agent.coach = Lane(spec["coach"], 6, False, agent.cfg) if agent.coach is not None else None
agent.actor = Lane(spec["actor"], 2, True, agent.cfg) if agent.actor is not None else None
rng = np.random.default_rng(seed)
pick = random.Random(seed)
out = []
game, t, last, size = -1, 1e9, {}, (1600, 1000)
for i in range(steps):
    if i % spec["game_len"] == 0:
        game += 1
        t, last = 0.0, {}
        size = [(640, 640), (1600, 1000), (1600, 900)][game % 3]
        brief = spec["briefs"][game % len(spec["briefs"])]
        tools = protocol.tools(*size)
    t = round(t + 0.2, 2)
    j = i % spec["game_len"]
    kind = "menu" if j < 6 or 200 <= j < 204 else "over" if (j % 90) in range(80, 84) else "play"
    img = jpeg(picture(size[0], size[1], rng, i, kind))
    info = {"description": brief[0], "controls": brief[1], "width": size[0], "height": size[1], "remaining_s": 600.0 - t,
            "fps": 20, "grid_frames": 4}
    obs = protocol.Observation(image=img, elapsed_s=t, info=info, frame=int(round(t * 20)), frames=[(t, img)],
                               held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0, last_action=last)
    for lane in (agent.coach, agent.actor):
        if lane is not None:
            lane.tick()
    a = agent.step(obs, tools)
    protocol.validate(a.tool, a.params, size[0], size[1])
    out.append([a.tool, a.params])
    ok = pick.random() > 0.03
    last = {"tool": a.tool, "ok": ok, "error": None if ok else "refused", "frame": int(round(t * 20)) + 1 if ok else None}
print(json.dumps({"actions": out, "errors": agent.errors, "games": agent.games,
                  "coach_replies": agent.coach.n if agent.coach else 0, "actor_replies": agent.actor.n if agent.actor else 0}))
'''


def run(root: Path, harness: Path, steps: int, seed: int, settings: str, llm: bool) -> dict:
    env = dict(os.environ)
    env["KESTREL_SET"] = ",".join(x for x in (settings, "log=false", "" if llm else "use_llm=false") if x)
    env["PARITY_SPEC"] = json.dumps({"coach": COACH, "actor": ACTOR, "briefs": BRIEFS, "game_len": 300})
    shim = str(Path(__file__).resolve().parent / "cv2shim")
    r = subprocess.run([sys.executable, "-c", CHILD, str(root), str(harness), shim, str(steps), str(seed)],
                       capture_output=True, text=True, env=env)
    if r.returncode:
        sys.exit(f"{root}: the agent run failed\n{r.stderr[-3000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--reference", required=True, help="folder with the reference agent (agent.py, kestrel/)")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--set", default=PARITY, help="KESTREL_SET for the candidate (default: every addition off)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    harness = Path(args.harness).resolve()
    bad = 0
    for llm in (True, False):
        for seed in range(args.seeds):
            ref = run(Path(args.reference).resolve(), harness, args.steps, seed, "use_llm=true" if llm else "", llm)
            new = run(Path(args.candidate).resolve(), harness, args.steps, seed,
                      args.set + (",use_llm=true" if llm else ""), llm)
            diff = [i for i, (a, b) in enumerate(zip(ref["actions"], new["actions"])) if a != b]
            sent = sum(1 for a in ref["actions"] if a[0] != "skip")
            print(f"model lanes {'on ' if llm else 'off'} seed {seed}: {len(ref['actions'])} decisions over {ref['games']} games, "
                  f"{sent} inputs sent, {ref['coach_replies']} coach and {ref['actor_replies']} actor replies; "
                  f"internal errors {ref['errors']} / {new['errors']}; differing decisions: {len(diff)}")
            if diff:
                bad += 1
                i = diff[0]
                print(f"   first difference at decision {i}:\n     reference {json.dumps(ref['actions'][i])[:300]}\n"
                      f"     candidate {json.dumps(new['actions'][i])[:300]}")
    if bad:
        sys.exit("NOT identical")
    print("identical: with its additions off, the candidate decides exactly as the reference")


if __name__ == "__main__":
    main()
