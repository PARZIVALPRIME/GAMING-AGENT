"""v12+ checks (CPU, no model, no browser): python kestrel/runs/check_v12plus.py

1. the v12 offline test suite (local_eval/test_agent.py) run against v12plus/agent;
2. control contract: detection from controls text and the ops it lets through;
3. objects: a boxed sprite is found again after it moves, among look-alikes of another colour; time per call;
4. coach: the OBJECTS prompt lines and field parsing;
5. agent: reflect notes, cross-game memory and endgame text reach the coach request; OBJECTS from a reply are learned.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AGENT = ROOT / "v12plus" / "agent"
HARNESS = ROOT / "generalist-gaming-agent"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(AGENT))

# ---- 1. v12's own offline suite, pointed at v12plus -----------------------------------------------
src = (ROOT / "kestrel" / "local_eval" / "test_agent.py").read_text(encoding="utf-8")
src = src.replace('str(Path(__file__).resolve().parent.parent / "agent")', repr(str(AGENT)))
sys.argv = ["test_agent.py", "--harness", str(HARNESS)]
exec(compile(src, "test_agent(v12plus)", "exec"), {"__name__": "__main__"})
os.environ["KESTREL_SET"] = "use_llm=false,log=false"

from kestrel import coach, objects  # noqa: E402
from kestrel.core import KestrelAgent, contract_of, contract_ops  # noqa: E402
from kestrel import act  # noqa: E402

# ---- 2. contract ------------------------------------------------------------------------------------
assert contract_of("Space is the only control.") == "space"
assert contract_of("Arrow keys move. No mouse input.") == "keyboard"
assert contract_of("Mouse only: click the buttons") == "mouse"
assert contract_of("Arrow keys or WASD to move, click to shoot") == ""
ops = act.parse("click 500 500; tap Space; tap a; hold ArrowLeft+Space 300; hold Mouse 400 400; wait 100")
assert [o[0] for o in contract_ops(ops, "space")] == ["tap", "hold", "wait"]
assert contract_ops(ops, "space")[1][1] == ("Space",)
assert [o[0] for o in contract_ops(ops, "keyboard")] == ["tap", "tap", "hold", "wait"]
assert [o[0] for o in contract_ops(ops, "mouse")] == ["click", "hold", "wait"]
print("2. contract: detection and filtering ok")

# ---- 3. objects -------------------------------------------------------------------------------------
H, W = 300, 480
view = np.zeros((H, W, 3), np.uint8)
view[:] = (20, 30, 90)
def sprite(a, x, y):                       # a two-colour sprite: white body, red top
    a[y:y + 20, x:x + 16] = (240, 240, 240)
    a[y:y + 6, x:x + 16] = (220, 40, 40)
v0 = view.copy()
sprite(v0, 100, 100)
v0[200:220, 300:316] = (220, 40, 40)       # a red decoy (one of the sprite's colours only)
looks = objects.Looks()
looks.update(v0, 0.0)
gx, gy = (100 + 8) * 1000 / W, (100 + 10) * 1000 / H
said = looks.learn({"player": (gx, gy, 16 * 1000 / W, 20 * 1000 / H)}, v0)
assert said == ["player: learned"], said
v1 = view.copy()
sprite(v1, 160, 130)
v1[200:220, 300:316] = (220, 40, 40)
looks.update(v1, 0.2)
t0 = time.perf_counter()
for _ in range(20):
    looks.memo = {}
    b = looks.see("player")
ms = (time.perf_counter() - t0) / 20 * 1000
ex, ey = (160 + 8) * 1000 / W, (130 + 10) * 1000 / H
assert b is not None and abs(b.x - ex) < 25 and abs(b.y - ey) < 25, (b, ex, ey)
assert len(looks.all("player")) >= 1
blank = objects.Looks()
blank.update(view, 0.0)
assert blank.learn({"nothing": (500, 500, 60, 60)}, view) == ["nothing: background only"]
assert objects.parse("OBJECTS: player 100 200 140 260; enemy=300,300,330,340") == {
    "player": (120.0, 230.0, 40.0, 60.0), "enemy": (315.0, 320.0, 30.0, 40.0)}
assert objects.parse("OBJECTS: none") == {}
print(f"3. objects: sprite found after moving ({b.x},{b.y} vs {ex:.0f},{ey:.0f}), decoy ignored, {ms:.1f} ms per see()")

# ---- 4. coach prompt and parsing -------------------------------------------------------------------
from kestrel import cfg as cfgmod  # noqa: E402
base = dict(cfgmod.DEFAULTS)
plain = coach.Coach(base).system
withobj = coach.Coach(dict(base, use_objects=True)).system
assert "s.see(name)" in withobj and withobj.rstrip().endswith("s.see / s.all)") and "s.see(name)" not in plain
f = coach.parse_reply("SCREEN: x\nSTATE: playing\nSCORE: 3\nMODE: live\nACT: tap Space\nOBJECTS: player 1 2 30 40\n"
                      "CODE:\n```python\ndef control(s):\n    return ''\n```")
assert f["OBJECTS"] == "player 1 2 30 40" and "def control" in f["CODE"], f
print("4. coach: OBJECTS prompt lines and field parsing ok")

# ---- 5. agent wiring ----------------------------------------------------------------------------------
os.environ["KESTREL_SET"] = ("use_llm=false,log=false,use_contract=true,use_reflect=true,use_memory=true,"
                             "use_objects=true,use_endgame=true")
from types import SimpleNamespace  # noqa: E402
import io  # noqa: E402
from PIL import Image  # noqa: E402


def jpg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=90)
    return b.getvalue()


def obs(t, img, desc, controls, remaining=500.0):
    return SimpleNamespace(image=jpg(img), frames=[], elapsed_s=t, frame=int(t * 20), program_left_s=0.0,
                           held={}, last_action={"tool": "skip", "ok": True} if t > 0 else {},
                           info={"description": desc, "controls": controls, "remaining_s": remaining,
                                 "width": 1600, "height": 1000})


from gga.protocol import ToolSpec  # noqa: E402,F401
agent = KestrelAgent()
big = np.zeros((1000, 1600, 3), np.uint8)
big[:] = (20, 30, 90)
sprite(big, 700, 500)
tools = []
desc1, ctl1 = "Dodge the falling rocks and collect gems", "Arrow keys move. Space is the only control for jumping."
for i in range(30):
    a = agent.step(obs(i * 0.2, big, desc1, ctl1), tools)
g = agent.g
assert g.contract == "space", g.contract
g.notes = "LEARNED: rocks fall faster after 60 s\nPLAN: stay low"
g.restarts = 1
text = agent._coach_text(obs(6.0, big, desc1, ctl1, remaining=40.0), "routine")
assert "ENDGAME" in text and "CONTROL CONTRACT" in text
# a reflect reply, and an OBJECTS reply learned from the asked view
agent.coach = SimpleNamespace(poll=lambda: None)
g.coach_asked = 1
reply = {"fields": coach.parse_reply("SCREEN: s\nSTATE: playing\nSCORE: 5\nLEARNED: CAUSE: hit by a rock; CHANGE: wait"
                                     " under the ledge\nPLAN: p\nMODE: live\nACT: tap Space\n"
                                     f"OBJECTS: player {700 * 1000 // 1600} {500 * 1000 // 1000} "
                                     f"{716 * 1000 // 1600} {520 * 1000 // 1000}"),
         "error": None, "took_s": 1.0, "meta": {"t": g.t, "why": "game over", "sig": g.sig, "game": agent.games,
                                                "quick_turn": False, "reflect": True, "view": g.view}}
agent.coach = SimpleNamespace(poll=lambda: reply)
agent._poll_coach(obs(6.2, big, desc1, ctl1))
assert g.failures and g.failures[0].startswith("CAUSE: hit by a rock"), g.failures
assert "player" in g.s.looks.items, g.s.looks.said
text = agent._coach_text(obs(6.4, big, desc1, ctl1), "routine")
assert "FAILED ATTEMPTS" in text and "OBJECTS you named" in text
agent.coach = None
# next game with a similar brief: the lesson is offered on the first request
desc2, ctl2 = "Dodge the falling rocks, collect gems and climb", "Arrow keys move. Space jumps."
agent.step(obs(0.0, big, desc2, ctl2), tools)
assert len(agent.lessons) == 1 and agent.g.contract == ""
text = agent._coach_text(obs(0.4, big, desc2, ctl2), "first look")
assert "LESSONS FROM EARLIER GAMES" in text and "hit by a rock" in text, text[-800:]
other = "Build towers along the path"
agent.step(obs(0.0, big, other, "Mouse only: click a tile to build."), tools)
text = agent._coach_text(obs(0.4, big, other, "Mouse only: click a tile to build."), "first look")
assert "LESSONS FROM EARLIER GAMES" not in text
# the contract filters a controller's program, not the start step's
a = agent._send(obs(1.0, big, other, ""), "tap Space; click 500 500", "ctl", time.perf_counter())
assert a.tool == "sequence" and all(not s.get("keys") for s in a.params["steps"]), a.params
print("5. agent: contract, reflect, objects, memory, endgame reach the coach request; all v12+ checks passed")
