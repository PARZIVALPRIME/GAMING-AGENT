"""v15.1 review checks (CPU only, no model). Each prints CONFIRMED (the hole is in the code) or not.

    cd kestrel && PYTHONPATH=<harness dir> python runs/check_v151_review.py

L2 card gate words open the one-button jump lines for a steering game
L3 young-code protection drops (does not queue) the coach's next controller in a survival game
L4 the score sensor is trusted in survival games with no agreement, and asks about every 0.8 s while a timer runs
L5 prompt growth: v15 system prompt vs v14 (input tokens on every coach call)
L6 dry run on frames from a dead attempt rejects a controller that is fine in play (phase filter is 'play' only)
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
os.environ["KESTREL_SET"] = "log=false"
from kestrel import card as card_mod, coach as C  # noqa: E402
from kestrel.cfg import DEFAULTS  # noqa: E402
from kestrel.core import KestrelAgent  # noqa: E402
from kestrel.kernels import CodeController  # noqa: E402
from gga.protocol import Observation  # noqa: E402

RES = []


def report(tag, confirmed, detail):
    RES.append((tag, confirmed))
    print(f"{tag}: {'CONFIRMED' if confirmed else 'not reproduced / fixed'} - {detail}")


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


OFF = ("Stay on the green line to preserve health, collect blue healing squares, and avoid orange squares. "
       "Score is time spent on the line.", "Press Space to start, and again after dying; use the arrow keys to steer.")
V15 = dict(use_card=True, use_looks=True, use_skills=True, use_code_gate=True, use_judge=True, use_judge_fix2=True,
           use_move_queue=True, use_score_sensor=True)
LAB = dict(DEFAULTS, use_tactic_gate=True, use_jump_kernel=True, use_blocks_kernel=True, use_paddle_kernel=True,
           use_score_fix=True, use_wide_gate=True)

# ---------------------------------------------------------------- L2
brief = f"{OFF[0]} {OFF[1]}"
plain = C.build_system(LAB, brief)
for fam in ("runner", "dodge", "racing", "other"):
    words = card_mod.gate_words({"family": fam})
    gated = C.build_system(LAB, f"{brief} {words}") if words else plain
    if fam == "runner":
        runner_jump = C._JUMP_LINE in gated and C._JUMP_LINE not in plain
report("L2 card opens jump lines on a steering game", runner_jump,
       "Off Line brief: jump kernel line in v14 prompt: %s; after a card with family=runner: %s (the card prompt "
       "offers 'runner' for endless games; Space is also Off Line's restart key)" % (C._JUMP_LINE in plain, runner_jump))

# ---------------------------------------------------------------- L5
v14p = C.build_system(LAB, brief)
v15p = C.build_system(dict(LAB, use_looks=True, use_skills=True, use_move_queue=True, use_score_sensor=True), brief)
report("L5 prompt growth", len(v15p) > 1.1 * len(v14p),
       f"system prompt {len(v14p)} -> {len(v15p)} chars (+{len(v15p) - len(v14p)}, ~{(len(v15p) - len(v14p)) // 4} tokens per call); "
       "the reply must also carry OBJECTS and SCORE_BOX lines")


# ---------------------------------------------------------------- helpers for agent-level checks
def fresh(**over):
    ag = KestrelAgent()
    ag.cfg.update(log=False, use_actor=False, **over)
    ag.actor = ag.sensor = ag.carder = None
    info = {"description": OFF[0], "controls": OFF[1], "width": 240, "height": 240}
    img = np.full((240, 240, 3), 30, np.uint8)
    o = Observation(image=jpeg(img), elapsed_s=0.0, info=info, frames=[(0.0, jpeg(img))],
                    held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0, last_action={}, frame=0)
    ag._new_game(o, [])
    ag._step(o, [], 0)
    return ag, ag.g


class OneReply:
    def __init__(self, fields, t, game):
        self.r = {"fields": fields, "raw": "", "error": None, "took_s": 5.0,
                  "meta": {"t": t, "why": "test", "sig": None, "game": game}}
        self.busy = False

    def poll(self):
        r, self.r = self.r, None
        return r

    def available(self):
        return False


def l3(gate):
    ag, g = fresh(use_code_gate=gate, use_judge=False)
    g.phase, g.mode, g.attempts, g.att_start = "play", "live", 3, 100
    old = CodeController("def control(s):\n    return 'hold ArrowLeft'")
    g.t = 20.0
    ag._install(old, "coach")
    g.ctl_log = ["hold ArrowLeft"] * 8
    g.t = 30.0                                       # 10 s old, no errors, dies every 4 s (survival game)
    new_src = "def control(s):\n    return 'hold ArrowRight'"
    ag.coach = OneReply({"STATE": "playing", "MODE": "live", "CODE": new_src, "KERNEL": "none", "SCORE_NUM": None}, 29.0, ag.games)
    ag._poll_coach(None)
    queued = g.ctl_next is not None and getattr(g.ctl_next[0], "source", "") == new_src
    playing = getattr(g.ctl, "source", "") == new_src
    return queued or playing


v14_keeps, v15_keeps = l3(False), l3(True)
report("L3 young-code gate drops the fix", v14_keeps and not v15_keeps,
       f"coach sends a new CODE 10 s after the last one: kept for the next attempt without the gate: {v14_keeps}; "
       f"with use_code_gate: {v15_keeps} (refused, not queued; the coach is told 'Reply CODE: keep')")

# ---------------------------------------------------------------- L4
ag, g = fresh(use_score_sensor=True)
g.sense_hits, g.sense_varied, g.sense_agree = [True] * 4, True, False
report("L4 sensor trusted without agreement in survival games", ag._sensor_ok() and g.brief.survival,
       "Brief.survival -> _sensor_ok() is True with sense_agree False: any changing number in the coach's SCORE_BOX "
       "(a timer, health) is trusted; in a survival game the number changes every step, so the sensor asks every "
       f"sensor_min_gap_s = {DEFAULTS.get('sensor_min_gap_s')} s for the whole game")

# ---------------------------------------------------------------- L6
def l6(gate):
    ag, g = fresh(use_code_gate=gate)
    live = np.full((240, 240, 3), 30, np.uint8)
    live[:, 100:110] = (40, 200, 60)                 # the green line: the controller reads it
    o = Observation(image=jpeg(live), elapsed_s=0.2, info={"description": OFF[0], "controls": OFF[1]},
                    frames=[(0.2, jpeg(live))], held={"keys": [], "buttons": [], "pointer": None},
                    program_left_s=0.0, last_action={"tool": "skip", "ok": True}, frame=4)
    ag._perceive(o)
    dead = np.full((240, 240, 3), 200, np.uint8)     # the death screen of the attempt just lost: still phase 'play'
    g.rec = [(float(k), dead, None, 3, [], (0.0, 0.0), 5, (0.0, 0.0), None) for k in range(8)]
    src = ("def control(s):\n    b = s.find('green')[0]\n    return 'hold ArrowLeft' if b.x < 500 else 'hold ArrowRight'")
    return ag._try(lambda: CodeController(src), "code"), g.ctl_error


ok14, _ = l6(False)
ok15, err = l6(True)
report("L6 dry run on a death screen", ok14 is not None and ok15 is None,
       f"a controller that reads the line (fine on the live frame) is accepted without the gate: {ok14 is not None}; "
       f"with the gate: {ok15 is not None} ({str(err)[:100]})")

print(f"{sum(c for _, c in RES)} of {len(RES)} confirmed")
