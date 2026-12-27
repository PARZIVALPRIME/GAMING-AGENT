"""v13 checks: parity with v12 when the new switches are off, score parsing, prompt gating, kernel trial and the
controller contest on synthetic sensor readings."""
import re
import sys

import numpy as np

sys.path.insert(0, 'agent'); sys.path.insert(0, r'..\generalist-gaming-agent')
from kestrel import coach as C
from kestrel.cfg import DEFAULTS
from kestrel.core import KestrelAgent, Game
from kestrel.kernels import CycleKernel, make_kernel

# 1. parity: switches off -> the v12 prompt, built the v12 way
cfg = dict(DEFAULTS)
old = C.SYSTEM
old = old.replace(C._CYCLE_LINE, C._CYCLE_LINE + C._JUMP_LINE).replace(C._RUNNER_V51, C._RUNNER_JUMP)
a = "- Tower defence:"
old = old.replace(C._CYCLE_LINE, C._CYCLE_LINE + C._BLOCKS_LINE).replace(a, C._BLOCKS_TACTIC + a)
old = old.replace(C._CYCLE_LINE, C._CYCLE_LINE + C._PADDLE_LINE).replace(a, C._PADDLE_TACTIC + a)
assert C.build_system(cfg) == old, "prompt differs from v12 with the v13 switches off"
co = C.Coach(cfg)
co.new_game("Score is the dollars earned. Use the arrow keys.")
assert co.system == old, "gating applied while use_tactic_gate is off"
print("1. parity: v12 prompt with all v13 switches off")

# 2. score parsing
cases = {"SCORE: 1,240": 1240.0, "SCORE: ? (distance not shown; mph 40)": None, "SCORE: 40 mph": None,
         "SCORE: $350 earned": 350.0, "SCORE: 12 (best 300)": 12.0, "SCORE: 3 lives": None, "SCORE: level 3": None}
for line, want in cases.items():
    got = C.parse_reply(line + "\nMODE: live", score_fix=True)["SCORE_NUM"]
    assert got == want, (line, got, want)
assert C.parse_reply("SCORE: ? (mph 40)\nMODE: live")["SCORE_NUM"] == 40.0          # v12 behaviour kept when off
assert C.parse_reply("SCORE_BOX: 10 20 200 60\nSCORE: 5")["SCORE_BOX"] == "10 20 200 60"
print("2. score fix:", len(cases), "cases; v12 parsing unchanged when off; SCORE_BOX parsed")

# 3. gating
on = dict(cfg, use_tactic_gate=True, use_score_fix=True, use_score_sensor=True, use_epoch_bandit=True)
offline = C.build_system(on, "Stay on the line, dodge orange squares, collect blue ones. Score is time on the line.")
tetris = C.build_system(on, "Falling blocks: rotate and place the pieces to clear rows.")
for name, s in (("off_line", offline), ("tetris", tetris)):
    print(f"3. {name}: blocks={'\"type\":\"blocks\"' in s} paddle={'\"type\":\"paddle\"' in s} "
          f"jump={'\"type\":\"jump\"' in s} merge={'\"type\":\"merge\"' in s} score_box={'SCORE_BOX:' in s} "
          f"bandit={'CONTROLLERS lists' in s}")
assert '"type":"blocks"' not in offline and '"type":"blocks"' in tetris and "SCORE_BOX:" in offline

# 4. kernel trial: a bound jump kernel is not replaced by CODE in its first 45 s
ag = KestrelAgent()
ag.cfg.update(on, use_kernel_stick=True, kernel_trial_s=45)
ag.g = g = Game({'description': 'Jump over cacti.', 'controls': 'Space jumps.'}, ag.cfg, (1600, 1000))
g.t, g.sig, g.view = 10.0, np.zeros((16, 16), np.float32), np.zeros((50, 80, 3), np.uint8)
g.s.update(g.view, None, 3, 0.0, [], (0.0, 0.0), 5)
ag._install(make_kernel({"type": "jump", "mode": "runner"}, ag.cfg), "coach")


class Obs:
    info, frame = {}, 0


def reply(**f):
    f.setdefault('STATE', 'playing'); f.setdefault('MODE', 'live'); f.setdefault('SCORE_NUM', None)
    ag.coach.poll = lambda: {'fields': f, 'raw': '', 'error': None, 'took_s': 1.0,
                             'meta': {'t': g.t, 'why': 'routine', 'sig': g.sig, 'game': ag.games}}
    ag._poll_coach(Obs())


ag.g.ctl.seen = "ground at 800"            # it sees its game
g.t = 20.0
reply(KERNEL='none', CODE='def control(s):\n    return "tap Space"')
t1 = type(g.ctl).__name__
g.t = 60.0
reply(KERNEL='none', CODE='def control(s):\n    return "tap Space"')
print(f"4. kernel trial: CODE at 10 s into the trial -> {t1}; after the trial -> {type(g.ctl).__name__}")
assert t1 == "JumpKernel" and type(g.ctl).__name__ == "CodeController"

# 5. contest on synthetic sensor readings: A gains 10/s, B gains nothing; B is tried, A comes back
ag = KestrelAgent()
ag.cfg.update(on)
ag.sensor = C.Sensor(ag.cfg)
ag.games = 1
ag.g = g = Game({'description': 'Score is points.', 'controls': 'Arrows.'}, ag.cfg, (1600, 1000))
g.phase, g.mode = "play", "live"
A, B = CycleKernel({'keys': ['ArrowLeft']}, ag.cfg), CycleKernel({'keys': ['ArrowRight']}, ag.cfg)
ag._install(A, "coach")
score = 0.0
log = []
for step in range(0, 1500):                 # 300 s at 5 Hz
    g.t = step * 0.2
    if step % 5 == 0:                        # one reading a second
        score += 10.0 if g.ctl is A else 0.0
        ag.sensor.poll = (lambda v=score, t=g.t: {'fields': {'VALUE': v}, 'raw': '', 'error': None, 'took_s': .3,
                                                    'meta': {'t': t, 'game': 1}})
        ag._poll_sensor()
    if step == 300:                          # at 60 s the coach offers B
        ag._offer(B)
    ag._epoch_tick()
    log.append('A' if g.ctl is A else 'B')
share = log[400:].count('A') / len(log[400:])
print(f"5. contest: rates { {k[:30]: [round(r) for r in v['rates']] for k, v in g.arms.items()} }; A plays {share:.0%} after 80 s")
assert share > 0.6 and any(v['rates'] and max(v['rates']) == 0 for v in g.arms.values())
print("all v13 checks passed")
