"""v15b audit: CPU checks for issues still in the code after the v15 review fixes.

Run from agent_src/kestrel with PYTHONPATH=../../harness:  python runs/check_v15b_audit.py
Each check prints CONFIRMED (the problem is there) or 'not reproduced / fixed'. Same style as check_v15_breaks.py.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))

from kestrel.core import KestrelAgent  # noqa: E402
from kestrel.judge import Judge  # noqa: E402
from kestrel.kernels import CodeController  # noqa: E402
from gga.protocol import Observation  # noqa: E402

RESULTS = []
FIX = "--fix" in sys.argv          # run with cfg use_judge_fix2 on: every N1-N4 line should then say 'fixed'


def report(tag, confirmed, detail):
    RESULTS.append((tag, confirmed))
    print(f"{tag}: {'CONFIRMED' if confirmed else 'not reproduced / fixed'} - {detail}")


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


IMG0 = np.full((160, 240, 3), 30, np.uint8)
INFO = {"description": "Collect coins. Score is coins collected.", "controls": "Arrow keys move.",
        "width": 240, "height": 160}


def fresh(**over):
    ag = KestrelAgent()
    ag.cfg.update(log=False, use_actor=False, use_score_sensor=False, use_judge_fix2=FIX, **over)
    ag.actor = ag.sensor = None
    o = Observation(image=jpeg(IMG0), elapsed_s=0.0, info=INFO, frames=[(0.0, jpeg(IMG0))],
                    held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0,
                    last_action={}, frame=0)
    ag._new_game(o, [])
    ag._step(o, [], 0)
    return ag, ag.g


def code(key):
    return CodeController(f"def control(s):\n    return 'hold {key}'")


# ---------------------------------------------------------------- N1 minimize: dying early = best finishing time
# judge.attempt_over: minimize -> val = -att_vals[-1] (the LAST reading of the attempt). An attempt that ends in a
# death has a small running timer, so it scores as a fast finish. Race/time-trial games end most attempts this way.
j = Judge(direction="min", per_attempt=True, fix=FIX)
j.play(0.0, "finisher")
for t in range(0, 62, 2):                        # finishes the course in 60 s (timer 0 -> 60)
    j.reading(float(t), float(t))
j.attempt_over(62.0)
j.play(63.0, "crasher")
for t in range(63, 75, 2):                       # crashes after 10 s: the timer read 0..10, then game over
    j.reading(float(t), float(t - 63))
j.attempt_over(75.0)
mf, mc = j.mark("finisher", 76.0), j.mark("crasher", 76.0)
report("N1 minimize rewards dying", mc is not None and (mf is None or mc > mf),
       f"finisher (60 s lap) mark {mf}, crasher (died at 10 s) mark {mc}: best arm = {j.best(76.0)}")

# ---------------------------------------------------------------- N2 a fast-growing score is never accepted
# judge.reading: a reading > 5x the median of the last 3 ACCEPTED readings is held until the next one is 'close'
# (_close: within 3 or within 2x). A score that more than doubles between readings (idle/clicker growth, combo
# multipliers, 100-point pickups from a low base) is never confirmed, and the median never moves.
j = Judge(per_attempt=False, fix=FIX)
j.play(0.0, "A")
series = [0, 0, 0, 5, 12, 30, 70, 160, 380, 900, 2100, 5000, 11800]
acc = [j.reading(float(2 * i), float(v)) for i, v in enumerate(series)]
report("N2 fast growth never accepted", j.arms["A"]["best"] is not None and j.arms["A"]["best"] < 100,
       f"readings {series[3:]} -> accepted {sum(acc[3:])} of {len(series) - 3}; arm best {j.arms['A']['best']}")

# ---------------------------------------------------------------- N3 mean-of-attempts vs a best-of-run metric
# judge.mark (attempt mode) = mean of the last <= 6 whole attempts; the docstring says 'mean of its best two'.
# The harness scores the run's BEST reading. An arm that cannot exceed the record adds nothing, yet the judge prefers
# a consistent arm under the record over the arm that set it.
j = Judge(per_attempt=True, fix=FIX)
t = 0.0
for arm, vals in (("record_setter", [3, 3, 30, 3]), ("steady", [12, 12, 12, 12])):
    j.play(t, arm)
    for v in vals:
        j.att_t0 = t
        j.reading(t + 1, float(v)); j.reading(t + 2, float(v))
        t += 5
        j.attempt_over(t)
best = j.best(t + 1)
report("N3 judge ranks by mean, harness scores max", best == "steady",
       f"marks: record_setter {j.mark('record_setter', t + 1)} (best attempt 30), steady {j.mark('steady', t + 1)} "
       f"(best 12) -> judge plays '{best}'; run best is already 30, so 'steady' can add 0")

# ---------------------------------------------------------------- N4 a broken controller is reinstalled as 'best'
# core._decide: on errors >= 3 the judge's best other arm is installed from judge_ctls. judge.best() does not know
# which arms are broken, and the stored CodeController still has errors >= 3, so it is stopped again on its first
# step and the next 'best' (maybe the one just stopped) comes back: controllers flip every step, nothing plays.
ag, g = fresh(use_judge=True)
A = CodeController("def control(s):\n    return s.mem['missing']")       # always KeyError
B = CodeController("def control(s):\n    return s.mem['also_missing']")
for c, val in ((A, 50.0), (B, 40.0)):
    ag._install(c, "coach")
    g.judge_trial = None
    for k in range(40):
        g.t += 0.5
        g.scores.append((g.t, val + k))
        ag._judge_tick()
    g.judge_trial = None
o = Observation(image=jpeg(IMG0), elapsed_s=g.t, info=INFO, frames=[(g.t, jpeg(IMG0))],
                held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0, last_action={},
                frame=int(g.t * 20))
g.phase, g.mode = "play", "live"
seq = []
for _ in range(12):
    g.t += 0.2
    try:
        ag._decide(o)
    except Exception:  # noqa: BLE001
        pass
    seq.append("A" if g.ctl is A else "B" if g.ctl is B else "-")
flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b and "-" not in (a, b))
report("N4 broken controllers ping-pong", flips >= 3,
       f"controller per step after both crashed: {''.join(seq)} ({flips} swaps in 12 steps)")

# ---------------------------------------------------------------- N5 how many coach controllers ever play
# core._judge_tick: a trial lasts judge_trial_s (40 s) with evidence, up to 2x without; then judge_rest_until = +40 s.
# New code in between waits in ctl_next and is REPLACED by newer code. Lab 6: coach replies every 12-30 s, 59% with CODE.
for readings in (True, False):
    ag, g = fresh(use_judge=True)
    ag._install(code("ArrowUp"), "coach")
    offered, played, n = 0, set(), 0
    while g.t < 600.0:
        g.t += 0.2
        n += 1
        if n % 100 == 0:                             # new coach CODE every 20 s
            offered += 1
            ag._judge_offer(code(f"Key{chr(65 + offered % 26)}{offered}"))
        if readings and n % 10 == 0:
            g.scores.append((g.t, float(n)))
        ag._judge_tick()
        played.add(g.ctl_key)
    report(f"N5 controllers that ever play ({'with' if readings else 'without'} score readings)",
           len(played) - 1 < offered / 2,
           f"{offered} offered in 10 min, {len(played) - 1} ever installed; the rest were replaced while waiting")

print()
bad = [t for t, c in RESULTS if c]
print(f"{len(bad)} of {len(RESULTS)} confirmed: {', '.join(bad)}")
