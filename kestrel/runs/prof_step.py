"""Where one agent step spends its CPU, v15 switches vs v14 (no model; looks taught 6 kinds by hand).

    python runs/prof_step.py --harness ..\\generalist-gaming-agent
"""
import argparse
import cProfile
import io
import os
import pstats
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--harness", required=True)
ap.add_argument("--steps", type=int, default=300)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.harness).resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

V15 = "use_card=true,use_looks=true,use_skills=true,use_code_gate=true,use_judge=true,use_judge_fix2=true,use_move_queue=true"
V14 = "use_card=false,use_looks=false,use_skills=false,use_code_gate=false,use_judge=false,use_judge_fix2=false,use_move_queue=false"
rng = np.random.default_rng(0)
bg = rng.integers(0, 50, (1000, 1600, 3)).astype(np.uint8)


def jpeg(t):
    a = bg.copy()
    for i in range(25):
        x, y = int((80 + 61 * i + 9 * t) % 1500), int((40 + 37 * i) % 900)
        a[y:y + 30, x:x + 30] = (210, 70, 60) if i % 3 else (60, 210, 70)
    a[500:540, 800 + t % 300:840 + t % 300] = (240, 240, 40)
    a[200:240, 300:340] = (35, 35, 35)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=85)
    return b.getvalue()


FR = [jpeg(t * 7) for t in range(12)]


def run(sets):
    os.environ["KESTREL_SET"] = "use_llm=false,log=false," + sets
    for m in [m for m in sys.modules if m == "kestrel" or m.startswith("kestrel.")]:
        del sys.modules[m]
    from gga import protocol
    from kestrel.core import KestrelAgent
    agent = KestrelAgent()
    tools = protocol.tools(1600, 1000)
    info = {"description": "Shoot the red ships and collect green gems.", "controls": "WASD to move, mouse to aim.",
            "width": 1600, "height": 1000, "remaining_s": 600.0, "fps": 20, "grid_frames": 4}
    times, el = [], 0.0
    prof = cProfile.Profile()
    for i in range(args.steps):
        el += 0.2
        obs = protocol.Observation(image=FR[i % 12], elapsed_s=round(el, 2), info=dict(info), frame=int(el * 20),
                                   frames=[(el - 0.15, FR[(i + 11) % 12]), (el, FR[i % 12])],
                                   held={"keys": [], "buttons": [], "pointer": None}, program_left_s=0.0,
                                   last_action={"tool": "sequence", "ok": True, "error": None, "frame": int(el * 20)})
        if i == 5 and getattr(agent, "g", None) is not None and agent.g.looks is not None:
            v = agent.g.view
            for name, box in {"player": (500, 500, 525, 540), "enemy": (50, 40, 70, 75), "gem": (88, 77, 107, 113),
                              "rock": (187, 200, 212, 240), "wall": (0, 900, 999, 999),
                              "button": (800, 800, 900, 860)}.items():
                agent.g.looks.teach(name, box, v, el)
        t0 = time.perf_counter()
        if i >= 20:
            prof.enable()
        agent.step(obs, tools)
        if i >= 20:
            prof.disable()
        times.append(1000 * (time.perf_counter() - t0))
    t = np.array(times[20:])
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(18)
    return t, s.getvalue()


for tag, sets in (("v14", V14), ("v15", V15)):
    t, rep = run(sets)
    print(f"===== {tag}: step p50 {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms, max {t.max():.1f} ms")
    print("\n".join(rep.splitlines()[:40]))
