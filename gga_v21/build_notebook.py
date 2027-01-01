#!/usr/bin/env python3
"""Build the agent2 (Atlas) submission notebook from submissions/version-12-0.392.ipynb.

    python build_notebook.py --base ../submissions/version-12-0.392.ipynb --out agent2_submission.ipynb --check

What is reused unchanged from the v12 notebook (proven in a scored rerun): the config cell, the model-server
cells (inputs, setup, SGLang launch with 2 slots, watchdog), the pre-flight logic and the serve cell.
What is replaced: the agent files (agent2/: kestrel v12 source + atlas + solvers + agent.py), the table of file
hashes in the pre-flight cell, and one added pre-flight cell that FAILS the notebook if Atlas does not load,
raises, or returns an action the harness would refuse.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE / "agent2"
ORDER = {"kestrel": ["__init__", "cfg", "vis", "brief", "act", "merge", "kernels", "nav", "coach", "core"],
         "atlas": ["__init__", "llm", "arms", "rewind", "core"],
         "solvers": ["__init__", "dispatch", "generic", "asteroid_capitalist", "blarglike", "cavebots", "off_line"]}
V12_OFF = {}

TITLE = """# Atlas (agent2): measured arms on top of Kestrel v12

Kestrel v12 (public LB 0.392) plays as before: start step, restarts, crop, commit window, coach + actor,
kernels, sample-game solvers. Atlas adds a measuring layer: the 10 minutes are cut into slots, in each slot
either Kestrel (`K`) or one model-free code arm plays, a meter scores the slot (score readings from the model,
else counter-like screen cells and novelty), and a bandit gives the remaining time to what measurably works.
Atlas never acts in menus, turn-based games, sample games or while a specialised kernel (Tetris, 2048, paddle)
plays; any Atlas error returns Kestrel's own action. Built by `build_notebook.py` from `agent2/`.
"""

ATLAS_CELL = '''# ===================== Atlas: switches of the measuring layer =====================
ATLAS_CONFIG = {
    "enabled": True,          # False = plain Kestrel v12
    "slot_s": 10.0,           # play seconds per screening slot
    "exploit_s": 40.0,        # play seconds per slot afterwards
    "max_arms": 6,            # code arms screened per game (plus K)
    "screen_share": 0.35,     # screening ends at this share of the episode at the latest
    "score_reads": True,      # ask the model for the score number at slot boundaries (12 tokens, no thinking)
    "read_mode": "whole",     # whole | crop | alt (alternate whole frame / cut-out of the counter cells: meter lab)
    "rewind": False,          # replay search: off (lab: game overs are not detected reliably enough for it)
    "budget_ms": 60.0,        # mean step time above this: Atlas looks at the screen less often
}
ATLAS_CONFIG.update(%(sets)r)
# KESTREL_CONFIG above is the scored v12 configuration, unchanged; agent2/kestrel is the v12 source, byte for byte.
'''

WRITE_CFG = '''import json
from pathlib import Path
for _d in ("kestrel", "atlas", "solvers"):
    Path("/kaggle/working/" + _d).mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/kestrel_config.json").write_text(json.dumps(KESTREL_CONFIG, indent=1))
Path("/kaggle/working/atlas_config.json").write_text(json.dumps(ATLAS_CONFIG, indent=1))
print(json.dumps({k: v for k, v in KESTREL_CONFIG.items() if k.startswith("use_") or k == "play_published"}))
print(json.dumps(ATLAS_CONFIG))
'''

ATLAS_PREFLIGHT = '''# Atlas pre-flight (Load the agent exactly as the evaluation does, then play a synthetic scene): FAILS the notebook if Atlas does not load, raises, is slow, or sends anything the harness
# would refuse. No browser and no model needed (a shooter brief on a synthetic moving scene).
import importlib.util, io, time
import numpy as np
from PIL import Image, ImageDraw
from gga import protocol

_spec = importlib.util.spec_from_file_location("atlas_smoke_agent", "/kaggle/working/agent.py")
_mod2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod2)
_a2 = _mod2.Agent()
assert type(_a2).__name__ == "AtlasAgent", "Atlas did not load; agent is " + type(_a2).__name__
_tools2 = protocol.tools(1600, 1000)
_info2 = {"description": "Pilot a ship through waves of enemies and shoot them down. Score is the number shown on screen.",
          "controls": "Arrow keys move. Hold Z to fire. P pauses.", "remaining_s": 600, "width": 1600, "height": 1000,
          "fps": 20, "grid_frames": 4, "watchdog_frames": 200, "max_keys": 8, "max_steps": 200}
_worst2, _who = 0.0, {}
for i in range(200):
    im = Image.new("RGB", (1600, 1000), (18, 22, 40)); d = ImageDraw.Draw(im)
    for k in range(3):
        x = int((300 + i * (17 + 9 * k) + 300 * k) % 1500); y = int(300 + 200 * k + 60 * np.sin(i / 5.0 + k))
        d.rectangle([x, y, x + 50, y + 50], fill=(220 - 60 * k, 60 + 70 * k, 60))
    d.text((30, 20), "SCORE %d" % (i // 7), fill=(255, 255, 255))
    buf = io.BytesIO(); im.save(buf, "JPEG"); j = buf.getvalue()
    o = protocol.Observation(image=j, elapsed_s=0.2 * (i + 1), info=dict(_info2, remaining_s=600 - 0.2 * i), frames=[(0.2 * (i + 1), j)],
                             frame=4 * (i + 1), held={"keys": [], "buttons": [], "pointer": None},
                             last_action={} if i == 0 else {"tool": "skip", "ok": True, "error": None, "frame": 4 * (i + 1)})
    t = time.perf_counter(); a = _a2.step(o, _tools2); _worst2 = max(_worst2, time.perf_counter() - t)
    assert isinstance(a, protocol.Action), type(a)
    protocol.validate(a.tool, a.params, 1600, 1000)
    _k = (a.meta or {}).get("atlas", "kestrel"); _who[_k] = _who.get(_k, 0) + 1
assert _a2.errors == 0 and _a2.atlas_errors == 0, (_a2.errors, _a2.atlas_errors)
assert _a2.pf is not None and len(_a2.pf.names) > 1, "Atlas built no arms for a shooter brief"
assert _worst2 < 2.0, "a step took %.1f s" % _worst2
print("atlas ok: arms", _a2.pf.names, "| who played:", _who, "| slowest step %.0f ms" % (_worst2 * 1000))
del _a2
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def src(cell) -> str:
    s = cell["source"]
    return s if isinstance(s, str) else "".join(s)


def agent_files() -> list[tuple[str, str]]:
    out = []
    for pkg in ("kestrel", "atlas", "solvers"):
        have = {p.stem for p in (AGENT / pkg).glob("*.py")}
        missing = [m for m in ORDER[pkg] if m not in have]
        if missing:
            raise SystemExit(f"agent2/{pkg}: missing {missing}")
        for m in ORDER[pkg]:
            out.append((f"{pkg}/{m}.py", (AGENT / pkg / f"{m}.py").read_text(encoding="utf-8")))
    out.append(("agent.py", (AGENT / "agent.py").read_text(encoding="utf-8")))
    return out


def _find(cells, pred, start=0):
    for i in range(start, len(cells)):
        if pred(cells[i]):
            return i
    raise SystemExit("base notebook: expected cell not found")


def build(base: Path, out: Path, sets: dict | None = None) -> None:
    nb = json.loads(Path(base).read_text(encoding="utf-8"))
    cells = nb["cells"]
    i_cfg = _find(cells, lambda c: c["cell_type"] == "code" and "KESTREL_CONFIG = {" in src(c))
    i_agent = _find(cells, lambda c: c["cell_type"] == "markdown" and src(c).lstrip().startswith("## The agent"))
    i_pre_md = _find(cells, lambda c: c["cell_type"] == "markdown" and src(c).lstrip().startswith("## Pre-flight"), i_agent)
    i_pre = _find(cells, lambda c: c["cell_type"] == "code" and "EMBEDDED_SHA256" in src(c), i_pre_md)
    i_serve_md = _find(cells, lambda c: c["cell_type"] == "markdown" and src(c).lstrip().startswith("## Serve"), i_pre)
    files = agent_files()
    new = [md(TITLE)] + cells[1:i_cfg + 1] + [code(ATLAS_CELL % {"sets": dict(sets or {})})] + cells[i_cfg + 1:i_agent]
    new += [md("## The agent\nWritten to `/kaggle/working/`: `agent.py`, `kestrel/` (v12 source), `atlas/` (arms, meter, bandit), `solvers/`."),
            code(WRITE_CFG)]
    for rel, text in files:
        new.append(code(f"%%writefile /kaggle/working/{rel}\n{text}"))
    pre = src(cells[i_pre])
    end = pre.index("\n}\n") + 3
    table = "EMBEDDED_SHA256 = {\n" + "".join(f' "{rel}": "{hashlib.sha256(text.encode("utf-8")).hexdigest()}",\n' for rel, text in files) + "}\n"
    new += [cells[i_pre_md], code(table + pre[end:]), code(ATLAS_PREFLIGHT)] + cells[i_serve_md:]
    nb["cells"] = new
    Path(out).write_text(json.dumps(nb, indent=1), encoding="utf-8")


def check(base: Path, out: Path, sets: dict | None = None) -> list[str]:
    """Problems found in the built notebook (empty list = good)."""
    problems = []
    b = json.loads(Path(base).read_text(encoding="utf-8"))["cells"]
    n = json.loads(Path(out).read_text(encoding="utf-8"))["cells"]
    texts = [src(c) for c in n]
    i_cfg = _find(b, lambda c: c["cell_type"] == "code" and "KESTREL_CONFIG = {" in src(c))
    i_agent = _find(b, lambda c: c["cell_type"] == "markdown" and src(c).lstrip().startswith("## The agent"))
    for rel, text in agent_files():                                  # kestrel/ and solvers/ are the scored v12 files
        if rel.startswith(("kestrel/", "solvers/")) and ("%%writefile /kaggle/working/" + rel + "\n" + text).rstrip("\n") not in [src(c).rstrip("\n") for c in b]:
            problems.append(f"{rel}: differs from the file in the v12 notebook")
    for c in b[1:i_agent]:                                           # config + model server cells: verbatim
        if src(c) not in texts:
            problems.append("a v12 config/server cell is missing or changed: " + src(c)[:60].replace("\n", " "))
    if src(b[-1]) != texts[-1] or "GGAInferenceServer().run()" not in texts[-1]:
        problems.append("the last cell is not the v12 serve cell")
    written = {}
    for t in texts:
        if t.startswith("%%writefile /kaggle/working/"):
            head, _, body = t.partition("\n")
            written[head.split("/kaggle/working/")[1].strip()] = body
    for rel, text in agent_files():
        if written.get(rel) != text:
            problems.append(f"{rel}: the notebook cell differs from agent2/{rel}")
        else:
            try:
                ast.parse(text)
            except SyntaxError as e:
                problems.append(f"{rel}: {e}")
    for probe in (ATLAS_PREFLIGHT, WRITE_CFG, ATLAS_CELL % {"sets": dict(sets or {})}):
        if probe not in texts:
            problems.append("an Atlas cell is missing")
        try:
            ast.parse(probe)
        except SyntaxError as e:
            problems.append(f"Atlas cell does not parse: {e}")
    pre = next((t for t in texts if t.startswith("EMBEDDED_SHA256")), "")
    for rel, text in agent_files():
        if hashlib.sha256(text.encode("utf-8")).hexdigest() not in pre:
            problems.append(f"{rel}: hash not in the pre-flight table")
    if "mod.Agent()" not in pre or "protocol.validate" not in pre:
        problems.append("the v12 pre-flight logic is missing")
    if texts.index(ATLAS_PREFLIGHT) > len(texts) - 3 or not texts[-2].lstrip().startswith("## Serve"):
        problems.append("cell order: pre-flight must come before the serve cell")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(HERE.parent / "submissions" / "version-12-0.392.ipynb"))
    ap.add_argument("--out", default=str(HERE / "agent2_submission.ipynb"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="ATLAS_CONFIG key=value (JSON value), e.g. read_mode=\"alt\"")
    a = ap.parse_args()
    sets = {}
    for item in a.set:
        k, _, v = item.partition("=")
        try:
            sets[k] = json.loads(v)
        except Exception:
            sets[k] = v
    build(Path(a.base), Path(a.out), sets)
    print("wrote", a.out, f"({Path(a.out).stat().st_size // 1024} kB)")
    if a.check:
        p = check(Path(a.base), Path(a.out), sets)
        print("check:", "ok" if not p else "\n  ".join(["PROBLEMS"] + p))
        sys.exit(1 if p else 0)
