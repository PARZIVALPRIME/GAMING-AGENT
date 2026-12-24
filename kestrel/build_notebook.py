#!/usr/bin/env python3
"""Build the Kaggle submission notebook from the sources in agent/.

    python build_notebook.py                 # -> kestrel_submission.ipynb        (coach on: Qwen3.8-Flash-Next via SGLang)
    python build_notebook.py --variant reflex  # -> kestrel_submission_reflex.ipynb (no model at all: reflex layers only)

The agent code is copied verbatim from agent/ into %%writefile cells, so the notebook and the local
evaluation always run the same files. The model-server cells (inputs, common setup, SGLang launch)
are taken from the public reference notebook ref_workbooks/gga-v55-predictive-credited.ipynb
(cells 2, 3 and 5): that stack is Daniel Franzen's (Pennyroyal SGLang + Qwen3.8-Flash-Next W4A16 +
albucino drafter) as packaged by flexonafft / ozertuu, it is the only serving path verified on the
competition machine, and retyping 30 kB of launch flags would only add ways to be wrong.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "ref_workbooks" / "gga-v55-predictive-credited.ipynb"
AGENT = HERE / "agent"
MODULES = ["__init__", "cfg", "vis", "brief", "act", "merge", "kernels", "nav", "coach", "core"]
SOLVERS = ["__init__", "dispatch", "generic", "asteroid_capitalist", "blarglike", "cavebots", "off_line"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


CONFIG_CELL = '''# ===================== CONFIG: every component is a switch (ablate from here) =====================
KESTREL_CONFIG = {
    # components
    "use_starter": True,         # scripted start / restart from the brief + screen change
    "use_explorer": True,        # model-free play from the brief while no controller is bound
    "use_brief_binding": True,   # bind the MPC kernel from colour words in the brief ("avoid orange ...")
    "use_llm": %(use_llm)s,           # background coach (needs the model server below)
    "use_kernels": True,         # coach may bind a built-in controller (KERNEL:)
    "use_code": True,            # coach may write a controller (CODE:)
    "use_turn_mode": True,       # coach plays turn-based games move by move
    "use_fast_turns": True,      # v6 candidate; False restores v5.1 turn scheduling
    "use_turn_recovery": True,   # False restores v6 review scheduling
    "use_live_review": False,    # v6.2 showed no verified benefit; keep the established turn path
    "use_menu_stack": True,      # candidate: in a column of like-sized menu buttons the start step clicks the top one
    "use_nav": False,            # goto walking (nav.py): built and tested 23 Dec, did NOT show a gain; keep off
    "use_tournament": True,      # keep the controller with the best measured score rate
    "use_lead": True,            # predict with the measured reply lag
    "use_solvers": True,         # sample games (game_id given) play with the public pixel solvers: public LB only
    "use_actor": True,           # fast no-thinking model lane: a command line every ~second when no controller plays
    # measurement
    "play_published": True,      # False = skip the 4 sample games: public LB x 16/12 = mean of the 12 hidden public games
    # coach
    "coach_every_s": 12.0, "coach_think_tokens": 2500, "coach_reply_tokens": 1100, "coach_timeout_s": 75.0,
    "llm_url": "http://127.0.0.1:8001", "llm_model": "flashnext", "llm_image_side": 1024,
    "seed": 0,
}
SMOKE_BLIND = True               # hide game_id/title/genre, so Kestrel (not the sample solvers) plays, as on hidden games
'''

SETUP_REFLEX = '''import json, os, sys, time
from pathlib import Path
NOTEBOOK_START_TIME = time.time()
RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}
harness = next(Path("/kaggle/input").rglob("gga/protocol.py")).parents[1]
sys.path.insert(0, str(harness))
os.environ["GGA_ROOT"] = str(harness)
WORKING_DIR = Path("/kaggle/working"); WORKING_DIR.mkdir(parents=True, exist_ok=True)
print("harness:", harness, "| rerun:", RERUN)
'''

INTERACTIVE_CONFIG = '''
import os
TEST_IN_EDITOR = True  # False for a quick pre-flight only
_interactive = os.getenv("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "interactive"
_scored = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}
RUN_BLIND_TEST = TEST_IN_EDITOR and _interactive and not _scored
SMOKE_GAME = ["off_line", "asteroid_capitalist", "blarglike", "cavebots"] if RUN_BLIND_TEST else None
SMOKE_MINUTES = 3.0
print("Run mode:", "scored rerun" if _scored else "interactive blind test" if RUN_BLIND_TEST else "pre-flight only")
'''

WRITE_CONFIG = '''import json
from pathlib import Path
Path("/kaggle/working/kestrel").mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/kestrel_config.json").write_text(json.dumps(KESTREL_CONFIG, indent=1))
print(json.dumps({k: v for k, v in KESTREL_CONFIG.items() if k.startswith("use_") or k == "play_published"}))
'''

SUPERVISOR = '''# Keep the model server alive during the 6-hour rerun: if SGLang exits, start it again (twice at most).
# The agent never waits for it: while the server is down the reflex layers play.
import threading, time

def _supervise():
    relaunches = 0
    while True:
        time.sleep(5)
        try:
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and relaunches < 2 and FLASH_ARGS is not None:
                relaunches += 1
                print(f"SGLang exited with {FLASH_PROC.returncode}; relaunch {relaunches}", flush=True)
                show_log_tail(2000)
                launch_flash()
        except Exception as exc:
            print("supervisor:", repr(exc)[:200], flush=True)

if RERUN or FULL_COMMIT:
    threading.Thread(target=_supervise, name="sglang-supervisor", daemon=True).start()
'''

SMOKE = '''# Load the agent exactly as the evaluation does (by file, class Agent) and push observations through it.
# This cell FAILS the notebook if the agent cannot load or returns an action the harness would refuse,
# so a broken agent cannot be submitted. It needs no browser and no model.
import importlib.util, io, sys, time
from PIL import Image
from gga import protocol

spec = importlib.util.spec_from_file_location("kestrel_smoke_agent", "/kaggle/working/agent.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
_agent = mod.Agent()
buf = io.BytesIO(); Image.new("RGB", (1600, 1000), (40, 60, 90)).save(buf, "JPEG"); _jpeg = buf.getvalue()
_tools = protocol.tools(1600, 1000)
_info = {"description": "Collect the yellow coins and avoid the red spikes.", "controls": "Click Play to start. Arrow keys move, Space jumps.",
         "remaining_s": 600, "width": 1600, "height": 1000, "fps": 20, "grid_frames": 4, "watchdog_frames": 200, "max_keys": 8, "max_steps": 200}
_worst = 0.0
for i in range(40):
    o = protocol.Observation(image=_jpeg, elapsed_s=0.2 * (i + 1), info=dict(_info, remaining_s=600 - 0.2 * i),
                             frames=[(0.2 * (i + 1) - 0.05 * k, _jpeg) for k in (3, 2, 1, 0)], frame=4 * (i + 1),
                             held={"keys": [], "buttons": [], "pointer": None},
                             last_action={} if i == 0 else {"tool": "skip", "ok": True, "error": None, "frame": 4 * (i + 1)})
    t = time.perf_counter(); a = _agent.step(o, _tools); _worst = max(_worst, time.perf_counter() - t)
    assert isinstance(a, protocol.Action), type(a)
    protocol.validate(a.tool, a.params, 1600, 1000)       # raises on anything the harness would refuse
print(f"smoke ok: 40 steps, slowest step {_worst * 1000:.0f} ms")
if KESTREL_CONFIG.get("use_solvers") and KESTREL_CONFIG.get("play_published"):
    o = protocol.Observation(image=_jpeg, elapsed_s=0.0, info=dict(_info, game_id="off_line"), frames=[(0.0, _jpeg)],
                             frame=0, held={"keys": [], "buttons": [], "pointer": None}, last_action={})
    a = _agent.step(o, _tools)
    assert _agent.solver is not None, "sample-game solver did not load"
    protocol.validate(a.tool, a.params, 1600, 1000)
    print("solvers ok:", type(_agent.solver).__module__)
del _agent

if SMOKE_GAME and not RERUN:
    # A scored rerun never starts this diagnostic.
    from gga.game import Game
    if globals().get("FULL_COMMIT"):
        while time.time() - NOTEBOOK_START_TIME < SERVE_AT_S and not _flash_healthy():
            time.sleep(5)
        if not _flash_healthy():
            show_log_tail(3000)
            raise RuntimeError("Blind GPU test requires a healthy model; see the SGLang log above.")
    if "chromium" in globals() and chromium.wait() != 0:
        raise RuntimeError("Chromium setup failed; cannot run the practice games.")
    agent = mod.Agent()
    report = []
    for _gid in ([SMOKE_GAME] if isinstance(SMOKE_GAME, str) else SMOKE_GAME):
        game = Game(_gid)
        samples = []
        marks = iter(sorted({0.0, 2.0, *(SMOKE_MINUTES * 60 * f for f in (.10, .35, .65, .95))}))
        next_mark = next(marks)
        try:
            game.initialize({"minutes": SMOKE_MINUTES}); tools = game.tools()
            lanes = {k: v for k in ("actor", "coach") if (v := getattr(agent, k, None)) is not None}
            start = {k: dict(v.stats) for k, v in lanes.items()}
            while not game.is_terminal():
                obs = game.get_observation()
                if game.is_terminal(): break
                if SMOKE_BLIND:
                    obs.info = {k: v for k, v in obs.info.items() if k not in ("game_id", "title", "genre")}
                a = agent.step(obs, tools)
                if SMOKE_BLIND and agent.solver is not None:
                    raise RuntimeError(f"{_gid}: blind test selected a sample solver; results invalid.")
                game.handle_tool(a.tool, a.params)
                if obs.elapsed_s >= next_mark:
                    samples.append((obs.elapsed_s, obs.image))
                    next_mark = next(marks, float("inf"))
        finally:
            game.stop()
        fresh = agent.g.fresh_coach_replies if agent.g is not None and lanes else 0
        row = {"game": _gid, "blind": SMOKE_BLIND, "fresh_coach_replies": fresh,
               "turn_programs_sent": agent.g.turn_programs if agent.g else 0,
               "turn_reviews": agent.g.turn_reviews if agent.g else 0,
               "live_reviews": agent.g.live_reviews if agent.g else 0, "cadence": dict(game.cadence_stats),
               "model": {k: {s: n - start[k].get(s, 0) for s, n in v.stats.items()} for k, v in lanes.items()}}
        report.append(row)
        Path("/kaggle/working/kestrel_blind_test.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)
        if samples:
            from PIL import ImageDraw
            from IPython.display import display
            sheet = Image.new("RGB", (1280, 384 * ((len(samples) + 1) // 2)), "black")
            draw = ImageDraw.Draw(sheet)
            for idx, (stamp, jpeg) in enumerate(samples):
                shot = Image.open(io.BytesIO(jpeg)).convert("RGB")
                shot.thumbnail((640, 356))
                x, y = idx % 2 * 640, idx // 2 * 384
                sheet.paste(shot, (x, y))
                draw.text((x + 6, y + 357), f"{_gid} | {stamp:.1f} game seconds", fill="white")
            sheet.save(Path("/kaggle/working") / f"kestrel_{_gid}_evidence.jpg")
            display(sheet)
        if SMOKE_BLIND and KESTREL_CONFIG["use_llm"] and (not game.cadence_stats["replies"] or not fresh):
            raise RuntimeError(f"{_gid}: blind test did not demonstrate a fresh coach reply. See report and coach log.")
'''

SERVE_FULL = '''from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
import io, json, base64, urllib.request
from PIL import Image

if chromium.wait():
    print("warning: Chromium install returned an error (only the optional smoke game needs it)")
if RERUN or FULL_COMMIT:
    # Wait for the model, but never past SERVE_AT_S: the server below must listen within 15 minutes of the start.
    while time.time() - NOTEBOOK_START_TIME < SERVE_AT_S and not _flash_healthy():
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
            break
        time.sleep(2)
    if _flash_healthy():
        try:   # one tiny vision request, so the first real one does not pay for warm-up
            buf = io.BytesIO(); Image.new("RGB", (640, 360), (40, 40, 40)).save(buf, "JPEG")
            body = {"model": SERVED_MODEL_NAME, "max_tokens": 4, "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                        {"type": "text", "text": "Say ok."}]}]}
            req = urllib.request.Request(FLASH_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=max(5, SERVE_AT_S + 60 - (time.time() - NOTEBOOK_START_TIME))).read()
            print("model warm")
        except Exception as exc:
            print("warm-up failed (the agent will keep polling):", repr(exc)[:200])
    else:
        print("model server not up yet: serving anyway, the reflex layers play until it answers")
        show_log_tail(3000)
print(f"serving at {time.time() - NOTEBOOK_START_TIME:.0f}s")
GGAInferenceServer().run()
'''

SERVE_REFLEX = '''from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
print(f"serving at {time.time() - NOTEBOOK_START_TIME:.0f}s")
GGAInferenceServer().run()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("full", "reflex"), default="full")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    full = args.variant == "full"
    cells = [md(
        "# Kestrel: a reflex-first agent for the Generalist Gaming Agent competition\n\n"
        + ("**Variant: full** (reflex layers + background coach on Qwen3.8-Flash-Next).\n\n" if full else
           "**Variant: reflex** (no model: starter, brief-bound MPC kernel, explorer). Inputs: the competition data only.\n\n")
        + "Three clocks, strictly separated: a 5 Hz reflex loop that always replies within one grid point; a background "
          "coach (VLM) that binds a built-in controller or writes one, and plays turn-based games; and a starter that "
          "remembers which input left which waiting screen. `step()` never waits for the model.\n\n"
          "Generated by `build_notebook.py` from `agent/`; edit the sources, not this file. "
          "Switches are in the CONFIG cell.\n\n"
        + ("**Inputs to attach** (RTX Pro 6000, internet off): the competition data, `dfranzen/pennyroyal-v253`, "
           "`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`, `dfranzen/albucino-qwen3-8-flash-next-drafter`.\n\n"
           "**Run All** in the interactive GPU editor tests the real model on all four sample games with their identities hidden "
           "(3 game minutes each). The practice sheets include the opening and 2-second views to check the menu selection. "
           "Menu-column selection is enabled; experimental tile walking is disabled. Save Version runs the quick pre-flight; "
           "the scored rerun skips practice. No flag edits needed.\n\n"
           "**Credits.** The three cells under *Model server* are adapted from the public notebook "
           "*Qwen, You Have 10 Minutes | GGA* (flexonafft), which packages Daniel Franzen's Pennyroyal SGLang stack; "
           "the coach's controller idea follows AutoPILOT (Zhao et al., arXiv:2611.28202). Everything under *The agent* is ours.\n"
           if full else "")),
        code((CONFIG_CELL % {"use_llm": "True" if full else "False"}) +
             (INTERACTIVE_CONFIG if full else "SMOKE_GAME = None\nSMOKE_MINUTES = 2.0\n"))]
    if full:
        ref = json.loads(REF.read_text())["cells"]
        srcs = ["".join(ref[i]["source"]) for i in (2, 3, 5)]
        assert "GGA_INPUTS" in srcs[0] and "NOTEBOOK_START_TIME" in srcs[1] and "def launch_flash" in srcs[2], \
            "the reference notebook's cells moved: check the indices"
        assert srcs[1].splitlines().count("FULL_COMMIT = False") == 1, "reference setup changed"
        srcs[1] = srcs[1].replace("FULL_COMMIT = False", "FULL_COMMIT = RUN_BLIND_TEST")
        cells += [md("## Model server (from the public Qwen3.8-Flash-Next notebooks)\n"
                     "Inputs, common setup (Chromium for the optional smoke game), then the SGLang launch. "
                     "In a commit run the server does not start (`FULL_COMMIT = False`); in the competition rerun it does."),
                  code(srcs[0]), code(srcs[1]), code(srcs[2]), code(SUPERVISOR)]
    else:
        cells += [md("## Setup"), code(SETUP_REFLEX)]
    cells += [md("## The agent\nWritten to `/kaggle/working/agent.py` and `/kaggle/working/kestrel/`, the files the evaluation loads."),
              code(WRITE_CONFIG)]
    for m in MODULES:
        cells.append(code(f"%%writefile /kaggle/working/kestrel/{m}.py\n" + (AGENT / "kestrel" / f"{m}.py").read_text()))
    cells.append(md("## Sample-game solvers\nScripted pixel solvers for the 4 published games only (they send `game_id`). "
                    "Dispatch requires an explicit published game ID. Solver implementations are from the public notebook "
                    "*GGA first agent: Qwen and pixel solvers* (Sameer Shaikh), MIT."))
    cells.append(code('from pathlib import Path\nPath("/kaggle/working/solvers").mkdir(parents=True, exist_ok=True)'))
    for m in SOLVERS:
        cells.append(code(f"%%writefile /kaggle/working/solvers/{m}.py\n" + (AGENT / "solvers" / f"{m}.py").read_text()))
    cells.append(code("%%writefile /kaggle/working/agent.py\n" + (AGENT / "agent.py").read_text()))
    cells += [md("## Pre-flight check\nFails the notebook (so there is nothing to submit) if the agent does not load or would be refused."),
              code(SMOKE),
              md("## Serve\nThe last cell, unconditional: in the competition rerun it plays the games; in a commit run it "
                 "writes the placeholder `submission.parquet`."),
              code(SERVE_FULL if full else SERVE_REFLEX)]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaRtxPro6000" if full else "none", "isInternetEnabled": False,
                                  "isGpuEnabled": full, "language": "python", "sourceType": "notebook"}}}
    out = Path(args.out or HERE / ("kestrel_submission.ipynb" if full else "kestrel_submission_reflex.ipynb"))
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out} ({out.stat().st_size // 1024} kB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
