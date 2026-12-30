#!/usr/bin/env python3
"""Build the Kaggle submission notebook from the sources in agent/.

    python build_notebook.py                 # -> kestrel_submission_final.ipynb  (coach on: Qwen3.8-Flash-Next via SGLang)
    python build_notebook.py --variant reflex  # -> kestrel_submission_reflex.ipynb (no model at all: reflex layers only)
    python build_notebook.py --check         # build, then verify the notebook against the sources (see check())

The agent code is copied verbatim from agent/ into %%writefile cells, so the notebook and the local
evaluation always run the same files. The model-server cells (inputs, common setup, SGLang launch)
are taken from the public reference notebook ref_workbooks/gga-v55-predictive-credited.ipynb
(cells 2, 3 and 5): that stack is Daniel Franzen's (Pennyroyal SGLang + Qwen3.8-Flash-Next W4A16 +
albucino drafter) as packaged by flexonafft / ozertuu, it is the only serving path verified on the
competition machine, and retyping 30 kB of launch flags would only add ways to be wrong.

The reference cells are used as they are except for the small, asserted edits in harden(): they only
add failure handling (a missing input or a failed install in the scored rerun plays without the model
instead of ending the run) and time limits (the install cannot run past the start-up budget). The
path that was verified on Kaggle, where every input is there and the install works, is unchanged.
"""
import argparse
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "ref_workbooks" / "gga-v55-predictive-credited.ipynb"
AGENT = HERE / "agent"
MODULES = ["__init__", "cfg", "vis", "looks", "brief", "act", "merge", "kernels", "nav", "turnq", "xgraph", "wm", "coach", "card",
           "judge", "ledger", "basics", "marks", "simple", "core"]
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
    # ---- v6/v7 features. v7.1 (all of them on) scored 0.352 on the public leaderboard, v5.1 (none of them) 0.386.
    # ---- So the turn scheduling, the prompt and the score reading are v5.1's again; each line brings one back.
    "use_fast_turns": False,     # v6: quick no-thinking turn moves between full reviews (False = v5.1 turn scheduling)
    "use_turn_recovery": False,  # v6: strategic review after repeated directional turns with a flat score
    "use_live_review": False,    # v6.2: review of flat live readings
    "use_v6_scoring": False,     # v6: reworded SCORE instruction, one-number-only parsing, readings only while playing
    "use_menu_stack": True,      # v7.1, kept: in a column of like-sized menu buttons the start step clicks the top one
                                 # (measured on Kaggle: v6.3 clicked Credits on Cavebots, v7.1 hit PLAY). False = v5.1
    "use_unstick": True,        # lab 2: the coach's game-over inputs failed again and again on T-Rex/Hextris; after
                                 # two failed ones on a frozen screen the start inputs are cycled (False = v5.1)
    "use_jump_kernel": True,     # lab 2: Floppy Bird 0 and T-Rex ~80 in every run. The coach is offered a one-button
                                 # jump/flap kernel (two prompt lines change; False = v5.1 prompt)
    "use_blocks_kernel": True,   # lab 3: Tetris 0.02-0.03 in every run (pieces just dropped). Falling-block kernel: reads
                                 # the well, places each piece by Dellacherie's features (local: 1210 in 90 s vs ~170)
    "use_ctl_hold": True,        # lab 3 logs: the coach replaced a controller whose score was rising on almost every
                                 # reply (10-35 s each). Such a controller now stays (at most 4 refusals in a row)
    "use_merge_deep": True,      # lab 4: 2048 died at ~1500 under the one-move planner. Expectimax (offline, 10 games:
                                 # mean 3114 -> 18818, max tile 512 -> 2048)
    "use_kernel_stick": True,    # lab 4: the coach left a working 2048 kernel for turn-by-turn play (0.19 vs 0.67).
                                 # A board kernel that reads its board stays; so does a controller whose score rises
    "use_paddle_kernel": True,   # lab 4: Pong 0-0.22. Paddle kernel: moves to where the ball will arrive
    # ---- v13 (lab 5 / review): the coach's score readings were the weak link of every selection rule
    "use_score_fix": True,       # "SCORE=? (... mph 40)" was recorded as 40: "?" and speeds are no reading
    "use_tactic_gate": True,     # 2048/Tetris/paddle/jump prompt lines only when the brief mentions such a game
    "kernel_trial_s": 45,        # Flappy: the coach replaced its flap kernel by CODE after 12 s
    "use_score_sensor": True,    # coach marks SCORE_BOX; a short no-thinking request reads it ~1/s when it changes
    "use_epoch_bandit": False,   # lab 6: 0.249 vs 0.265 without it, and misreads ("gained 600155") steered it; the judge replaces it
    # ---- v15 architecture: understand (card) -> see (looks) -> program (skills) -> test (code gate) -> measure (judge)
    "use_card": True,            # one text-only call at t=0: brief -> game card (family, turn-based, score rules, start keys)
    "use_looks": True,           # the coach boxes the player and each kind of thing (OBJECTS); tracked every step: s.see/s.all
    "use_skills": True,          # controllers get s.toward / s.away / s.steer / s.aim / s.both (command lines from targets)
    "use_code_gate": True,       # new CODE is dry-run on the last ~3 s of frames; a young error-free controller is not replaced
    "use_judge": True,           # a new controller is tried and kept only if its measured score is as good as the one before
    "use_judge_fix2": True,      # audit v15b: minimize games not judged by attempts, fast-rising scores believed, marks =
                                 # mean of the best two attempts, stopped controllers never brought back, no rest unmeasured
    "use_move_queue": True,      # turn-based plans play move by move on a settled screen (Blarglike rule: presses during an
                                 # animation are ignored; a timed chain landed 3 of 6 in simulation, the queue 6 of 6)
    "use_nav": False,            # goto walking (nav.py): built and tested 23 Dec, did NOT show a gain; keep off
    "use_tournament": True,      # keep the controller with the best measured score rate
    "use_lead": True,            # predict with the measured reply lag
    "use_solvers": True,         # sample games (game_id given) play with the public pixel solvers: public LB only
    "use_actor": True,           # fast no-thinking model lane: a command line every ~second when no controller plays
    # ---- final build: fixes for leaks seen in the recorded real-model runs and in the local blind scorer.
    # ---- All ON; setting one to False restores the v5.1 behaviour for that item.
    "use_soft_sandbox": True,    # the coach's controllers may use ordinary Python (lambda, while, try, getattr, type,
                                 # import math): 23 controllers were refused in five recorded 3-minute sessions for these.
                                 # Every call is still cut off by a line/time budget; files, network, dunders stay out.
    "use_lenient_code": True,    # a controller that begins with a comment or an import is a controller (it was read as
                                 # "CODE: none", which removed the controller in play)
    "use_reject_feedback": True, # a refused or crashed controller is always reported to the coach, with the reason,
                                 # also while another controller plays (it stayed silent then: 11 repeats in one game)
    "use_path_guard": True,      # a few stray pixels are not the path (the path estimate jumped onto the player)
    "use_tracker_fixes": True,   # after a restart follow the blob nearest to the player's start, not the largest one
    "use_attempt_tournament": True,   # ONLY where the brief says the score is how long an attempt lasts: a new coach
                                 # controller gets a trial at the next restart, and the player (brief-bound planner or
                                 # coach controller) whose attempts last longest plays. Tested with a stand-in coach,
                                 # NOT with the real model: this is the first switch to turn off if the score drops.
    # ---- final build: EXPERIMENTAL, OFF. Built and unit-tested, but the local blind scorer did not improve with them.
    "use_free_code_prompt": False,    # tell the coach that ordinary Python is fine in a controller (off: v5.1 prompt, word for word)
    "use_compound_agency": %(reflex)s,    # player = touching blobs that move together (multi-colour sprites)
    "use_probe_pulses": %(reflex)s,       # look for the player with short opposite key pulses before steering
    "use_colour_lock": %(reflex)s,        # keep following the player's colours when another blob passes
    # measurement
    "play_published": True,      # False = skip the 4 sample games: public LB x 16/12 = mean of the 12 hidden public games
    # coach
    "coach_every_s": 12.0, "coach_think_tokens": 2500, "coach_reply_tokens": 1100, "coach_timeout_s": 75.0,
    "coach_first_think_tokens": 0,   # experiment: e.g. 600 = a shorter think on the first reply of each game (0 = unchanged)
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
import os, signal, threading, time

FLASH_RELAUNCHES = 0
_SUPERVISOR_GEN = globals().get("_SUPERVISOR_GEN", 0) + 1   # a re-run in the same session retires the older thread

def _supervise(gen):
    global FLASH_RELAUNCHES
    while gen == _SUPERVISOR_GEN:
        time.sleep(5)
        if gen != _SUPERVISOR_GEN:
            break                          # the cell was run again: the newer thread is in charge
        try:
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and FLASH_RELAUNCHES < 2 and FLASH_ARGS is not None:
                FLASH_RELAUNCHES += 1
                print(f"SGLang exited with {FLASH_PROC.returncode}; relaunch {FLASH_RELAUNCHES}", flush=True)
                show_log_tail(2000)
                try:                       # what is left of the dead server (its workers) must go first,
                    os.killpg(FLASH_PROC.pid, signal.SIGKILL)   # or the new one does not fit in memory
                except OSError:
                    pass
                _kill_stale_servers("before the relaunch")
                if gen == _SUPERVISOR_GEN:
                    launch_flash()
        except Exception as exc:
            print("supervisor:", repr(exc)[:200], flush=True)

if RERUN or FULL_COMMIT:
    threading.Thread(target=_supervise, args=(_SUPERVISOR_GEN,), name="sglang-supervisor", daemon=True).start()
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

# The files the evaluation loads are the files this notebook was built from.
import hashlib
_same, _eol = 0, chr(10).encode()
for _name, _digest in EMBEDDED_SHA256.items():
    _text = (Path("/kaggle/working") / _name).read_bytes()
    if hashlib.sha256(_text).hexdigest() == _digest or hashlib.sha256(_text.rstrip(_eol) + _eol).hexdigest() == _digest:
        _same += 1
    else:
        print("WARNING: differs from the build:", _name)
print(f"embedded files: {_same}/{len(EMBEDDED_SHA256)} identical to the build")

# The controller sandbox: what the model was recorded writing must run (v7.1 refused it), the file system
# stays out and a runaway controller is cut off instead of holding a decision.
import numpy as _np
from kestrel import kernels as _kern
_nl = chr(10)
_probe = _kern.S()
_blank = _np.full((40, 64, 3), 40, _np.uint8)
_probe.update(_blank, _blank, 3, 0.0, [], (0.0, 0.0), 5)
for _bad in (["import os", "def control(s):", "    return ''"], ["def control(s):", "    return open('/etc/passwd').read()"]):
    try:
        _kern.compile_code(_nl.join(_bad))
    except ValueError:
        continue
    raise AssertionError("the controller sandbox accepted: " + " / ".join(_bad))
if KESTREL_CONFIG.get("use_soft_sandbox", True):
    _c = _kern.CodeController(_nl.join(["def control(s):", "    b = sorted([3, 1, 2], key=lambda v: -v)",
                                        "    return 'hold a' if b[0] == 3 else ''"]))
    assert _c.step(_probe) == "hold a" and _c.errors == 0, "the soft sandbox refused a lambda controller"
    _c = _kern.CodeController(_nl.join(["def control(s):", "    while True:", "        pass"]))
    _t = time.perf_counter()
    assert _c.step(_probe) == "" and _c.errors == 1 and time.perf_counter() - _t < 3.0, "a runaway controller was not cut off"
    assert sys.gettrace() is None
    print("sandbox ok: ordinary Python runs, the file system is refused, runaway code is cut off")
else:
    print("sandbox ok: strict (v7.1) rules")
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
        # A practice run in the editor is not bound by the 15-minute start-up rule of the scored rerun: wait
        # for the model as long as its server is still coming up (seen on Kaggle: 12.7 minutes to load on a
        # slow disk, where a 13-minute limit gave up 20 seconds too early).
        _limit, _told = max(SERVE_AT_S, 35 * 60), 0.0
        while time.time() - NOTEBOOK_START_TIME < _limit and not _model_up():
            if FLASH_ARGS is None and FLASH_PROC is None:
                break                                    # the server was never started
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and globals().get("FLASH_RELAUNCHES", 2) >= 2:
                break                                    # it exited and will not be started again
            if time.time() - _told >= 60:
                _told = time.time()
                print(f"waiting for the model server: {time.time() - NOTEBOOK_START_TIME:.0f} s since the start", flush=True)
            time.sleep(5)
        if not _model_up():
            show_log_tail(3000)
            raise RuntimeError("The practice games need the model server and it is not up; see the SGLang log above. "
                               "The pre-flight above passed. If the log shows 'exit code: -9', restart the session "
                               "(Run > Restart & clear cell outputs, or Power off) and run again: an older server "
                               "was still holding memory.")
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
import io, json, base64, subprocess, urllib.request
from PIL import Image

try:   # only the optional practice games need Chromium: never wait long for it
    if chromium.wait(timeout=max(1.0, min(120.0, SERVE_AT_S - (time.time() - NOTEBOOK_START_TIME)))):
        print("warning: Chromium install returned an error (only the optional smoke game needs it)")
except subprocess.TimeoutExpired:
    print("warning: Chromium install still running (only the optional smoke game needs it)")
if RERUN or FULL_COMMIT:
    # Wait for the model, but never past SERVE_AT_S: the server below must listen within 15 minutes of the start.
    while time.time() - NOTEBOOK_START_TIME < SERVE_AT_S and not _model_up():
        if FLASH_ARGS is None:
            break                  # the server could not be prepared (see the launch cell): nothing to wait for
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None and globals().get("FLASH_RELAUNCHES", 2) >= 2:
            break                  # it exited and will not be started again
        time.sleep(2)
    if _model_up():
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
        if globals().get("MODEL_SERVER_ERROR"):
            print("reason:", MODEL_SERVER_ERROR)
        show_log_tail(3000)
print(f"serving at {time.time() - NOTEBOOK_START_TIME:.0f}s")
GGAInferenceServer().run()
'''

SERVE_REFLEX = '''from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
print(f"serving at {time.time() - NOTEBOOK_START_TIME:.0f}s")
GGAInferenceServer().run()
'''


def read(path):
    """A source file as text, with Unix line ends whatever the checkout did to it."""
    return Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n")


def _swap(text, old, new, what):
    assert text.count(old) == 1, f"the reference notebook changed ({what}): expected exactly one match, found {text.count(old)}"
    return text.replace(old, new)


def harden(inputs, setup, launch, slots=3):
    """Failure handling and time limits around the reference model-server cells.

    With every input mounted and a working install (the only path verified on Kaggle) nothing changes.
    Otherwise, in the scored rerun only, the notebook keeps going and serves without the model: the
    reflex layers and the sample-game solvers play. Outside the rerun every problem still raises, so a
    notebook with a missing input cannot be saved and submitted."""
    inputs = _swap(inputs, """    if missing_inputs:
        raise RuntimeError(
            "Attach these inputs in the Kaggle editor before Save & Run All: " + ", ".join(missing_inputs)
        )
""", """    if missing_inputs and is_rerun and "generalist-gaming-agent" not in missing_inputs:
        # final: a mount problem in the scored rerun must not end the run. The reflex layers and the
        # sample-game solvers still play; the coach stays off (MODEL_INPUTS_OK in the next cell).
        print("WARNING: inputs missing in the scored rerun; playing without the model: " + ", ".join(missing_inputs))
    elif missing_inputs:
        raise RuntimeError(
            "Attach these inputs in the Kaggle editor before Save & Run All: " + ", ".join(missing_inputs)
        )
""", "missing inputs")
    inputs = _swap(inputs, """    else:
        print("All 4 Strategic Recovery inputs are mounted.")""", """    elif not missing_inputs:
        print("All 4 inputs are mounted.")""", "inputs summary")

    assert setup.splitlines().count("FULL_COMMIT = False") == 1, "reference setup changed"
    setup = setup.replace("FULL_COMMIT = False", "FULL_COMMIT = RUN_BLIND_TEST")
    setup = _swap(setup, """WHEELHOUSE_DIR = GGA_INPUTS["wheelhouse"][0].parent
FLASH_MODEL_DIR = GGA_INPUTS["model"][0].parent
FLASH_DRAFT_DIR = GGA_INPUTS["drafter"][0].parent
""", """MODEL_INPUTS_OK = all(k in GGA_INPUTS for k in ("wheelhouse", "model", "drafter"))  # final: False only in a rerun with a mount problem
WHEELHOUSE_DIR = GGA_INPUTS["wheelhouse"][0].parent if MODEL_INPUTS_OK else None
FLASH_MODEL_DIR = GGA_INPUTS["model"][0].parent if MODEL_INPUTS_OK else None
FLASH_DRAFT_DIR = GGA_INPUTS["drafter"][0].parent if MODEL_INPUTS_OK else None
""", "input paths")
    setup = _swap(setup, """subprocess.run(f"pip install -q --no-index --find-links {kit}/wheels playwright", shell=True, check=True)
subprocess.Popen(
    ["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
""", """# final: Playwright and Xvfb are for the practice games only; in the scored rerun their failure must not end the run
subprocess.run(f"pip install -q --no-index --find-links {kit}/wheels playwright", shell=True, check=not RERUN)
try:
    subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
except OSError as exc:
    if not RERUN:
        raise
    print("Xvfb did not start:", exc)
""", "practice-game setup")

    launch = _swap(launch, """    result = subprocess.run(cmd, text=True, capture_output=True, env=env)
""", """    # final: in the scored rerun the install is bounded, so it cannot use up the 15-minute start-up budget
    limit = max(30.0, SERVE_AT_S - 180.0 - (time.time() - NOTEBOOK_START_TIME)) if RERUN else None
    result = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=limit)
""", "install time limit")
    # v13: a third request slot for the score sensor (coach, actor, sensor). The public Forge notebook ran this
    # stack with 4 slots, 4 graph sizes and a mamba cache of 32 on the same card.
    if slots != 2:
        launch = _swap(launch, '"MAXREQ": 2,', f'"MAXREQ": {slots},', "request slots")
        launch = _swap(launch, '"CUDAGRAPH_MAXBS": 2,', f'"CUDAGRAPH_MAXBS": {slots},', "graph batch")
        launch = _swap(launch, '"MAMBA_CACHE": 16,', f'"MAMBA_CACHE": {8 * slots},', "mamba cache")
    launch = _swap(launch, """def _flash_healthy(timeout=2.0):
    try:
        with urllib.request.urlopen(f"{FLASH_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False
""", """def _flash_healthy(timeout=2.0):
    try:
        with urllib.request.urlopen(f"{FLASH_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _model_up(timeout=10.0):
    # final: the server is up when /health says so, or when it lists its model. Seen on Kaggle (24 Dec): right
    # after start-up /health answered 503 while the first kernels compiled, and the 2 s probe gave up on it.
    if _flash_healthy(timeout):
        return True
    try:
        with urllib.request.urlopen(f"{FLASH_URL}/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _kill_stale_servers(why=""):
    # final: a model server left over in this session (an earlier Run All, a server that died half-way) still
    # holds host memory and the GPU; a second one next to it is killed by the out-of-memory killer (seen on
    # Kaggle, 24 Dec: "scheduler died during initialization (exit code: -9)"). Only processes started from the
    # server's own environment (VENV) are touched; in a fresh session there are none.
    def found():
        out = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if f"{VENV}/bin/" in cmd:
                out.append(int(entry.name))
        return out

    pids = found()
    if not pids:
        return 0
    print(f"stopping {len(pids)} leftover model-server process(es) {why}".rstrip(), flush=True)
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    for _ in range(40):
        if not found():
            break
        time.sleep(0.5)
    time.sleep(2.0)                      # let the driver release the GPU memory
    return len(pids)
""", "health check")
    launch = _swap(launch, """elif _flash_healthy():
    print("Flash-Next server already running; reusing it")""", """elif _model_up():
    print("Flash-Next server already running; reusing it")""", "reuse check")
    launch = _swap(launch, """PY312 = find_python312()
print("server interpreter:", PY312, _py_version(PY312))
""", """try:
    PY312 = find_python312()
    print("server interpreter:", PY312, _py_version(PY312))
except Exception as exc:   # final: in the scored rerun this plays without the model instead of ending the run
    if not RERUN:
        raise
    PY312 = None
    print("WARNING: no Python 3.12 for the model server:", repr(exc)[:300])
""", "server interpreter")
    launch = _swap(launch, """else:
    precache(str(WHEELHOUSE_DIR))
    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(
        str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR)
    )
    threading.Thread(
        target=precache,
        args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
        kwargs={"threads": 3},
        daemon=True,
    ).start()
    print("\\n" + shlex.join(FLASH_ARGS) + "\\n")
    launch_flash()""", """else:
    # final: the same steps as the reference, inside one try. In the scored rerun a failure here plays
    # without the model (reflex layers + sample-game solvers) instead of ending the run; elsewhere it raises.
    MODEL_SERVER_ERROR = None
    try:
        if not MODEL_INPUTS_OK or PY312 is None:
            raise RuntimeError("the model server's inputs are not all there (see the cells above)")
        _kill_stale_servers("before the launch")
        _warm = threading.Thread(target=precache, args=(str(WHEELHOUSE_DIR),), daemon=True)
        _warm.start()
        _warm.join(timeout=240 if RERUN else None)   # as before, but it cannot hold the start-up for long
        _args, _env = _prepare_flashnext(
            str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR)
        )
        threading.Thread(
            target=precache,
            args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
            kwargs={"threads": 3},
            daemon=True,
        ).start()
        print("\\n" + shlex.join(_args) + "\\n")
        FLASH_ARGS, FLASH_ENV = _args, _env
        launch_flash()
    except Exception as exc:
        MODEL_SERVER_ERROR = repr(exc)[:500]
        if FLASH_PROC is None:
            FLASH_ARGS = FLASH_ENV = None
        print("WARNING: the model server could not be started:", MODEL_SERVER_ERROR)
        if not RERUN:
            raise
        print("Scored rerun: serving anyway. The reflex layers and the sample-game solvers play.")""", "server launch")
    return inputs, setup, launch


def embedded_files():
    """{path under /kaggle/working: text} of every file the notebook writes for the evaluation."""
    files = {f"kestrel/{m}.py": read(AGENT / "kestrel" / f"{m}.py") for m in MODULES}
    files.update({f"solvers/{m}.py": read(AGENT / "solvers" / f"{m}.py") for m in SOLVERS})
    files["agent.py"] = read(AGENT / "agent.py")
    return files


def _override(config, overrides):
    """Set CONFIG entries ("key": value,) from --set; each key must be in the cell exactly once."""
    import re
    for k, v in overrides.items():
        v = {"true": "True", "false": "False"}.get(v.lower(), v)
        pat = re.compile(r'("' + re.escape(k) + r'":\s*)[^,\n]+,')
        assert len(pat.findall(config)) == 1, f"--set {k}: not exactly one CONFIG entry"
        config = pat.sub(lambda m: m.group(1) + v + ",", config)
    return config


def build(variant="full", out=None, reflex_default=False, overrides=None, slots=3):
    full = variant == "full"
    files = embedded_files()
    import hashlib
    digests = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in files.items()}
    cells = [md(
        "# Kestrel: a reflex-first agent for the Generalist Gaming Agent competition\n\n"
        + ("**Variant: full** (reflex layers + background coach on Qwen3.8-Flash-Next).\n\n" if full else
           "**Variant: reflex** (no model: starter, brief-bound MPC kernel, explorer). Inputs: the competition data only.\n\n")
        + "Three clocks, strictly separated: a 5 Hz reflex loop that always replies within one grid point; a background "
          "coach (VLM) that binds a built-in controller or writes one, and plays turn-based games; and a starter that "
          "remembers which input left which waiting screen. `step()` never waits for the model.\n\n"
          "Generated by `build_notebook.py` from `agent/`; edit the sources, not this file. "
          "Switches are in the CONFIG cell.\n\n"
        + ("**Inputs to attach with Add Input** (accelerator RTX Pro 6000, internet off):\n\n"
           "| What | Handle | Framework / variation / version |\n|---|---|---|\n"
           "| Competition | `generalist-gaming-agent` | - |\n"
           "| Dataset | `dfranzen/pennyroyal-v253` | version 1 |\n"
           "| Model | `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` | Transformers / default / 1 |\n"
           "| Model | `dfranzen/albucino-qwen3-8-flash-next-drafter` | Transformers / default / 1 |\n\n"
           "The first code cell under *Model server* finds all four and stops with the list of missing ones.\n\n"
           "**What this build is.** v5.1's play (public 0.386), decision for decision when the additions are off "
           "(`local_eval/parity_v51.py`), plus fixes. The v6/v7 turn scheduling, prompt and score-reading changes are "
           "switches, off: v7.1 with all of them scored 0.352. Kept from v7.1: the menu-column start click.\n\n"
           "**Fixes (on).** The coach's controllers were refused 23 times in five recorded 3-minute sessions because the "
           "sandbox banned ordinary Python (`lambda` 20 times, `getattr`, `type`); they now run, still cut off by a line "
           "and time budget, with files, network and interpreter internals out of reach (`use_soft_sandbox`). A controller "
           "that began with a comment or an import was read as `CODE: none` and removed the one in play "
           "(`use_lenient_code`). A refused or crashed controller is always reported back to the coach with the reason "
           "(`use_reject_feedback`). Controllers may use the names the model reaches for (`s.player()`, `s.distance()`, "
           "colour words such as `light blue`). Two reflex fixes found with the local blind scorer (`use_path_guard`, "
           "`use_tracker_fixes`). Where the brief says the score is how long an attempt lasts, the player whose attempts "
           "last longest plays (`use_attempt_tournament`; tested with a stand-in coach only). In the scored rerun a "
           "missing input or a failed model-server install no longer ends the run: the reflex layers and the "
           "sample-game solvers keep playing.\n\n"
           "**Off, experimental:** `use_free_code_prompt`, `use_compound_agency`, `use_probe_pulses`, `use_colour_lock`. "
           "Each is one line in the CONFIG cell.\n\n"
           "**Run All** in the interactive GPU editor tests the real model on all four sample games with their identities hidden "
           "(3 game minutes each). The practice sheets include the opening and 2-second views to check the menu selection. "
           "Save Version runs the quick pre-flight; the scored rerun skips practice. No flag edits needed.\n\n"
           "**Credits.** The three cells under *Model server* are adapted from the public notebook "
           "*Qwen, You Have 10 Minutes | GGA* (flexonafft), which packages Daniel Franzen's Pennyroyal SGLang stack; "
           "the sample-game solvers are from the public notebook *GGA first agent: Qwen and pixel solvers* (Sameer Shaikh, MIT); "
           "the coach's controller idea follows AutoPILOT (Zhao et al., arXiv:2611.28202). Everything under *The agent* is ours (MIT).\n"
           if full else "")),
        code(_override(CONFIG_CELL % {"use_llm": "True" if full else "False", "reflex": "True " if reflex_default else "False"},
                       overrides or {}) +
             (INTERACTIVE_CONFIG if full else "SMOKE_GAME = None\nSMOKE_MINUTES = 2.0\n"))]
    if full:
        ref = json.loads(REF.read_text(encoding="utf-8"))["cells"]
        srcs = ["".join(ref[i]["source"]) for i in (2, 3, 5)]
        assert "GGA_INPUTS" in srcs[0] and "NOTEBOOK_START_TIME" in srcs[1] and "def launch_flash" in srcs[2], \
            "the reference notebook's cells moved: check the indices"
        srcs = harden(*srcs, slots=slots)
        cells += [md("## Model server (from the public Qwen3.8-Flash-Next notebooks)\n"
                     "Inputs, common setup (Chromium for the optional smoke game), then the SGLang launch. "
                     "In a commit run the server does not start (`FULL_COMMIT = False`); in the competition rerun it does. "
                     "Lines marked `final:` are ours: they add failure handling and time limits and change nothing "
                     "when the inputs are mounted and the install works."),
                  code(srcs[0]), code(srcs[1]), code(srcs[2]), code(SUPERVISOR)]
    else:
        cells += [md("## Setup"), code(SETUP_REFLEX)]
    cells += [md("## The agent\nWritten to `/kaggle/working/agent.py` and `/kaggle/working/kestrel/`, the files the evaluation loads."),
              code(WRITE_CONFIG)]
    for m in MODULES:
        cells.append(code(f"%%writefile /kaggle/working/kestrel/{m}.py\n" + files[f"kestrel/{m}.py"]))
    cells.append(md("## Sample-game solvers\nScripted pixel solvers for the 4 published games only (they send `game_id`). "
                    "Dispatch requires an explicit published game ID. Solver implementations are from the public notebook "
                    "*GGA first agent: Qwen and pixel solvers* (Sameer Shaikh), MIT."))
    cells.append(code('from pathlib import Path\nPath("/kaggle/working/solvers").mkdir(parents=True, exist_ok=True)'))
    for m in SOLVERS:
        cells.append(code(f"%%writefile /kaggle/working/solvers/{m}.py\n" + files[f"solvers/{m}.py"]))
    cells.append(code("%%writefile /kaggle/working/agent.py\n" + files["agent.py"]))
    cells += [md("## Pre-flight check\nFails the notebook (so there is nothing to submit) if the agent does not load, would be "
                 "refused by the harness, or if the controller sandbox misbehaves."),
              code("EMBEDDED_SHA256 = " + json.dumps(digests, indent=1) + "\n" + SMOKE),
              md("## Serve\nThe last cell, unconditional: in the competition rerun it plays the games; in a commit run it "
                 "writes the placeholder `submission.parquet`."),
              code(SERVE_FULL if full else SERVE_REFLEX)]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaRtxPro6000" if full else "none", "isInternetEnabled": False,
                                  "isGpuEnabled": full, "language": "python", "sourceType": "notebook"}}}
    out = Path(out or HERE / ("kestrel_submission_final.ipynb" if full else "kestrel_submission_reflex.ipynb"))
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size // 1024} kB, {len(cells)} cells)")
    return out


OFFLINE_OK = ("http://127.0.0.1", "http://localhost")


def check(path, variant="full"):
    """Verify a built notebook against the sources. Raises AssertionError at the first problem.

      1. every code cell parses (a %%writefile cell: its Python payload);
      2. every embedded file is byte-identical to its source in agent/ (Unix line ends);
      3. the CONFIG cell's dictionary only names switches that cfg.py knows;
      4. the pre-flight cell is there and comes before the serve cell;
      5. the last cell ends with GGAInferenceServer().run();
      6. nothing reaches for the internet: no pip without --no-index, no URL other than this machine's
         (URLs inside comments and messages are listed, not refused)."""
    import re
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in nb["cells"] if c["cell_type"] == "code"]
    written = {}
    for n, src in enumerate(cells):
        if src.startswith("%%writefile "):
            head, body = src.split("\n", 1)
            name = head.split(None, 1)[1].strip()
            assert name.startswith("/kaggle/working/"), name
            written[name[len("/kaggle/working/"):]] = body
            ast.parse(body, filename=name)
        else:
            assert not re.search(r"(?m)^\s*[%!]", src), f"code cell {n}: a magic or shell line outside %%writefile"
            ast.parse(src, filename=f"cell {n}")
    print(f"1. all {len(cells)} code cells parse")

    files = embedded_files()
    assert set(written) == set(files), (sorted(set(written) ^ set(files)))
    for name, text in files.items():
        assert written[name].encode("utf-8") == text.encode("utf-8"), f"{name}: the notebook's copy differs from the source"
    print(f"2. all {len(files)} embedded files are byte-identical to agent/")

    sys.path.insert(0, str(AGENT))
    from kestrel import cfg as _cfg
    ns = {}
    exec(compile(cells[0], "config cell", "exec"), {"__name__": "config", "__builtins__": __builtins__}, ns)
    unknown = sorted(k for k in ns["KESTREL_CONFIG"] if k not in _cfg.DEFAULTS)
    assert not unknown, f"CONFIG names switches cfg.py does not know: {unknown}"
    print(f"3. CONFIG: {len(ns['KESTREL_CONFIG'])} settings, all known to cfg.py")

    smoke = [n for n, src in enumerate(cells) if "protocol.validate(a.tool, a.params" in src and "smoke ok" in src]
    assert len(smoke) == 1 and smoke[0] == len(cells) - 2, "the pre-flight cell must be the one before the serve cell"
    print("4. the pre-flight cell runs right before the serve cell")

    assert cells[-1].rstrip().endswith("GGAInferenceServer().run()"), "the last cell must end with GGAInferenceServer().run()"
    print("5. the last cell ends with GGAInferenceServer().run()")

    notes = []
    for n, src in enumerate(cells):
        for line in src.splitlines():
            if re.search(r"\bpip\b.*\binstall\b", line) and "--no-index" not in line and not line.lstrip().startswith("#"):
                # the reference builds its offline command in two steps: `install = uv + ["pip", "install", ..., "--no-index", ...]`
                assert "run(install +" in line or '"--no-index"' in src, f"cell {n}: pip without --no-index: {line.strip()[:120]}"
            for url in re.findall(r"https?://[^\s\"')]+", line):
                if not url.startswith(OFFLINE_OK):
                    code_part = line.split("#", 1)[0]
                    assert url not in code_part or "urlopen" not in code_part, f"cell {n}: fetches {url}"
                    notes.append(url)
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is False
    print(f"6. offline: no network installs or fetches; internet is off in the metadata"
          + (f" ({len(set(notes))} URLs appear in comments or messages only)" if notes else ""))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("full", "reflex"), default="full")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="verify the built notebook against the sources")
    ap.add_argument("--reflex-on", action="store_true",
                    help="build with the three experimental player-finding switches on (default: off)")
    ap.add_argument("--set", default="", help="key=value,... overrides of CONFIG entries (values as Python literals)")
    ap.add_argument("--slots", type=int, default=3, help="model-server request slots (2 = the reference setting)")
    args = ap.parse_args()
    overrides = dict(kv.split("=", 1) for kv in args.set.split(",") if kv)
    out = build(args.variant, args.out, args.reflex_on, overrides, args.slots)
    if args.check:
        check(out, args.variant)
        print("all notebook checks passed")


if __name__ == "__main__":
    main()
