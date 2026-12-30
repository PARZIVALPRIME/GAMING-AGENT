"""KestrelAgent: reflex first, model in the background.

Three clocks, strictly separated:
  * 5 Hz  - step(): decode, perceive, let a controller (or the starter / explorer) pick the input,
            reply within ~85 ms so the reply lands on the very next grid point. Never waits for a model.
  * ~0.1 Hz - the coach (a VLM, in a thread): understands the game, binds a kernel or writes code,
            plays turn-based games move by move. Its replies are polled, never awaited.
  * per attempt - the starter remembers which input left which waiting screen and replays it the
            moment that screen is back (restart without a model call).

Harness facts this relies on (gga/game.py, gga/inputs.py, gga/protocol.py; API 1.3):
  * a reply takes effect at the first grid point after it arrives; within ~130 ms that is the next one;
  * the next observation is that grid point; its image is drawn BEFORE the reply's inputs;
  * skip keeps the running program; any other reply replaces it; an open hold lasts 10 s at most;
  * one Agent plays all games: elapsed_s dropping (or equal with an empty last_action) is a new game;
  * last_action.dropped codes reload/relaunch mean the game restarted from its start;
  * a decision over 90 s ends the game; an exception plays skip. step() here cannot do either.
"""
from __future__ import annotations

import importlib
import math
import re
import os
import random
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from . import act, cfg as cfgmod, vis
from .xgraph import XGraph
from .turnq import MoveQueue, split_moves
from .brief import Brief
from .nav import Nav
from .coach import Actor, Coach, Sensor, build_system
from . import card as card_mod
from .judge import Judge
from . import kernels as kernels_mod
from .kernels import S, BlocksKernel, CodeController, Controller, FieldKernel, make_kernel, DIRS
from .looks import Looks, parse_objects
from .merge import MergeKernel
from .basics import Basics, start_like
from .simple import SimpleLane, Talk

GENERIC_STARTS = ["tap Space", "tap Enter", "@button", "click 500 500"]
_CLICK_RE = re.compile(r"\b(?:click|clicks|rclick|dclick)\s+(\d+)\s+(\d+)")
BUTTON_POINTS = [(500, 620), (500, 500), (500, 750), (500, 400), (500, 880)]


class Game:
    """Everything remembered about the game being played (reset on every new game)."""

    def __init__(self, info: dict, cfg: dict, size: tuple[int, int]):
        self.brief = Brief(info.get("description"), info.get("controls"), bool(cfg.get("use_brief_words")))
        self.W, self.H = size
        self.box_view = None                 # game area in view pixels
        self.mapper = act.Mapper(self.W, self.H)
        self.s = S()
        self.looks = Looks() if cfg.get("use_looks") else None
        self.s.looks = self.looks
        self.s.keys = dict(self.brief.move_keys)
        self.s.mouse = bool(self.brief.pointer and not self.brief.move_keys)
        self.card = None                      # cfg use_card: the game card (card.py), once the model has filled it
        self.card_asked = 0
        self.card_retry_t = 0.0
        self.card_turns = False               # the card says turn-based; believed once the screen confirms it
        self.card_survival = False            # the card says the score is time survived (survival tournament only)
        self.turns_votes: list[bool] = []
        self.turns_play_s = 0.0
        self.judge = Judge(fix=bool(cfg.get("use_judge_fix2"))) if cfg.get("use_judge") else None
        self.judge_done: set = set()          # score readings already handed to the judge
        self.judge_rest_until = -1e9          # no new challenger before this: the last winner plays
        self.judge_trial = None               # (incumbent key, controller, origin, t0, _) during a trial
        self.judge_ctls: dict[str, tuple] = {}   # arm key -> (controller, origin), to bring the best one back
        self.rec: list[tuple] = []            # cfg use_code_gate: recent perception states for dry runs
        self.code_t = -1e9                    # when the last new coach CODE was installed
        self.looks_n = 0                      # playing looks since the last found-rate line
        self.looks_hits: dict[str, int] = {}
        self.looks_log_t = 0.0
        self.view = self.prev_view = None
        self.sig = None
        self.t = 0.0
        self.steps = 0
        self.lag = 4.0                        # frames from the observed frame to the reply's effect (EMA)
        self.sent_frame = None
        self.delta = 0.0
        self.frozen_s = 0.0
        self.phase = "start"
        # the brief's own start inputs first, then the usual ones; '@button' may be tried on several candidates
        generic = (["@button", "@button", "tap Space", "tap Enter", "@button", "click 500 500"] if self.brief.pointer
                   else GENERIC_STARTS + ["@button", "@button"])
        starts = list(self.brief.start)
        self.start_list = starts + [c for c in generic if c not in starts or c == "@button"]
        self.start_i = 0
        self.start_wait = None                # (command, sent_t, view before, signature before)
        self.button_i = 0
        self.exits: list[list] = []           # [signature of a waiting screen, the command that left it, failed replays]
        self.seen_play = False                # the game has been away from every known waiting screen since the last exit
        self.away_s = 0.0                     # seconds spent on screens unlike every known waiting screen
        self.exit_try = None                  # (index in exits, sent_t, view before): a replay being verified
        self.act_check = None                 # (command, sent_t, view before, signature): a coach menu ACT being verified
        self.act_fails = 0                    # coach menu/game-over inputs in a row that did not change the screen
        self.unsticking = False               # the start inputs are being cycled because the coach's did not work
        # --- attempts and replay (use_replay): what we sent, on which frame of the attempt, and what we saw
        self.att_start = None                 # episode frame the current attempt began on (its start input took effect)
        self.att_log: dict[int, list] = {}    # frame of the attempt -> the program that took effect there
        self.att_sigs: dict[int, np.ndarray] = {}   # frame of the attempt -> screen signature seen there
        self.att_pending = None               # (steps, is_start): sent last step, effect frame known next step
        self.att_replayed = False             # this attempt began with a replay
        self.best = None                      # the longest attempt so far: {"len", "log", "sigs", "fails"}
        self.replay = None                    # {"cut": frame to hand over at, "bad": diverging looks in a row}
        self.replay_fail = 0
        self.replay_off = False
        self.attempts = 0
        self.after_replay_until = -1.0        # game time until which play is deliberately varied
        self.stuck_n = 0                      # actor lines in a row that were the same and changed nothing
        self.exit_cool = 0.0
        self.restarts = 0
        self.last_restart_t = 0.0
        self.busy_until = -1                  # episode frame until which a timed program of ours runs
        self.held_key = None                  # identity of the open hold in place
        self.held_t = 0.0
        self.dir_log = [((0.0, 0.0), None)]    # per step: (movement direction, frames or None) in force after the reply
        self.mode = "live"
        self.ctl: Controller | None = None
        self.ctl_origin = ""
        self.ctl_since = 0.0
        self.ctl_log: list[str] = []
        self.ctl_error = ""
        self.best_ctl = None                  # (rate, controller) of the best measured controller
        # --- survival tournament (use_attempt_tournament): who was playing when each attempt ended, and how long
        # those attempts lasted. Needs no model and no score reading: only the restarts the starter sees.
        self.trials: dict[str, dict] = {}     # arm key -> {"ctl", "origin", "lens": [attempt seconds], "broken"}
        self.att_share: dict[str, int] = {}   # controller key -> grid points it was in charge of, this attempt
        self.att_steps = 0
        self.ctl_next = None                  # (controller, t first deferred): a coach controller waiting its turn
        self.ctl_key = ""                     # key of the controller in charge now
        self.ctl_attempts0 = 0                # attempts finished when the controller in charge took over
        self.tourney_note = ""                # what the tournament did last, for the coach
        self.holds = 0                        # new coach controllers refused in a row because the current one scores
        self.hold_note = ""
        # --- v13 score sensor (use_score_sensor) and controller contest (use_epoch_bandit)
        self.score_box = None                 # (x0, y0, x1, y1) on the 0..999 grid of the game area, from the coach
        self.sense_t = -1e9                   # when the sensor was last asked
        self.sense_sig = None                 # the box's pixels when it was last asked (ask again when they change)
        self.sense_hits: list[bool] = []      # did the last readings give a number
        self.sense_vals: list[tuple[float, float]] = []
        self.sense_varied = False             # the readings have changed at least once (a fixed number is not a score)
        self.sense_agree = False              # a reading matched the coach's reading of the brief's score
        self.sense_pending = None             # a jump or fall waiting for the next reading to confirm it
        self.sense_reset_t = -1e9             # when the score last fell back (a new attempt)
        self.sense_tourney_t = -1e9
        self.coach_reads: list[tuple[float, float]] = []
        self.arms: dict[str, dict] = {}       # controller key -> {"ctl", "origin", "rates", "secs", "since"}
        self.epoch = None                     # {"key", "t0", "gain", "prev", "last_gain_t"}
        self.att_first: list[float] = []      # seconds of the first three attempts: are attempts short in this game?
        self.last_trial_t = -1e9              # when a new coach controller last began a trial
        self.ctl_score0 = None                # (t, score) when the current controller took over
        self.notes = ""
        self.scores: list[tuple[float, float]] = []
        self.inputs: list[tuple[float, str, float]] = []   # (t, command, screen change after)
        self.credit_sent = self.credit_effect = None
        self.coach_last_ask = -1e9
        self.coach_last_reply = -1e9
        self.actor_last_ask = -1e9
        self.actor_last_reply = -1e9
        self.coach_asked = 0
        self.coach_replied = False            # the coach has answered at least once in this game
        self.fresh_coach_replies = 0
        self.turn_programs = 0
        self.turn_trace = []
        self.turn_score = None
        self.turn_reviews = 0
        self.live_readings = []
        self.live_reviews = 0
        self.last_live_review = -1e9
        self.last_review_at = -1
        self.turn_pending = False             # turns mode: a move was made, waiting for the screen to settle
        self.turn_still = 0.0
        self.clicks_sent: list[tuple[float, int, int]] = []   # (t, x, y) grid clicks recently sent
        self.banned: list[tuple[int, int]] = []               # spots whose click navigated off the game (links)
        self.snaps: list[tuple[float, bytes]] = []        # a few full frames for the coach (t, jpeg)
        self.event = ""                       # why the coach should be asked now
        self.explore_i = 0
        self.explore_gain: dict[str, float] = {}
        self.brief_kernel = None              # None: not built yet; False: the brief binds nothing
        self.pending_act = None               # a coach ACT waiting to be sent
        # --- goto (use_nav): the coach points at a tile, nav.py walks there one verified step at a time
        self.nav = Nav(self.brief.move_keys) if cfg.get("use_nav") else None
        self.nav_goal = None                  # (x, y) on the 0..999 grid, while a walk is on
        self.nav_before = None                # (picture before the press, direction): a press being read
        self.nav_sent_t = -1e9
        self.nav_still = 0
        self.nav_n = 0                        # presses of this walk
        self.nav_log: list[str] = []          # what each press of this walk did
        self.nav_report = ""                  # how the last walk ended, for the coach
        self.mq = None                        # cfg use_move_queue: the coach plan being played move by move
        self.xg = XGraph(cfg) if cfg.get("use_xgraph") else None   # v18: what each input did on each settled screen
        self.mq_report = ""                   # how the last plan ended, for the coach
        self.mq_ready = False                 # a plan ended on a settled screen: ask the coach now
        self.mq_stats = {"plans": 0, "moves": 0, "stopped": 0}
        self.nav_walks = 0
        self.nav_px = None                    # the goal in pixels of the game-area picture (follows a moving thing)
        self.held_steps = None                # the steps of the open hold in place
        self.dead_keys: set[str] = set()
        self.quick_try = None                 # (command, sent_t, view before, signature): a quick restart being verified
        self.quick_t, self.quick_fail = -1e9, 0
        self.full_shape = None
        self.still_s, self.calm = 0.0, 0.0    # seconds without a visible change; share of still looks while playing
        self.robots: dict[str, dict] = {}     # controller key -> {"n", "best", "secs", "src"}: what each one reached
        # --- v19 basics (use_basics) and Final A's simple lane (use_simple)
        self.basics = None                    # basics.Basics: tempo, in play, watchdog, score track
        self.simple = None                    # simple.SimpleLane
        self.simple_on = False                # the simple lane plays now
        self.lane_flip_until = -1e9           # the lane watchdog handed play to the other lane until then
        self.act_waiting = False              # the pending coach ACT was sent because the screen was waiting
        self.simple_menu = False              # the simple lane is on for a waiting screen (menu, dialog, game over)
        self.exit_pending: list[tuple] = []   # (signature, command, t): exits waiting for play to follow
        self.start_hold_t = 0.0               # last time the start screen held still (loading wait is capped at 8 s)
        self.views1: list[tuple] = []         # (t, view) of the last 1.25 s: change over one second (loading bars)
        self.simple_try = None                # (command, t, signature before): a menu move of the lane being read
        self.dog_note = ""


class _BadFrame(Exception):
    """The observation's image could not be decoded (v19: answered with skip, not counted as a step error)."""


class KestrelAgent:
    def __init__(self):
        self.cfg = cfgmod.load(Path(__file__).resolve().parent.parent)
        kernels_mod.configure(self.cfg)
        self.rng = random.Random(self.cfg.get("seed", 0))
        self._log_file = None
        if self.cfg.get("log_path"):
            try:
                self._log_file = open(self.cfg["log_path"], "a", buffering=1)
            except OSError:
                self._log_file = None
        self.coach = Coach(self.cfg, self.log) if self.cfg["use_llm"] else None
        self.actor = Actor(self.cfg, self.log) if self.cfg["use_llm"] and self.cfg.get("use_actor") else None
        self.sensor = Sensor(self.cfg, self.log) if self.cfg["use_llm"] and self.cfg.get("use_score_sensor") else None
        self.carder = card_mod.Card(self.cfg, self.log) if self.cfg["use_llm"] and self.cfg.get("use_card") else None
        # v19 Final A: one stateful conversation per game for WAIT/SLOW games (simple.py)
        self.talk = Talk(self.cfg, self.log) if self.cfg["use_llm"] and self.cfg.get("use_simple") else None
        self.last_elapsed = float("inf")
        self.g: Game | None = None
        self.solver = None
        self.solver_errors = 0
        self.games = 0
        self.errors = 0
        self.log(f"kestrel ready; switches: " + ", ".join(k for k, v in self.cfg.items() if k.startswith("use_") and v))

    def log(self, *a):
        if not self.cfg.get("log"):
            return
        msg = " ".join(str(x) for x in a)
        try:
            print(f"[kestrel] {msg}", file=self._log_file or sys.stderr, flush=True)
        except Exception:  # noqa: BLE001
            pass

    # ======================================================================== step
    def step(self, obs, tools):
        t0 = time.perf_counter()
        try:
            action = self._step(obs, tools, t0)
        except _BadFrame:
            self.bad_frames = getattr(self, "bad_frames", 0) + 1
            if self.bad_frames <= 5:
                self.log("bad frame: the image could not be decoded; skip")
            action = act.skip({"why": "bad frame"})
        except (Exception, kernels_mod._Budget):  # noqa: BLE001 - never let an exception reach the harness
            self.errors += 1
            if self.errors <= 20:
                self.log("step error:\n" + traceback.format_exc()[-1500:])
            action = act.skip({"error": True})
        if self.g is not None and self.g.basics is not None:
            try:
                b = self.g.basics
                meta = action.meta if isinstance(getattr(action, "meta", None), dict) else None
                if meta is not None:
                    meta["bx"] = {"tp": b.tempo, "ip": b.in_play(), "lv": b.live(), "sc": b.score,
                                  "ln": "simple" if self.g.simple_on else ""}
            except Exception:  # noqa: BLE001
                pass
        return action

    def _step(self, obs, tools, t0):
        la = obs.last_action or {}
        new = obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la)
        self.last_elapsed = obs.elapsed_s
        if new or self.g is None:
            self._new_game(obs, tools)
        g = self.g
        g.t = float(obs.elapsed_s)
        g.steps += 1
        if not self.cfg["play_published"] and (obs.info or {}).get("game_id"):
            return act.skip({"why": "published game not played (measurement run)"})
        if self.solver is not None:
            if any(d.get("code") in ("reload", "relaunch") for d in la.get("dropped") or []):
                self.solver = self._load_solver(obs)
            if self.solver is not None:
                try:
                    return self.solver.step(obs, tools)
                except Exception:  # noqa: BLE001
                    self.solver_errors += 1
                    self.log("solver error:\n" + traceback.format_exc()[-800:])
                    if self.solver_errors >= 10:
                        self.solver = None      # Kestrel plays the rest of this game
                    return act.skip({"error": True})
        self._feedback(obs, la)
        self._perceive(obs)
        if self.carder is not None:
            self._card_tick(obs)
        self._attempt_tick(obs, la)
        if g.basics is not None:
            self._watchdog(obs)
        self._poll_coach(obs)
        self._maybe_ask(obs)
        self._poll_actor(obs)
        self._maybe_act(obs)
        if self.sensor is not None:
            self._poll_sensor()
            self._maybe_sense(obs)
        if g.judge is not None:
            self._judge_tick()
        self._epoch_tick()
        if g.replay is not None:
            action = self._replay_step(obs)
            if action is not None:
                return action

        # a timed program of ours is still running: let it finish (skip keeps it)
        if obs.frame is not None and obs.frame < g.busy_until and (obs.program_left_s or 0) > 0.0:
            g.sent_frame = obs.frame
            self._note_dir(*self._carry())
            return act.skip({"why": "program"})

        cmd, why = self._decide(obs)
        if self.cfg.get("debug"):                        # one line per decision, for local analysis only
            me = g.s._cache.get("me")
            self.log(f"dbg t={g.t:.1f} {why} me={me!r} names={sorted(g.s._me_names)} eff={g.s.eff_dir} "
                     f"lag={g.lag:.1f} d={g.delta:.3f} cmd={cmd[:70]!r} {g.s.mem.get('dbg', '')}")
        return self._send(obs, cmd, why, t0)

    # ======================================================================== per game
    @staticmethod
    def _viewport(obs, tools) -> tuple[int, int]:
        """The viewport, from the most authoritative source at hand: the click tool's bounds (what the harness
        will check our coordinates against), else obs.info, else the picture itself."""
        try:
            props = next(t for t in tools if t.name == "click").parameters["properties"]
            return int(props["x"]["maximum"]) + 1, int(props["y"]["maximum"]) + 1
        except Exception:  # noqa: BLE001
            pass
        info = obs.info or {}
        if info.get("width") and info.get("height"):
            return int(info["width"]), int(info["height"])
        try:
            return vis.full(obs.image).size
        except Exception:  # noqa: BLE001
            return 1600, 1000

    def _new_game(self, obs, tools):
        self.games += 1
        self.g = Game(obs.info or {}, self.cfg, self._viewport(obs, tools))
        self.solver_errors = 0
        self.solver = self._load_solver(obs)
        if self.coach is not None:
            info = obs.info or {}
            self.coach.new_game(f"{info.get('description') or ''} {info.get('controls') or ''}")
        if self.actor is not None:
            self.actor.new_game()
        if self.sensor is not None:
            self.sensor.new_game()
        if self.carder is not None:
            self.carder.new_game()
        if self.cfg.get("use_basics"):
            self.g.basics = Basics(self.cfg, self.log)
        if self.talk is not None:
            info = obs.info or {}
            brief = f"{info.get('description') or ''} Controls: {info.get('controls') or ''}"
            self.talk.new_game(brief)
            self.g.simple = SimpleLane(self.cfg, self.talk, self.log,
                                       allow_drag=bool(re.search(r"\bdrag", brief, re.I)))
        self.log(f"=== game {self.games}: {self.g.W}x{self.g.H} | {self.g.brief.summary()}")

    def _load_solver(self, obs):
        """A scripted solver for a published sample game (identified by game_id), else None."""
        if not (self.cfg.get("use_solvers") and self.cfg["play_published"]):
            return None
        try:
            dispatch = importlib.import_module("solvers.dispatch")
            name = dispatch.SOLVERS.get(dispatch.game_of(obs))
            if name is None:
                return None
            self.log("sample game: playing with", name)
            return importlib.import_module(name).Solver()
        except Exception:  # noqa: BLE001 - a broken solver must not cost the game
            self.log("solver load failed:\n" + traceback.format_exc()[-800:])
            return None

    def _feedback(self, obs, la):
        """Read how the previous reply went: refusals, lost programs, and the real reply lag."""
        g = self.g
        if la.get("ok") is False and la.get("error"):
            err = str(la["error"])
            self.log("refused:", la.get("tool"), err[:160])
            g.held_key = None
        if la.get("frame") is not None and g.sent_frame is not None and la.get("tool") is not None:
            lag = float(la["frame"] - g.sent_frame)
            if 0 < lag < 200:
                g.lag = 0.7 * g.lag + 0.3 * lag
        for d in la.get("dropped") or []:
            g.held_key = None
            if d.get("code") == "reload" and self.cfg.get("use_link_ban", True):
                spots = [(x, y) for t, x, y in g.clicks_sent][-2:]   # the drop is reported ~5 s of load later
                g.clicks_sent = []
                for s in spots:
                    if s not in g.banned:
                        g.banned.append(s)
                if spots:
                    self.log(f"link ban: a click left the game page; never clicking near {spots[-3:]} again")
                else:
                    self.log(f"page left the game; recent inputs {[c for _, c, _ in g.inputs[-3:]]}")
            if d.get("code") in ("reload", "relaunch") and g.t - g.last_restart_t > 3.0 and g.restarts < 4:
                g.restarts += 1
                g.last_restart_t = g.t
                g.phase, g.start_i, g.start_wait, g.button_i = "start", 0, None, 0
                self.log("game restarted by the harness:", d.get("code"))

    def _perceive(self, obs):
        g = self.g
        try:
            cur = vis.decode(obs.image)
        except Exception:  # noqa: BLE001 - an undecodable frame: skip this grid point, keep everything as it was
            raise _BadFrame()
        first = None
        span = 3
        if len(obs.frames) >= 2:
            first = vis.decode(obs.frames[0][1])
            span = max(1, round((obs.frames[-1][0] - obs.frames[0][0]) * 20))
        if g.box_view is None or g.steps % 25 == 1:
            box = vis.content_box(cur)
            if box != g.box_view:
                g.box_view = box
                k = g.W / cur.shape[1]
                g.mapper = act.Mapper(g.W, g.H, (int(box[0] * k), int(box[1] * k), int(box[2] * k), int(box[3] * k)))
                g.prev_view = None
        x0, y0, x1, y1 = g.box_view
        g.full_shape = cur.shape
        view = cur[y0:y1, x0:x1]
        if first is not None and first.shape == cur.shape:
            first = first[y0:y1, x0:x1]
        else:
            first = g.prev_view if (g.prev_view is not None and g.prev_view.shape == view.shape) else None
            span = 4
        g.delta = vis.change(view, g.prev_view) if g.prev_view is not None else 1.0
        g.frozen_s = g.frozen_s + 0.2 if g.delta < 0.0015 else 0.0
        g.still_s = g.still_s + 0.2 if g.delta < 0.01 else 0.0
        if g.phase == "play" and g.still_s < 1.3:            # a long stillness is a waiting screen, not play
            g.calm = 0.97 * g.calm + 0.03 * (g.delta < 0.01)
        if g.delta > 0.12:
            g.s.lose_me()                                # a new screen: the player is not where it was
        self._credit_input(obs, view)
        g.prev_view, g.view = view, view
        if g.act_check is not None and g.t - g.act_check[1] >= 0.8:
            cmd0, _, before, sig0 = g.act_check
            g.act_check = None
            if before.shape == view.shape and vis.change(view, before) > 0.10:
                self._learn_exit(sig0, cmd0)             # the coach's menu input worked: next time, no model call
                g.act_fails = 0
            else:
                g.act_fails += 1
        g.sig = vis.sig(view)
        ch, cw = (g.full_shape or view.shape)[:2]
        g.s.pics = (obs.image, obs.frames[0][1] if len(obs.frames) >= 2 else None, (x0 / cw, y0 / ch, x1 / cw, y1 / ch))
        lead = int(round(g.lag)) + 1 if self.cfg["use_lead"] else 0
        eff = g.dir_log[-2][0] if len(g.dir_log) >= 2 else (0.0, 0.0)
        cur, cur_frames = g.dir_log[-1]
        if g.looks is not None:
            g.looks.frame(view, g.t)
            g.looks.warm()                               # outside the controller sandbox's tracer: cache hits inside it
            if g.phase == "play" and g.looks.kinds:
                g.looks_n += 1
                for k in g.looks.kinds:
                    g.looks_hits[k] = g.looks_hits.get(k, 0) + bool(g.looks.all(k))
                if g.t - g.looks_log_t >= 30.0 and g.looks_n >= 20:
                    self.log("looks: found " + " ".join(f"{k} {100 * n // g.looks_n}%" for k, n in g.looks_hits.items()))
                    g.looks_n, g.looks_hits, g.looks_log_t = 0, {}, g.t
        g.s.update(view, first, span, g.t - g.ctl_since, list((obs.held or {}).get("keys") or []), eff, lead,
                   cur, cur_frames)
        if self.cfg.get("use_code_gate") and g.steps % 2 == 0 and g.phase == "play":
            g.rec.append((g.t, view, first, span, list(g.s.held), eff, lead, cur, cur_frames))
            del g.rec[:-8]
        if not g.snaps or g.t - g.snaps[-1][0] >= 1.5:
            g.snaps.append((g.t, obs.image))
            del g.snaps[:-4]
        if g.xg is not None and (g.mode == "turns" or g.phase != "play" or g.simple_on):
            g.xg.observe(view, g.t, moving=g.delta >= 0.0015)    # the game waits: keep the experiment graph
        if g.basics is not None and g.exit_pending and g.basics.proof_t > g.exit_pending[-1][2] \
                and g.basics.proof_t - g.exit_pending[-1][2] <= 8.0:
            sig0, cmd0, t0 = g.exit_pending.pop()
            g.exit_pending = []
            self.log(f"basics: '{cmd0[:40]}' led into play ({g.basics.proof_why}); remembered as the way out of that screen")
            self._learn_exit(sig0, cmd0, confirmed=True)
        if g.basics is not None:
            try:
                near = any(float(np.abs(e[0] - g.sig).mean()) < 5.0 for e in g.exits)
                g.views1 = [x for x in g.views1 if g.t - x[0] <= 1.25] + [(g.t, view)]
                old = g.views1[0]
                d1 = (vis.change(view, old[1]) if g.t - old[0] >= 0.95 and old[1].shape == view.shape else None)
                g.basics.observe(g.t, g.delta if not near else 0.0, g.sig,
                                 program_running=(obs.program_left_s or 0) > 0 or g.held_key is not None,
                                 delta1s=None if near else d1)
            except Exception:  # noqa: BLE001
                self.log("basics observe error:\n" + traceback.format_exc()[-600:])

    def _credit_input(self, obs, view):
        g = self.g
        ack = obs.last_action or {}
        if g.credit_effect is not None:
            stamp, cmd, lane, before = g.credit_effect
            if before.shape == view.shape and not ack.get("dropped"):
                gain = round(vis.change(view, before), 4)
                for i in range(len(g.inputs) - 1, -1, -1):
                    if g.inputs[i][:2] == (stamp, cmd):
                        g.inputs[i] = (stamp, cmd, gain)
                        break
                if lane == "explore":
                    key = " ".join(cmd.split()[:2])
                    g.explore_gain[key] = .7 * g.explore_gain.get(key, .02) + .3 * gain
                if g.basics is not None:
                    try:
                        sb = vis.sig(before)
                        jump = float(np.abs(vis.sig(view) - sb).mean())
                    except Exception:  # noqa: BLE001
                        sb, jump = None, 0.0
                    g.basics.note_effect(g.t, cmd, gain, "simple-menu" if (lane == "simple" and g.simple_menu)
                                         else lane, jump, sb)
        # Pixels in the acknowledgement still precede the acknowledged input.
        g.credit_effect = None
        if g.credit_sent and ack.get("ok") and ack.get("tool") == "sequence" and not ack.get("dropped"):
            g.credit_effect = (*g.credit_sent, view)
        g.credit_sent = None

    # ======================================================================== who plays
    def _decide(self, obs):
        g = self.g
        started = False
        if g.simple is not None and g.phase == "play" and self.cfg["use_starter"]:
            started = True
            cmd = self._starter(obs)                    # a known waiting screen: the memo leaves it at once
            if cmd is not None:
                return cmd, "start"
        if g.basics is not None and g.phase == "play" and not g.simple_on:
            b = g.basics
            if b.testing:
                return "", "stillness test"              # no input at all while the test runs
            if b.want_test(g.t) and (obs.program_left_s or 0) <= 0 and not self._stick():
                b.start_test(g.t)
                g.held_key = None
                return "wait 50", "stillness test"       # releases every hold; then nothing for 1.2 s
        if g.simple is not None:
            cmd = self._simple_step(obs)
            if cmd is not None:
                return cmd, "simple"
        if (g.simple is not None and self.talk is not None and self.talk.ready and g.phase == "start" and g.t < 3.0
                and not any(str(c).startswith("tap") for c in g.brief.start)):
            return "", "wait-lane"                      # a screen to read, not a key to press: the conversation reads it
        if self.cfg["use_starter"] and not started:
            cmd = self._starter(obs)
            if cmd is not None:
                return cmd, "start"
        if g.mode == "live" and not g.coach_replied and g.brief.turn_based and self.cfg["use_turn_mode"] \
                and self._llm_up():
            return "", "turns"                         # the brief says every move counts: wait for the coach
        if g.mode == "turns":
            if g.mq is not None:
                return self._mq_step(obs), "queue"      # cfg use_move_queue: a coach plan, move by move
            if g.nav_goal is not None or g.nav_before is not None:
                return self._nav_step(obs), "nav"       # a goto is being walked, or a press is being read
            return "", "turns"                         # only the coach's ACT plays (sent from _poll_coach)
        if g.ctl is not None:
            cmd = g.ctl.step(g.s)
            if isinstance(g.ctl, MergeKernel) and g.ctl.misses >= 4:
                g.ctl_error = "merge board no longer readable; inspect screenshot and play a turn"
                self.log(g.ctl_error)
                self._install(None, "")
                g.mode = "turns" if self.cfg["use_turn_mode"] else "live"
                g.event = "unreadable board"
                return "", "merge-unreadable"
            if isinstance(g.ctl, CodeController) and g.ctl.errors >= 3:
                g.ctl_error = g.ctl.last_error
                self.log("controller stopped:", g.ctl_error)
                if g.ctl_key in g.arms:
                    g.arms[g.ctl_key]["broken"] = True
                skip = {g.ctl_key}
                if self.cfg.get("use_judge_fix2"):          # N4: never bring back a controller that was stopped
                    skip |= {k for k, (c, _) in g.judge_ctls.items()
                             if isinstance(c, CodeController) and c.errors >= 3}
                best = g.judge.best(g.t, exclude=skip) if g.judge is not None else None
                if best is not None and best in g.judge_ctls and not self._att_on():
                    g.judge_trial = None
                    self._install(*g.judge_ctls[best])         # the best measured controller plays again
                elif self._att_on():
                    if g.ctl_key in g.trials:
                        g.trials[g.ctl_key]["broken"] = True
                    arms = self._arms()
                    best = max(arms, key=arms.get) if arms else None
                    if best is not None and g.trials[best]["ctl"] is not None:
                        self._install(g.trials[best]["ctl"], g.trials[best]["origin"])   # the best arm so far
                    else:
                        self._install(None, "")
                else:
                    g.ctl = None                                 # as in v7.1
                    g.ctl_key = self._key_of(None)
                g.event = "controller error"
                cmd = ""
            if len(g.ctl_log) < 400:
                g.ctl_log.append(cmd)
            del g.ctl_log[:-12]
            return cmd, "ctl"
        if self.cfg["use_explorer"]:
            if g.brief_kernel is False and self.actor is not None and g.t - g.actor_last_reply < 3.0:
                return "", "actor"                    # the actor is playing: no random inputs in between
            cmd = self._explore(obs)
            return cmd, ("ctl" if g.brief_kernel else "explore")
        return "", "idle"

    # ------------------------------------------------------------------------ v19: Final A lane and watchdog
    def _simple_wanted(self) -> bool:
        g = self.g
        b = g.basics
        tempo = b.tempo if b is not None else None
        if self.talk is None or not self.talk.available():
            return False
        play_tempos = ("WAIT", "SLOW") if self.cfg.get("simple_slow", True) else ("WAIT",)
        play = tempo in play_tempos or (tempo is None and g.brief.turn_based and g.phase == "play")
        if play and g.ctl is not None and self._stick():
            play = False                                # a board kernel reads its game (2048, Tetris): it plays
        if g.t < g.lane_flip_until and self.cfg.get("lane_flip", True):
            play = not play
        # a waiting screen (title, menu, dialog, game over) that the starter does not know: the conversation reads
        # it (no thinking: a menu needs a click, not a plan); known screens are left by the starter's memo
        menu = (b is not None and not play and g.t >= 0.4 and g.still_s >= 0.6
                and not b.blocks_restart(g.t, g.still_s)
                and not any(float(np.abs(e[0] - g.sig).mean()) < 5.0 for e in g.exits))
        if g.simple_on and g.simple_menu and not play and b is not None:
            menu = menu or not b.live(g.t, 3.0)         # stay on through menu after menu until play is proven
        g.simple_menu = bool(menu and not play)
        return bool(play or menu)

    def _simple_step(self, obs):
        """Final A (use_simple): the simple lane plays WAIT and SLOW games. Returns a command, '' to wait, or None
        when the lane is not playing (the usual players act)."""
        g, L, b = self.g, self.g.simple, self.g.basics
        want = self._simple_wanted()
        if want != g.simple_on:
            g.simple_on = want
            self.log(f"simple lane {'on' if want else 'off'} at {g.t:.1f}s (tempo {b.tempo if b else None})")
            if g.mq is not None:
                g.mq.abort("the simple lane took over" if want else "the simple lane left")
                g.mq = None
            if L.q is not None:
                L.q.abort("lane switch")
                L.q = None
            if want and g.ctl is not None:
                self._install(None, "")
            g.held_key = None
            g.pending_act = None
            return "wait 50"                            # a program with nothing held: every hold is released
        if not want:
            return None
        if g.phase == "start":
            g.phase, g.start_wait = "play", None        # the conversation reads this screen; the starter waits
        if g.simple_try is not None:                    # did the lane's menu move leave the screen? remember it
            cmd0, t0, sig0 = g.simple_try
            if g.t - t0 >= 0.8:
                g.simple_try = None
                if sig0 is not None and g.sig is not None and float(np.abs(g.sig - sig0).mean()) > 12.0:
                    self._learn_exit(sig0, cmd0)
                    if b is not None:
                        b.note_started(g.t)
        r = self.talk.poll()
        if r is not None:
            if r.get("error"):
                self.log("simple error:", r["error"])
            elif r.get("fields"):
                sc = L.take(r)
                if b is not None and sc is not None:
                    b.note_score(r["meta"]["t"], sc)
                spec = r["fields"].get("KERNEL_SPEC")
                if spec and self.cfg["use_kernels"] and not g.simple_menu:
                    k = self._try(lambda: make_kernel(spec, self.cfg), "kernel")
                    if k is not None:
                        self.log(f"simple: the conversation bound the {spec.get('type')} kernel; it plays while it reads "
                                 "its board")
                        if L.q is not None:
                            L.q.abort("a kernel plays")
                            L.q = None
                        self._install(k, "coach")
                        g.mode = "live"
        left = float(obs.program_left_s or 0)
        if L.wants_ask() and left <= 0 and g.t - L.asked_t >= 1.0 and (
                g.still_s >= 0.4 or (b is not None and b.tempo == "SLOW") or g.t - L.asked_t > 8.0):
            try:
                x0, y0, x1, y1 = g.mapper.box
                img = vis.full(obs.image).crop((x0, y0, x1, y1))
                facts = g.xg.report() if g.xg is not None else ""
                info = obs.info or {}
                L.ask(img, g.t, float(info.get("remaining_s") or 0.0),
                      "MENU" if g.simple_menu else ((b.tempo if b else None) or "WAIT"),
                      b.score if b is not None else None, facts,
                      f"{info.get('description') or ''} Controls: {info.get('controls') or ''}", g.dog_note)
                g.dog_note = ""
            except Exception:  # noqa: BLE001
                self.log("simple ask error:\n" + traceback.format_exc()[-600:])
        cmd = L.step(g.t, g.view, g.sig, g.delta, g.lag, left)
        if cmd and g.simple_menu and start_like(cmd) and g.sig is not None:
            g.simple_try = (cmd, g.t, g.sig.copy())
        return "" if cmd is None else cmd

    def _watchdog(self, obs):
        """v19 basics: nothing changed for watchdog_s -> another input family, the menu routine, or a fresh plan;
        no progress for lane_s -> the other lane for a minute."""
        g, b = self.g, self.g.basics
        ev = b.watchdog(g.t)
        if ev is None:
            return
        self.log(f"watchdog: {ev} at {g.t:.1f}s ({b.summary()})")
        if ev == "stuck":
            g.event = g.event or "nothing on screen and no score changed for 20 s: try a different kind of input"
            g.dog_note = ("WATCHDOG: nothing on screen and no score changed for 20 s. Your inputs are not working "
                          "here: use another kind of input (keys instead of clicks or the other way round), another "
                          "part of the screen, or the screen's own button.")
            if g.simple is not None and g.simple.q is not None:
                g.simple.q.abort("watchdog")
            if g.mq is not None:
                g.mq.abort("watchdog")
            if g.ctl is not None and g.ctl_origin == "coach" and not self._stick():
                self._install(None, "")                 # the explorer tries other input families
            if g.still_s >= 3.0 and not b.blocks_restart(g.t, g.still_s) and g.phase == "play":
                g.phase, g.start_i, g.start_wait, g.button_i = "start", 0, None, 0     # the menu routine once more
        elif ev == "lane" and g.simple is not None:
            g.lane_flip_until = g.t + 60.0

    # ------------------------------------------------------------------------ starter
    def _starter(self, obs):
        """Leave waiting screens (title, game over) with the brief's inputs; remember what worked."""
        g = self.g
        if g.basics is not None and g.basics.blocks_restart(g.t, g.still_s):
            # v19 basics: the game is being played (the score rose, our inputs make local changes, or it moves
            # by itself): no start or restart input is sent into it, whatever the screen looks like
            if g.phase == "start" and g.basics.entered:
                g.phase, g.start_wait = "play", None
            if g.phase == "play":
                g.exit_try = g.quick_try = None
                return None
        # v19 basics: in a game that waits (tempo WAIT, entered), a still board is the game itself, not a menu: the
        # frozen-screen routines stay off (known waiting screens still restart; the watchdog runs the menu routine)
        wait_game = g.basics is not None and ((g.basics.tempo == "WAIT" and g.basics.entered)
                                              or (g.simple is not None and self.talk is not None and self.talk.ready))
        if g.phase == "play":
            llm = self._llm_up()
            # A known waiting screen is back: leave it at once with the input that worked before. "Known" has to
            # be earned: the screen must have been away (the game was played) and be still now; and a replay that
            # does not change the screen twice is dropped (it was not a waiting screen: a board, a map, a shop).
            near = [i for i, e in enumerate(g.exits) if float(np.abs(e[0] - g.sig).mean()) < 5.0]
            g.away_s = 0.0 if near else g.away_s + 0.2
            if g.exit_try is not None:
                i, sent_t, before = g.exit_try
                if g.t - sent_t >= 0.8:
                    moved = vis.change(g.view, before) if before.shape == g.view.shape else 1.0
                    if i < len(g.exits):
                        g.exits[i][2] = 0 if moved > 0.10 else g.exits[i][2] + 1
                        if g.exits[i][2] >= 2:
                            self.log(f"start: '{g.exits[i][1]}' no longer leaves that screen; forgotten")
                            del g.exits[i]
                        elif moved > 0.10:
                            g.restarts += 1
                            g.event = g.event or "game over (restarted)"
                        if moved <= 0.10 and g.replay is not None:
                            g.replay = None             # that was no restart: nothing to replay
                    g.exit_try = None
                return None
            board = bool(self.cfg.get("use_calm_guard")) and g.calm > 0.3
            if near and g.t >= g.exit_cool and g.delta < 0.01 and g.seen_play and g.mode == "live" \
                    and not (board and g.still_s < 1.2):
                g.exit_cool = g.t + 1.5
                g.exit_try = (near[0], g.t, g.view.copy())
                self._attempt_end(obs)
                return self._expand(g.exits[near[0]][1])
            if g.away_s >= 1.0:
                g.seen_play = True
            if g.quick_try is not None:
                cmd0, sent_t, before, sig0 = g.quick_try
                if g.t - sent_t >= 0.8:
                    g.quick_try = None
                    if before.shape == g.view.shape and vis.change(g.view, before) > 0.10:
                        self._learn_exit(sig0, cmd0)
                        g.restarts += 1
                        g.quick_fail = 0
                        g.event = g.event or "game over (restarted)"
                    else:
                        g.quick_fail += 1
            elif (self.cfg.get("use_quick_restart") and g.exits and not near and g.mode == "live" and g.seen_play
                    and not wait_game
                    and g.frozen_s >= 1.2 and g.quick_fail < 2 and g.t - g.quick_t > 6.0 and not g.pending_act
                    and g.act_check is None and not board):
                # a still screen we do not know, after play: most often a game-over screen that looks a little
                # different each time. Two tries that change nothing end this for the game (a quiet board).
                g.quick_t = g.t
                cmd0 = g.exits[-1][1]
                g.quick_try = (cmd0, g.t, g.view.copy(), g.sig)
                self._attempt_end(obs)
                self.log(f"quick restart: '{cmd0}' at {g.t:.1f}s")
                return self._expand(cmd0)
            # Nothing has changed for a while although we are playing live. With a model to ask, ask it (it sees
            # whether this is a menu or just a quiet board); only without one, try the start inputs blind.
            # the coach called it a waiting screen, but its own inputs failed twice: try the usual exits
            stuck = bool(self.cfg.get("use_unstick")) and g.act_fails >= 2
            # v19 basics: a still screen right after real-time play is most often a game-over screen: try the
            # restart inputs after 1 s, not 2.5 s (the restart veto still holds while play is proven)
            frozen_need = 1.0 if (g.basics is not None and g.basics.tempo in ("FAST", "SLOW")) else 2.5
            if (g.mode == "live" or stuck) and g.frozen_s >= frozen_need and g.t - g.last_restart_t > 4.0 \
                    and g.t > 4.0 and not wait_game:
                g.last_restart_t = g.t
                g.event = g.event or "screen frozen"
                if llm and not stuck:
                    return None
                if stuck:
                    self.log(f"unstick: {g.act_fails} coach inputs did not leave the screen; cycling start inputs")
                    g.act_fails, g.unsticking = 0, True
                g.phase, g.start_wait, g.button_i = "start", None, 0
                restart = [c for c in g.brief.restart if c]
                extra = ["hold Space 300", "tap r", "tap ArrowUp"] if stuck else []
                g.start_list = restart + [c for c in g.start_list if c not in restart or c == "@button"] + extra
                g.start_i = 0
            else:
                return None
        # phase == "start"
        if g.basics is not None and g.start_wait is None and g.t < 1.0:
            return ""                                   # v19: look for a second before the first press
        if g.basics is not None and g.start_wait is None and g.basics.self_moving(g.t) and g.t - g.start_hold_t < 8.0:
            return ""                                   # v19: loading, countdown or intro: wait, never press
        g.start_hold_t = g.t if g.basics is not None and not g.basics.self_moving(g.t) else g.start_hold_t
        if g.start_wait is not None:
            cmd, sent_t, before, sig = g.start_wait
            moved = vis.change(g.view, before) if before is not None and before.shape == g.view.shape else 1.0
            if g.t - sent_t >= 0.55 and moved > 0.10:
                self._learn_exit(sig, cmd)
                self.log(f"start: '{cmd}' left the screen (change {moved:.2f}) at {g.t:.1f}s")
                if g.basics is not None:
                    g.basics.note_started(g.t)
                g.phase, g.start_wait = "play", None
                g.frozen_s, g.unsticking = 0.0, False
                return None
            if g.basics is not None and g.t - sent_t >= 0.55 and 0.002 <= moved <= 0.10 and sig is not None \
                    and g.sig is not None and float(np.abs(g.sig - sig).mean()) < 6.0:
                # v19: the start input changed the screen in place (a tile, a counter): the game is already being
                # played. No more start inputs; the players take over.
                self.log(f"start: '{cmd}' changed the screen in place ({moved:.3f}): already in play at {g.t:.1f}s")
                g.basics.note_effect(g.t, cmd, moved, "explore", 0.0, sig)
                g.phase, g.start_wait = "play", None
                g.frozen_s = 0.0
                return None
            if g.t - sent_t < (1.4 if g.basics is not None else 1.0):
                return ""                               # give it time (v19: 1.4 s, so a quiet second can be read)
            g.start_wait = None
            g.start_i += 1
        if g.start_i >= len(g.start_list) or (g.t > 14.0 and g.restarts == 0 and not g.unsticking
                                              and g.start_i >= len(g.brief.start)):
            g.phase = "play"                            # out of ideas: the coach / explorer take over
            g.frozen_s, g.unsticking = 0.0, False
            return None
        cmd = self._expand(g.start_list[g.start_i])
        g.start_wait = (g.start_list[g.start_i] if not g.start_list[g.start_i].startswith("@") else cmd,
                        g.t, g.view.copy(), g.sig)
        return cmd

    # ------------------------------------------------------------------------ attempts and replay
    # Go-Explore inside one episode (Ecoffet et al. 2021: return, then explore), without any emulator state:
    # the score is the best value reached and a death costs nothing, the harness schedules inputs on exact
    # frames, and many games play the same way again after a restart. So after a restart the inputs of the
    # longest attempt are sent again on the same frames of the new attempt, up to shortly before it ended,
    # and only from there does anyone decide anything. Every look is checked against what was seen on that
    # frame last time; if the game does not repeat, the replay stops at once and is switched off for the game.
    def _attempt_tick(self, obs, la):
        g = self.g
        if g.att_pending is not None:
            steps, is_start = g.att_pending
            g.att_pending = None
            eff = la.get("frame")
            if la.get("tool") == "sequence" and la.get("ok") and eff is not None:
                if is_start:                             # the attempt begins where the start input took effect
                    g.att_start, g.att_log, g.att_sigs, g.att_replayed = int(eff), {}, {}, False
                    g.attempts += 1
                    self._replay_arm()
                elif g.att_start is not None:
                    g.att_log[int(eff) - g.att_start] = steps
        if g.att_start is not None and obs.frame is not None and len(g.att_sigs) < 4000:
            g.att_sigs[int(obs.frame) - g.att_start] = g.sig
        if g.att_start is not None and g.phase == "play":
            key = self._key_of(g.ctl)
            g.att_share[key] = g.att_share.get(key, 0) + 1
            g.att_steps += 1
        if g.judge is not None and not self._att_on():
            return                                       # the judge seats waiting controllers (_judge_tick)
        if g.ctl_next is not None and g.t - g.ctl_next[1] >= self._defer_cap():
            ctl, g.ctl_next = g.ctl_next[0], None        # it has waited long enough
            if not g.trials.get(self._key_of(ctl), {}).get("broken"):
                self._install(ctl, "coach")

    def _attempt_end(self, obs):
        """A waiting screen is back: the attempt is over. Keep it if it is the longest."""
        g = self.g
        if g.att_start is None or obs.frame is None:
            return
        length = int(obs.frame) - g.att_start
        if g.replay is not None:                         # it ended while still replaying: the game did not repeat
            g.replay = None
            self._replay_failed("ended during the replay")
        if g.best is None or length > g.best["len"] + 20:
            if length >= int(self.cfg["replay_min_s"] * 20):
                g.best = {"len": length, "log": dict(g.att_log), "sigs": dict(g.att_sigs), "fails": 0}
                self.log(f"attempt {g.attempts}: {length / 20:.1f} s, the longest so far")
        elif g.att_replayed:
            g.best["fails"] += 1                         # went back, explored, and did no better: go back further
        g.att_start = None
        for k in (g.brief_kernel, g.ctl):                # the variation was for that attempt only
            if isinstance(k, FieldKernel):
                k.slack, k.noise = k.slack0, 0.0
        if g.judge is not None:
            g.judge.attempt_over(g.t)
        self._attempt_scored(length / 20.0)

    # ------------------------------------------------------------------------ survival tournament
    # In a game that ends and restarts, how long an attempt lasted is a reading of progress the agent can
    # take by itself at every death, with no model and no score on screen. And the score is the BEST value
    # reached, so a poor attempt costs nothing but its time: trying things is cheap, losing the best player
    # is not. The coach rewrites its controller on almost every reply (recorded sessions: one Off Line
    # controller survived 77 s, the next ones 5 s, and each replaced the one before it; in another session
    # no coach controller outlived the brief-bound planner it had replaced). So the players of a game are
    # arms: the brief-bound planner and every coach controller. Each attempt belongs to one arm:
    #   * a new coach controller waits for the next restart, then plays att_trial_attempts attempts;
    #   * otherwise the arm whose attempts lasted longest plays (mean of its best two of the last six),
    #     and one attempt in four goes to another arm that is not hopeless, because arms change: the
    #     planner learns the player's speed, a controller meets a later part of the level.
    # Nothing here acts in a game without restarts; there the coach's newest controller plays at once.
    def _att_on(self) -> bool:
        """The survival tournament applies to this game: it is switched on, and the brief says that the score IS
        how long an attempt lasts (Brief.survival), so the tournament ranks players by the game's own measure.
        In every other game nothing changes: the coach's latest controller plays."""
        if not self.cfg.get("use_attempt_tournament"):
            return False
        g = self.g
        if not (g.brief.survival or g.card_survival or not self.cfg.get("att_require_brief", True)):
            return False
        # ... and attempts are short here. Judged once, on the first three attempts: where an attempt is a
        # long battle (real-model run of Cavebots: 95 s), waiting for "the next restart" would hold the coach's
        # controller back for most of the game, and there are too few attempts to compare anyone by.
        first = sorted(g.att_first)
        return not first or first[len(first) // 2] <= float(self.cfg.get("att_short_s", 30.0))

    def _key_of(self, ctl) -> str:
        if ctl is None:
            return "brief" if self.g.brief_kernel else "none"
        src = getattr(ctl, "source", "") or ""
        return ("code:%08x" % zlib.crc32(src.encode())) if src else ("kernel:" + ctl.describe()[:160])

    @staticmethod
    def _fitness(lens) -> float:
        top = sorted(lens[-6:], reverse=True)[:2]
        return sum(top) / len(top) if top else 0.0

    def _arms(self) -> dict:
        """Arms that have played: key -> fitness. Broken controllers are out."""
        return {k: self._fitness(tr["lens"]) for k, tr in self.g.trials.items() if tr["lens"] and not tr["broken"]}

    def _attempt_scored(self, seconds: float):
        """An attempt ended after `seconds`: credit the arm that played it, then seat the next arm."""
        g = self.g
        share, steps = g.att_share, g.att_steps
        g.att_share, g.att_steps = {}, 0
        if steps < 5:
            return
        key = max(share, key=share.get)
        if len(g.att_first) < 3:
            g.att_first.append(float(seconds))
        if g.attempts <= 60 or g.attempts % 10 == 0:
            self.log(f"attempt {g.attempts}: {seconds:.1f} s, played by {key}")
        if not self._att_on() or g.mode != "live":
            return
        if key != "none" and share[key] >= 0.6 * steps:
            if key == "brief":
                tr = g.trials.setdefault(key, {"ctl": None, "origin": "", "lens": [], "broken": False})
            else:
                tr = g.trials.get(key)                   # coach controllers are entered when installed
            if tr is not None:
                tr["lens"].append(round(seconds, 1))
                del tr["lens"][:-8]
        self._seat_next()

    def _on_trial(self) -> bool:
        """The controller in charge is a coach controller that has not had its trial attempts yet."""
        g = self.g
        if g.ctl is None or g.ctl_origin != "coach" or g.attempts < 2:
            return False
        tr = g.trials.get(g.ctl_key)
        return tr is not None and not tr["broken"] and len(tr["lens"]) < self._trial_attempts()

    def _losers(self) -> int:
        """Coach controllers that had their trial and clearly lost it (the best arm lasts att_margin times as long)."""
        arms = self._arms()
        if not arms:
            return 0
        top = max(arms.values())
        return sum(1 for k, f in arms.items() if k != "brief" and float(self.cfg.get("att_margin", 1.3)) * f < top)

    def _trial_attempts(self) -> int:
        """Attempts a new coach controller gets. Seen with the real model on Off Line: every reply brought a
        new controller, each lasted about 4 s where the planner lasted 15-18 s, and two trial attempts each
        cost a quarter of the play. So once two have clearly lost, the next ones get a single attempt."""
        return int(self.cfg["att_trial_attempts"]) if self._losers() < 2 else 1

    def _seat_next(self):
        """At a restart: who plays the next attempt."""
        g = self.g
        if self._on_trial():
            return                                       # the challenger finishes its trial
        arms = self._arms()
        best = max(arms, key=arms.get) if arms else None
        # Not clearly worse is not worse: a coach controller that has had its trial stays unless the best arm's
        # attempts last att_margin times as long. Where attempts all last about the same (timed rounds, levels)
        # the coach's latest controller therefore keeps playing, as in v7.1, apart from the att_explore share.
        if (best is not None and g.ctl_key in arms and g.ctl_key != best and g.ctl_origin == "coach"
                and arms[best] < float(self.cfg.get("att_margin", 1.3)) * arms[g.ctl_key]):
            best = g.ctl_key
        if g.ctl_next is not None:
            ctl, _ = g.ctl_next
            # a new challenger, unless the attempt just played was itself a losing trial: the best arm
            # plays one attempt between trials, so that a stream of poor rewrites cannot take every attempt
            lost = (best is not None and g.ctl_key != best and g.ctl_key in arms and g.ctl_origin == "coach"
                    and len(g.trials[g.ctl_key]["lens"]) <= int(self.cfg["att_trial_attempts"]))
            # ... and once three have clearly lost, a new one is tried only every att_cooldown_s
            if not lost and self._losers() >= 3 and g.t - g.last_trial_t < float(self.cfg.get("att_cooldown_s", 40.0)):
                lost = True
            if not lost:
                g.ctl_next = None
                if not g.trials.get(self._key_of(ctl), {}).get("broken"):
                    self._install(ctl, "coach")
                    return
        if best is None:
            return
        pick = best
        others = [k for k, f in arms.items() if k != best and f >= float(self.cfg["att_explore_floor"]) * arms[best]]
        if others and self.rng.random() < float(self.cfg["att_explore"]):
            pick = others[self.rng.randrange(len(others))]
        if pick != g.ctl_key:
            if g.ctl_key in arms:
                g.tourney_note = (f"Attempts with your latest controller lasted {self._fitness(g.trials[g.ctl_key]['lens']):.0f} s; "
                                  f"with {'the brief-bound planner' if pick == 'brief' else 'an earlier controller'} "
                                  f"{arms[pick]:.0f} s, so that one plays now. Reply CODE: keep unless you can name "
                                  "what ends the attempts and fix exactly that.")
            self.log(f"tournament: {pick} plays the next attempt ({arms[pick]:.1f} s; "
                     + ", ".join(f"{k} {f:.1f}" for k, f in arms.items() if k != pick)[:120] + ")")
            tr = g.trials[pick]
            self._install(tr["ctl"], tr["origin"] if tr["ctl"] is not None else "")

    def _record_run(self) -> bool:
        """The attempt in progress is already clearly longer than the best arm's usual one."""
        g = self.g
        arms = self._arms()
        if not arms or g.att_start is None or g.att_steps < 5:
            return False
        return g.att_steps * 0.2 >= max(20.0, 1.5 * max(arms.values()))

    def _defer_cap(self) -> float:
        return float(self.cfg["att_defer_max_s"]) * (2.0 if self._record_run() else 1.0)

    def _offer(self, ctl):
        """A controller from the coach. In a game that restarts it takes over at the next restart, so that
        every attempt is one arm's own and a good run is not cut short; it never waits longer than
        att_defer_max_s (twice that during a record attempt). In any other game: at once."""
        g = self.g
        if g.judge is not None and not self._att_on():
            self._judge_offer(ctl)
            return
        if self._bandit_on() and g.epoch is not None and g.epoch["key"] == self._key_of(g.ctl) \
                and g.t - g.epoch["last_gain_t"] < 20.0 and g.t - g.epoch["t0"] < float(self.cfg.get("epoch_s", 45.0)):
            # the sensor sees the controller in play scoring: the new one is tried when its time slice ends
            if g.ctl_next is None:
                self.log("epoch: new controller waits for the end of the current slice")
            g.ctl_next = (ctl, g.t)
            g.hold_note = ("The controller in play is gaining score (measured), so your new one will be tried when its "
                           "time slice ends and kept if it gains more.")
            return
        if self.cfg.get("use_ctl_hold") and g.ctl is not None and g.ctl_origin == "coach" and not self._att_on() \
                and not self._bandit_on():
            # the coach rewrites its controller on almost every reply (lab logs: score 30, 50 ... 130 under one
            # controller, a new one on each reply); one whose score is rising stays, up to ctl_hold_max refusals
            rise = self._rising()
            if rise is not None and g.holds < int(self.cfg.get("ctl_hold_max", 4)):
                g.holds += 1
                g.hold_note = (f"Your controller in play raised the score from {rise[0]:g} to {rise[1]:g}, so it stays and "
                               "your new CODE/KERNEL was not installed. Reply CODE: keep and KERNEL: keep unless the "
                               "screenshot shows it failing.")
                self.log(f"hold: score rose {rise[0]:g} -> {rise[1]:g} under the controller in play; new one not installed")
                return
        g.holds = 0
        if self._att_on():
            if g.trials.get(self._key_of(ctl), {}).get("broken"):
                self.log("tournament: the coach sent a controller that already failed; the current one stays")
                return
            someone_plays = g.ctl is not None or bool(g.brief_kernel)
            if g.attempts >= 2 and g.att_start is not None and g.phase == "play" and someone_plays:
                first = g.ctl_next[1] if g.ctl_next is not None else g.t
                if g.t - first < self._defer_cap():
                    if g.ctl_next is None:
                        self.log("tournament: the new controller takes over at the next restart")
                    g.ctl_next = (ctl, first)
                    return
        g.ctl_next = None
        self._install(ctl, "coach")

    def _stick(self) -> bool:
        """The controller in play must not be dropped: a board kernel that reads its board, or (with use_ctl_hold)
        a coach controller under which the score is rising."""
        g = self.g
        if not self.cfg.get("use_kernel_stick") or g.ctl is None:
            return False
        if isinstance(g.ctl, MergeKernel):
            return g.ctl.misses < 3
        if isinstance(g.ctl, BlocksKernel):
            return g.ctl.pieces > 0 and g.ctl.misses < 25
        if self._in_trial():
            return True
        return bool(self.cfg.get("use_ctl_hold")) and g.ctl_origin == "coach" and self._rising() is not None

    def _in_trial(self) -> bool:
        """A built-in kernel the coach bound has its first kernel_trial_s seconds before code may replace it (lab 5:
        Flappy's flap kernel was replaced by CODE after 12 s), unless it reports that it cannot see its game."""
        g = self.g
        trial = float(self.cfg.get("kernel_trial_s") or 0)
        if trial <= 0 or g.ctl is None or g.ctl_origin != "coach" or not hasattr(g.ctl, "status") \
                or g.t - g.ctl_since >= trial:
            return False
        st = str(g.ctl.status()).lower()
        return not any(w in st for w in ("not found", "no open sky", "no ground", "no placement", "not read"))

    # ------------------------------------------------------------------------ score sensor and controller contest
    # The score is the only feedback that says whether a controller works. The coach reads it every 10-35 s and
    # sometimes wrongly; the sensor reads the box the coach pointed at, about once a second when it changes.
    def _sensor_ok(self) -> bool:
        """Trusted: it reads numbers, the number has changed, and once it agreed with the coach's own reading of the
        brief's score (or the brief says the score is time survived). Lives, levels and timers rarely agree."""
        g = self.g
        hits = g.sense_hits[-6:]
        return (len(hits) >= 3 and sum(hits) >= 3 and g.sense_varied
                and (g.sense_agree or g.brief.survival))

    def _bandit_on(self) -> bool:
        g = self.g
        return (bool(self.cfg.get("use_epoch_bandit")) and self.sensor is not None and g.mode == "live"
                and g.phase == "play" and self._sensor_ok() and not self._att_on() and g.judge is None)

    def _maybe_sense(self, obs):
        g, sn = self.g, self.sensor
        if g.score_box is None or sn.busy or not sn.available() or g.view is None:
            return
        since = g.t - g.sense_t
        if since < float(self.cfg.get("sensor_min_gap_s", 0.8)):
            return
        x0, y0, x1, y1 = g.score_box
        h, w = g.view.shape[:2]
        crop = g.view[int(y0 * h / 1000):max(int(y0 * h / 1000) + 1, int(y1 * h / 1000)),
                      int(x0 * w / 1000):max(int(x0 * w / 1000) + 1, int(x1 * w / 1000))].astype(np.int16)
        same = g.sense_sig is not None and g.sense_sig.shape == crop.shape and float(np.abs(crop - g.sense_sig).mean()) < 4.0
        if same and since < 5.0:
            return
        try:
            px0, py0 = g.mapper.px(x0, y0)
            px1, py1 = g.mapper.px(x1, y1)
            img = vis.full(obs.image).crop((px0, py0, max(px0 + 2, px1), max(py0 + 2, py1)))
            if img.height < 64:
                k = 64.0 / max(1, img.height)
                img = img.resize((max(1, int(img.width * k)), 64))
        except Exception:  # noqa: BLE001
            return
        sentence = next((s.strip() for s in re.split(r"(?<=[.!?])\s+", g.brief.description) if "score" in s.lower()), "")
        if sn.ask([img], f"The game's score: {sentence or 'the number shown'}\nThe number in this crop:",
                  {"t": g.t, "game": self.games}):
            g.sense_t, g.sense_sig = g.t, crop

    def _poll_sensor(self):
        g = self.g
        r = self.sensor.poll()
        if r is None or r["meta"].get("game") != self.games:
            return
        v = r["fields"].get("VALUE")
        g.sense_hits = (g.sense_hits + [v is not None])[-12:]
        if v is None:
            return
        t = r["meta"]["t"]
        recent = sorted(x for _, x in g.sense_vals[-3:])
        med = recent[len(recent) // 2] if recent else None
        reset = False
        if med is not None and med > 10 and (v > 5 * med or v < 0.2 * med):
            # a jump or a fall: a misread (a digit too many or too few) unless the next reading confirms it
            p = g.sense_pending[1] if g.sense_pending else None
            if p is None or abs(v - p) > 0.05 * max(1.0, abs(p)) and not (v < 0.2 * med and p < 0.2 * med):
                g.sense_pending = (t, v)
                return
            reset = v < 0.2 * med
            g.sense_vals.append(g.sense_pending)      # confirmed: the first of the two counts too
        g.sense_pending = None
        if reset:
            g.sense_reset_t = g.t
        prev = g.sense_vals[-1][1] if g.sense_vals else None
        g.sense_varied = g.sense_varied or (prev is not None and v != prev)
        if not g.sense_agree and any(abs(tc - t) <= 20.0 and abs(vc - v) <= 0.1 * max(1.0, abs(v)) for tc, vc in g.coach_reads):
            g.sense_agree = True
            self.log(f"sensor: agrees with the coach's reading ({v:g}); trusted")
        g.sense_vals.append((t, v))
        del g.sense_vals[:-300]
        if len(g.sense_vals) % 20 == 1:
            self.log(f"sensor: {v:g} at {t:.0f}s ({r['took_s']:.2f}s; {sum(g.sense_hits)}/{len(g.sense_hits)} read)")
        if self._sensor_ok():
            g.scores.append((t, v))
            del g.scores[:-300]
            if not self._bandit_on() and t - g.sense_tourney_t >= 10.0:
                g.sense_tourney_t = t
                self._tournament()
        e = g.epoch
        if e is not None and t >= e["t0"]:
            if reset or e["last"] is None:
                e["conf"] = v if reset or e["conf"] is None else e["conf"]
            else:
                conf = min(v, e["last"])               # a level seen twice in a row
                if e["conf"] is not None and conf > e["conf"]:
                    e["gain"] += conf - e["conf"]      # rises only: a reset after a game over is not a loss
                    e["last_gain_t"] = g.t
                e["conf"] = conf
            e["last"] = v

    def _epoch_tick(self):
        g = self.g
        if not self._bandit_on():
            if g.epoch is not None:
                self._epoch_close(g.epoch)              # the slice played so far is evidence too
            g.epoch = None
            return
        key = self._key_of(g.ctl)
        e = g.epoch
        if e is not None and (e["key"] != key or g.t - e["t0"] >= float(self.cfg.get("epoch_s", 45.0))):
            self._epoch_close(e)
            g.epoch = None
            if e["key"] == key:
                self._epoch_next(e)
                key = self._key_of(g.ctl)
        if g.epoch is None:
            arm = g.arms.setdefault(key, {"ctl": g.ctl, "origin": g.ctl_origin, "rates": [], "secs": 0.0, "since": g.t})
            arm["ctl"], arm["origin"] = g.ctl, g.ctl_origin
            last = g.sense_vals[-1][1] if g.sense_vals else None
            g.epoch = {"key": key, "t0": g.t, "gain": 0.0, "last": last, "conf": last, "last_gain_t": g.t}

    def _epoch_close(self, e):
        g = self.g
        dur = g.t - e["t0"]
        if dur < 10.0 or e["key"] not in g.arms:
            return
        arm = g.arms[e["key"]]
        arm["rates"] = (arm["rates"] + [e["gain"] / dur * 60.0])[-4:]
        arm["secs"] += dur
        self.log(f"epoch: {e['key'][:60]} gained {e['gain']:g} in {dur:.0f}s ({arm['rates'][-1]:.1f}/min)")

    def _mean_rate(self, key):
        r = self.g.arms[key]["rates"]
        return sum(r) / len(r) if r else None

    def _epoch_next(self, e):
        """The current slice ended: a waiting challenger plays next; otherwise the arm with the best measured gain.
        Only the best value counts, so the controller in play is never taken away while it holds the record or may
        not be dropped (_stick); exploration only right after a reset or when the one in play has stalled, and
        never in the last two minutes."""
        g = self.g
        if g.ctl_next is not None:
            ctl, g.ctl_next = g.ctl_next[0], None
            self._install(ctl, "coach")
            return
        vals = [v for _, v in g.sense_vals]
        if vals and vals[-1] > 0 and vals[-1] >= 0.98 * max(vals) and g.t - e["last_gain_t"] < 20.0:
            return                                     # a record run still climbing: leave it alone
        if self._stick():
            return
        rated = {k: self._mean_rate(k) for k in g.arms if g.arms[k]["rates"] and not g.arms[k].get("broken")}
        if not rated or max(rated.values()) <= 0:
            return
        best = max(rated, key=rated.get)
        pick = best
        others = [k for k, v in rated.items() if k != best and v >= 0.3 * rated[best]]
        calm = g.t - g.sense_reset_t < 5.0 or g.t - e["last_gain_t"] >= 20.0
        if others and calm and g.t < 480.0 and self.rng.random() < float(self.cfg.get("epoch_explore", 0.2)):
            pick = others[self.rng.randrange(len(others))]
        if pick != self._key_of(g.ctl):
            arm = g.arms[pick]
            self.log(f"epoch: {pick[:60]} plays next ({rated[pick]:.1f}/min; best {rated[best]:.1f}/min)")
            self._install(arm["ctl"], arm["origin"])

    def _rising(self):
        """(first, best recent) score readings under the controller in play, when the recent ones are higher."""
        g = self.g
        rs = [(t, v) for t, v in g.scores if t >= g.ctl_since]
        if len(rs) < 2:
            return None
        recent = [v for t, v in rs if t >= g.t - 30.0]
        return (rs[0][1], max(recent)) if recent and max(recent) > rs[0][1] else None

    def _replay_arm(self):
        g = self.g
        if not self.cfg.get("use_replay") or g.best is None or g.replay_off or g.mode != "live" or g.lag > 5.0:
            return
        # Every other attempt stays fresh, and a best attempt that three replays could not extend is left alone:
        # measured on off_line (health drains over a whole attempt, so going back a little cannot save it),
        # replaying every time locked play onto one mediocre opening and scored 0.086 against 0.129 without.
        if g.attempts % 2 == 1 or g.best["fails"] >= 3:
            return
        margin = int(self.cfg["replay_margin_s"] * 20 * (2 ** min(g.best["fails"], 5)))   # 1.5, 3, 6, 12 ... s
        cut = g.best["len"] - min(margin, int(0.6 * g.best["len"]))
        if cut >= 20:
            g.replay = {"cut": cut, "bad": 0}
            g.att_replayed = True

    def _replay_failed(self, why):
        g = self.g
        g.replay_fail += 1
        g.replay_off = g.replay_fail >= 2
        self.log(f"replay stopped ({why})" + ("; switched off for this game" if g.replay_off else ""))

    def _replay_step(self, obs):
        """One grid point of a replay: the program that took effect 4 frames from here last time, or skip."""
        g = self.g
        if g.att_start is None or obs.frame is None or g.mode != "live" or g.phase != "play":
            g.replay = None
            return None
        r = int(obs.frame) - g.att_start
        ref = g.best["sigs"].get(r)
        if ref is not None and r >= 8:
            g.replay["bad"] = g.replay["bad"] + 1 if float(np.abs(ref - g.sig).mean()) > 10.0 else 0
            if g.replay["bad"] >= 2:
                g.replay = None
                self._replay_failed(f"the screen differs at {r / 20:.1f} s")
                return None
        if r + 4 >= g.replay["cut"]:
            g.replay = None
            g.after_replay_until = g.t + 6.0
            g.event = g.event or f"replayed the best attempt up to {r / 20:.0f} s; it died {g.best['len'] / 20:.0f} s in"
            self.log(f"replay handed over at {r / 20:.1f} s of attempt {g.attempts} (best {g.best['len'] / 20:.1f} s)")
            for k in (g.brief_kernel, g.ctl):            # the same decisions would die the same death: vary them
                if isinstance(k, FieldKernel):
                    k.vary(self.rng)
            return None
        g.pending_act = None
        g.sent_frame = obs.frame
        steps = g.best["log"].get(r + 4)
        self._note_dir(*self._carry())
        if steps is None:
            return act.skip({"why": "replay"})
        g.held_key = None
        g.att_pending = (steps, False)
        return act.sequence(steps, {"why": "replay"})

    def _learn_exit(self, sig, cmd, confirmed=False):
        g = self.g
        if g.basics is not None:
            if not start_like(cmd):
                self.log(f"basics: '{str(cmd)[:50]}' is not a start input; not remembered as a restart")
                return
            if not confirmed:
                # v19: an exit is remembered only once play follows it (title -> credits is not a way into play)
                g.exit_pending = [p for p in g.exit_pending if g.t - p[2] <= 10.0][-4:] + [(sig, cmd, g.t)]
                return
            g.basics.note_left_screen(sig)
        if not any(float(np.abs(sig - e[0]).mean()) < 5.0 for e in g.exits):
            g.exits.append([sig, cmd, 0])
            del g.exits[:-6]
        g.away_s, g.seen_play = 0.0, False

    def _llm_up(self) -> bool:
        return self.coach is not None and self.coach.ready

    def _expand(self, cmd: str) -> str:
        """'@button' -> a click on the most button-like thing on screen (else on usual button places)."""
        if not cmd.startswith("@"):
            return cmd
        g = self.g
        cands = [b for b in g.s.things() if 40 <= b.w <= 520 and 25 <= b.h <= 260 and 0.7 <= b.w / max(1, b.h) <= 9
                 and 150 <= b.x <= 850]
        cands.sort(key=lambda b: abs(b.x - 500) + 0.6 * abs(b.y - 620))
        if self.cfg.get("use_menu_stack", True) and len(cands) >= 2:
            # A column of like-sized buttons is a menu (Play / Settings / Credits ...): the first entry is the
            # one that starts the game. Measured on Cavebots: the nearest-to-lower-centre rule clicked Credits.
            ref = cands[0]
            col = sorted((b for b in cands if abs(b.x - ref.x) <= 60 and 0.6 <= b.h / max(1, ref.h) <= 1.6),
                         key=lambda b: b.y)
            # the labels differ in width, so the column is told by its even spacing (a title above sits apart)
            run, best = [], []
            for b in col:
                if len(run) >= 2 and abs((b.y - run[-1].y) - (run[-1].y - run[-2].y)) > 0.2 * (run[-1].y - run[-2].y):
                    run = [run[-1]]
                if not run or b.y - run[-1].y >= 1.2 * ref.h:
                    run.append(b)
                if len(run) > len(best):
                    best = list(run)
            if len(best) >= 3 or (len(best) == 2 and len(col) == 2):
                cands = best + [b for b in cands if b not in best]
        pts = [(b.x, b.y) for b in cands[:3]] + BUTTON_POINTS
        pts = [p for p in pts if not self._banned(*p)] or [(500, 500)]
        x, y = pts[g.button_i % len(pts)]
        g.button_i += 1
        return f"click {x} {y}"

    # ------------------------------------------------------------------------ explorer
    def _brief_kernel(self):
        b = self.g.brief
        if not (self.cfg["use_brief_binding"] and self.cfg["use_kernels"]) or b.turn_based or not b.move_keys:
            return None
        if not b.roles and not b.aim:
            return None
        params = {"type": "field", "keys": b.move_keys, "good": b.roles.get("good"), "bad": b.roles.get("bad"),
                  "foe": b.roles.get("foe"), "path": (b.roles.get("path") or [None])[0], "aim": b.aim,
                  "fire": "mouse" if (b.fire_hold or b.aim) else None}
        return FieldKernel(params, self.cfg)

    def _explore(self, obs):
        """No controller and no model answer yet: play from the brief alone."""
        g = self.g
        if g.brief_kernel is None:
            g.brief_kernel = self._brief_kernel() or False
            if g.brief_kernel:
                self.log("brief-bound kernel:", g.brief_kernel.describe()[:200])
        if g.brief_kernel:
            k = g.brief_kernel
            if (self.cfg.get("use_brief_release") and k.lost >= 30 and not k.ever and not k.aim and not k.fire
                    and self.actor is not None and self.actor.ready):
                self.log("brief-bound kernel never found the player; the fast player takes over")
                g.brief_kernel = False
                g.s.lose_me()
                return ""
            return k.step(g.s)
        b = g.brief
        prims = []
        for name, k in b.move_keys.items():
            if k not in g.dead_keys:
                prims.append(f"hold {k} 600" if not b.turn_based else f"tap {k}")
        for k in b.action_keys:
            if k not in g.dead_keys and k.lower() not in ("escape", "r"):
                prims.append(f"tap {k}")
        if b.pointer:
            mv = g.s.moving()[:3] or g.s.things()[:4]
            for bl in mv:
                prims.append(f"click {bl.x} {bl.y}")
            prims.append(f"click {self.rng.randint(150, 850)} {self.rng.randint(150, 850)}")
        if not prims:
            prims = ["tap Space", "hold ArrowRight 600", "hold ArrowLeft 600", "hold ArrowUp 600", "click 500 500"]
        # Pixel change is evidence of an effect, not evidence of scoring.
        if self.rng.random() < 0.3:
            cmd = prims[g.explore_i % len(prims)]
            g.explore_i += 1
        else:
            def gain(p):
                parts = p.split(" ")
                return g.explore_gain.get(parts[0] + " " + (parts + [""])[1], 0.02) + self.rng.random() * 0.01
            cmd = max(prims, key=gain)
        return cmd

    # ======================================================================== coach
    def _stalled_turn(self):
        g = self.g
        if not self.cfg["use_turn_recovery"] or g.mode != "turns" or len(g.turn_trace) < 4:
            return None
        if g.last_review_at >= 0 and g.turn_programs - g.last_review_at < 4:
            return None
        recent = g.turn_trace[-4:]
        scores = [v for _, v in recent]
        if None in scores or len(set(scores)) != 1:
            return None
        keys = [k for k, _ in recent]
        key = max(keys, key=keys.count)
        return key if key and keys.count(key) >= 3 else None

    def _live_plateau(self):
        g = self.g
        if not self.cfg["use_live_review"] or g.mode != "live" or len(g.live_readings) != 3:
            return False
        first, _, last = g.live_readings
        return (last[0] - first[0] >= 12 and first[0] > g.last_live_review
                and g.t - g.last_live_review >= 30 and len({v for _, v in g.live_readings}) == 1)

    def _maybe_ask(self, obs):
        g, c = self.g, self.coach
        if c is None or c.busy or not c.available() or g.simple_on:
            return
        since = g.t - g.coach_last_ask
        if since < self.cfg["coach_min_gap_s"] and g.coach_asked:
            return
        why = None
        if not g.coach_asked:
            if self.carder is not None and g.card is None and g.card_asked and g.t < 4.0:
                return                                  # the card is on its way (1-3 s): the first look gets it
            if g.t >= self.cfg["coach_first_s"] and (g.phase == "play" or g.t > 2.0):
                why = "first look"
        elif g.mode == "turns" and (g.mq is not None or g.mq_ready):
            if g.mq is None and (obs.program_left_s or 0) <= 0:
                g.mq_ready = False
                why = "your move"                       # the plan ended on a settled screen (turnq.MoveQueue)
            else:
                return
        elif g.mode == "turns":
            # The observation at the input's delivery frame is still the OLD board.
            # Never plan another move from it, or from half a multi-step program.
            if g.pending_act or (obs.program_left_s or 0) > 0 or g.nav_goal is not None or g.nav_before is not None:
                g.turn_still = 0.0
                return
            if g.inputs and g.t - g.inputs[-1][0] <= (g.lag + 1) / 20:
                return
            if g.turn_pending:
                g.turn_still = g.turn_still + 0.2 if g.delta < 0.004 else 0.0
                if g.turn_still >= self.cfg["turn_settle_s"] or g.t - g.coach_last_reply > 4.0:
                    why = "your move"
            elif since > 2.0:
                why = "your move"
        elif g.event:
            why = g.event
        elif since >= (self.cfg["coach_every_s"] if g.ctl is not None else 5.0):
            why = "routine"
        if why is None:
            return
        from PIL import Image  # local import keeps module import light
        imgs = []
        x0, y0, x1, y1 = g.mapper.box
        old = [s for s in g.snaps if 1.0 <= g.t - s[0] <= 6.0]
        for jpeg in ([old[0][1]] if old and g.mode != "turns" else []) + [obs.image]:
            try:
                imgs.append(vis.full(jpeg).crop((x0, y0, x1, y1)))
            except Exception:  # noqa: BLE001
                pass
        if not imgs:
            return
        text = self._coach_text(obs, why)
        live_review = why == "routine" and self._live_plateau()
        if live_review:
            why = "verify live plateau"
            text += ("\nThree playing frames report the same number. Compare the screenshots: is a run active, "
                     "or are we on a results screen? Distinguish CURRENT from BEST. Report only the current "
                     "objective value in SCORE, or ? if unknown. If on a waiting screen, use STATE: menu and ACT "
                     "on its visible continue button. If playing, identify evidence of progress in PLAN. Keep a "
                     "working controller; if it fails, change one targeting or movement rule. Do not restart on "
                     "the basis of the number alone.")
        stalled = self._stalled_turn() if why == "your move" else None
        if stalled:
            why = "review repeated direction"
            text += (f"\nTACTIC REVIEW: Recent turns repeatedly began with {stalled} while the displayed score "
                     "stayed flat. This alone does not prove the move was blocked. Inspect the player, exits, "
                     "resources and hazards. Name a visible intermediate goal in PLAN and choose one legal "
                     "probe toward it. Change route unless the screen shows continued progress. "
                     "Do not restart a live attempt just because its score is flat.")
        quick = (self.cfg["use_fast_turns"] and why == "your move" and g.coach_replied
                 and g.coach_asked % 5 != 0 and not g.event and not g.ctl_error)
        if c.ask(imgs, text, {"t": g.t, "why": why, "sig": g.sig, "game": self.games, "quick_turn": quick,
                              "patient": bool(self.cfg.get("use_patient")) and g.mode == "turns",
                              "view": g.view if g.looks is not None else None}):
            if stalled:
                g.turn_reviews += 1
                g.last_review_at = g.turn_programs
            if live_review:
                g.live_reviews += 1
                g.last_live_review = g.t
            g.coach_last_ask = g.t
            g.coach_asked += 1
            g.event = ""
            g.turn_pending = False

    def _maybe_act(self, obs):
        """Ask the fast lane for the next command line when nothing better is playing."""
        g, a = self.g, self.actor
        if a is None or a.busy or g.phase != "play" or g.ctl is not None or g.brief_kernel or g.pending_act \
                or g.simple_on:
            return
        if g.t - g.actor_last_ask < self.cfg["actor_min_gap_s"] or not a.available():
            return
        if g.mode == "turns" or (g.brief.turn_based and not g.coach_replied and self.cfg["use_turn_mode"]):
            return                                     # every move counts there: only the coach's ACT plays
        x0, y0, x1, y1 = g.mapper.box
        try:
            img = vis.full(obs.image).crop((x0, y0, x1, y1))
        except Exception:  # noqa: BLE001
            return
        parts = [f"BRIEF: {g.brief.description}\nCONTROLS: {g.brief.controls}"]
        if g.notes:
            parts.append("COACH NOTES:\n" + g.notes[-600:])
        if g.inputs:
            parts.append("RECENT INPUTS (time: command -> share of the screen that changed):\n" + "\n".join(
                f"  {t:.1f}: {c[:70]} -> {('%.3f' % d) if d >= 0 else '?'}" for t, c, d in g.inputs[-5:]))
        if g.stuck_n >= 2:
            parts.append(f"WARNING: you sent '{g.inputs[-1][1][:60]}' {g.stuck_n + 1} times and the screen did not change. "
                         "Send a DIFFERENT command: another key, another place to click, or the start/continue button.")
        parts.append(f"TIME: {g.t:.0f} s played. Your command line:")
        vary = g.t < g.after_replay_until
        if vary:
            parts.insert(-1, "You died around here last time. Do something DIFFERENT from the obvious move.")
        if a.ask([img], "\n\n".join(parts), {"t": g.t, "sig": g.sig, "game": self.games, "vary": vary}):
            g.actor_last_ask = g.t

    def _poll_actor(self, obs):
        g, a = self.g, self.actor
        if a is None:
            return
        r = a.poll()
        if r is None or r["meta"].get("game") != self.games:
            return
        line = r["fields"].get("ACT")
        if r["error"] or not line:
            if r["error"] and a.stats["errors"] % 20 == 1:
                self.log("actor error:", r["error"])
            return
        if (g.t - r["meta"]["t"] > self.cfg["actor_stale_s"] or g.ctl is not None or g.pending_act
                or g.phase != "play" or g.mode == "turns" or g.brief_kernel
                or float(np.abs(r["meta"]["sig"] - g.sig).mean()) >= 12.0):
            return
        # the same line again after it changed nothing: count it, the next request says so
        last = next((x for x in reversed(g.inputs) if x[2] >= 0), None)
        g.stuck_n = g.stuck_n + 1 if (last is not None and last[1] == line and last[2] < 0.003) else 0
        g.pending_act = line
        g.actor_last_reply = g.t
        a.stats["used"] = a.stats.get("used", 0) + 1
        if a.stats["used"] % 25 == 1:
            self.log(f"actor ({r['took_s']:.2f}s, {a.stats['used']} used, {a.stats['errors']} errors): {line[:90]}")

    def _palette(self) -> str:
        g = self.g
        rows = {}
        for b in g.s.things()[:30]:
            r = rows.setdefault(b.name, {"n": 0, "rgb": b.rgb, "ex": []})
            r["n"] += 1
            if len(r["ex"]) < 3:
                mv = " moving" if math.hypot(b.vx, b.vy) > 0.6 else ""
                r["ex"].append(f"{b.x},{b.y} {b.w}x{b.h}{mv}")
        me = g.s.me()
        out = [f"{k} {list(v['rgb'])} x{v['n']}: " + "; ".join(v["ex"]) for k, v in rows.items()]
        out.append("background " + str([int(v) for v in g.s.bg]))
        if me is not None:
            out.append(f"the {me.name} thing at {me.x},{me.y} follows the movement keys (the player)")
        return "\n".join(out)

    def _coach_text(self, obs, why) -> str:
        g = self.g
        info = obs.info or {}
        parts = [f"BRIEF: {g.brief.description}\nCONTROLS: {g.brief.controls}",
                 f"TIME: {g.t:.0f} s played, {float(info.get('remaining_s') or 0):.0f} s left. Asked because: {why}.",
                 "COLOURS (now):\n" + self._palette()]
        if g.card is not None:
            parts.insert(1, "GAME CARD (read from the brief): " + card_mod.summary(g.card))
        if g.judge is not None:
            res = g.judge.report(g.t, lambda k: "the brief-bound planner" if k == "brief" else "no controller" if k == "none"
                                 else ("CODE " + k[5:9]) if k.startswith("code:") else k[7:60])
            if res:
                parts.append("MEASURED RESULTS by controller (the best one plays; a new one is tried for "
                             f"{self.cfg.get('judge_trial_s', 40.0):g} s and kept only if it does as well): " + res)
        if g.scores and not (self.sensor is not None and self._sensor_ok()):
            parts.append("SCORE readings (time s: value): " + ", ".join(f"{t:.0f}: {v:g}" for t, v in g.scores[-6:]))
        if g.best is not None:
            parts.append(f"ATTEMPTS: {g.attempts}; the longest lasted {g.best['len'] / 20:.0f} s. After a restart its inputs are "
                         "replayed automatically until shortly before it ended; what you decide matters from there on.")
        if g.restarts:
            parts.append(f"The game has been restarted {g.restarts} time(s) after a waiting or game-over screen.")
        if g.ctl is not None:
            st = f"CONTROLLER running for {g.t - g.ctl_since:.0f} s: {getattr(g.ctl, 'status', g.ctl.describe)()[:300]}\n  last commands: " + \
                 " | ".join(c or "(keep)" for c in g.ctl_log[-6:])
            if isinstance(g.ctl, CodeController) and g.ctl.last_error:
                st += f"\n  last error: {g.ctl.last_error}"
            if isinstance(g.ctl, CodeController) and g.ctl.slow >= 5:
                st += (f"\n  it was slow (over 60 ms) on {g.ctl.slow} calls: the game moves on meanwhile. Simplify it "
                       "(no loops over pixels or over many blobs).")
            parts.append(st)
        if self.cfg.get("use_show_source"):
            src = getattr(g.ctl, "source", "") if g.ctl is not None else ""
            if src:
                parts.append("SOURCE of the controller in play (change only what fails, or reply CODE: keep):\n" + src[:3500])
            rows = sorted(g.robots.items(), key=lambda kv: kv[1]["n"])[-6:]
            if len(rows) >= 2 and not any(a["rates"] for a in g.arms.values()):
                parts.append("HIGHEST SCORE READING under each controller: " + "; ".join(
                    f"#{r['n']} {r['kind']}{' (in play)' if k == g.ctl_key else ''}: {r['best']:g} in {r['secs']:.0f} s"
                    for k, r in rows))
                top = max(g.robots.items(), key=lambda kv: kv[1]["best"])
                if top[0] != g.ctl_key and top[1]["src"]:
                    parts.append(f"SOURCE of #{top[1]['n']}, the one with the highest reading (send it again if the "
                                 "newer ones do worse):\n" + top[1]["src"][:3500])
        if g.ctl_error and (g.ctl is None or self.cfg.get("use_reject_feedback", True)):
            # v7.1 reported this only when no controller was running: in the recorded Cavebots session the
            # first controller ran on while 11 later ones were rejected, and the coach was never told why.
            if g.ctl is None:
                parts.append(f"Your last controller was stopped: {g.ctl_error}")          # as in v7.1
            else:
                parts.append(f"Your last CODE/KERNEL was NOT installed: {g.ctl_error}. Fix exactly that, or reply keep.")
            g.ctl_error = ""
        if g.best_ctl is not None:
            parts.append(f"Best controller so far gained {g.best_ctl[0]:.1f} score per minute: {g.best_ctl[1].describe()[:200]}")
        if g.hold_note:
            parts.append(g.hold_note)
            g.hold_note = ""
        rated = [(k, a) for k, a in g.arms.items() if a["rates"]]
        if rated:
            def label(k, a):
                if k.startswith("code:"):
                    return f"your CODE from {a['since']:.0f} s"
                return "the actor (no controller)" if a["ctl"] is None else a["ctl"].describe()[:80]
            rows = sorted(rated, key=lambda ka: -sum(ka[1]["rates"]) / len(ka[1]["rates"]))
            parts.append("CONTROLLERS by measured score gained per minute: " + "; ".join(
                f"{label(k, a)}{' (playing now)' if k == self._key_of(g.ctl) else ''}: "
                f"{sum(a['rates']) / len(a['rates']):.1f}" for k, a in rows[:5]))
            top = rows[0][1]["ctl"]
            if isinstance(top, CodeController) and top is not g.ctl:
                parts.append("The best controller so far (improve this one):\n```python\n" + top.source[:1200] + "\n```")
        if self.sensor is not None and g.sense_vals:
            hist, last_t = [], -1e9
            for t, v in g.sense_vals:
                if t >= g.t - 120.0 and t - last_t >= 10.0:
                    hist.append(f"{t:.0f}s: {v:g}")
                    last_t = t
            parts.append(f"SCORE SENSOR (box {list(g.score_box) if g.score_box else None}): " + ", ".join(hist[-12:])
                         + f"; now {g.sense_vals[-1][1]:g}, best {max(v for _, v in g.sense_vals):g}"
                         + ("" if self._sensor_ok() else ". Not trusted yet: give SCORE_BOX around the score the brief defines."))
        if self._att_on() and g.trials:
            rows = [f"{'the brief-bound planner' if k == 'brief' else k.split(':')[0]}"
                    f"{' (playing now)' if k == g.ctl_key else ''}: {', '.join('%g' % v for v in tr['lens'][-4:])} s"
                    for k, tr in g.trials.items() if tr["lens"]]
            if rows:
                parts.append("SURVIVAL per attempt, by who played it (longer is better): " + "; ".join(rows[-5:])
                             + (". " + g.tourney_note if g.tourney_note else ""))
                g.tourney_note = ""
        if g.inputs:
            parts.append("RECENT INPUTS (time: command -> share of the screen that changed):\n" + "\n".join(
                f"  {t:.1f}: {c[:80]} -> {('%.3f' % d) if d >= 0 else '?'}" for t, c, d in g.inputs[-8:]))
        if g.nav is not None and not g.nav.dead and g.mode == "turns" and len(g.brief.move_keys) >= 3:
            parts.append("WALKING: if a key press moves your character one tile, `goto X Y` as the whole ACT walks it to the "
                         "tile at X Y (0-999 grid: point at the centre of the thing to reach) by the shortest route around "
                         "walls, one checked step at a time, wasting no moves. Use it instead of chains of taps to reach "
                         "an item, an exit or stairs; choose the target that the goal of the game needs most."
                         + (f"\nLAST WALK: {g.nav_report}" if g.nav_report else ""))
        elif g.nav is not None and g.nav.dead and g.nav_report:
            parts.append(f"LAST WALK: {g.nav_report}. Do not use goto in this game.")
        if g.mq_report:
            parts.append(f"YOUR LAST MOVE LIST: {g.mq_report}")
            g.mq_report = ""
        if g.looks is not None:
            seen = g.looks.summary()
            want = [o for o in (g.card or {}).get("objects", []) if o not in g.looks.kinds]
            parts.append("OBJECT TRACKER (things you boxed in OBJECTS, found now by their looks): " + seen +
                         ". Box any that are wrong or missing again." if seen else
                         "OBJECT TRACKER: nothing named yet. Give OBJECTS with a box around the player and each kind of "
                         "thing that matters, so controllers can use s.see(name) and s.all(name).")
            if want:
                parts.append("Still to box in OBJECTS: " + ", ".join(want[:6]))
        if g.xg is not None and (g.mode == "turns" or g.phase != "play"):
            facts = g.xg.report()
            if facts:
                parts.append(facts)
        if g.notes:
            parts.append("YOUR NOTES:\n" + g.notes[-1200:])
        parts.append(f"MODE now: {g.mode}. The last screenshot is NOW. Reply in the required format.")
        return "\n\n".join(parts)

    def _poll_coach(self, obs):
        g, c = self.g, self.coach
        if c is None:
            return
        r = c.poll()
        if r is None or r["meta"].get("game") != self.games:
            return
        g.coach_last_reply = g.t
        f = r["fields"]
        if g.basics is not None and f.get("SCORE") is not None:
            g.basics.note_score(r["meta"]["t"], f.get("SCORE"))
        if g.simple_on:
            return                                      # Final A: the simple lane plays this game now
        if r["error"] or not any(f.get(k) for k in ("MODE", "ACT", "KERNEL", "CODE", "STATE")):
            self.log("coach error:", r["error"] or "no control fields in reply")
            return
        age = g.t - r["meta"]["t"]
        self.log(f"coach ({r['took_s']:.1f}s, age {age:.1f}s, {r['meta']['why']}): STATE={f.get('STATE')} MODE={f.get('MODE')} "
                 f"SCORE={f.get('SCORE')} ACT={str(f.get('ACT'))[:70]} KERNEL={str(f.get('KERNEL'))[:90]} "
                 f"CODE={'yes' if 'def control' in str(f.get('CODE', '')) else f.get('CODE')}")
        if self.sensor is not None and f.get("SCORE_BOX"):
            nums = [int(n) for n in re.findall(r"\d+", str(f["SCORE_BOX"]))[:4]]
            if len(nums) == 4:
                x0, y0, x1, y1 = (min(999, max(0, n)) for n in nums)
                if 8 <= x1 - x0 <= 600 and 6 <= y1 - y0 <= 300:
                    box = (max(0, x0 - 10), max(0, y0 - 8), min(999, x1 + 10), min(999, y1 + 8))
                    old = g.score_box
                    if old is not None:
                        ix = max(0, min(box[2], old[2]) - max(box[0], old[0]))
                        iy = max(0, min(box[3], old[3]) - max(box[1], old[1]))
                        union = ((box[2] - box[0]) * (box[3] - box[1]) + (old[2] - old[0]) * (old[3] - old[1]) - ix * iy)
                        if ix * iy >= 0.5 * union:
                            box = old                  # the same place, drawn a little differently: keep it
                    if box != old:
                        # another number: what was read in the old box says nothing about this one
                        self.log(f"sensor: score box {box}")
                        g.score_box, g.sense_sig = box, None
                        g.sense_vals, g.sense_hits, g.sense_pending = [], [], None
                        g.sense_varied = g.sense_agree = False
                        g.epoch = None
        if self.sensor is not None and f.get("SCORE_NUM") is not None:
            g.coach_reads = (g.coach_reads + [(r["meta"]["t"], f["SCORE_NUM"])])[-30:]
        if g.looks is not None and f.get("OBJECTS") and r["meta"].get("view") is not None:
            for name, box in parse_objects(f["OBJECTS"]):
                self.log(f"looks: {name} {box} {g.looks.teach(name, box, r['meta']['view'], r['meta']['t'])}")
        if not r["meta"].get("quick_turn"):
            g.notes = "\n".join(f"{k}: {f[k]}" for k in ("LEARNED", "PLAN") if f.get(k))[:1500]
        # Score readings. v5.1 (public 0.386) took every number the coach reported, also from a stale reply; v6
        # changed the question, the parsing and this bookkeeping together, and v7.1 with all of it scored 0.352.
        # The default is v5.1's; cfg use_v6_scoring brings the v6 rules back.
        v6 = bool(self.cfg.get("use_v6_scoring"))
        if f.get("SCORE_NUM") is not None and g.ctl is not None and r["meta"]["t"] >= g.ctl_since:
            row = g.robots.setdefault(g.ctl_key, {"n": len(g.robots) + 1, "kind": getattr(g.ctl, "name", type(g.ctl).__name__), "best": f["SCORE_NUM"],
                                                  "secs": 0.0, "src": getattr(g.ctl, "source", "")})
            row["best"], row["secs"] = max(row["best"], f["SCORE_NUM"]), max(row["secs"], g.t - g.ctl_since)
        if not v6 and f.get("SCORE_NUM") is not None and not (self.sensor is not None and self._sensor_ok()):
            g.scores.append((r["meta"]["t"], f["SCORE_NUM"]))
            del g.scores[:-40]
            self._tournament()
        if age > self.cfg["coach_stale_s"]:
            if self.cfg.get("use_late_code") and g.mode == "live" and "turn" not in str(f.get("MODE", "")).lower():
                self._late_controller(f)
            return
        g.coach_replied = True
        g.fresh_coach_replies += 1
        state = str(f.get("STATE", "")).lower()
        if v6:
            if state == "playing" and f.get("SCORE_NUM") is not None:
                g.scores.append((r["meta"]["t"], f["SCORE_NUM"]))
                del g.scores[:-40]
                self._tournament()
            else:
                g.ctl_score0 = None
        mode = g.mode
        mode_text = str(f.get("MODE", "")).lower().strip("* ")
        if mode_text in ("turns", "live"):
            mode = mode_text if self.cfg["use_turn_mode"] else "live"
        if self.cfg["use_fast_turns"] and self.cfg["use_turn_mode"] and g.brief.explicit_turns:
            mode = "turns"
        waiting = any(w in state for w in ("menu", "over", "dialog", "pause"))
        if g.basics is not None:
            # v19 basics: the STATE word alone never makes a waiting screen. The CPU must agree: a still screen
            # with no recent proof of play (bounce_back: STATE=menu in 7 of 10 replies during live play)
            cpu_wait = g.basics.waiting(g.still_s, g.t)
            if waiting and not cpu_wait:
                self.log(f"basics: coach says '{state[:20]}', the CPU sees play ({g.basics.proof_why}); "
                         "its reply is read as play")
            waiting = waiting and cpu_wait
        stick = not waiting and self._stick()
        if stick and mode == "turns":
            # lab 4: the coach left a working 2048 kernel for turn-by-turn play (0.19 vs 0.67 when it stayed)
            self.log("stick: the controller in play keeps playing; MODE turns ignored")
            mode = "live"
        display = str(f.get("SCORE", "")).strip()
        if mode == "live" and state == "playing" and display.replace(",", "").replace(".", "", 1).isdigit() and f.get("SCORE_NUM") is not None:
            g.live_readings.append((r["meta"]["t"], f["SCORE_NUM"]))
            del g.live_readings[:-3]
        else:
            g.live_readings.clear()
        g.turn_score = f.get("SCORE_NUM") if not waiting else None
        if waiting or mode != "turns":
            g.turn_trace.clear()
        new_ctl = None
        if not waiting and mode == "live":
            code, kern = f.get("CODE"), f.get("KERNEL")
            if f.get("CODE_CUT"):                         # v16 cut_guard: half a program never removes the one in play
                g.ctl_error = "your program was cut off at the length limit; write a shorter one"
                g.event = g.event or "controller rejected"
                self.log("coach program cut off at the length limit: the one in play stays")
            # (v7.1 took only code whose first characters were "def": a leading comment, import or constant
            # dropped the controller without a word to anyone)
            is_code = isinstance(code, str) and (("def control" in code) if self.cfg.get("use_lenient_code", True)
                                                 else code.startswith("def"))
            young = (self.cfg.get("use_code_gate") and isinstance(g.ctl, CodeController) and g.ctl_origin == "coach"
                     and g.ctl.errors == 0 and g.t - g.code_t < float(self.cfg.get("code_min_gap_s", 30.0))
                     and len(g.ctl_log) >= 5 and sum(bool(c) for c in g.ctl_log) >= 0.5 * len(g.ctl_log))
            if self.cfg["use_code"] and is_code and young:
                g.hold_note = (f"Your controller in play has run only {g.t - g.code_t:.0f} s without an error; it gets "
                               f"{self.cfg.get('code_min_gap_s', 30.0):g} s before a new one replaces it. Reply CODE: keep, "
                               "or send a fix after that.")
                self.log("code gate: new CODE refused, the one in play is young and has no errors")
            elif self.cfg["use_code"] and is_code:
                new_ctl = self._try(lambda: CodeController(code), "code")
            if new_ctl is None and self.cfg["use_kernels"] and isinstance(kern, dict):
                new_ctl = self._try(lambda: make_kernel(kern, self.cfg), "kernel")
                if new_ctl is None and kern.get("type") == "merge" and self.cfg["use_turn_mode"] and not stick:
                    mode = "turns"
            if new_ctl is None and code == "none" and kern == "none" and g.ctl is not None and g.ctl_origin == "coach" \
                    and not stick:
                self._install(None, "")
            if new_ctl is None and g.ctl_error and self.cfg.get("use_reject_feedback", True) and (
                    (isinstance(code, str) and "def control" in code) or isinstance(kern, dict)):
                g.event = g.event or "controller rejected"
        g.mode = mode
        if g.mq is not None and (mode != "turns" or waiting):
            g.mq.abort("the coach left turn play")
            g.mq = None
        if waiting and mode == "live" and self.cfg.get("use_menu_code"):
            self._late_controller(f, waiting=True)
        if new_ctl is not None and g.ctl is not None and (
                (new_ctl.source and new_ctl.source == g.ctl.source) or
                (not new_ctl.source and not g.ctl.source and new_ctl.describe() == g.ctl.describe())):
            new_ctl = None                              # the same controller again: keep what it has learned
        if new_ctl is not None and stick and (isinstance(g.ctl, (MergeKernel, BlocksKernel)) or self._in_trial()) \
                and type(new_ctl) is not type(g.ctl):
            g.hold_note = (f"The {g.ctl.describe()[:60]} kernel reads the board and plays it, so it stays and your new "
                           "CODE/KERNEL was not installed. Reply KERNEL: keep.")
            self.log("stick: the kernel in play reads its game (board kernel or trial); new controller not installed")
            new_ctl = None
        if new_ctl is not None:
            self._offer(new_ctl)
        # the ACT line: always for waiting screens and turns; in live mode only when nothing else plays
        actline = str(f.get("ACT") or "").strip()
        scene_same = float(np.abs(r["meta"]["sig"] - g.sig).mean()) < 12.0 if r["meta"].get("sig") is not None else True
        live_ok = (g.ctl is None and new_ctl is None and not g.brief_kernel and age <= self.cfg["actor_stale_s"] + 1.5)
        goto = self._goto_of(actline) if (mode == "turns" and not waiting) else None
        g.nav_goal = None                               # any new coach reply ends the walk in progress
        if goto is not None and scene_same:
            if g.mq is not None:                        # a walk replaces the move list in play
                g.mq.abort("replaced by a walk")
                g.mq = None
            g.nav_goal, g.nav_n, g.nav_log, g.nav_still = goto, 0, [], 0
            g.nav_px = None
            g.nav.new_goal()
            g.nav_walks += 1
            g.turn_pending = False
        elif actline and scene_same and (waiting or mode == "turns" or live_ok):
            if g.mq is not None:                        # a newer plan replaces the one in play
                g.mq.abort("replaced by a newer plan")
                g.mq = None
            patient = bool(self.cfg.get("use_patient"))
            items = (split_moves(actline, int(self.cfg.get("patient_max_moves" if patient else "mq_max_moves", 8)))
                     if (self.cfg.get("use_move_queue") or patient) and mode == "turns" and not waiting else [])
            if len(items) >= 2:
                g.mq, g.mq_ready = MoveQueue(items, self.cfg), False
                g.mq_stats["plans"] += 1
                g.turn_pending = False
                self.log(f"queue: {len(items)} moves: {'; '.join(items)[:120]}")
                return
            g.pending_act = actline
            if mode == "turns":
                g.turn_pending, g.turn_still = True, 0.0
            if waiting:
                g.phase = "play"
                g.act_check = (actline, g.t, g.view.copy(), g.sig)   # if it leaves the screen, remember it
                g.act_waiting = True
        elif mode == "turns":
            g.turn_pending, g.turn_still = True, 0.0

    def _late_controller(self, f, waiting=False):
        """Install the controller of a reply whose screen is gone (late, or written on a menu): a controller reads
        the screen itself. Board kernels are left out: their box is checked against the screen now showing."""
        g = self.g
        if isinstance(g.ctl, (MergeKernel, BlocksKernel)) and self._stick():
            return                                      # (one whose score is rising is kept by _offer, which says so)
        code, kern, new = f.get("CODE"), f.get("KERNEL"), None
        if self.cfg["use_code"] and isinstance(code, str) and "def control" in code:
            new = self._try(lambda: CodeController(code), "code")
        elif self.cfg["use_kernels"] and isinstance(kern, dict) and kern.get("type") not in ("merge", "blocks"):
            new = self._try(lambda: make_kernel(kern, self.cfg), "kernel")
        if new is None:
            if g.ctl_error:
                g.event = g.event or "controller rejected"
            return
        if g.ctl is not None and self._key_of(new) == self._key_of(g.ctl):
            return
        g.coach_replied = True
        self.log("controller taken from a", "menu/game-over reply" if waiting else "late reply")
        self._offer(new)

    # ------------------------------------------------------------------------ move queue (cfg use_move_queue)
    def _mq_step(self, obs) -> str:
        """One grid point of a coach plan in turns mode: the next move once the last one has settled and
        changed the screen; '' while waiting. When the plan is over the coach is asked at once."""
        g, q = self.g, self.g.mq
        if (obs.program_left_s or 0) > 0 or g.pending_act:
            return ""
        cmd = q.step(g.t, g.view, g.sig, g.delta, g.lag)
        if cmd is None:
            g.mq_report = q.report()
            g.mq_stats["moves"] += len(q.made)
            g.mq_stats["stopped"] += bool(q.stop_reason)
            self.log("queue:", g.mq_report[:200])
            g.mq, g.mq_ready = None, True
            return ""
        return cmd

    # ------------------------------------------------------------------------ goto
    def _goto_of(self, actline: str):
        """(x, y) when the ACT line starts with `goto X Y` and walking is possible here, else None."""
        g = self.g
        m = re.match(r"\s*(?:goto|go to|walk to)\s+(\d{1,3})[\s,]+(\d{1,3})\b", actline or "", re.I)
        if m is None or g.nav is None or g.nav.dead:
            return None
        return float(m.group(1)), float(m.group(2))

    def _nav_picture(self, obs):
        x0, y0, x1, y1 = self.g.mapper.box
        return np.asarray(vis.full(obs.image).crop((x0, y0, x1, y1)))

    def _nav_step(self, obs) -> str:
        """One grid point of a walk: wait for the screen to settle, read what the last press did, then
        press the next key of the shortest known route. Returns a command line or '' (wait)."""
        g, nav = self.g, self.g.nav
        if (obs.program_left_s or 0) > 0 or g.pending_act:
            return ""
        if g.t - g.nav_sent_t <= (g.lag + 2) / 20:
            return ""                                   # the press is not on screen yet
        g.nav_still = g.nav_still + 1 if g.delta < 0.004 else 0
        if g.nav_still < 2 and g.t - g.nav_sent_t < 1.6:
            return ""                                   # still animating
        img = self._nav_picture(obs)
        if g.nav_before is not None:
            before, d = g.nav_before
            g.nav_before = None
            g.nav_log.append(f"{d}: {nav.observe(before, img, d)}")
        if g.nav_goal is None:
            return ""
        h, w = img.shape[:2]
        if g.nav_px is None:
            g.nav_px = ((g.nav_goal[0] + 0.5) * w / 1000.0, (g.nav_goal[1] + 0.5) * h / 1000.0)
        g.nav_px = nav.retarget(img, g.nav_px)           # a thing that moved is followed
        d, status = nav.next_move(img, g.nav_px)
        if d is not None and g.nav_n >= int(self.cfg["nav_max_moves"]):
            d, status = None, "stopped at the move limit"
        if d is None:
            blocked = sum(s.endswith("blocked") for s in g.nav_log)
            g.nav_report = (f"goto {g.nav_goal[0]:.0f} {g.nav_goal[1]:.0f}: {status} after {g.nav_n} presses"
                            + (f", {blocked} into walls" if blocked else "")
                            + (". Steps: " + ", ".join(g.nav_log[-12:]) if g.nav_log else ""))
            self.log("nav:", g.nav_report[:200])
            g.nav_goal = None
            g.turn_pending, g.turn_still = True, 0.0     # the coach moves next, on the settled screen
            return ""
        g.nav_n += 1
        g.nav_before, g.nav_sent_t, g.nav_still = (img, d), g.t, 0
        return f"tap {nav.keys[d]}"

    def _try(self, build, kind):
        """Build a controller and run it on the current frame a few times before trusting it."""
        g = self.g
        try:
            ctl = build()
            probe = S()
            probe.update(g.s.view, g.s.first, g.s.span, 0.0, g.s.held, (0.0, 0.0), g.s.lead_frames)
            if isinstance(ctl, MergeKernel) and ctl.read(probe) is None:
                raise ValueError("board box or tile palette does not match; use turns instead")
            for _ in range(int(self.cfg["ctl_trial_calls"])):
                out = ctl.step(probe)
                if not isinstance(out, str):
                    raise ValueError("control(s) must return a string")
                if isinstance(ctl, CodeController) and ctl.errors:
                    raise ValueError(ctl.last_error)
                if out:
                    steps, _ = act.compile_ops(act.parse(out), g.mapper)
                    if not steps or not act.checked(steps, g.mapper):
                        raise ValueError(f"not a command line: {out[:80]!r}")
            if isinstance(ctl, CodeController):
                if self.cfg.get("use_code_gate") and len(g.rec) >= 3:
                    self._dry_run(ctl)
                    ctl = CodeController(ctl.source)     # fresh: nothing the dry run left in its state plays
                ctl.errors = 0
            return ctl
        except Exception as e:  # noqa: BLE001
            g.ctl_error = f"{kind} rejected: {type(e).__name__}: {e}"[:300]
            self.log(g.ctl_error)
            return None

    def _dry_run(self, ctl):
        """cfg use_code_gate: play a new controller on the 4 newest recorded frames before it plays the game. Two
        crashes, or command lines the harness would refuse, reject it (the coach is told the error). It runs on the
        step path, so it stops after code_gate_ms and then accepts: slow is not wrong."""
        import copy
        g = self.g
        t_start = time.perf_counter()
        probe = S()
        probe.keys, probe.mouse = dict(g.s.keys), g.s.mouse
        probe.looks = copy.deepcopy(g.looks) if g.looks is not None else None
        crashes, err, n = 0, "", 0
        for t, view, first, span, held, eff, lead, cur, cur_frames in g.rec[-4:]:
            if (time.perf_counter() - t_start) * 1000 > float(self.cfg.get("code_gate_ms", 150)):
                break
            if probe.looks is not None:
                probe.looks.frame(view, t)
                probe.looks.warm()
            probe.update(view, first, span, 0.0, held, eff, lead, cur, cur_frames)
            before = ctl.errors
            out = ctl.step(probe)
            n += 1
            if ctl.errors > before:
                crashes += 1
                err = ctl.last_error
            elif out:
                steps, _ = act.compile_ops(act.parse(out), g.mapper)
                if not steps or not act.checked(steps, g.mapper):
                    raise ValueError(f"on a frame from {g.t - t:.1f} s ago it returned {out[:80]!r}, not a command line")
        if crashes >= 2:
            raise ValueError(f"crashed on {crashes} of the last {n} frames (dry run): {err}")

    # ------------------------------------------------------------------------ game card (cfg use_card)
    def _card_tick(self, obs):
        g, c = self.g, self.carder
        if g.card is None and g.card_asked < 2 and not c.busy and c.available() and g.t >= g.card_retry_t:
            info = obs.info or {}
            if c.ask([], f"BRIEF: {info.get('description') or ''}\nCONTROLS: {info.get('controls') or ''}",
                     {"t": g.t, "game": self.games}):
                g.card_asked += 1
        if g.card is not None:
            self._turns_check()
        r = c.poll()
        if r is None or r["meta"].get("game") != self.games:
            return
        card = r["fields"].get("CARD")
        if card is None:
            self.log(f"card: none ({r['error'] or r['raw'][:120]!r})")
            g.card_retry_t = g.t + 3.0                   # one more try (a timeout or a 503 while the server warms up)
            return
        g.card = card
        b = g.brief
        # turn-based is a claim about the pixels: a hint until the screen is seen to wait for input (_turns_check)
        g.card_turns, card["turn_based"] = bool(card["turn_based"] and not card["score"]["survival"]), False
        g.card_survival = bool(card["score"]["survival"])
        if card["move"] and not b.move_keys:
            b.move_keys = dict(card["move"])
            g.s.keys = dict(card["move"])
        if card["mouse"] in ("aim", "click", "drag") and not g.s.keys:
            g.s.mouse = True
        if g.looks is not None and card["objects"]:
            g.looks.player_hint = card["objects"][0]
        if card["start"] and g.phase == "start":        # after the brief's own start inputs, before the generic ones
            i = g.start_i
            while i < len(g.start_list) and g.start_list[i] in b.start:
                i += 1
            g.start_list[i:i] = [s for s in card["start"] if s not in b.start]
        b.restart = list(b.restart) + [s for s in card["restart"] if s not in b.restart]
        if g.judge is not None:
            g.judge.sign = -1.0 if card["score"]["direction"] == "min" else 1.0
            g.judge.per_attempt = card["score"]["per_attempt"]
        if self.coach is not None and self.cfg.get("use_tactic_gate"):
            words = card_mod.gate_words(card)
            if words:
                self.coach.system = build_system(self.cfg, f"{b.description} {b.controls} {words}")
        self.log(f"card ({r['took_s']:.1f}s): {card_mod.summary(card)[:300]}"
                 + (" (turn-based: to be confirmed by the screen)" if g.card_turns else ""))

    def _turns_check(self):
        """The card said turn-based: believe it once the screen is seen to hold still most of the time while playing
        (15 of the last 25 looks without a visible change: a game that waits settles between inputs; a real-time one
        keeps moving); give up after 20 s of play without that. Until then nothing changes (v14 behaviour)."""
        g = self.g
        if not g.card_turns or g.brief.turn_based or g.phase != "play":
            return
        g.turns_votes = (g.turns_votes + [g.delta < 0.0015])[-25:]
        g.turns_play_s += 0.2
        if len(g.turns_votes) >= 25 and sum(g.turns_votes) >= 15:
            g.brief.turn_based = True
            g.card["turn_based"] = True
            g.card_turns = False
            self.log("card: turn-based confirmed (the screen waits while nothing is sent)")
        elif g.turns_play_s >= 20.0:
            g.card_turns = False
            self.log("card: turn-based NOT confirmed by the screen; playing as real-time")

    # ------------------------------------------------------------------------ judge (cfg use_judge)
    def _judge_tick(self):
        g = self.g
        j = g.judge
        j.play(g.t, g.ctl_key or self._key_of(g.ctl))
        for item in g.scores[-60:]:
            if item not in g.judge_done:              # readings may arrive out of time order (coach vs sensor)
                j.reading(*item)
                g.judge_done.add(item)
        if len(g.judge_done) > 2000:
            g.judge_done = set(g.scores[-60:])
        if self._att_on():
            return                                      # survival games: the attempt tournament seats controllers
        tr = g.judge_trial
        trial_s = float(self.cfg.get("judge_trial_s", 40.0))
        if tr is not None:
            key0, ctl0, origin0, t0, _ = tr
            new = g.ctl_key
            played = j.secs(new, g.t)
            # a verdict needs evidence (readings or whole attempts); without it the trial runs on, to twice as long
            done = new == key0 or (played >= trial_s and j.enough(new, g.t)) or played >= 2 * trial_s
            if done:
                g.judge_trial = None
                g.judge_rest_until = g.t + trial_s       # the winner plays before the next challenger
                m_new, m_old = j.mark(new, g.t), j.mark(key0, g.t)
                if self.cfg.get("use_judge_fix2") and m_new is None and m_old is None:
                    g.judge_rest_until = g.t                # N5: nothing measured, so there is no winner to protect
                if new != key0 and j.worse_arm(new, key0, g.t, float(self.cfg.get("judge_keep", 0.9))):
                    self.log(f"judge: back to it, the one before did better ({m_new} vs {m_old})")
                    g.hold_note = ("Your new controller did worse than the one before it (measured), so the earlier one "
                                   "plays again. Improve the best one (see MEASURED RESULTS), do not start over.")
                    self._install(ctl0, origin0)
                else:
                    self.log(f"judge: the new controller stays ({m_new} vs {m_old})")
        if g.judge_trial is None and g.ctl_next is not None and g.t >= g.judge_rest_until \
                and not (j.record_run() and g.t - g.ctl_next[1] < 45.0):
            ctl, g.ctl_next = g.ctl_next[0], None
            self._judge_offer(ctl)

    def _judge_offer(self, ctl):
        """A new coach controller: a trial now, unless a trial runs, the last winner is having its turn, or the
        attempt in play is a record still climbing (then it waits; a newer one replaces the waiting one)."""
        g = self.g
        if g.judge_trial is not None or g.t < g.judge_rest_until or (g.ctl is not None and g.judge.record_run()):
            if g.ctl_next is None:
                self.log("judge: the new controller waits (trial, winner's turn or record run)")
            g.ctl_next = (ctl, g.ctl_next[1] if g.ctl_next is not None else g.t)
            return
        g.ctl_next = None
        prev = (g.ctl_key, g.ctl, g.ctl_origin)
        self._install(ctl, "coach")
        if prev[1] is not None or prev[0] == "brief":
            g.judge_trial = (prev[0], prev[1], prev[2], g.t, 0)

    def _install(self, ctl, origin):
        g = self.g
        g.ctl, g.ctl_origin, g.ctl_since, g.ctl_log = ctl, origin, g.t, []
        g.ctl_key, g.ctl_attempts0 = self._key_of(ctl), g.attempts
        if ctl is not None and self._att_on():
            if g.ctl_key not in g.trials and origin == "coach":
                g.last_trial_t = g.t                    # a new challenger begins its trial
            g.trials.setdefault(g.ctl_key, {"ctl": ctl, "origin": origin, "lens": [], "broken": False})["ctl"] = ctl
        g.ctl_score0 = None if self.cfg.get("use_v6_scoring") else (g.scores[-1] if g.scores else None)
        g.s.mem = {}
        g.held_key = None
        fresh_code = isinstance(ctl, CodeController) and origin == "coach" and self._key_of(ctl) not in g.judge_ctls
        if g.judge is not None:
            g.judge_ctls[g.ctl_key] = (ctl, origin)
            g.judge.play(g.t, g.ctl_key)
        if fresh_code:
            g.code_t = g.t                              # a revert to an older one does not make it young again
        if isinstance(ctl, CodeController) and (g.looks is not None or self.cfg.get("use_skills")):
            used = sorted(set(re.findall(r"\bs\.(toward|away|steer|aim|both|see|all|me|find)\(", ctl.source)))
            self.log("controller: code uses", ",".join("s." + u for u in used) or "nothing of s")
        self.log("controller:", ctl.describe()[:200] if ctl is not None else "none")

    def _tournament(self):
        """Keep the controller with the best measured score rate; fall back to it if a newer one does worse."""
        g = self.g
        if not self.cfg["use_tournament"] or g.ctl is None or not g.scores or self._bandit_on():
            return
        if g.judge is not None and not self._att_on():
            return                                      # the judge decides (_judge_tick)
        if self._att_on() and g.attempts >= 2:
            return                                      # restarts are seen: attempts decide (_seat_next)
        t1, s1 = g.scores[-1]
        if self.cfg.get("use_v6_scoring"):
            if t1 < g.ctl_since:
                return
            if g.ctl_score0 is None or (len(g.scores) > 1 and s1 < g.scores[-2][1]):
                g.ctl_score0 = (t1, s1)
                return
        elif g.ctl_score0 is None or len(g.scores) < 2:  # v5.1
            return
        t0, s0 = g.ctl_score0
        if t1 - t0 < 20.0:
            return
        rate = (s1 - s0) / (t1 - t0) * 60.0
        if g.best_ctl is None or rate > g.best_ctl[0]:
            g.best_ctl = (rate, g.ctl)
        elif g.best_ctl[1] is not g.ctl and rate < 0.5 * g.best_ctl[0] and t1 - t0 >= 40.0:
            self.log(f"tournament: back to the better controller ({g.best_ctl[0]:.1f}/min vs {rate:.1f}/min)")
            self._install(g.best_ctl[1], "coach")

    # ======================================================================== output
    def _send(self, obs, cmd, why, t0):
        g = self.g
        if g.pending_act:                               # a coach ACT waits for its turn: it goes first
            cmd, why, g.pending_act = g.pending_act, "coach", None
            if g.act_waiting and g.basics is not None and g.basics.blocks_restart(g.t, g.still_s) \
                    and g.basics.veto_start(g.t, cmd, "coach menu input"):
                g.act_waiting, g.act_check = False, None
                cmd, why = "", "vetoed"
            g.act_waiting = False
        g.sent_frame = obs.frame
        if cmd and g.basics is not None:
            g.basics.note_input(g.t, cmd)
        if not cmd:
            # keep what is held, but re-arm the 10 s watchdog of an open hold before it lets go
            if g.held_key is not None and g.held_steps and g.t - g.held_t >= self.cfg["hold_refresh_s"]:
                g.held_t = g.t
                self._note_dir(g.dir_log[-1][0], g.dir_log[-1][1])
                g.att_pending = (g.held_steps, False)
                return act.sequence(g.held_steps, {"why": "refresh"})
            self._note_dir(*self._carry())
            return act.skip({"why": why})
        steps, open_hold = act.compile_ops(act.parse(cmd), g.mapper)
        if not steps or not act.checked(steps, g.mapper):
            self._note_dir(*self._carry())
            return act.skip({"why": "unusable", "cmd": cmd[:60]})
        if (g.xg is not None and self.cfg.get("xgraph_veto", True) and why in ("coach", "queue", "simple")
                and (g.mode == "turns" or why == "simple") and not cmd.startswith("clicks ") and g.xg.is_noop(cmd)):
            # tried twice on exactly this board and nothing changed: not sent a third time; the coach is asked
            # again and its prompt lists the fact (xgraph.report)
            g.xg.vetoed += 1
            if g.xg.vetoed <= 20:
                self.log(f"xgraph: '{cmd[:50]}' did nothing on this board twice; not sent again")
            g.event = g.event or "that input changes nothing on this board"
            self._note_dir(*self._carry())
            return act.skip({"why": "known no-op", "cmd": cmd[:60]})
        clicks = [(int(x), int(y)) for x, y in _CLICK_RE.findall(cmd)]
        if g.banned and any(self._banned(x, y) for x, y in clicks):
            self._note_dir(*self._carry())
            return act.skip({"why": "banned link", "cmd": cmd[:60]})
        if clicks:
            g.clicks_sent = (g.clicks_sent + [(g.t, x, y) for x, y in clicks])[-12:]
        frames = act.frames_of(steps)
        key = act.state_key(steps)
        if open_hold and frames == 0 and key == g.held_key and g.t - g.held_t < self.cfg["hold_refresh_s"]:
            self._note_dir(*self._carry())
            return act.skip({"why": "same"})            # the same hold is already in place
        g.held_key, g.held_t, g.held_steps = (key, g.t, steps) if open_hold else (None, g.t, None)
        if frames > 0 and why != "ctl":                 # a controller decides again at every grid point
            g.busy_until = (obs.frame or 0) + int(round(g.lag)) + frames
        first = steps[0]
        dx = dy = 0.0
        inv = {v: k for k, v in g.brief.move_keys.items()}
        inv.update({"a": "left", "d": "right", "w": "up", "s": "down", "ArrowLeft": "left", "ArrowRight": "right",
                    "ArrowUp": "up", "ArrowDown": "down"})
        for k in first.get("keys", []):
            d = DIRS.get(inv.get(k, ""))
            if d:
                dx, dy = dx + d[0], dy + d[1]
        n = math.hypot(dx, dy)
        self._note_dir((dx / n, dy / n) if n else (0.0, 0.0),
                       None if (open_hold and len(steps) == 1) else int(first.get("duration_frames", 0)))
        if why != "ctl" or not g.inputs or g.inputs[-1][1] != cmd:
            g.inputs.append((g.t, cmd, -1.0))
            g.credit_sent = (g.t, cmd, why)
            del g.inputs[:-30]
        g.att_pending = (steps, why == "start")
        if g.xg is not None and why != "ctl" and (g.mode == "turns" or g.phase != "play" or g.simple_on):
            g.xg.act(cmd, g.t)
        if g.mode == "turns" and why == "coach":
            g.turn_programs += 1
            if self.cfg["use_turn_recovery"]:
                first = steps[0].get("keys", [])
                direction = first[0] if len(first) == 1 and first[0] in g.brief.move_keys.values() else None
                g.turn_trace.append((direction, g.turn_score))
                del g.turn_trace[:-4]
        return act.sequence(steps, {"why": why, "cmd": cmd[:80], "ms": round((time.perf_counter() - t0) * 1000, 1)})

    def _banned(self, x, y) -> bool:
        # v19 basics: a wider zone (a link button is often 100 x 25 px; v14b banned about 50 x 20 px around one point)
        rx, ry = (60, 40) if self.g.basics is not None else (30, 20)
        return any(abs(x - bx) <= rx and abs(y - by) <= ry for bx, by in self.g.banned)

    def _carry(self):
        """The movement in force when a reply changes nothing: an open hold goes on, a timed move runs out."""
        d, fr = self.g.dir_log[-1]
        if fr is None:
            return d, None
        left = fr - 4
        return (d, left) if left > 0 else ((0.0, 0.0), None)

    def _note_dir(self, d, frames):
        log = self.g.dir_log
        log.append((d, frames))
        del log[:-4]
