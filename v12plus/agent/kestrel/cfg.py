"""Configuration: every component is a switch so it can be ablated from the notebook.

Order of precedence: defaults < kestrel_config.json next to agent.py (or $KESTREL_CONFIG) <
$KESTREL_SET ("key=value,key=value"; values parsed as JSON when possible).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULTS = {
    # --- components (ablation switches) ---
    "use_starter": True,          # scripted start/restart handling from the brief + screen change
    "use_explorer": True,         # LLM-free fallback play (brief-grounded motor primitives + bandit)
    "use_brief_binding": True,    # bind colours named in the brief to valences without the LLM
    "use_llm": True,              # background coach (needs a server at llm_url)
    "use_kernels": True,          # coach may bind a built-in parameterized controller (KERNEL:)
    "use_code": True,             # coach may write a closed-loop controller (CODE:)
    "use_turn_mode": True,        # coach plays turn-based games move by move (MODE: turns)
    "use_fast_turns": False,      # v6: quick no-thinking turn moves between full reviews. OFF = v5.1 turn scheduling
    "use_turn_recovery": False,   # v6: a strategic review after repeated directional turns with a flat score. OFF = v5.1
    "use_live_review": False,     # experimental review of flat visible readings
    "use_v6_scoring": False,      # v6: the reworded SCORE instruction, one-number-only parsing, readings only while
                                  # playing. OFF = v5.1's question, parsing and bookkeeping (public 0.386; v7.1 with
                                  # all of v6 on scored 0.352)
    "use_tournament": True,       # keep the controller with the best measured progress
    "use_attempt_tournament": True,   # Only in games whose brief says the score IS how long an attempt lasts ("score is
                                  # time spent on the line", "seconds your Core survives"; Brief.survival), in live
                                  # mode, once two restarts have been seen: each attempt belongs to one player (the
                                  # brief-bound planner or a coach controller); a new coach controller takes over at
                                  # the next restart and gets att_trial_attempts attempts; then the player whose
                                  # attempts last longest plays, unless the newest is not clearly worse (att_margin).
                                  # In every other game nothing changes (core._att_on).
                                  # Why on: with the soft sandbox more coach controllers run, and in the recorded
                                  # Off Line sessions they were usually worse than the planner (v6, v7.1: planner
                                  # 16.6 s by its third attempt, never beaten in the 150 s that followed; v6.3: one
                                  # controller lasted 77.4 s and was replaced by worse). Stand-in coach, Off Line,
                                  # 3 min: 0.017 / 0.020 without it, 0.165 / 0.102 with it. Not verified with the
                                  # real model. False = the coach's latest controller always plays (v5.1).
    "use_soft_sandbox": True,     # coach code: accept lambda / while / try / safe imports / getattr / type and make
                                  # them safe, instead of rejecting the controller (False: the v7.1 rules)
    "use_lenient_code": True,     # a controller that begins with a comment, an import or a constant is a controller
                                  # (v5.1-v7.1 read it as "CODE: none" and removed the controller in play)
    "use_reject_feedback": True,  # always tell the coach why its controller was not installed, and ask again soon
    "use_tracker_fixes": True,    # player tracker: after a restart take the blob nearest to where the player starts
                                  # (v7.1: the largest one near it), and accept a player seen moving with the keys
                                  # three looks in a row at one place even when its largest part changes colour
    "use_path_guard": True,       # the path position is not taken from a few stray pixels (v7.1: any pixel counted;
                                  # measured on Off Line: 'path' jumped onto the player and the attempt ended).
                                  # Local blind scorer, Off Line, 3 seeds: 126/96/82 -> 215/201/105 with these two.
    # EXPERIMENTAL, OFF: built and unit-tested, but the local scorer did not improve with them (Off Line, 3 seeds:
    # 95/101/82 with all three on) and they are not verified with the real model.
    "use_free_code_prompt": False,  # tell the coach that ordinary Python is fine in a controller. Off: the prompt is
                                  # v7.1's, word for word (its replies were recorded under it); the sandbox runs
                                  # what the model writes either way. A prompt change is unverified until it is tried.
    "use_compound_agency": False, # the player may be several touching blobs (multi-colour sprite, health bar)
    "use_probe_pulses": False,    # unknown player: short cancelling key pulses first, long holds only after
    "use_colour_lock": False,     # the player tracker keeps to the colours the player was found with
    "att_require_brief": True,    # the tournament needs a brief that says the goal is to last (False: every live game)
    "att_margin": 1.3,            # a coach controller is displaced only by an arm whose attempts last this many times longer
    "att_short_s": 30.0,          # the tournament applies only where the first attempts are this short (median of 3)
    "att_cooldown_s": 40.0,       # after three clear losers a new coach controller is tried only this often
    "att_trial_attempts": 2,      # attempts a new coach controller plays before the arms are compared
    "att_explore": 0.25,          # share of attempts given to an arm other than the best one
    "att_explore_floor": 0.3,     # ... among arms whose attempts last at least this share of the best arm's
    "att_defer_max_s": 45.0,      # a controller waiting for the next restart is installed after this long anyway
    "use_lead": True,             # predictive aiming / dodging with measured reply lag
    "use_solvers": True,          # play the 4 published sample games with the public pixel solvers (public LB only)
    "use_replay": False,          # EXPERIMENTAL (off): after a restart, replay the longest attempt's inputs
                                  # frame-exact on every other attempt, then explore. Mechanically verified
                                  # (off_line repeats exactly); a score gain is NOT shown (see REPORT addendum)
    "replay_min_s": 3.0,          # attempts shorter than this are not worth replaying
    "replay_margin_s": 1.5,       # hand over this long before the replayed attempt ended (grows after failures)
    "use_menu_stack": True,       # start step: in a column of like-sized buttons, click the top one first
    "use_unstick": True,          # the coach's waiting-screen inputs failed twice on a frozen screen: cycle the start inputs
    "use_jump_kernel": True,      # the coach is offered the one-button jump/flap kernel for runners and flappy games
    "use_blocks_kernel": True,    # the coach is offered the falling-block (Tetris) kernel
    "use_ctl_hold": True,         # a coach controller under which the score is rising is not replaced by the next one
    "ctl_hold_max": 4,            # ... at most this many replacements in a row are refused
    "use_merge_deep": True,       # 2048 kernel plans with expectimax (offline: mean score 3114 -> 18818, 10 games)
    "use_kernel_stick": True,     # a board kernel that reads its board (or a controller under which the score rises)
                                  # is not dropped for MODE turns, KERNEL/CODE none or another kind of controller
    "use_paddle_kernel": True,    # the coach is offered the paddle kernel (Pong, Breakout, catching games)
    "use_nav": False,             # `goto X Y` in turn mode: the coach points at a tile, nav.py walks there closed-loop
    "nav_max_moves": 40,          # presses one goto may spend
    "use_actor": True,            # fast no-thinking model lane: one command line per ~second when no controller plays
    "actor_tokens": 60,
    "actor_image_side": 768,
    "actor_timeout_s": 8.0,
    "actor_min_gap_s": 0.4,
    "actor_stale_s": 2.5,         # an actor reply older than this (game time) is dropped
    # --- v12+ (ideas from the 0.41+ public/team notebooks; each False = v12 exactly) ---
    "use_contract": False,        # controls say "keyboard only" / "mouse only" / "Space is the only control": drop
                                  # the other inputs from every program except the start step's
    "use_reflect": False,         # after each restart the coach names the cause of the failed attempt and one change;
                                  # the last 3 are shown in every later request of the game
    "use_memory": False,          # lessons of earlier games (brief, LEARNED/PLAN, the controller that played) offered
                                  # to the first coach request of a later game with a similar brief
    "use_objects": False,         # OBJECTS: the coach boxes things once; controllers find them by appearance
                                  # (s.see / s.all), objects.py
    "use_endgame": False,         # last 60 s: tell the coach to cash in and push the score
    # --- timing (seconds unless noted) ---
    "step_budget_ms": 85,         # compute budget per step to make the next grid point (~130 ms incl. transport)
    "hold_refresh_s": 6.0,        # re-issue an open hold before the 10 s watchdog releases it
    "coach_every_s": 12.0,        # routine coach cadence while a controller plays
    "coach_min_gap_s": 3.0,
    "coach_first_s": 0.6,         # first coach call this soon after the first frame
    "coach_timeout_s": 75.0,      # hard cap on one coach call (the 90 s decision limit never depends on it)
    "coach_think_tokens": 2500,
    "coach_first_think_tokens": 0,  # > 0: thinking budget of the first reply of a game only (0 = coach_think_tokens, as in v5.1)
    "coach_reply_tokens": 1100,
    "coach_stale_s": 40.0,        # a reply older than this (game time) is used for notes only
    "turn_settle_s": 0.6,
    "ctl_trial_calls": 3,
    # --- LLM endpoint (OpenAI-compatible chat completions) ---
    "llm_url": "http://127.0.0.1:8001",
    "llm_model": "flashnext",
    "llm_image_side": 1024,
    "llm_extra_body": {},
    # --- measurement ---
    "play_published": True,       # False: reply skip in the 4 sample games (they send game_id), so that
                                  # public LB x 16 / 12 is the mean over the 12 hidden public games alone
    # --- misc ---
    "log": True,
    "debug": False,               # one log line per decision (local analysis; never on in a submission)
    "log_path": None,             # default: stderr
    "seed": 0,
}


def _parse(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def load(agent_dir: Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    path = os.environ.get("KESTREL_CONFIG")
    candidates = [Path(path)] if path else []
    if agent_dir is not None:
        candidates.append(Path(agent_dir) / "kestrel_config.json")
    for cand in candidates:
        try:
            if cand.is_file():
                cfg.update(json.loads(cand.read_text()))
                break
        except Exception:  # noqa: BLE001 - a bad config file must never stop the agent
            pass
    for item in filter(None, os.environ.get("KESTREL_SET", "").split(",")):
        k, _, v = item.partition("=")
        if k.strip():
            cfg[k.strip()] = _parse(v.strip())
    return cfg
