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
    # --- v13: all OFF here (= v12); the notebook CONFIG turns them on
    "use_score_fix": False,       # SCORE: the brief's quantity; "?" or a speed/lives reading is no reading
    "use_tactic_gate": False,     # game-kind prompt lines (2048, Tetris, paddle, jump) only when the brief mentions them
    "kernel_trial_s": 0,          # a coach-bound kernel cannot be replaced by code for this long (0: off)
    "use_score_sensor": False,    # the coach marks SCORE_BOX; a no-thinking request reads it ~1/s when it changes
    "sensor_min_gap_s": 0.8,
    "sensor_timeout_s": 6.0,
    "use_epoch_bandit": False,    # controllers play time slices; the one gaining most measured score plays most
    "epoch_s": 45.0,
    "epoch_explore": 0.2,
    "use_move_queue": False,      # turns mode: an ACT with several moves plays them one at a time, each after the
                                  # screen settled from the last and changed (else one retry, then stop); a screen
                                  # that becomes another screen stops the list; the coach is asked at once with a
                                  # report (turnq.py). Off = v13: the chain is one timed program, 150 ms per tap.
    "mq_max_moves": 8,            # moves kept from one ACT
    # --- v18: OFF here (= v14b behaviour, checked by runs/check_xgraph.py part 1)
    "use_xgraph": False,          # xgraph.py: in turn mode and on waiting screens, record (settled screen, input) ->
                                  # screen. The coach's prompt lists what each input already did on this exact
                                  # board; an input tried twice here without any change is not sent a third time
                                  # (xgraph_veto) and the coach is asked again. No model call, CPU only.
    "xgraph_veto": True,
    "xgraph_max_nodes": 3000,
    "use_patient": False,         # turns mode: the coach gets coach.PATIENT_SYSTEM (plan, no kernel/code docs), longer memory
    "patient_think_tokens": 4000,
    "patient_max_moves": 12,
    "mq_settle_steps": 2,         # grid points in a row with a still screen = settled
    "mq_max_wait_s": 2.0,         # a move is judged after this long even if the screen never settles
    "mq_still": 0.004,            # share of changed pixels below which a grid point counts as still (as turn_settle)
    "mq_noop": 0.0015,            # share of changed pixels below which a move changed nothing (as frozen_s)
    "mq_scene_sig": 30.0,         # mean 16x16 signature distance above which the screen became another screen
    "use_looks": False,           # the coach boxes the player and each kind of thing (OBJECTS); looks.py learns their
                                  # looks and finds them every step: controllers call s.see(name) / s.all(name),
                                  # and s.me() falls back to the named player. Off = v14.
    "use_card": False,            # card.py: one text-only model call at t=0 turns the brief into a game card (family,
                                  # turn-based, score direction / per attempt / survival, start, restart, keys, things
                                  # to track); it sets brief flags, start inputs, prompt gates and the judge's mode
    "card_tokens": 400,
    "card_timeout_s": 20.0,
    "use_judge": False,           # judge.py: score readings are credited to the controller that played; a new coach
                                  # controller gets a trial and stays only if it does as well (best score per attempt,
                                  # or score/min where the score adds up). Replaces ctl_hold, the rate tournament and
                                  # the epoch contest outside survival games
    "judge_trial_s": 40.0,        # play time a new controller gets before it is compared (or one attempt)
    "judge_keep": 0.9,            # it stays when its mark is at least this share of the one before
    "use_code_gate": False,       # new CODE is dry-run on the last ~3 s of frames (2 crashes = rejected), and a young
                                  # error-free coach controller is not replaced within code_min_gap_s
    "code_min_gap_s": 30.0,
    "use_looks_seed_guard": False,  # v15.1 review L1: the coach's player box answers s.me() for one look but seeds
                                  # the tracker only once it moves with the keys (a wrong box no longer blocks agency)
    "use_judge_fix2": False,      # v15b audit N1-N4: minimize games are not judged by attempts (a death also ends
                                  # one with a small timer); a fast-rising score is believed; attempt marks are the
                                  # mean of the best two (the harness keeps the best reading); a stopped controller
                                  # is never brought back as 'best'. False = v15b.
    "code_gate_ms": 150,          # the dry run stops after this long on the step path and accepts (slow is not wrong)
    "use_metric_lock": False,     # v16 metric.py: CPU HUD search + one Set-of-Mark pick call + glyphs learnt from the model's copy -> the score read on CPU every 2nd step; behaviour vetoes (speed, timer, high score). runs/check_metric.py
    "use_skills": False,          # the coach is told about s.toward / s.away / s.steer / s.aim / s.both (always there)
    # --- v19 (all OFF here = v14b; runs/check_gauntlet.py, runs/check_basics.py) ---
    "use_basics": False,          # basics.py: tempo (WAIT/SLOW/FAST), "in play" measured from what inputs do and from
                                  # the score, never from the coach's STATE word; no start/restart input into a live
                                  # game; restart inputs learnt only from start-like commands; watchdog; ScoreTrack
    "watchdog_s": 20.0,           # in play, no score and no screen change this long: another input family / menu routine
    "lane_s": 60.0,               # no progress this long: the other lane plays for a minute (Final A)
    "live_s": 8.0,                # a score rise this recent blocks restarts while the screen is not still
    "lane_flip": True,
    "use_simple": False,          # simple.py (Final A): WAIT and SLOW games are played by one stateful conversation
                                  # whose replies are short action scripts carried out and checked by the CPU
    "simple_max_moves": 10,
    "simple_think_wait": 3000,    # thinking tokens per reply when the game waits
    "simple_think_slow": 600,     # ... when it moves slowly
    "simple_think_menu": 0,       # ... on a waiting screen nobody knows yet (title, dialog, game over): no thinking
    "simple_reply_tokens": 400,
    "simple_memory_turns": 12,
    "simple_timeout_s": 60.0,
    "simple_slow": True,         # the simple lane also plays SLOW games (False: v14b's players keep them; req_1 canvas_td)
    "use_marks": False,           # marks.py: numbered boxes on the simple lane's screenshot; the model answers '#N'
    "marks_max": 40,
    "simple_loop_hz": 6.0,        # CPU clicks per second on the LOOP spot (idle / clicker games)
    "use_cut_guard": False,       # v16 (teammate): a reply cut at the length limit no longer removes the program in play
    "coach_retry_tokens": 1800,   # with use_cut_guard: room for the answer when thinking used up the budget (v14: 1100)
    # --- v14 (False = the partner's v13) ---
    "use_menu_code": True,  # a controller written while a menu or game-over screen was showing is installed (v12 dropped it silently)
    "use_late_code": True,  # a controller from a reply older than coach_stale_s is installed; only its ACT is too old
    "use_error_decay": True,  # 3 errors stop a controller only when they come close together (v12: 3 in its whole life)
    "use_show_source": True,  # the coach sees the source of the controller in play, and what each earlier one reached
    "use_brief_release": True,  # a brief-bound planner that never finds the player makes room for the fast player
    "use_brief_words": True,  # 'avoid the red cars on the road' makes red bad (v12 read it as the path to follow)
    "use_quick_restart": True,  # a frozen screen after play: the input that restarted before is tried at once, not after a coach reply
    "use_calm_guard": True,  # in a calm game (often a still picture) a remembered game-over screen counts only after 1.2 s without any change: lab 6 threw a good 2048 game away again and again
    "use_units_fix": True,  # 12m is 12 metres, not 12 million; **1250**, ~1200, 1250/2000 and +30 are scores too
    "use_wide_gate": True,  # the one-button robot is also offered when the brief says fly, gap, pipe, tap, gravity, endless ...
    "use_jump2": False,  # the one-button robot is the second version (jump/jump2.py): it learns the physics and knows its presses in flight
    "use_nav": False,             # `goto X Y` in turn mode: the coach points at a tile, nav.py walks there closed-loop
    "nav_max_moves": 40,          # presses one goto may spend
    "use_actor": True,            # fast no-thinking model lane: one command line per ~second when no controller plays
    "actor_tokens": 60,
    "actor_image_side": 768,
    "actor_timeout_s": 8.0,
    "actor_min_gap_s": 0.4,
    "actor_stale_s": 2.5,         # an actor reply older than this (game time) is dropped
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
