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
    "use_fast_turns": True,       # preserve explicit turn rules and alternate quick moves with full reviews
    "use_turn_recovery": True,    # request a strategic review on repeated directional turns with flat visible score
    "use_live_review": False,     # experimental review of flat visible readings
    "use_tournament": True,       # keep the controller with the best measured progress
    "use_lead": True,             # predictive aiming / dodging with measured reply lag
    "use_solvers": True,          # play the 4 published sample games with the public pixel solvers (public LB only)
    "use_replay": False,          # EXPERIMENTAL (off): after a restart, replay the longest attempt's inputs
                                  # frame-exact on every other attempt, then explore. Mechanically verified
                                  # (off_line repeats exactly); a score gain is NOT shown (see REPORT addendum)
    "replay_min_s": 3.0,          # attempts shorter than this are not worth replaying
    "replay_margin_s": 1.5,       # hand over this long before the replayed attempt ended (grows after failures)
    "use_menu_stack": True,       # start step: in a column of like-sized buttons, click the top one first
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
