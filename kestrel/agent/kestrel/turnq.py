"""Move queue for turn-based and grid games (cfg use_move_queue, default off).

Problem (measured): in MODE turns the coach makes about one move per reply, one reply every 3-10 s
(v13-safe blind test, Blarglike: score 2 against a reference of 902). When it does chain moves with ';',
act.compile_ops plays them 3 frames (150 ms) apart, so a game that ignores presses while a step is still
animating (the Blarglike brief says exactly that) drops most of them.

What this does: a coach ACT with several moves becomes a queue. Each move is pressed only after the screen
has settled from the previous one, and its effect is checked:
  * nothing on screen changed  -> pressed once more (the press may have landed during an animation);
                                  nothing again -> the queue stops: the move is blocked or not a move;
  * the screen became another screen (low-res signature far away: new level, death, dialog, menu)
                               -> the queue stops: the plan was made for a screen that is gone;
  * otherwise                  -> next move.
When the queue ends the coach is asked at once and is told how far its plan got (report()).

Everything here is CPU, a few microseconds per grid point. No model call. Game-agnostic: it needs only the
frame difference the agent already computes (vis.change) and the 16x16 signature (vis.sig).
"""
from __future__ import annotations

import re

import numpy as np

from . import act, vis

_SPLIT = re.compile(r"[;\n]+")


def split_moves(actline: str, max_moves: int = 8) -> list[str]:
    """The ACT line as single moves: 'tap ArrowUp 3; wait 300; click 10 20' -> ['tap ArrowUp'] * 3 +
    ['click 10 20']. Waits are dropped (the queue does its own timing); parts the DSL cannot read are dropped."""
    items: list[str] = []
    for part in _SPLIT.split(str(actline or "")):
        part = part.strip().strip("`").strip()
        if not part:
            continue
        ops = act.parse(part)
        if not ops:
            continue
        if len(ops) == 1 and ops[0][0] == "wait":
            continue
        if len(ops) == 1 and ops[0][0] == "tap" and ops[0][2] > 1:
            items.extend([f"tap {ops[0][1]}"] * int(ops[0][2]))
        else:
            items.append(part)
        if len(items) >= max_moves:
            break
    return items[:max_moves]


class MoveQueue:
    """One coach plan, played move by move on settled screens. step() is called once per grid point when no
    program of ours is running; it returns a command line to send, '' to wait, or None when the queue is over
    (then report() says what happened)."""

    def __init__(self, items: list[str], cfg: dict):
        self.items = list(items)
        self.i = 0                         # the move in progress (sent or about to be sent)
        self.sent_t: float | None = None
        self.before = None                 # view when the move was sent
        self.before_sig = None
        self.still = 0                     # grid points in a row with a still screen
        self.floor = None                  # the smallest frame change seen while waiting (ambient animation)
        self.retried = False
        self.made: list[str] = []
        self.stop_reason = ""
        self.over = False
        self.settle_steps = int(cfg.get("mq_settle_steps", 2))
        self.max_wait = float(cfg.get("mq_max_wait_s", 2.0))
        self.eps = float(cfg.get("mq_still", 0.004))
        self.noop = float(cfg.get("mq_noop", 0.0015))
        self.scene = float(cfg.get("mq_scene_sig", 30.0))
        self.t0: float | None = None

    # ---------------------------------------------------------------- per grid point
    def step(self, t: float, view, sig, delta: float, lag_frames: float, cmd_frames: int = 3):
        if self.over:
            return None
        if self.t0 is None:
            self.t0 = t
        if self.i >= len(self.items):
            return self._end("")
        if self.sent_t is None:                          # the first move: the screen the coach saw is settled
            return self._send(t, view, sig)
        # the press must be on screen before its effect is judged
        if t - self.sent_t < (lag_frames + cmd_frames + 2) / 20.0:
            return ""
        self.floor = delta if self.floor is None else min(self.floor, delta)
        thresh = max(self.eps, 1.5 * self.floor + 1e-4)
        self.still = self.still + 1 if delta <= thresh else 0
        if self.still < self.settle_steps and t - self.sent_t < self.max_wait:
            return ""                                    # still animating
        moved = vis.change(view, self.before) if self.before is not None else 1.0
        jump = (float(np.abs(np.asarray(sig, np.float32) - np.asarray(self.before_sig, np.float32)).mean())
                if sig is not None and self.before_sig is not None
                and np.shape(sig) == np.shape(self.before_sig) else 0.0)
        cur = self.items[self.i]
        if moved < self.noop:
            if not self.retried:
                self.retried = True
                return self._send(t, view, sig)          # once more: it may have landed in an animation
            return self._end(f"move {self.i + 1} '{cur}' changed nothing, twice")
        self.made.append(cur)
        self.i += 1
        self.retried = False
        if jump > self.scene and self.i < len(self.items):
            return self._end(f"the screen changed a lot after move {self.i} '{cur}' (new level, death or dialog?)")
        if self.i >= len(self.items):
            return self._end("")
        return self._send(t, view, sig)

    def abort(self, why: str):
        if not self.over:
            self._end(why)

    # ---------------------------------------------------------------- helpers
    def _send(self, t, view, sig):
        self.sent_t = t
        self.before = None if view is None else view.copy()
        self.before_sig = None if sig is None else np.array(sig, copy=True)
        self.still = 0
        return self.items[self.i]

    def _end(self, why: str):
        self.over = True
        self.stop_reason = why
        return None

    def report(self) -> str:
        n, total = len(self.made), len(self.items)
        runs: list[list] = []
        for m in self.made:                              # 'tap ArrowUp x3, tap ArrowLeft'
            if runs and runs[-1][0] == m:
                runs[-1][1] += 1
            else:
                runs.append([m, 1])
        done = ", ".join(f"{m} x{k}" if k > 1 else m for m, k in runs) or "none"
        out = f"{n} of {total} moves made ({done})"
        if self.stop_reason:
            out += f"; stopped: {self.stop_reason}"
        if n < total and not self.stop_reason:
            out += "; stopped early"
        return out + "."
