"""v19 basics layer (cfg use_basics, default off): CPU evidence that every lane shares. No model call.

What it decides, from pixels and from what our own inputs did, never from the coach's STATE word:
  * tempo     WAIT / SLOW / FAST. WAIT: the screen holds still on its own (no input for >= 0.6 s and under
              0.5 % of pixels change). SLOW: it moves on its own but no key moves a thing (clicks/menus drive it).
              FAST: it moves on its own and our key or pointer inputs make local changes (an avatar).
  * in play   proof of play = the trusted score rose, or one of our play inputs made a local change (not a whole
              new screen) on a screen that is not a known waiting screen, or the screen moved on its own for 2 s
              after the game had been entered. `live(t)` = proof within the last few seconds.
  * waiting   the screen is still and there is no recent proof of play (a menu, a dialog, a game-over screen).
  * watchdog  in play, no score change and no screen change for `watchdog_s` -> 'stuck'; no progress at all
              for `lane_s` -> 'lane'.
  * score     ledger.candidates + ScoreTrack: never two numbers joined, units vetoed (mph, fps, lives ...).

Every method is cheap (a few numbers per grid point) and never raises into the step: core wraps each call.
"""
from __future__ import annotations

import re

from .ledger import ScoreTrack, candidates

_UNIT_VETO = re.compile(r"\b(hi|top|mph|km/?h|kph|fps|hp|lives?|health|ammo|fuel|hi-?score|high\s*score|best|record)\b", re.I)
_START_VERBS = ("tap ", "click ", "press ", "type ")


def start_like(cmd: str) -> bool:
    """A command that could start or restart a game: a few taps or clicks, no movement holds, no drags."""
    c = str(cmd or "").strip().lower()
    if not c:
        return False
    parts = [p.strip() for p in re.split(r"[;\n]+", c) if p.strip() and not p.strip().startswith("wait")]
    if not parts or len(parts) > 3:
        return False
    return all(p.startswith(_START_VERBS) for p in parts)


def score_values(text) -> list[float]:
    """Candidate values of a SCORE reading, with readings of speed, lives, health or a high score refused."""
    s = str(text or "").strip()
    if not s or s in ("?", "none", "unknown"):
        return []
    if _UNIT_VETO.search(s) and not re.search(r"\bscore\b", s, re.I):
        return []
    return candidates(s)


class Basics:
    STILL = 0.005          # share of changed pixels below which a look counts as still
    LOCAL_MIN, LOCAL_MAX = 0.002, 0.30   # an input's effect that is a local change, not a new screen
    SCENE_JUMP = 12.0                    # mean 16x16 grey change above which an input made a new screen

    def __init__(self, cfg: dict, log=lambda *a: None):
        self.cfg, self.log = cfg, log
        self.watchdog_s = float(cfg.get("watchdog_s", 20.0))
        self.lane_s = float(cfg.get("lane_s", 60.0))
        self.live_s = float(cfg.get("live_s", 8.0))
        self.new_game()

    def new_game(self):
        self.t = 0.0
        self.last_input_t = -1e9      # when our last input was sent
        self.quiet = []               # (t, delta) looks with no input of ours for >= 0.6 s
        self.moving_quiet = 0
        self.still_quiet = 0
        self.key_effects = 0          # key / pointer inputs that made a local change
        self.click_effects = 0
        self.local_ts: list = []
        self.motion_run = 0
        self.started_t = -1e9         # when a start input last left a screen
        self.inputs_judged = 0
        self.noops = 0
        self.proof_t = -1e9           # last proof of play
        self.proof_why = ""
        self.proof_at: dict[str, float] = {}
        self.entered = False          # the game has been in play at least once
        self.first_play_t = None
        self.tempo = None
        self.tempo_t = -1e9
        self.test_t = -1e9            # stillness test: start time of the last one
        self.testing = False
        self.test_d: list[float] = []
        self.votes: list[bool] = []   # True = the screen held still with no input of ours
        self.pending_vote = None      # (t, still): a test result waiting for play to go on after it
        self.recent: list[tuple[float, float]] = []   # (t, delta) of every quiet look of the last 3 s
        self.recent1: list[tuple[float, float]] = []  # (t, change over the last 1 s) with no input of ours in it
        self.track = ScoreTrack()
        self.score = None             # last accepted value
        self.score_t = -1e9           # when the accepted value last changed
        self.screen_t = 0.0           # when the screen last changed noticeably
        self.progress_t = 0.0         # last score change or new screen while in play
        self.dog_t = -1e9
        self.lane_t = -1e9
        self.vetoes = 0
        self.waiting_screens = []     # signatures of screens a start input left (title, game over)
        self.events: list[str] = []

    # ------------------------------------------------------------------ evidence
    def observe(self, t: float, delta: float, sig=None, program_running: bool = False, delta1s: float | None = None):
        self.t = t
        if delta1s is not None and t - self.last_input_t >= 1.3 and not program_running:
            self.recent1 = [x for x in self.recent1 if t - x[0] <= 3.0] + [(t, delta1s)]
        quiet = (t - self.last_input_t) >= 0.6 and not program_running
        if quiet and delta < 0.999:                    # 1.0 = no earlier look to compare with
            self.recent = [x for x in self.recent if t - x[0] <= 3.0] + [(t, delta)]
        if self.testing:
            self.test_d.append(delta)
            if t - self.test_t >= 1.2:
                self._end_test(t)
        if quiet and self.entered and self.live(t, 3.0):
            self.quiet.append((t, delta))
            if len(self.quiet) > 150:
                del self.quiet[:-150]
            if delta >= self.STILL:
                self.moving_quiet += 1
            else:
                self.still_quiet += 1
        if delta >= 0.02:
            self.screen_t = t
            if self.in_play(t):
                self.progress_t = max(self.progress_t, t) if delta >= 0.05 else self.progress_t
        # continuous motion (every look for 2 s, no cut) after the game was entered or right after a start input
        # left a screen is play: scrolling and real-time games whose every input changes much of the screen
        self.motion_run = self.motion_run + 1 if self.STILL <= delta < 0.9 else 0
        if self.motion_run >= 10 and (self.entered or t - self.started_t <= 6.0):
            self._proof(t, "moving")
        # the screen moving on its own for 2 s after the game was entered is play (or a cut-scene: harmless)
        if self.entered and quiet and len(self.quiet) >= 10:
            recent = [d for tt, d in self.quiet[-10:] if t - tt <= 2.2]
            if len(recent) >= 10 and all(self.STILL <= d < self.LOCAL_MAX for d in recent):
                self._proof(t, "moving")
        if t - self.tempo_t >= 2.0:
            self._update_tempo(t)

    def note_input(self, t: float, cmd: str):
        self.last_input_t = t

    def note_effect(self, t: float, cmd: str, gain: float, why: str = "", jump: float = 0.0, before_sig=None):
        """What one of our inputs changed: the share of pixels, and how far the 16x16 signature moved (a new
        screen moves it far: a menu step is not play). Three local changes in a row within 8 s, made on the same
        place (their screens before the input all alike), are proof of play: menu steps that hop between screens
        are not."""
        if gain < 0:
            return
        self.inputs_judged += 1
        if gain < 0.0015:
            self.noops += 1
            return
        local = self.LOCAL_MIN <= gain < self.LOCAL_MAX and jump < self.SCENE_JUMP
        c = str(cmd).lower()
        if local and why not in ("start", "restart"):
            if "click" in c or "drag" in c:
                self.click_effects += 1
            else:
                self.key_effects += 1
            self.local_ts = [x for x in self.local_ts if t - x[0] <= 8.0] + [(t, before_sig)]
            last3 = self.local_ts[-3:]
            if len(last3) == 3 and self._same_place([x[1] for x in last3]):
                self._proof(t, "input")
        elif not local:
            self.local_ts = []                       # a new screen (or nothing) breaks the run

    @staticmethod
    def _same_place(sigs) -> bool:
        if any(s is None for s in sigs):
            return True
        a = sigs[0]
        try:
            return all(float(abs(a.astype("float32") - s.astype("float32")).mean()) < 8.0 for s in sigs[1:])
        except Exception:  # noqa: BLE001
            return True

    def note_started(self, t: float):
        self.started_t = t

    def note_left_screen(self, sig):
        """A start input left this screen: it is a waiting screen (title, game over)."""
        if sig is not None:
            self.waiting_screens = (self.waiting_screens + [sig])[-6:]

    def note_score(self, t: float, text) -> float | None:
        vals = score_values(text)
        if not vals:
            return None
        before = self.track.value
        try:
            v = self.track.add(t, vals)
        except Exception:  # noqa: BLE001
            return None
        if self.track.value is not None and self.track.value != before:
            self.score, self.score_t = self.track.value, t
            if before is not None and self.track.value > before:
                self._proof(t, "score")
                self.progress_t = t
        return v

    def self_moving(self, t: float, window: float = 1.5) -> bool:
        """The screen changed by itself (no input of ours for 0.6 s) within the last `window` seconds: loading,
        a countdown, an intro animation. Start inputs wait."""
        return (any(t - tt <= window and d >= 0.003 for tt, d in self.recent)
                or any(t - tt <= 0.6 and d >= 0.004 for tt, d in self.recent1))

    def _proof(self, t: float, why: str):
        if self.pending_vote is not None and why in ("input", "moving", "score"):
            vt, v = self.pending_vote
            self.pending_vote = None
            if t - vt <= 4.0:
                self.votes = (self.votes + [v])[-3:]
                self._update_tempo(t, force=True)
        self.proof_t, self.proof_why = t, why
        self.proof_at[why] = t
        if not self.entered:
            self.entered, self.first_play_t = True, t
            self.log(f"basics: in play at {t:.1f}s ({why})")

    # ------------------------------------------------------------------ verdicts
    def live(self, t: float | None = None, within: float | None = None) -> bool:
        """Recent proof that the game is being played: start or restart inputs must not be sent now."""
        t = self.t if t is None else t
        return t - self.proof_t <= (self.live_s if within is None else within)

    def blocks_restart(self, t: float, still_s: float) -> bool:
        """A start/restart input must wait: our inputs made local changes in the last 2 s, or the screen moved by
        itself in the last 2 s, or the score rose in the last 8 s and the screen is not still (a game-over screen
        right after a record holds still, so a restart is not delayed by the score's own proof)."""
        at = self.proof_at
        if t - max(at.get("input", -1e9), at.get("moving", -1e9)) <= 1.2:
            return True
        return t - at.get("score", -1e9) <= self.live_s and still_s < 1.2

    def in_play(self, t: float | None = None) -> bool:
        t = self.t if t is None else t
        return self.entered and t - self.proof_t <= 20.0

    def waiting(self, still_s: float, t: float | None = None) -> bool:
        """A still screen without recent proof of play: a menu, dialog or game-over screen."""
        return still_s >= 0.8 and not self.live(t, 3.0)

    def veto_start(self, t: float, cmd: str, why: str) -> bool:
        """True when a start/restart input would land in a game being played."""
        if not self.live(t):
            return False
        self.vetoes += 1
        if self.vetoes <= 12:
            self.log(f"basics: '{str(cmd)[:40]}' ({why}) not sent: the game is in play ({self.proof_why} "
                     f"{t - self.proof_t:.1f}s ago)")
        return True

    # -- the stillness test: core sends nothing for 1.2 s (holds released); does the screen hold still?
    def want_test(self, t: float) -> bool:
        if not self.entered or self.testing or not self.live(t, 3.0):
            return False
        gap = 6.0 if len(self.votes) < 2 else 60.0
        return t - self.test_t >= gap

    def start_test(self, t: float):
        self.testing, self.test_t, self.test_d = True, t, []

    def _end_test(self, t: float):
        self.testing = False
        tail = self.test_d[2:]                      # the first 0.4 s may still show our last input's animation
        if len(tail) < 3:
            return
        still = max(tail) < self.STILL
        self.log(f"basics: stillness test at {t:.1f}s: {'still' if still else 'moving'} (max change {max(tail):.4f})")
        if still:
            self.pending_vote = (t, True)            # counts once play goes on (a game-over screen is also still)
        else:
            self.votes = (self.votes + [False])[-3:]
            self._update_tempo(t, force=True)

    def _update_tempo(self, t: float, force: bool = False):
        self.tempo_t = t
        if not self.votes:
            return
        # quiet looks while in play that moved contradict a WAIT verdict: test again soon
        recent = [d for tt, d in self.quiet if t - tt <= 10.0]
        if self.tempo == "WAIT" and len(recent) >= 8 and sum(d >= self.STILL for d in recent) / len(recent) > 0.5:
            self.votes.append(False)
            self.votes = self.votes[-3:]
        still = sum(self.votes) * 2 > len(self.votes) or (len(self.votes) == 1 and self.votes[0])
        if still:
            tempo = "WAIT"
        elif self.key_effects >= 3 and self.key_effects >= 0.5 * self.click_effects:
            tempo = "FAST"
        else:
            tempo = "SLOW"
        if tempo != self.tempo:
            self.log(f"basics: tempo {self.tempo} -> {tempo} at {t:.1f}s (tests {self.votes}; key effects "
                     f"{self.key_effects}, click effects {self.click_effects})")
            self.tempo = tempo

    def watchdog(self, t: float) -> str | None:
        """'stuck' after watchdog_s in play without a score change or a screen change; 'lane' after lane_s
        without any progress. Each fires at most once per its period."""
        if t < 10.0:
            return None
        quiet_for = t - max(self.score_t, self.screen_t, self.dog_t)
        if quiet_for >= self.watchdog_s:
            self.dog_t = t
            self.events.append(f"{t:.0f}s stuck")
            return "stuck"
        if self.entered and t - max(self.progress_t, self.lane_t, self.score_t, self.first_play_t or 0.0) >= self.lane_s:
            self.lane_t = t
            self.events.append(f"{t:.0f}s lane")
            return "lane"
        return None

    def summary(self) -> str:
        return (f"tempo {self.tempo}, first play {self.first_play_t}, start vetoes {self.vetoes}, "
                f"no-ops {self.noops}/{self.inputs_judged}, score {self.score}, events {self.events[-4:]}")
