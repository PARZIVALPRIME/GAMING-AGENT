"""The judge (cfg use_judge): which controller plays, decided by the score each one actually reached.

The harness scores the BEST reading of the 10 minutes (max, or min for minimize games), so a poor stretch of play
costs only its time, while losing the best controller costs the rest of the game. The coach sends a new controller on
most replies; here every controller is an arm and the score readings (coach SCORE and the trusted sensor) are
credited to the arm that was playing when they were taken:
  * per-attempt games (the score starts again after a game over): an arm's mark is the best score it reached;
  * cumulative games (the score only grows): its mark is the confirmed rise per minute while it played.
A new controller gets a trial (judge_trial_s of play, or one attempt); after it the better arm plays. Misreads are
filtered: a reading 5x above or below the recent median counts only once the next reading confirms it.
"""
from __future__ import annotations


class Judge:
    def __init__(self, direction: str = "max", per_attempt: bool | None = None):
        self.sign = -1.0 if direction == "min" else 1.0
        self.per_attempt = per_attempt              # None: decided from the readings (a reset seen = per attempt)
        self.resets = 0
        self.arms: dict[str, dict] = {}             # key -> {"best", "gain", "secs", "n", "attempts"}
        self.key = None                             # the arm playing now
        self.since = 0.0
        self.vals: list[tuple[float, float]] = []   # accepted readings (t, v)
        self.pending = None
        self.att_best = None                        # best (signed) reading of the current attempt
        self.level = None                           # last confirmed level (the lower of two readings in a row)

    # -- events ------------------------------------------------------------------
    def play(self, t: float, key: str) -> None:
        """The arm `key` plays from time t."""
        if key == self.key:
            return
        self._close(t)
        self.key, self.since = key, t
        self.arms.setdefault(key, {"best": None, "gain": 0.0, "secs": 0.0, "n": 0, "attempts": 0})
        self.level = self.vals[-1][1] if self.vals else None

    def attempt_over(self, t: float) -> None:
        """A game-over/waiting screen ended the attempt."""
        self.resets += 1
        self.att_best = None
        self.level = None
        if self.key in self.arms:
            self.arms[self.key]["attempts"] += 1

    def reading(self, t: float, v: float) -> bool:
        """A score reading. Returns False when it is held back as a possible misread."""
        if v is None:
            return False
        recent = sorted(x for _, x in self.vals[-3:])
        med = recent[len(recent) // 2] if recent else None
        if med is not None and abs(med) > 10 and (abs(v) > 5 * abs(med) or abs(v) < 0.2 * abs(med)):
            p = self.pending
            if p is None or abs(v - p[1]) > 0.1 * max(1.0, abs(p[1])):
                self.pending = (t, v)
                return False
            if abs(v) < 0.2 * abs(med):              # confirmed fall: a new attempt
                self.attempt_over(t)
        self.pending = None
        prev = self.vals[-1][1] if self.vals else None
        if prev is not None and abs(prev) > 10 and abs(v) < 0.3 * abs(prev) and self.att_best is not None:
            self.attempt_over(t)
        self.vals.append((t, v))
        del self.vals[:-400]
        a = self.arms.get(self.key)
        if a is None:
            return True
        sv = self.sign * v
        a["n"] += 1
        a["best"] = sv if a["best"] is None else max(a["best"], sv)
        self.att_best = sv if self.att_best is None else max(self.att_best, sv)
        conf = v if prev is None else (min(v, prev) if self.sign > 0 else max(v, prev))
        if self.level is not None and self.sign * (conf - self.level) > 0:
            a["gain"] += self.sign * (conf - self.level)
        self.level = conf if self.level is None or self.sign * (conf - self.level) > 0 else self.level
        return True

    def _close(self, t: float) -> None:
        if self.key in self.arms:
            self.arms[self.key]["secs"] += max(0.0, t - self.since)
        self.since = t

    # -- verdicts ----------------------------------------------------------------
    def mode(self) -> str:
        if self.per_attempt is not None:
            return "attempt" if self.per_attempt else "rate"
        return "attempt" if self.resets >= 1 else "rate"

    def secs(self, key: str, t: float) -> float:
        a = self.arms.get(key)
        if a is None:
            return 0.0
        return a["secs"] + (max(0.0, t - self.since) if key == self.key else 0.0)

    def mark(self, key: str, t: float):
        """The arm's measured result (bigger is better), or None while there is too little evidence."""
        a = self.arms.get(key)
        if a is None or a["n"] < 2:
            return None
        if self.mode() == "attempt":
            return a["best"]
        s = self.secs(key, t)
        return a["gain"] / s * 60.0 if s >= 15.0 else None

    def best(self, t: float, exclude=()):
        marks = {k: self.mark(k, t) for k in self.arms if k not in exclude}
        marks = {k: m for k, m in marks.items() if m is not None}
        return max(marks, key=marks.get) if marks else None

    def record_run(self) -> bool:
        """Per-attempt games: the attempt in play is at or above every arm's best, so do not interrupt it."""
        if self.att_best is None or self.mode() != "attempt":
            return False
        bests = [a["best"] for a in self.arms.values() if a["best"] is not None]
        return bool(bests) and self.att_best >= max(bests) and (self.vals and self.vals[-1][1] * self.sign >= self.att_best)

    def report(self, t: float, label) -> str:
        """For the coach: each arm's measured result, best first."""
        rows = []
        for k in self.arms:
            m = self.mark(k, t)
            if m is None:
                continue
            val = (self.sign * m) if self.mode() == "attempt" else m
            rows.append((m, f"{label(k)}{' (playing now)' if k == self.key else ''}: "
                            + (f"best score {val:g}" if self.mode() == "attempt" else f"+{val:.1f} score/min")
                            + f" in {self.secs(k, t):.0f} s"))
        rows.sort(key=lambda r: -r[0])
        return "; ".join(r for _, r in rows[:6])
