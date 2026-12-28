"""The judge (cfg use_judge): which controller plays, decided by the score each one actually reached.

The harness scores the BEST reading of the 10 minutes (max, or min for minimize games), so a poor stretch of play
costs only its time, while losing the best controller costs the rest of the game. The coach sends a new controller on
most replies; here every controller is an arm, and each score reading is credited to the arm that was playing when
the screenshot it was read from was taken (a coach reading is 10-30 s old when it arrives):
  * per-attempt games (the score starts again after a game over): an arm's mark is the mean of its best two of its
    last six whole attempts (attempts it started), the same statistic for every arm;
  * minimize games: an attempt's value is its last reading (the finishing time), smaller is better;
  * cumulative games (the score adds up; spending may lower it): confirmed rise per minute while it played.
The mode comes from the game card when it says, else from game-over screens (two of them = per attempt); a drop in
the readings alone never decides it (a misread digit or a purchase looks the same). A reading far from the recent
median, or the first one of a game, counts only once the next reading agrees with it.
"""
from __future__ import annotations


def _close(a: float, b: float) -> bool:
    lo, hi = sorted((abs(a), abs(b)))
    return hi - lo <= 3.0 or hi <= 2.0 * lo


class Judge:
    def __init__(self, direction: str = "max", per_attempt: bool | None = None, fix: bool = False):
        self.fix = bool(fix)                        # cfg use_judge_fix2 (v15b audit N1-N3); False = v15b behaviour
        self.sign = -1.0 if direction == "min" else 1.0
        self.per_attempt = per_attempt              # None: decided from game-over screens
        self.screen_resets = 0                      # attempts ended by a waiting/game-over screen
        self.arms: dict[str, dict] = {}             # key -> {"best", "gain", "secs", "n", "atts": [values]}
        self.key = None                             # the arm playing now
        self.since = 0.0
        self.timeline: list[tuple[float, str]] = []   # (t, key): who played from when
        self.vals: list[tuple[float, float]] = []     # accepted readings (t, v)
        self.pending = None
        self.att_t0 = 0.0                           # when the current attempt began
        self.att_vals: list[tuple[float, float]] = []   # readings of the current attempt
        self.levels: dict[str, float] = {}          # per arm: last confirmed level (rate mode)
        self.low: dict[str, float] = {}             # per arm: a drop waiting for the next reading to confirm it

    @property
    def resets(self) -> int:
        return self.screen_resets

    # -- events ------------------------------------------------------------------
    def play(self, t: float, key: str) -> None:
        """The arm `key` plays from time t."""
        if key == self.key:
            return
        self._close(t)
        self.key, self.since = key, t
        self.timeline.append((t, key))
        del self.timeline[:-200]
        self.arms.setdefault(key, {"best": None, "gain": 0.0, "secs": 0.0, "n": 0, "atts": []})
        self.levels.pop(key, None)
        self.low.pop(key, None)

    def owner(self, t: float):
        """The arm that was playing at time t (None before the first)."""
        who = None
        for t0, k in self.timeline:
            if t0 <= t:
                who = k
            else:
                break
        return who

    def attempt_over(self, t: float, screen: bool = True) -> None:
        """An attempt ended (screen=True: a game-over/waiting screen was seen). The arm that played the whole attempt
        is credited with its value."""
        if screen:
            self.screen_resets += 1
        k = self.owner(self.att_t0 + 3.0)               # a takeover in the attempt's first 3 s still counts as whole
        whole = k is not None and all(kk == k for t0, kk in self.timeline if self.att_t0 + 3.0 < t0 <= t)
        if self.fix and self.sign < 0:
            whole = False                               # N1: a death also ends an attempt with a small timer
        if whole and self.att_vals and k in self.arms:
            if self.sign > 0:
                val = max(v for _, v in self.att_vals)
            else:
                val = -self.att_vals[-1][1]             # minimize: the finishing value
            self.arms[k]["atts"] = (self.arms[k]["atts"] + [val])[-6:]
        self.att_t0, self.att_vals = t, []
        self.levels.clear()
        self.low.clear()

    def reading(self, t: float, v: float) -> bool:
        """A score reading taken at time t. Returns False when it is held back (unconfirmed or before any arm)."""
        if v is None:
            return False
        recent = sorted(x for _, x in self.vals[-3:])
        med = recent[len(recent) // 2] if recent else None
        odd = med is None or abs(v) > 5 * max(abs(med), 2.0) or (abs(med) > 10 and abs(v) < 0.2 * abs(med))
        if odd:
            p = self.pending
            rising = (self.fix and self.sign > 0 and p is not None and med is not None
                      and v >= p[1] > max(med, 0.0) and v <= 20.0 * p[1])   # N2: a score growing fast, not a misread
            if rising:
                self.pending = None
                self._take(*p)
                return self._take(t, v)
            if p is None or not _close(v, p[1]):
                self.pending = (t, v)
                return False
            self.pending = None
            self._take(*p)                              # confirmed: the first of the two counts too
        else:
            self.pending = None
        return self._take(t, v)

    def _take(self, t, v) -> bool:
        k = self.owner(t)
        if k is None or k not in self.arms:
            return False
        if t >= self.att_t0:
            prev_att = self.att_vals[-1][1] if self.att_vals else None
            if prev_att is not None and abs(prev_att) > 10 and abs(v) < 0.3 * abs(prev_att) and self.sign > 0:
                self.att_vals = []                      # a fall: a new segment for the per-attempt values (no reset count)
            self.att_vals.append((t, v))
        self.vals.append((t, v))
        del self.vals[:-400]
        a = self.arms[k]
        sv = self.sign * v
        a["n"] += 1
        a["best"] = sv if a["best"] is None else max(a["best"], sv)
        lvl = self.levels.get(k)
        if lvl is None or self.sign * (v - lvl) >= 0:
            if lvl is not None:
                a["gain"] += self.sign * (v - lvl)
            self.levels[k] = v
            self.low.pop(k, None)
        else:                                           # a drop (purchase, reset, misread): believed when repeated
            lo = self.low.get(k)
            if lo is not None and _close(v, lo):
                self.levels[k] = v
                self.low.pop(k, None)
            else:
                self.low[k] = v
        return True

    def _close(self, t: float) -> None:
        if self.key in self.arms:
            self.arms[self.key]["secs"] += max(0.0, t - self.since)
        self.since = t

    # -- verdicts ----------------------------------------------------------------
    def mode(self) -> str:
        if self.sign < 0:
            return "attempt"
        if self.per_attempt is not None:
            return "attempt" if self.per_attempt else "rate"
        return "attempt" if self.screen_resets >= 2 else "rate"

    def secs(self, key: str, t: float) -> float:
        a = self.arms.get(key)
        if a is None:
            return 0.0
        return a["secs"] + (max(0.0, t - self.since) if key == self.key else 0.0)

    def mark(self, key: str, t: float):
        """The arm's measured result (bigger is better), or None while there is too little evidence."""
        a = self.arms.get(key)
        if a is None:
            return None
        if self.mode() == "attempt":
            vals = list(a["atts"])
            if self.sign > 0 and key == self.key and self.owner(self.att_t0) == key and self.att_vals:
                cur = max(v for _, v in self.att_vals)  # the attempt in play counts once it is above the others
                if not vals or cur > min(vals):
                    vals.append(cur)
            if not vals:
                return None
            vals = vals[-6:]
            if self.fix:                                # N3: the harness keeps the best reading: rank by the top two
                vals = sorted(vals)[-2:]
            return sum(vals) / len(vals)
        if a["n"] < 2:
            return None
        s = self.secs(key, t)
        return a["gain"] / s * 60.0 if s >= 15.0 else None

    def worse(self, new, old, keep: float) -> bool:
        """`new` is clearly below `old` (marks; None = no evidence, never worse)."""
        if new is None or old is None:
            return False
        return new < old - (1.0 - keep) * abs(old) if old != 0 else new < 0

    def worse_arm(self, new_key: str, old_key: str, t: float, keep: float) -> bool:
        """Verdict on a trial. Per attempt: the mean of the last n whole attempts of each arm, n the smaller count
        (an incumbent's best of many against a challenger's single attempt keeps only 30 percent of 1.5x better
        challengers; equal counts keep about 70 percent). Rate: the marks."""
        if self.mode() == "attempt":
            an, ao = self.arms.get(new_key, {}).get("atts", []), self.arms.get(old_key, {}).get("atts", [])
            n = min(len(an), len(ao))
            if n == 0:
                return False
            if self.fix:
                top = lambda xs: sorted(xs[-n:])[-min(2, n):]   # noqa: E731
                tn, to = top(an), top(ao)
                return self.worse(sum(tn) / len(tn), sum(to) / len(to), keep)
            return self.worse(sum(an[-n:]) / n, sum(ao[-n:]) / n, keep)
        return self.worse(self.mark(new_key, t), self.mark(old_key, t), keep)

    def enough(self, key: str, t: float) -> bool:
        """The new arm has evidence enough for a verdict: two whole attempts, or 15 s of rated play with readings."""
        a = self.arms.get(key)
        if a is None:
            return False
        if self.mode() == "attempt":
            return len(a["atts"]) >= 2
        return a["n"] >= 2 and self.secs(key, t) >= 15.0

    def best(self, t: float, exclude=()):
        marks = {k: self.mark(k, t) for k in self.arms if k not in exclude}
        marks = {k: m for k, m in marks.items() if m is not None}
        return max(marks, key=marks.get) if marks else None

    def record_run(self) -> bool:
        """Per-attempt games: the attempt in play is at or above every arm's best, so do not interrupt it."""
        if self.mode() != "attempt" or self.sign < 0 or not self.att_vals:
            return False
        cur = max(v for _, v in self.att_vals)
        bests = [max(a["atts"]) for a in self.arms.values() if a["atts"]]
        return bool(bests) and cur >= max(bests) and self.att_vals[-1][1] >= cur

    def report(self, t: float, label) -> str:
        """For the coach: each arm's measured result, best first."""
        rows = []
        for k in self.arms:
            m = self.mark(k, t)
            if m is None:
                continue
            if self.mode() == "attempt":
                txt = f"{'best attempts' if self.sign > 0 else 'finishing time'} {self.sign * m:g}"
            else:
                txt = f"+{m:.1f} score/min"
            rows.append((m, f"{label(k)}{' (playing now)' if k == self.key else ''}: {txt} in {self.secs(k, t):.0f} s"))
        rows.sort(key=lambda r: -r[0])
        return "; ".join(r for _, r in rows[:6])
