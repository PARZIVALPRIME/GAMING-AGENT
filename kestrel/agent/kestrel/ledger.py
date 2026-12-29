"""The ledger (cfg use_ledger, default off): one trusted progress signal, and one rule for who plays.

Why. The score is the only feedback that says whether play works, and Kestrel had four separate rules that
acted on it (score-rate tournament, controller hold, kernel trial, 45 s contest), each with its own filter.
Measured in logs/lab6-v13.log:
  * line 405: a T-Rex kernel was credited with "gained 600155 in 45s" while the readings were 14-205. The
    sensor's reply held two numbers (best score, current score); coach.read_number removes spaces, so
    "600 155" became 600155, and two such readings in a row confirmed each other (core._poll_sensor).
  * lines 607-621: 2048 was restarted 10 times after its first game over (raw 1044 against about 5400).
  * "coach replies 18, with new CODE 16" (line 1128): the newest controller always plays, so no controller
    is ever played long enough to be measured, let alone kept.

What this module does (no model call, no pixels, a few microseconds per step):
  candidates(text)  every number a score reading could mean, most likely first; never glues two numbers.
  ScoreTrack        accepts the candidate that continues the series; a jump or a fall needs the next reading
                    to confirm it; a number that stands still next to one that moves is not the score. It
                    reports gains (rises only, each seen twice), resets, the best value and time since a gain.
  Ledger            who played which time slice and what the score gained meanwhile; decide() is the one
                    rule: measure a challenger for one slice, keep it only if it gains clearly more, give
                    trials less time once challengers keep losing, never interrupt a record run that is still
                    climbing (in games whose score falls back at a game over), commit to the best arm at the end.

core.py uses it behind cfg use_ledger (see KestrelAgent._ledger_*). Unit checks: runs/check_ledger.py.
"""
from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"(?P<clock>\d+:\d{2}(?::\d{2})?)|(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
                    r"(?:\s?(?P<suf>[kKmMbB])(?![A-Za-z]))?")
_NOT_NOW = re.compile(r"(?:\b(?:hi|high|hi-?score|high-?score|best|top|record|max|goal|target)\b[\s:=.\-]*|/\s*)$",
                      re.I)
_MULT = {"k": 1e3, "m": 1e6, "b": 1e9}


def candidates(text) -> list[float]:
    """Every value a score reading could mean, most likely first ([] when it holds no number).

    '1,250' [1250]; '$350' [350]; '**1250**' [1250]; '~1200' [1200]; '1.2K' [1200]; '3M' [3e6];
    '1:23' [83] (a clock, in seconds); '1250/2000' [1250, 2000] (the part after '/' is a target);
    '12m' and '12 m' [12, 12e6] (metres or minutes far more often than millions: the series decides);
    'HI 600 155' [155, 600] (a number after HI/BEST/... is not the current one);
    '600 155' [600, 155] (two numbers are never glued into one: the series decides which is the score;
    a score written '1 250' is then followed as 250, whose rises are the score's rises)."""
    s = str(text or "").replace(" ", " ")
    s = re.sub(r"[*_`~$€£≈]", "", s).strip()
    now, later = [], []
    for m in _TOKEN.finditer(s):
        before = s[:m.start()]
        if m.group("clock"):
            parts = [int(p) for p in m.group("clock").split(":")]
            vals = [float(parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3
                    else float(parts[0] * 60 + parts[1])]
        else:
            v = float(m.group("num").replace(",", "") + (m.group("frac") or ""))
            if before.endswith("-") and not re.search(r"[\w)]\s*-$", before):
                v = -v
            suf = m.group("suf")
            if not suf:
                vals = [v]
            elif suf == "m" and not m.group("frac"):
                vals = [v, v * 1e6]                      # "12m": 12 first, 12 million as the alternative
            else:
                vals = [v * _MULT[suf.lower()]]
        (later if _NOT_NOW.search(before) else now).extend(vals)
    seen, uniq = set(), []
    for v in now + later:
        if math.isfinite(v) and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq[:6]


class ScoreTrack:
    """A trusted score series from noisy readings (each reading: a list of candidates, most likely first)."""

    KEEP = 400

    def __init__(self):
        self.clear()

    def clear(self):
        self.vals: list[tuple[float, float]] = []       # accepted readings (t, value)
        self.events: list[tuple[float, float]] = []     # (t, rise): rises of the level seen twice in a row
        self.resets: list[float] = []                   # when the score fell back (a new attempt)
        self.pending = None                             # (t, candidates): waits for the next reading
        self.conf = None                                # the level seen twice in a row
        self.best = None                                # the highest such level
        self.varied = False
        self.rejected = 0
        self.last_gain_t = -1e9
        self._records: list[tuple[float, float]] = []
        self._seg_t = -1e9                              # when the current attempt's series began
        self._wait = 0                                  # readings with several numbers of which none has moved yet
        self._shadow = None                             # the other numbers of the last reading
        self._shadow_n = 0                              # readings in a row: ours stood still, another one rose

    # -- reading ------------------------------------------------------------------------------------------
    @property
    def value(self):
        return self.vals[-1][1] if self.vals else None

    def _median(self):
        recent = sorted(v for t, v in self.vals[-3:] if t >= self._seg_t) or [self.vals[-1][1]]
        return recent[len(recent) // 2]

    @staticmethod
    def _plausible(m: float, v: float) -> bool:
        """v can follow a series whose recent median is m: no more than a few times higher, not far lower."""
        return 0.5 * m - 3.0 <= v <= 4.0 * m + 60.0

    @staticmethod
    def _continues(p: float, c: float) -> bool:
        """c confirms p: the same level, a little later (a digit too many or too few is 10 times off)."""
        return 0.7 * p - 2.0 <= c <= 2.0 * p + 5.0

    def add(self, t: float, cands) -> float | None:
        """One reading. Returns the accepted value, or None while it waits to be confirmed (or was dropped)."""
        cands = [float(c) for c in (cands or []) if c is not None and math.isfinite(float(c))]
        if not cands:
            return None
        if self.vals:
            m, last = self._median(), self.vals[-1][1]
            ok = [c for c in cands if self._plausible(m, c)]
            if ok:
                self.pending, self._wait = None, 0
                v = min(ok, key=lambda c: abs(c - last))
                others = [c for c in cands if c != v]
                if v == last and others and self._shadow:
                    # ours stands still while another number in the box keeps rising: that one is the live
                    # score, ours was a best score or a counter (it appeared, or became plausible, at a reset)
                    riser = next((c for c in others for p in self._shadow if c > p and self._continues(p, c)), None)
                    self._shadow_n = self._shadow_n + 1 if riser is not None else 0
                    if self._shadow_n >= 2:
                        return self._switch(t, riser)
                else:
                    self._shadow_n = 0
                self._shadow = others or None
                return self._accept(t, v)
        if self.pending is not None:
            pt, pc = self.pending
            pairs = [(p, c) for c in cands for p in pc if self._continues(p, c)]
            moved = [pair for pair in pairs if pair[0] != pair[1]]
            # of several numbers in the box the one that moved is the live score; while none has, wait (twice)
            if pairs and (moved or len(cands) == 1 or self._wait >= 2):
                p, c = (moved or pairs)[0]
                reset = bool(self.vals) and p < 0.5 * self._median() - 3.0
                self.pending, self._wait = None, 0
                self._shadow, self._shadow_n = [x for x in cands if x != c] or None, 0
                self._accept(pt, p, reset=reset)
                return self._accept(t, c)
            if pairs:
                self._wait += 1
            else:
                self.rejected += 1                       # the reading before this one stays unconfirmed
                self._wait = 0
        self.pending = (t, cands)
        return None

    def _switch(self, t: float, v: float) -> float:
        """The series followed a number that then stood still: take back what that run was credited with and
        follow `v`, the number that moved, as a new attempt."""
        still = self.vals[-1][1]
        i = len(self.vals)
        while i > 0 and self.vals[i - 1][1] == still:
            i -= 1
        t0 = self.vals[i][0]
        self.events = [e for e in self.events if e[0] < t0]
        self.last_gain_t = self.events[-1][0] if self.events else -1e9
        del self.vals[i:]
        self.conf = self.vals[-1][1] if self.vals else None
        self._records = [r for r in self._records if r[0] < t0]
        self.best = self._records[-1][1] if self._records else None
        self._shadow, self._shadow_n = None, 0
        return self._accept(t, v, reset=bool(self.vals))

    def _accept(self, t: float, v: float, reset: bool = False) -> float:
        prev = self.vals[-1][1] if self.vals else None
        if reset or prev is None:
            self.conf = v
            if reset:
                self.resets.append(t)
                self._seg_t = t
        else:
            conf = min(v, prev)                          # a level counts once it was seen twice in a row
            if conf > self.conf:
                # ... and is dated when it was first seen, so a slice is not credited with the last rise
                # of the slice before it
                at = self.vals[-1][0] if prev <= v else t
                self.events.append((at, conf - self.conf))
                self.last_gain_t = at
            self.conf = conf
            self.varied = self.varied or v != prev
        if self.best is None or self.conf > self.best:
            self.best = self.conf
            self._records.append((t, self.best))        # when each record was set (_switch may take one back)
        self.vals.append((t, v))
        del self.vals[:-self.KEEP], self.events[:-self.KEEP], self.resets[:-50], self._records[:-self.KEEP]
        return v

    # -- what the rest of the agent asks -------------------------------------------------------------------
    def trusted(self) -> bool:
        """Enough accepted readings, and the number has moved (a fixed number is not a score)."""
        return len(self.vals) >= 4 and self.varied

    def gain(self, t0: float, t1: float = float("inf")) -> float:
        """Score gained in (t0, t1]: rises only (a reset after a game over is not a loss)."""
        return sum(dv for t, dv in self.events if t0 < t <= t1)

    def since_gain(self, t: float) -> float:
        return t - self.last_gain_t

    def climbing(self, t: float, within_s: float = 20.0) -> bool:
        """A record run in progress: at (almost) the best level ever and still gaining."""
        return (self.best is not None and self.best > 0 and self.conf is not None
                and self.conf >= 0.98 * self.best and self.since_gain(t) < within_s)


class Ledger:
    """Who played which time slice, and what the trusted score gained meanwhile.

    An arm is one player: the key core._key_of gives a controller ('code:<crc>', 'kernel:<params>'), 'brief'
    for the brief-bound planner, 'none' for the fast model lane. `arms` may be shared with Game.arms, which the
    coach's CONTROLLERS line already prints."""

    def __init__(self, cfg: dict | None = None, arms: dict | None = None):
        c = cfg or {}
        self.slice_s = float(c.get("ledger_slice_s", 40.0))
        self.margin = float(c.get("ledger_margin", 1.25))
        self.commit_last_s = float(c.get("ledger_commit_last_s", 150.0))
        self.min_tenure_s = float(c.get("ledger_min_tenure_s", 40.0))
        self.stall_s = float(c.get("ledger_stall_s", 25.0))
        self.arms: dict[str, dict] = arms if arms is not None else {}
        self.cur = None                                 # {"key", "t0", "challenger"}
        self.lost_streak = 0                            # challengers in a row that clearly lost their slice
        self.rest_left = 0                              # slices the best arm plays before the next trial

    # -- slices -------------------------------------------------------------------------------------------
    def arm(self, key: str, ctl=None, origin: str = "", t: float = 0.0) -> dict:
        a = self.arms.setdefault(key, {"ctl": ctl, "origin": origin, "rates": [], "secs": 0.0, "since": t})
        a.setdefault("broken", False)
        if ctl is not None:
            a["ctl"], a["origin"] = ctl, origin
        return a

    def open(self, key: str, ctl, origin: str, t: float, challenger: bool = False):
        self.arm(key, ctl, origin, t)
        self.cur = {"key": key, "t0": t, "challenger": challenger}

    def close(self, t: float, track: ScoreTrack | None, trusted: bool):
        """End the slice in progress. Rated only when it lasted 10 s and the score is trusted."""
        cur, self.cur = self.cur, None
        if cur is None:
            return None
        dur = t - cur["t0"]
        arm = self.arms.get(cur["key"])
        if arm is None or dur < 10.0 or not trusted or track is None:
            return None
        rate = track.gain(cur["t0"], t) / dur * 60.0
        arm["rates"] = (arm["rates"] + [rate])[-4:]
        arm["secs"] += dur
        if cur["challenger"]:
            others = [self.rate(k) for k in self.arms if k != cur["key"] and self.rate(k) is not None]
            lost = bool(others) and max(others) > 0 and self.margin * rate < max(others)
            self.lost_streak = self.lost_streak + 1 if lost else 0
            # trials cost play: after 2 losers in a row the best arm plays 1 slice between trials, then 2, then 3
            # (half, a third, a quarter of the time on trial)
            self.rest_left = min(max(self.lost_streak - 1, 0), 3)
        elif self.rest_left > 0:
            self.rest_left -= 1
        return rate

    def rate(self, key: str):
        a = self.arms.get(key)
        if a is None or a.get("broken") or not a["rates"]:
            return None
        r = a["rates"][-3:]
        return sum(r) / len(r)

    def best(self):
        rated = {k: self.rate(k) for k in self.arms}
        rated = {k: v for k, v in rated.items() if v is not None}
        return max(rated, key=rated.get) if rated else None

    # -- the rule -----------------------------------------------------------------------------------------
    def decide(self, t: float, remaining: float, track: ScoreTrack | None, trusted: bool,
               has_challenger: bool) -> tuple[str, str, float | None]:
        """The one rule. Returns (what, why, rate of the slice just closed or None).

        While the slice in progress goes on, what is 'keep' and self.cur stays. Otherwise the slice has been
        closed and rated (self.cur is None) and the caller opens the next one for: 'keep' the same player,
        'challenger' the waiting controller, or the key of the arm to bring back."""
        cur = self.cur
        if cur is None:
            return "keep", "no slice", None
        age = t - cur["t0"]
        if not trusted or track is None:
            # no measurement: the only rule is a minimum tenure, so that nobody is replaced unmeasured
            # on every reply (lab 6: 16 new controllers in 18 coach replies)
            if has_challenger and age >= self.min_tenure_s:
                self.close(t, track, False)
                return "challenger", "no trusted score; the controller in play has had its tenure", None
            return "keep", "tenure", None
        trials_open = remaining > self.commit_last_s
        stalled = has_challenger and trials_open and age >= 15.0 and track.since_gain(t) >= self.stall_s
        if age < self.slice_s and not stalled:
            return "keep", "slice", None
        if track.resets and track.climbing(t):
            # where the score falls back at a game over, only the best run counts: the run that holds the
            # record is left alone while it gains (where the score never falls back, a trial costs no record)
            return "keep", "a record run still climbing", None
        key = cur["key"]
        mine = self.close(t, track, True)                # also counts a lost trial (lost_streak, rest_left)
        if mine is None:
            mine = 0.0
        best = self.best()
        best_rate = self.rate(best) if best is not None else None
        better = (best is not None and best != key and best_rate is not None and best_rate > 0
                  and best_rate > self.margin * mine)
        if not trials_open:
            return (best, "commit: the best measured arm plays to the end", mine) if better else ("keep", "commit", mine)
        if has_challenger:
            if stalled:
                return "challenger", f"no gain for {track.since_gain(t):.0f} s", mine
            if self.rest_left > 0:
                return (best, "the best arm plays between two trials", mine) if better else ("keep", "rest", mine)
            return "challenger", "its turn to be measured", mine
        if better:
            return best, f"{best_rate:.1f}/min against {mine:.1f}/min", mine
        return "keep", "nothing better measured", mine
