"""Rewind: replay search. The games are deterministic, a game over costs nothing, and only the best attempt counts.

So an attempt is a list of inputs that can be played again frame-exactly. Rewind records what its base arm did,
and after a death it replays the best attempt up to a little before the place it died, plays something else for
a short window (another arm's pattern, or nothing), and lets the base arm carry on. An attempt that lives longer
becomes the new best. A base arm that is nearly right is repaired where it fails, instead of being replaced.

It checks itself: while replaying, the screen must look as it did the first time. If it does not (the game draws
its random numbers differently in every attempt), Rewind switches itself off after two such replays and the
bandit never picks it again. It needs game overs that Kestrel's start step notices; where nobody dies, or the
game-over screen is not recognised, it simply plays its base arm.
"""
from __future__ import annotations

from gga.protocol import Action

from .arms import Arm, Motif

BACK = (4, 8, 14, 24, 40)            # grid points before the death at which the change starts (0.8 s ... 8 s)


class _K(Arm):
    """Kestrel's own action as a base."""
    name = "K"

    def reset(self, ctx):
        pass

    def act(self, ctx):
        return ctx.k_action


def _same(a: bytes, b: bytes) -> bool:
    if a == b:
        return True
    if len(a) != len(b) or not a:
        return False
    return sum(x != y for x, y in zip(a, b)) <= max(4, len(a) // 20)


class Rewind(Arm):
    name = "rewind"
    sticky = True                     # keeps its slot across game overs

    def __init__(self, arms, log=lambda *a: None):
        self.log = log
        self.makers = []
        for a in arms:
            if isinstance(a, Motif):
                self.makers.append((a.name, (lambda n=a.name, fn=a.fn: Motif(n, fn))))
            else:
                self.makers.append((a.name, (lambda a=a: a)))
        self.makers.append(("idle", lambda: Motif("idle", lambda f, c: ((), (), None))))
        self.base_arm = arms[0]
        self.disabled = False
        self.best = None              # {"acts": [...], "sigs": [...], "T": grid points survived}
        self.first_T = None
        self.improved = self.fails = self.broken = self.attempts = self.verified = 0
        self.live_only = True
        self.base = self.patch = None
        self.k = self.cut = self.win = 0
        self.desync = False

    def set_base(self, arm):          # None = Kestrel's own play
        self.base_arm = arm

    def _fresh(self, arm, ctx):
        if arm is None:
            return _K()
        a = Motif(arm.name, arm.fn) if isinstance(arm, Motif) else arm
        a.reset(ctx)
        return a

    def reset(self, ctx):             # a slot begins, possibly in the middle of an attempt: play live until the next start
        self.live_only = True
        self.base = self._fresh(self.base_arm, ctx)

    def attempt_start(self, ctx):
        self.live_only, self.desync = False, False
        self.k, self.origin = 0, ctx.obs.frame
        self.rec, self.rsig, self.cmp, self.miss = [], [], 0, 0
        self.base = self._fresh(self.base_arm, ctx)
        self.cut, self.win, self.patch = 0, 0, None
        if self.best is not None:
            n = len(self.makers)
            b = BACK[(self.fails // n) % len(BACK)]
            self.cut = max(0, self.best["T"] - b)
            self.win = b + 2
            name, make = self.makers[self.fails % n]
            self.patch = make()
            self.patch.reset(ctx)
            self.patch_name = name

    def act(self, ctx):
        if self.live_only or self.desync or self.base is None:
            if self.base is None:
                self.base = self._fresh(self.base_arm, ctx)
            return self.base.act(ctx)
        k = self.k
        if ctx.obs.frame is not None and self.origin is not None and ctx.obs.frame != self.origin + 4 * k:
            self.desync = True        # a grid point was missed: this attempt cannot be replayed or compared
            return self.base.act(ctx)
        self.rsig.append(ctx.sig)
        if k < self.cut and k < len(self.best["acts"]):
            a = self.best["acts"][k]
            a = None if a is None else Action(a.tool, a.params, {})
            if ctx.sig and self.best["sigs"][k]:
                self.cmp += 1
                self.miss += not _same(ctx.sig, self.best["sigs"][k])
        elif self.patch is not None and k < self.cut + self.win:
            if k == self.cut and isinstance(self.patch, Motif):
                self.patch.f0 = None
            a = self.patch.act(ctx)
        else:
            if k == self.cut + self.win and isinstance(self.base, Motif):
                self.base.f0 = None
            a = self.base.act(ctx)
        self.rec.append(a)
        self.k += 1
        return a

    def attempt_end(self, ctx, still_steps: int):
        if self.live_only:
            return
        self.live_only = True
        self.attempts += 1
        if self.desync:
            return
        T = max(0, self.k - still_steps)
        if self.cut > 0 and self.cmp >= 8:
            if self.miss / self.cmp > 0.35:
                self.broken += 1
                self.log(f"atlas: rewind: the replay did not look the same ({self.miss}/{self.cmp} screens differ)")
                if self.broken >= 2:
                    self.disabled = True
                    self.log("atlas: rewind: attempts of this game are not repeatable; switched off")
                return
            self.verified += 1
        if T < 5:
            return
        if self.best is None or T > self.best["T"] + 1:
            if self.best is not None:
                self.improved += 1
                self.fails = 0
                self.log(f"atlas: rewind: attempt lived {T * 0.2:.1f}s (was {self.best['T'] * 0.2:.1f}s) with "
                         f"{getattr(self, 'patch_name', '?')} from {self.cut * 0.2:.1f}s")
            self.best = {"acts": list(self.rec), "sigs": list(self.rsig), "T": T}
            if self.first_T is None:
                self.first_T = T
        else:
            self.fails += 1

    def status(self) -> str:
        if self.best is None:
            return f"no attempt, {self.attempts} tried"
        return (f"{self.first_T * 0.2:.0f}s->{self.best['T'] * 0.2:.0f}s improved={self.improved} attempts={self.attempts} "
                f"replays ok={self.verified} bad={self.broken}{' OFF' if self.disabled else ''}")
