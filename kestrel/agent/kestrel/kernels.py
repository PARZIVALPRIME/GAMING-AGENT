"""Closed-loop controllers that play from pixels at every grid point (5 Hz), with no model call.

Three sources, one interface (`Controller.step(S) -> DSL command or ''`):
  * FieldKernel   - a built-in, parameterized one-step-lookahead controller. The coach (or the brief)
                    only BINDS it: which colour is the player, what attracts, what repels, which keys.
                    Binding a tested controller is a much easier job for a model than writing one.
  * CycleKernel / ClickKernel - two more bindable kernels (key cycles; click what matches).
  * CodeController - a controller the coach wrote (AutoPILOT-style), run in a restricted sandbox.

`S` is the view they all share. Positions are on the 0..999 grid of the game area; velocities in
grid units per frame (50 ms). `S.lead_frames` is how far ahead to predict: the frames between the
picture we decide on and the frame our reply can first take effect (measured from obs.last_action).
"""
from __future__ import annotations

import ast
import builtins
import math
import random
import sys
import time

import numpy as np

from . import vis
from .merge import MergeKernel

DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


class S:
    """What a controller sees at one grid point."""

    def __init__(self):
        self.mem: dict = {}
        self.t = 0.0
        self.lead_frames = 5
        self.view = self.first = None
        self.span = 3                     # frames between `first` and `view`
        self.held: list[str] = []
        self.eff_dir = (0.0, 0.0)         # movement direction that was in force while these frames ran
        self.cur_dir = (0.0, 0.0)         # movement direction in force from now until our reply lands
        self.cur_frames = None            # ... for this many frames (None: until replaced)
        self._cache: dict = {}
        self._agency: dict = {}           # (colour name, size bucket) -> agreement score
        self._me_xy = None                # the tracked player: position, pixels, largest box seen
        self._me_n = 0.0
        self._me_wh = (0, 0)
        self._me_home = None              # where it was first found (it reappears there after a restart)
        self._me_ghost = 0
        self.me_hint = (0.0, 0.0)         # displacement a controller expects before the next look

    # -- per step ---------------------------------------------------------------
    def update(self, view, first, span, t, held, eff_dir, lead_frames, cur_dir=(0.0, 0.0), cur_frames=None):
        self.view, self.first, self.span, self.t = view, first, max(1, span), t
        self.held, self.eff_dir, self.lead_frames = held, eff_dir, lead_frames
        self.cur_dir, self.cur_frames = cur_dir, cur_frames
        self._cache = {}
        self._learn_agency()

    @property
    def bg(self):
        if "bg" not in self._cache:
            self._cache["bg"] = vis.background(self.view)[0]
        return self._cache["bg"]

    def _layers(self, which):
        """(colour-word index map, not-background mask) of the current (1) or the earlier (0) frame."""
        key = ("L", which)
        if key not in self._cache:
            a = self.view if which else self.first
            self._cache[key] = (vis.name_index(a), vis.not_background(a, self.bg, 30))
        return self._cache[key]

    def _mask(self, spec, tol, which):
        a = self.view if which else self.first
        if isinstance(spec, str):
            name = vis.ALIASES.get(spec.strip().lower(), spec.strip().lower())
            idx, fg = self._layers(which)
            if name not in vis.NAME_ID:
                return np.zeros(a.shape[:2], bool)
            return (idx == vis.NAME_ID[name]) & fg
        return vis.rgb_mask(a, spec, tol)

    # -- finding things -----------------------------------------------------------
    def find(self, spec, tol=40, min_px=3):
        """Blobs of a colour (a word like 'orange' or an (r, g, b) triple), largest first, with velocity.
        Background-coloured pixels never count."""
        key = ("f", str(spec), tol, min_px)
        if key not in self._cache:
            now = vis.blobs(self._mask(spec, tol, 1), self.view, min_px=min_px)
            if self.first is not None and now:
                vis.link(vis.blobs(self._mask(spec, tol, 0), self.first, min_px=min_px), now, self.span)
            self._cache[key] = now
        return list(self._cache[key])

    def things(self, min_px=4):
        """Every blob that is not background, by colour word, largest first, with velocity."""
        key = ("t", min_px)
        if key not in self._cache:
            idx, fg = self._layers(1)
            cnt = np.bincount(idx[fg], minlength=len(vis.NAMES))
            out = []
            for i in np.argsort(-cnt)[:8]:
                if cnt[i] >= min_px:
                    out += self.find(vis.NAMES[i], min_px=min_px)[:14]
            out.sort(key=lambda b: -b.n)
            self._cache[key] = out
        return list(self._cache[key])

    def moving(self, min_px=3):
        """Blobs of pixels that changed over the last few frames."""
        if self.first is None:
            return []
        key = ("m", min_px)
        if key not in self._cache:
            d = (np.abs(self.view.astype(np.int16) - self.first.astype(np.int16)) > 30).any(-1)
            self._cache[key] = vis.blobs(d, self.view, min_px=min_px, dilate=True)
        return list(self._cache[key])

    def me(self):
        """The player, tracked by where it can be rather than by what it looks like: sprites change colour
        (health bars, hit flashes), but they cannot jump. Found first by agency (it moved the way the keys
        said) or seeded by a controller (seed_me); then the nearest plausible blob to the expected position;
        if none, the expected position itself for a couple of seconds (blob.name == 'ghost')."""
        if "me" in self._cache:
            return self._cache["me"]
        out = None
        if self._me_xy is None and self._me_home is not None:
            near = [b for b in self.things() if math.hypot(b.x - self._me_home[0], b.y - self._me_home[1]) < 90
                    and 0.3 * self._me_n <= b.n <= 3 * self._me_n]
            if near:
                self._me_xy = (near[0].x, near[0].y)
        if self._me_xy is not None:
            ex, ey = self._me_xy[0] + self.me_hint[0], self._me_xy[1] + self.me_hint[1]
            gate = 110.0 + 0.5 * math.hypot(*self.me_hint)
            cands = [b for b in self.things() if math.hypot(b.x - ex, b.y - ey) < gate
                     and 0.2 * self._me_n <= b.n <= 4 * self._me_n and b.w < 400 and b.h < 400]
            if cands:
                b = min(cands, key=lambda b: math.hypot(b.x - ex, b.y - ey))
                self._me_ghost = 0
                self._me_n = 0.9 * self._me_n + 0.1 * b.n if b.n < self._me_n else float(b.n)
                self._me_wh = tuple(w + (0.15 if d > w else 0.03) * (d - w) for w, d in zip(self._me_wh, (b.w, b.h)))
                out = vis.Blob(b.x, b.y, int(self._me_wh[0]), int(self._me_wh[1]), b.n, b.rgb)
                out.vx, out.vy = b.vx, b.vy
                self._me_xy = (b.x, b.y)
            else:
                self._me_ghost += 1
                if self._me_ghost > 10:
                    self._me_xy = None
                else:
                    self._me_xy = (min(999.0, max(0.0, ex)), min(999.0, max(0.0, ey)))
                    out = vis.Blob(int(self._me_xy[0]), int(self._me_xy[1]), int(self._me_wh[0]), int(self._me_wh[1]),
                                   int(self._me_n))
                    out.name = "ghost"
        self.me_hint = (0.0, 0.0)
        self._cache["me"] = out
        return out

    def seed_me(self, blob):
        """A controller that knows the player (by colour, say) starts the tracker there."""
        if self._me_xy is None and blob is not None:
            self._me_xy, self._me_n, self._me_wh = (blob.x, blob.y), float(blob.n), (blob.w, blob.h)
            self._me_home = self._me_home or self._me_xy
            self._me_ghost = 0

    def lose_me(self):
        """The scene changed (a new attempt, a menu): look for the player again, first where it started."""
        self._me_xy = None
        self._cache.pop("me", None)

    def _learn_agency(self):
        """Find the player: the one thing that moved the way the keys in force said. The frames in hand ran
        under the reply before last (a reply acts from the grid point its observation shows), hence eff_dir,
        not the latest keys. If several things moved that way at once it is the camera, not the player."""
        ux, uy = self.eff_dir
        if (ux, uy) == (0.0, 0.0) or self.first is None or self._me_xy is not None:
            return
        agreeing = []
        for b in self.things()[:30]:
            sp = math.hypot(b.vx, b.vy)
            if sp < 0.8 or b.w > 400 or b.h > 400:
                continue
            if (b.vx * ux + b.vy * uy) / sp > 0.85:
                agreeing.append(b)
        if len(agreeing) != 1:
            return
        b = agreeing[0]
        k = _akey(b)
        self._agency[k] = self._agency.get(k, 0.0) + 1.0
        if self._agency[k] >= 2.0:                        # twice the same kind of thing: that is the player
            self._me_xy, self._me_n, self._me_wh = (b.x, b.y), float(b.n), (b.w, b.h)
            self._me_home = self._me_home or self._me_xy
            self._me_ghost = 0

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _xy(a):
        return (a.x, a.y) if hasattr(a, "x") else (a[0], a[1])

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        if y is None:
            x, y = self._xy(x)
        return min(blobs, key=lambda b: math.hypot(b.x - x, b.y - y)) if blobs else None

    def lead(self, blob, seconds=None):
        """Where a blob will be when our reply can act (or `seconds` from now)."""
        n = self.lead_frames if seconds is None else seconds * 20.0
        return (int(min(999, max(0, blob.x + blob.vx * n))), int(min(999, max(0, blob.y + blob.vy * n))))

    def pixel(self, x, y):
        h, w = self.view.shape[:2]
        return tuple(int(v) for v in self.view[min(h - 1, max(0, int(y * h / 1000))), min(w - 1, max(0, int(x * w / 1000)))])

    def share(self, spec, x0, y0, x1, y1, tol=40):
        """Share (0..1) of a box covered by a colour."""
        h, w = self.view.shape[:2]
        m = self._mask(spec, tol, 1)[max(0, int(y0 * h / 1000)):max(1, int(y1 * h / 1000)),
                                     max(0, int(x0 * w / 1000)):max(1, int(x1 * w / 1000))]
        return float(m.mean()) if m.size else 0.0

    def col(self, spec, y0=0, y1=1000, tol=40):
        """Mean x of a colour inside a horizontal band (None when absent): where a track or line is."""
        h, w = self.view.shape[:2]
        m = self._mask(spec, tol, 1)[max(0, int(y0 * h / 1000)):max(1, int(y1 * h / 1000))]
        if not m.any():
            return None
        return float(np.nonzero(m)[1].mean() + 0.5) * 1000.0 / w


def _akey(b):
    return (b.name, int(math.log2(max(1, b.n))))


# ---------------------------------------------------------------------------------------------
class Controller:
    name = "controller"
    source = ""

    def step(self, s: S) -> str:      # '' = keep the current input
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class FieldKernel(Controller):
    """Model-predictive control on a tiny world model, solved exactly by dynamic programming.

    World model (learned from the frames, no game knowledge): every thing keeps its velocity; the player
    moves `speed` grid units per frame along the keys held. Each grid point the kernel builds a cost volume
    over (time, y, x) for the next ~1.8 s - touching a `bad` thing costs, touching a `good` thing pays, being
    off the `path` costs - and runs value iteration backwards through it. The first four frames of the best
    route are sent as a frame-exact program (the harness schedules steps on frames), so the player can move
    for one frame and stop: finer than the 200 ms decision grid.

    params: player (colour or None: use agency), good, bad, foe (lists of colours), path (colour),
    keys {left,right,up,down}, aim (pointer on the nearest foe, leading it), fire ('mouse' | key | None),
    keep (distance to hold from foes), w_bad, w_good, w_path (cost weights)."""
    name = "field"
    HORIZON = 36                                         # frames planned ahead

    def __init__(self, params: dict, cfg: dict):
        p = dict(params or {})
        self.p = p
        self.keys = {k: v for k, v in (p.get("keys") or {}).items() if k in DIRS and v}
        self.player = p.get("player")
        self.good, self.bad, self.foe = (_as_list(p.get(k)) for k in ("good", "bad", "foe"))
        self.path = p.get("path")
        self.aim, self.fire, self.keep = bool(p.get("aim")), p.get("fire"), float(p.get("keep") or 0)
        self.w_bad, self.w_good, self.w_path = (float(p.get(k) or d) for k, d in
                                                (("w_bad", 5.0), ("w_good", 2.0), ("w_path", 1.0)))
        self.speed = float(p.get("speed") or 14.0)       # grid units per frame; learned as we move
        self.use_lead = cfg.get("use_lead", True)
        self.slack, self.noise = 1.5, 0.0                # timing slack (frames) and cost noise; see vary()
        self._noise_rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.plan: list[tuple[int, int]] = []            # per-frame moves of the program sent last
        self.plan_t = -1.0
        self.lost = 0

    def describe(self):
        return f"field {self.p}"

    def vary(self, rng):
        """After a replay the same decisions would end the same way: change how careful the planner is and
        break its ties differently."""
        self.slack = rng.choice([0.5, 1.0, 2.0, 2.5, 3.0])
        self.noise = 0.15

    def _player(self, s: S):
        if self.player and s._me_xy is None:
            cands = [b for b in s.find(self.player) if b.w < 400 and b.h < 400]
            if cands:
                s.seed_me(cands[0])                       # the largest thing of the player's colour
        return s.me()

    def step(self, s: S) -> str:
        pl = self._player(s)
        fresh = abs(s.t - self.plan_t - 0.2) < 0.15      # our last program is the one in force
        plan = self.plan if fresh else []
        self.plan_t = s.t
        foes = [b for c in self.foe for b in s.find(c)]
        if not self.foe and (self.aim or self.fire == "mouse"):
            # nothing named to shoot: shoot what moves (and is not us)
            ref = s._me_xy or (-999, -999)
            foes = [b for b in s.things() if math.hypot(b.vx, b.vy) > 0.6 and b.w < 300
                    and math.hypot(b.x - ref[0], b.y - ref[1]) > 60][:12]
        if pl is None:
            self.lost += 1
            origin = s.mem.get("p_xy", (500, 500))
        else:
            self.lost = 0
            origin = (pl.x, pl.y)
            s.mem["p_xy"] = origin
            sp = math.hypot(pl.vx, pl.vy)
            if s.eff_dir != (0.0, 0.0) and s.mem.get("steady") and sp > 1.5:
                self.speed = 0.7 * self.speed + 0.3 * min(60.0, sp)
        tgt = min(foes, key=lambda b: math.hypot(b.x - origin[0], b.y - origin[1])) if foes else None
        tail = ""
        if self.fire == "mouse" or self.aim:
            if tgt is not None:
                ax, ay = s.lead(tgt) if self.use_lead else (tgt.x, tgt.y)
            else:
                ax, ay = s.mem.get("aim_xy", (500, 400))
            s.mem["aim_xy"] = (ax, ay)
            tail = f"+Mouse {ax} {ay}"
        fire_key = self.fire if self.fire and self.fire != "mouse" else None
        if pl is None:
            # cannot see the player: wiggle so that agency shows it, keep firing
            order = list(self.keys.values())
            keys = [order[(self.lost // 3) % len(order)]] if order else []
            s.mem["steady"] = bool(keys)
            self.plan = []
            if fire_key:
                keys.append(fire_key)
            return ("hold " + "+".join(keys) + tail) if (keys or tail) else ""
        bad = [b for c in self.bad for b in s.find(c) if s.dist(b, pl) > 1]
        good = [b for c in self.good for b in s.find(c) if s.dist(b, pl) > max(pl.w, pl.h) * 0.4]
        if self.path is not None:
            px = s.col(self.path, max(0, pl.y - 300), min(1000, pl.y + 80))
            if px is not None:
                s.mem["path_x"] = px
        moves = self._solve(s, pl, bad, good, s.mem.get("path_x"), tgt, bool(tail), plan)
        self.plan = moves
        s.mem["steady"] = len(set(moves[:4])) == 1 and moves[0] != (0, 0)
        return self._program(moves[:4], fire_key, tail)

    # -- the planner ---------------------------------------------------------------
    def _solve(self, s, pl, bad, good, path_x, tgt, aimed, plan):
        lag = max(0, s.lead_frames - 1) if self.use_lead else 0
        sp = max(2.0, self.speed)
        k = 1 if sp >= 8 else int(math.ceil(8.0 / sp))    # frames per planning step
        can_h, can_v = ("left" in self.keys or "right" in self.keys), ("up" in self.keys or "down" in self.keys)
        if can_h and can_v:
            k = max(k, 2)                                 # a plane costs more than a line: plan in 100 ms steps
        cell = sp * k
        # where the player is when the reply lands: the program in force runs until then
        x0, y0 = float(pl.x), float(pl.y)
        for f in range(lag):
            mv = plan[f] if f < len(plan) else (plan[-1] if plan and len(plan) > 4 else (0, 0))
            n = math.hypot(*mv) or 1.0
            x0 += mv[0] / n * sp
            y0 += mv[1] / n * sp
        hw, hh = pl.w / 2.0, pl.h / 2.0
        x0, y0 = min(1000 - hw, max(hw, x0)), min(1000 - hh, max(hh, y0))
        s.me_hint = (x0 - pl.x, y0 - pl.y)               # where the tracker should look next time
        il = min(24, int((x0 - hw) // cell)) if can_h else 0
        ir = min(24, int((1000 - hw - x0) // cell)) if can_h else 0
        iu = min(24, int((y0 - hh) // cell)) if can_v else 0
        idn = min(24, int((1000 - hh - y0) // cell)) if can_v else 0
        xs = x0 + (np.arange(-il, ir + 1) * cell).astype(np.float32)
        ys = y0 + (np.arange(-iu, idn + 1) * cell).astype(np.float32)
        T = max(4, min(40, int(math.ceil(self.HORIZON / k))))
        fr = lag + (np.arange(T, dtype=np.float32) + 1) * k   # absolute frame of each planning step
        C = np.zeros((T, len(ys), len(xs)), np.float32)

        def box(b, margin, slack=None):
            slack = self.slack if slack is None else slack
            # `slack` frames of timing error either way: a fast thing is treated as that much longer
            bx, by = b.x + b.vx * fr, b.y + b.vy * fr
            mx = np.abs(xs[None, :] - bx[:, None]) < (b.w / 2.0 + hw + margin + slack * abs(b.vx))
            my = np.abs(ys[None, :] - by[:, None]) < (b.h / 2.0 + hh + margin + slack * abs(b.vy))
            return my[:, :, None] & mx[:, None, :]

        bad = sorted(bad, key=lambda b: math.hypot(b.x - x0, b.y - y0))[:16]   # the nearest matter; bounds the time
        for b in bad:
            C += self.w_bad * 0.75 * box(b, 4.0) + self.w_bad * 0.25 * box(b, 14.0)
        for b in good[:12]:
            C -= self.w_good * box(b, -2.0, 0.0)
        if self.noise:
            C += (self._noise_rng.random((1, len(ys), len(xs))) * self.noise).astype(np.float32)
        if path_x is not None:
            off = np.abs(xs - path_x)
            C += (self.w_path * (off > max(4.0, hw - 4.0)) + 0.002 * off)[None, None, :]
        if tgt is not None:
            tx, ty = tgt.x + tgt.vx * fr, tgt.y + tgt.vy * fr
            dxm, dym = np.abs(xs[None, :] - tx[:, None]), np.abs(ys[None, :] - ty[:, None])
            if self.keep > 0:
                C += 0.004 * np.abs(np.hypot(dxm[:, None, :], dym[:, :, None]) - self.keep)
            elif not aimed:                               # no pointer: line the shot up on the free axis
                C += 0.004 * (dxm[:, None, :] if can_h else dym[:, :, None])
        acts = [(0, 0)]
        acts += [(-1, 0)] * ("left" in self.keys) + [(1, 0)] * ("right" in self.keys)
        acts += [(0, -1)] * ("up" in self.keys) + [(0, 1)] * ("down" in self.keys)
        if can_h and can_v:
            acts += [(dx, dy) for dx in (-1, 1) for dy in (-1, 1)
                     if (("left" in self.keys) if dx < 0 else ("right" in self.keys))
                     and (("up" in self.keys) if dy < 0 else ("down" in self.keys))]
        ny, nx = len(ys), len(xs)

        def shifted(N, dx, dy):                           # value of the cell reached by (dx, dy); walls stop
            out = N
            if dx:
                out = np.concatenate([out[:, 1:], out[:, -1:]], 1) if dx > 0 else np.concatenate([out[:, :1], out[:, :-1]], 1)
            if dy:
                out = np.concatenate([out[1:], out[-1:]], 0) if dy > 0 else np.concatenate([out[:1], out[:-1]], 0)
            return out

        V = np.zeros((ny, nx), np.float32)
        Ns = [None] * T
        for t in range(T - 1, -1, -1):
            N = C[t] + V
            Ns[t] = N
            V = np.minimum.reduce([shifted(N, dx, dy) + (0.0 if (dx, dy) == (0, 0) else 0.01) for dx, dy in acts])
        # read the route off for the first frames
        iy, ix, moves = iu, il, []
        for t in range(min(T, int(math.ceil(8 / k)))):
            best, bc = (0, 0), None
            for dx, dy in acts:
                jx, jy = min(nx - 1, max(0, ix + dx)), min(ny - 1, max(0, iy + dy))
                c = float(Ns[t][jy, jx]) + (0.0 if (dx, dy) == (0, 0) else 0.01)
                if bc is None or c < bc - 1e-6:
                    best, bc = (dx, dy), c
            ix, iy = min(nx - 1, max(0, ix + best[0])), min(ny - 1, max(0, iy + best[1]))
            moves += [best] * k
        return moves

    def _program(self, moves, fire_key, tail) -> str:
        """Per-frame moves -> a frame-exact program; the last move stays held if it is a move."""
        segs = []
        for mv in moves:
            if segs and segs[-1][0] == mv:
                segs[-1][1] += 1
            else:
                segs.append([mv, 1])
        parts = []
        for i, (mv, n) in enumerate(segs):
            keys = [self.keys[d] for d, (vx, vy) in DIRS.items()
                    if d in self.keys and ((vx and vx == mv[0]) or (vy and vy == mv[1]))]
            if fire_key:
                keys.append(fire_key)
            last = i == len(segs) - 1
            if not keys and not tail:
                parts.append(f"wait {n * 50}")
            elif last:
                parts.append("hold " + "+".join(keys) + tail)
            else:
                parts.append("hold " + "+".join(keys) + tail + f" {n * 50}")
        return "; ".join(parts)


class CycleKernel(Controller):
    """Tap keys in a fixed cycle (2048-like merge games, rhythmless mashers): params keys [..], every_ms."""
    name = "cycle"

    def __init__(self, params: dict, cfg: dict):
        self.keys = [k for k in _as_list((params or {}).get("keys")) if isinstance(k, str)] or ["ArrowDown", "ArrowLeft"]
        self.i = 0
        self.p = params

    def describe(self):
        return f"cycle {self.keys}"

    def step(self, s: S) -> str:
        k = self.keys[self.i % len(self.keys)]
        self.i += 1
        return f"tap {k}"


class ClickKernel(Controller):
    """Click the nearest/biggest thing of the target colours, leading it (aim trainers, whack-a-mole,
    clickers): params targets [...], avoid [...], rate (clicks per reply)."""
    name = "click"

    def __init__(self, params: dict, cfg: dict):
        p = params or {}
        self.p = p
        self.targets, self.avoid = _as_list(p.get("targets")), _as_list(p.get("avoid"))
        self.rate = int(p.get("rate") or 1)
        self.use_lead = cfg.get("use_lead", True)

    def describe(self):
        return f"click {self.p}"

    def step(self, s: S) -> str:
        cands = [b for c in self.targets for b in s.find(c)] if self.targets else s.moving()
        bad = [b for c in self.avoid for b in s.find(c)]
        cands = [b for b in cands if b.w < 600 and not any(s.dist(b, x) < 30 for x in bad)]
        if not cands:
            return ""
        b = cands[0]
        x, y = s.lead(b) if self.use_lead else (b.x, b.y)
        return f"clicks {x} {y} {self.rate}" if self.rate > 1 else f"click {x} {y}"


KERNELS = {"field": FieldKernel, "cycle": CycleKernel, "click": ClickKernel, "merge": MergeKernel}


def _as_list(v):
    if v is None or v == "":
        return []
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v) and len(v) == 3:
        return [tuple(int(x) for x in v)]                 # one rgb triple
    if isinstance(v, (list, tuple)):
        return [tuple(int(c) for c in x) if isinstance(x, (list, tuple)) else x for x in v]
    return [v]


def make_kernel(spec: dict, cfg: dict) -> Controller:
    kind = str((spec or {}).get("type", "field")).lower()
    if kind not in KERNELS:
        raise ValueError(f"unknown kernel {kind!r}; kernels: {', '.join(KERNELS)}")
    return KERNELS[kind](spec, cfg)


# ---------------------------------------------------------------------------------------------
# Coach-written code, sandboxed: no imports, no attribute access to dunders, a line budget per call.
_SAFE = {k: getattr(builtins, k) for k in (
    "abs", "min", "max", "len", "range", "sorted", "enumerate", "zip", "int", "float", "round", "sum", "any",
    "all", "list", "dict", "tuple", "set", "bool", "str", "isinstance", "reversed", "map", "filter", "divmod",
    "pow", "next", "iter", "Exception", "ValueError", "IndexError", "KeyError", "ZeroDivisionError", "TypeError")}
_SAFE["print"] = lambda *a, **k: None
_BAD_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom,
              ast.Global, ast.Nonlocal, ast.ClassDef, ast.With, ast.AsyncWith, ast.AsyncFor, ast.Try, ast.Lambda)
if hasattr(ast, "TryStar"):
    _BAD_NODES += (ast.TryStar,)
_BAD_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr", "setattr",
              "delattr", "type", "object", "super", "dir", "__import__", "breakpoint", "exit", "quit"}
MAX_LINES = 20000
MAX_SRC = 4000


class _Budget(Exception):
    pass


def compile_code(src: str):
    """Source of `def control(s): ...` -> callable. Raises ValueError with a message the coach can act on."""
    src = src.strip()
    if len(src) > MAX_SRC:
        raise ValueError(f"controller too long ({len(src)} chars; limit {MAX_SRC})")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise ValueError(f"syntax error line {e.lineno}: {e.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            raise ValueError(f"{type(node).__name__} is not allowed in a controller")
        if isinstance(node, ast.Name) and node.id in _BAD_NAMES:
            raise ValueError(f"{node.id} is not allowed in a controller")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("attributes starting with _ are not allowed")
    env = {"__builtins__": _SAFE, "math": math, "random": random.Random(0)}
    exec(compile(tree, "<controller>", "exec"), env)      # noqa: S102 - restricted above
    fn = env.get("control")
    if not callable(fn):
        raise ValueError("define def control(s): returning one line of commands")
    return fn


def _limited(fn, arg):
    count = [0]

    def tracer(frame, event, a):
        if frame.f_code.co_filename == "<controller>":
            count[0] += 1
            if count[0] > MAX_LINES:
                raise _Budget()
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(arg)
    finally:
        sys.settrace(old)


class CodeController(Controller):
    name = "code"

    def __init__(self, src: str):
        self.source = src
        self.fn = compile_code(src)
        self.errors = 0
        self.last_error = ""
        self.slow = 0

    def describe(self):
        return "code"

    def step(self, s: S) -> str:
        t0 = time.perf_counter()
        try:
            out = _limited(self.fn, s)
        except _Budget:
            self.errors += 1
            self.last_error = "too slow: more than 20000 lines in one call (no big loops over pixels)"
            return ""
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            return ""
        if time.perf_counter() - t0 > 0.06:
            self.slow += 1
        return out if isinstance(out, str) else ""
