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

# Switches for what changed after v7.1 (each one False restores the v7.1 behaviour); set from the agent's
# configuration by configure(). Module-level because S and the sandbox are built without a config.
# Module-wide switches, set from the configuration by configure(). The defaults here are cfg.py's.
OPTIONS = {"use_soft_sandbox": True, "use_tracker_fixes": True, "use_path_guard": True,
           "use_compound_agency": False, "use_probe_pulses": False, "use_colour_lock": False}


def configure(cfg: dict) -> None:
    for k in OPTIONS:
        if k in cfg:
            OPTIONS[k] = bool(cfg[k])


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
        self._me_names: set = set()       # the colour words of the player's parts, as far as seen
        self._me_votes: dict = {}         # colour word -> times a sizeable part of that colour moved with the player
        self._me_home_n = 0.0             # its pixel count where it was first found
        self._me_idle = 0                 # looks in a row in which keys were held and the tracked thing stood still
        self.me_hint = (0.0, 0.0)         # displacement a controller expects before the next look
        self.looks = None                 # objects.Looks when cfg use_objects

    def see(self, name):
        """The object the coach named in OBJECTS, found by its appearance now, or None."""
        return self.looks.see(name) if self.looks is not None else None

    def all(self, name):
        """Every object that looks like the one the coach named, best first."""
        return self.looks.all(name) if self.looks is not None else []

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
        spec = vis.canon(spec)
        if isinstance(spec, str):
            idx, fg = self._layers(which)
            if spec not in vis.NAME_ID:
                return np.zeros(a.shape[:2], bool)
            return (idx == vis.NAME_ID[spec]) & fg
        try:
            return vis.rgb_mask(a, [int(v) for v in spec][:3], tol)
        except (TypeError, ValueError):
            return np.zeros(a.shape[:2], bool)

    # -- finding things -----------------------------------------------------------
    def find(self, spec, tol=40, min_px=3):
        """Blobs of a colour (a word like 'orange' or an (r, g, b) triple), largest first, with velocity.
        Background-coloured pixels never count."""
        if isinstance(spec, (list, tuple, set)) and spec and not all(isinstance(v, (int, float)) for v in spec):
            out = [b for one in spec for b in self.find(one, tol, min_px)]     # several colours: all of them
            out.sort(key=lambda b: -b.n)
            return out
        if self.view is None or spec is None:
            return []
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
            fixed = OPTIONS["use_tracker_fixes"]
            n0 = (self._me_home_n or self._me_n) if fixed else self._me_n   # at its start it looks as when first found
            near = [b for b in self.things() if math.hypot(b.x - self._me_home[0], b.y - self._me_home[1]) < 90
                    and 0.3 * n0 <= b.n <= 3 * n0 and self._mine(b)]
            if near:                                      # the one nearest to where it starts (v7.1: the largest)
                b = min(near, key=lambda q: math.hypot(q.x - self._me_home[0], q.y - self._me_home[1])) if fixed else near[0]
                self._me_xy, self._me_idle = (b.x, b.y), 0
        if self._me_xy is not None:
            ex, ey = self._me_xy[0] + self.me_hint[0], self._me_xy[1] + self.me_hint[1]
            gate = 110.0 + 0.5 * math.hypot(*self.me_hint)
            # Position first, but not position alone: v7.1 took the nearest blob of ANY colour, and on Off Line
            # the tracker left the player for a piece of the line, then for particles of six colours in turn
            # (measured). The player keeps the colours it was found with; if nothing of those colours is near,
            # it is unseen for a moment (ghost) rather than something else.
            cands = [b for b in self.things() if math.hypot(b.x - ex, b.y - ey) < gate
                     and 0.2 * self._me_n <= b.n <= 4 * self._me_n and b.w < 400 and b.h < 400 and self._mine(b)]
            if cands:
                b = min(cands, key=lambda b: math.hypot(b.x - ex, b.y - ey))
                self._me_ghost = 0
                self._me_n = 0.9 * self._me_n + 0.1 * b.n if b.n < self._me_n else float(b.n)
                self._me_wh = tuple(w + (0.15 if d > w else 0.03) * (d - w) for w, d in zip(self._me_wh, (b.w, b.h)))
                out = vis.Blob(b.x, b.y, int(self._me_wh[0]), int(self._me_wh[1]), b.n, b.rgb)
                out.vx, out.vy = b.vx, b.vy
                self._me_xy = (b.x, b.y)
                # keys held and it does not move: after a second of that it is not the player (a wall would
                # stop the player too; then the search that follows costs nothing, it cannot move anyway)
                if OPTIONS["use_colour_lock"] and self.eff_dir != (0.0, 0.0) and math.hypot(b.vx, b.vy) < 0.3:
                    self._me_idle += 1
                    if self._me_idle >= 6:
                        self._me_xy, self._me_idle, out = None, 0, None
                        self._agency = {}
                elif math.hypot(b.vx, b.vy) >= 0.8:
                    self._me_idle = 0
            else:
                # nothing of its colours is near. If one thing of its size sits where it should be, look after
                # look, the player has changed colour (a power-up, a hit flash, another animation frame)
                alt = [b for b in self.things() if math.hypot(b.x - ex, b.y - ey) < 0.6 * gate
                       and 0.5 * self._me_n <= b.n <= 2 * self._me_n and b.w < 400 and b.h < 400]
                if len(alt) == 1:
                    self._me_votes["~" + alt[0].name] = self._me_votes.get("~" + alt[0].name, 0) + 1
                    if self._me_votes["~" + alt[0].name] >= 3:
                        self._me_names.add(alt[0].name)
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

    def _mine(self, b) -> bool:
        """The blob has one of the player's colours (any colour while none is known)."""
        return not OPTIONS["use_colour_lock"] or not self._me_names or b.name in self._me_names

    def seed_me(self, blob):
        """A controller that knows the player (by colour, say) starts the tracker there."""
        if self._me_xy is None and blob is not None:
            self._me_xy, self._me_n, self._me_wh = (blob.x, blob.y), float(blob.n), (blob.w, blob.h)
            if self._me_home is None:
                self._me_home, self._me_home_n = self._me_xy, float(blob.n)
            self._me_ghost = self._me_idle = 0
            self._me_names.add(blob.name)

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
        if not agreeing:
            return
        # A sprite is rarely one colour (a body and its outline, a ship and its cockpit, a square with a
        # health bar inside): its parts are several blobs that touch and move alike. They are ONE thing.
        # v7.1 gave up whenever more than one blob agreed, so such a player was never found: on Off Line the
        # health bar turns part of the player black as soon as it leaves the line, and two whole attempts
        # were spent wiggling off the line (measured: me() was None for all of attempts 1 and 2).
        groups = _touching(agreeing) if OPTIONS["use_compound_agency"] else [[q] for q in agreeing]
        if len(groups) != 1:
            return                                        # separate things moved that way: the camera, a wave
        parts = groups[0]
        b = max(parts, key=lambda q: q.n)
        x0, x1 = min(q.x - q.w / 2.0 for q in parts), max(q.x + q.w / 2.0 for q in parts)
        y0, y1 = min(q.y - q.h / 2.0 for q in parts), max(q.y + q.h / 2.0 for q in parts)
        if x1 - x0 > 400 or y1 - y0 > 400:
            return
        k = _akey(b)
        self._agency[k] = self._agency.get(k, 0.0) + 1.0
        # the same thing whatever its largest part is called this time (a health bar grows and shrinks, a
        # sprite animates): three agreeing looks in a row at one place
        last = self._agency.get("at")
        near = last is not None and math.hypot(b.x - last[0], b.y - last[1]) < 150
        self._agency["any"] = (self._agency.get("any", 0.0) + 1.0) if near else 1.0
        self._agency["at"] = (b.x, b.y)
        if self._agency[k] >= 2.0 or (OPTIONS["use_tracker_fixes"] and self._agency["any"] >= 3.0):
            # twice the same kind of thing, or (new) three looks in a row at one place: the player
            self._me_xy, self._me_n, self._me_wh = (b.x, b.y), float(b.n), (x1 - x0, y1 - y0)
            if self._me_home is None:
                self._me_home, self._me_home_n = self._me_xy, float(sum(q.n for q in parts))
            self._me_ghost = self._me_idle = 0
            self._me_names.add(b.name)
            for q in parts:                               # a second colour counts once it has been seen twice
                if q is not b and q.n >= 0.15 * b.n:      # as a sizeable part (not a spark, not a passer-by)
                    self._me_votes[q.name] = self._me_votes.get(q.name, 0) + 1
                    if self._me_votes[q.name] >= 2:
                        self._me_names.add(q.name)

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _xy(a):
        return (a.x, a.y) if hasattr(a, "x") else (a[0], a[1])

    def dist(self, a, b):
        if a is None or b is None:
            return 1e9                                    # "nothing there" is far away, not a crash
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x=None, y=None):
        if not blobs or x is None:
            return None
        if y is None:
            x, y = self._xy(x)
        return min(blobs, key=lambda b: math.hypot(b.x - x, b.y - y))

    # Other spellings a coach-written controller may use (see vis.Blob): the same calls under other names.
    width = height = 1000

    @property
    def time(self):
        return self.t

    def player(self):
        return self.me()

    def objects(self, *a):
        return self.things()

    def blobs(self, spec=None, tol=40):
        return self.things() if spec is None else self.find(spec, tol)

    def distance(self, a, b):
        return self.dist(a, b)

    def closest(self, blobs, x=None, y=None):
        return self.nearest(blobs, x, y)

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
        st = self.col_n(spec, y0, y1, tol)
        return None if st is None else st[0]

    def col_n(self, spec, y0=0, y1=1000, tol=40):
        """(mean x, pixels) of a colour inside a horizontal band, or None when absent."""
        if self.view is None:
            return None
        h, w = self.view.shape[:2]
        m = self._mask(spec, tol, 1)[max(0, int(y0 * h / 1000)):max(1, int(y1 * h / 1000))]
        xs = np.nonzero(m)[1]
        if not len(xs):
            return None
        return float(xs.mean() + 0.5) * 1000.0 / w, int(len(xs))


def _akey(b):
    return (b.name, int(math.log2(max(1, b.n))))


def _touching(blobs, gap: float = 10.0):
    """Blobs grouped into things: two blobs belong together when their boxes touch (within `gap` grid units)."""
    groups: list[list] = []
    for b in blobs:
        mine = [g for g in groups if any(abs(b.x - q.x) <= (b.w + q.w) / 2.0 + gap and
                                         abs(b.y - q.y) <= (b.h + q.h) / 2.0 + gap for q in g)]
        merged = [b]
        for g in mine:
            merged += g
            groups.remove(g)
        groups.append(merged)
    return groups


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
        self.debug = bool(cfg.get("debug"))
        self.slack0 = float(cfg.get("field_slack", 1.5))
        self.soft = float(cfg.get("field_soft_margin", 14.0))
        self.slack, self.noise = self.slack0, 0.0        # timing slack (frames) and cost noise; see vary()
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
            # cannot see the player: move so that agency shows it, keep firing. First in short pulses, one
            # key after the other (left, right, up, down: they cancel out, so the player stays where the game
            # put it; v7.1 held each key for 0.6 s from the first moment, which on Off Line leaves the line and
            # ends the attempt in 3.4 s). Only if two rounds of pulses show nothing, longer holds: a game with
            # inertia or tile steps may need them.
            order = list(self.keys.values())
            keys, ms = [], None
            if order:
                rounds = (self.lost - 1) // len(order)
                if OPTIONS["use_probe_pulses"] and rounds < 2 and len(order) % 2 == 0:
                    keys, ms = [order[(self.lost - 1) % len(order)]], (100 if rounds == 0 else 200)
                else:
                    keys = [order[(self.lost // 3) % len(order)]]
            s.mem["steady"] = bool(keys) and ms is None
            self.plan = []
            if fire_key:
                keys.append(fire_key)
            if not (keys or tail):
                return ""
            cmd = "hold " + "+".join(keys) + tail
            if ms is None:
                return cmd
            rest = ("hold " + (fire_key or "") + tail) if (fire_key or tail) else ""   # keep aiming and firing
            return f"{cmd} {ms}" + (f"; {rest}" if rest else "")
        bad = [b for c in self.bad for b in s.find(c) if s.dist(b, pl) > 1]
        good = [b for c in self.good for b in s.find(c) if s.dist(b, pl) > max(pl.w, pl.h) * 0.4]
        if self.path is not None:
            st = s.col_n(self.path, max(0, pl.y - 300), min(1000, pl.y + 80))
            if st is not None:
                # v7.1 took whatever was there. On Off Line the line changes colour while the player is off
                # it, and the few path-coloured pixels left (JPEG fringes around the player) moved the "path"
                # onto the player itself (measured: path 500 -> 592 in one look, the attempt ended there).
                # So an estimate from far fewer pixels than usual is not believed, unless it lasts.
                usual = s.mem.get("path_n", 0.0)
                if not OPTIONS["use_path_guard"] or "path_x" not in s.mem or st[1] >= 0.25 * usual:
                    s.mem["path_x"] = st[0]
                    s.mem["path_n"] = st[1] if not usual else 0.8 * usual + 0.2 * st[1]
                else:
                    s.mem["path_n"] = 0.9 * usual
        moves = self._solve(s, pl, bad, good, s.mem.get("path_x"), tgt, bool(tail), plan)
        if self.debug:
            s.mem["dbg"] = (f"sp={self.speed:.1f} path={s.mem.get('path_x')} bad=" + " ".join(
                f"{b.x},{b.y},{b.w}x{b.h},v{b.vx:.0f},{b.vy:.0f}" for b in sorted(bad, key=lambda b: -b.y)[:5])
                + " good=" + " ".join(f"{b.x},{b.y}" for b in good[:3]) + f" mv={moves[:8]}")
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
            C += self.w_bad * 0.75 * box(b, 4.0) + self.w_bad * 0.25 * box(b, self.soft)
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


class JumpKernel(Controller):
    """One-button games: the player stays at one x and the world scrolls left past it.
      mode "runner": press when a thing in the player's row will reach it within `early` frames of the press
                     landing (endless runners: T-Rex and the like).
      mode "flap":   press when the player will be below its target height (the lower part of the gap in the
                     next column of obstacles, else mid-screen) and is not already rising (Flappy Bird likes).
    params: mode, key (default Space; "click" = a mouse click), player (colour; default: the largest thing in
    the left part of the screen that does not scroll), early (frames), restart (press when nothing moves)."""
    name = "jump"

    def __init__(self, params: dict, cfg: dict):
        p = dict(params or {})
        self.p = p
        self.mode = "flap" if str(p.get("mode") or "runner").lower().startswith("flap") else "runner"
        key = str(p.get("key") or "Space")
        hold = int(float(p.get("hold_ms") or 0))
        self.press = ("click 500 500" if key.lower() in ("click", "mouse") else
                      f"hold {key} {hold}" if hold > 0 else f"tap {key}")
        self.player = p.get("player")
        self.early = float(p.get("early") if p.get("early") is not None else (5 if self.mode == "runner" else 2))
        self.restart = p.get("restart", True) is not False
        self.bias = float(p.get("bias") if p.get("bias") is not None else 0.25)   # flap: aim above the gap centre
        self.use_lead = cfg.get("use_lead", True)
        self.jumps = 0
        self.seen = "player not found yet"

    def describe(self):
        return f"jump {self.p}"

    def status(self):
        return f"jump {self.p} ({self.seen}; {self.jumps} presses)"

    def step(self, s: S) -> str:
        lead = s.lead_frames if self.use_lead else 1
        last = s.mem.get("j_last", -9.0)
        quiet = s.first is not None and s.first.shape == s.view.shape and vis.change(s.view, s.first) < 0.002
        s.mem["j_quiet"] = (s.mem.get("j_quiet", 0.0) + 0.2) if quiet else 0.0
        if self.restart and s.mem["j_quiet"] >= 1.5 and s.t - last > 2.0:
            s.mem["j_last"] = s.t                         # nothing moves: a start or game-over screen
            self.jumps += 1
            return self.press
        if self.mode == "runner":
            return self._runner(s, lead, last)
        return self._flap(s, lead, last)

    def _flap(self, s: S, lead, last) -> str:
        """The open sky = the longest run of rows that are mostly background; pipes = columns ahead that block
        much of it; the gap = the background run in the nearest pipe column. The player = the small thing on
        the left that moves up and down the most."""
        fg = s._layers(1)[1]
        h, w = fg.shape
        if s.mem.get("j_shape") != (h, w):
            for k in ("j_px", "j_py", "j_target", "j_vy", "j_lock", "j_moved"):
                s.mem.pop(k, None)
            s.mem["j_shape"] = (h, w)
        open_r = fg.mean(1) < 0.5
        runs, start = [], None
        for r in range(h + 1):
            if r < h and open_r[r]:
                start = r if start is None else start
            elif start is not None:
                runs.append((start, r))
                start = None
        runs = [ru for ru in runs if ru[1] - ru[0] >= 0.1 * h]
        if not runs:
            self.seen = "no open sky found"
            return ""
        gy = lambda r: r * 1000.0 / h                     # noqa: E731
        # the player
        if self.player:
            cands = [b for b in s.find(self.player) if b.w < 150 and b.h < 150]
        else:
            cands = [b for b in s.things() if b.w < 120 and b.h < 120 and b.x < 450 and abs(b.vx) < 1.5]
        if s.mem.get("j_lock") is not None:               # it stays at one x: nothing far from there is it
            cands = [b for b in cands if abs(b.x - s.mem["j_lock"]) < 50]
        moved = s.mem.setdefault("j_moved", {})
        for b in cands:
            k = (b.x // 40, b.name)
            moved[k] = 0.8 * moved.get(k, 0.0) + 0.2 * abs(b.vy)
        pl = max(cands, key=lambda b: moved.get((b.x // 40, b.name), 0.0) + 1e-3 * b.n) if cands else None
        if pl is not None and moved.get((pl.x // 40, pl.name), 0.0) < 0.3 and not self.player:
            pl = None                                     # nothing small has moved up or down yet
        if pl is not None and s.mem.get("j_lock") is None and moved.get((pl.x // 40, pl.name), 0.0) > 2.0:
            s.mem["j_lock"] = pl.x
        if pl is None:
            py, vy = s.mem.get("j_py"), s.mem.get("j_vy", 0.0)
            if py is None:
                self.seen = "player not found"
                return ""
            px, ph = s.mem.get("j_px", 100.0), 25.0
        else:
            py, vy, px, ph = float(pl.y), float(pl.vy), float(pl.x), float(pl.h)
            s.mem["j_px"], s.mem["j_py"], s.mem["j_vy"] = px, py, vy
        # the open band the player flies in (the one containing it, else the nearest)
        pr = py * h / 1000.0
        r0, r1 = min(runs, key=lambda ru: 0 if ru[0] <= pr < ru[1] else min(abs(pr - ru[0]), abs(pr - ru[1]) + 1))
        # the pipes ahead
        c_from = int((px + 20) * w / 1000.0)
        block = fg[r0:r1, c_from:].mean(0) > 0.25 if c_from < w else np.zeros(0, bool)
        hit = np.nonzero(block)[0]
        target = s.mem.get("j_target", gy((r0 + r1) / 2.0))
        if len(hit):
            c = c_from + int(hit[0])
            e = c
            while e + 1 < w and e - c < 0.2 * w and block[e + 1 - c_from]:
                e += 1
            colm = ~fg[r0:r1, (c + e) // 2]
            run, a0, a1, st = 0, 0, 0, None
            for i in range(len(colm) + 1):
                if i < len(colm) and colm[i]:
                    st = i if st is None else st
                elif st is not None:
                    if i - st > run:
                        run, a0, a1 = i - st, st, i
                    st = None
            if run > 0:
                top, bot = gy(r0 + a0), gy(r0 + a1)
                target = (top + bot) / 2.0 - self.bias * (bot - top)
                s.mem["j_target"] = target
        y_then = py + vy * (lead + self.early)
        self.seen = f"player at {px:.0f},{py:.0f} (vy {vy:.1f}), aiming at height {target:.0f}"
        if y_then > target and vy > -6.0 and s.t - last >= 0.2:
            s.mem["j_last"] = s.t
            self.jumps += 1
            return self.press
        return ""

    def _runner(self, s: S, lead, last) -> str:
        """From pixel columns, not blobs: the player and the obstacles stand on the ground line and would be
        one blob with it. Ground = the topmost row that is mostly foreground; the player = the first run of
        foreground columns above it from the left; an obstacle = foreground in the player's height band ahead."""
        fg = s._layers(1)[1]
        h, w = fg.shape
        if s.mem.get("j_shape") != (h, w):              # a new crop of the game area: measure again
            for k in ("j_cols", "j_ph", "j_ox", "j_v"):
                s.mem.pop(k, None)
            s.mem["j_shape"] = (h, w)
        rows = np.nonzero(fg.mean(1) > 0.6)[0]
        rows = rows[rows > h // 4]
        if not len(rows):
            self.seen = "no ground line found"
            return ""
        g0 = int(rows[0])
        above = fg[:max(1, g0 - 1)]
        cols = s.mem.get("j_cols")
        if cols is None:
            on = np.nonzero(above[:, : max(2, int(0.35 * w))].sum(0) >= 2)[0]
            if not len(on):
                self.seen = "player not found above the ground line"
                return ""
            end = int(on[0])
            while end + 1 < w and above[:, end + 1].sum() >= 1:
                end += 1
            if end - int(on[0]) > 0.25 * w:
                self.seen = "player not found above the ground line"
                return ""
            cols = (int(on[0]), end)
            s.mem["j_cols"] = cols
        c0, c1 = cols
        body = np.nonzero(above[:, c0:c1 + 1].any(1))[0]
        if not len(body):
            return ""
        feet = int(body[-1])
        on_ground = feet >= g0 - 4
        ph = max(s.mem.get("j_ph", 0.0), float(g0 - body[0])) if on_ground else s.mem.get("j_ph", float(g0 - body[0]))
        s.mem["j_ph"] = ph
        top = max(0, int(g0 - 1.05 * ph))
        ahead = fg[top:max(top + 1, g0 - 1), c1 + 2:].sum(0) >= 2
        hit = np.nonzero(ahead)[0]
        self.seen = (f"ground at {g0 * 1000 // h}, player columns {c0 * 1000 // w}-{c1 * 1000 // w}, "
                     f"{'on ground' if on_ground else 'in the air'}")
        if not len(hit):
            s.mem["j_ox"] = None
            return ""
        x = c1 + 2 + int(hit[0])
        gap = float(hit[0])
        px, pt = s.mem.get("j_ox"), s.mem.get("j_ot", s.t)
        v = s.mem.get("j_v", 0.03 * w)
        if px is not None and 0 < px - x < 0.5 * w and s.t > pt:
            v = 0.6 * v + 0.4 * (px - x) / ((s.t - pt) * 20.0)
            s.mem["j_v"] = v
        s.mem["j_ox"], s.mem["j_ot"] = x, s.t
        self.seen += f", obstacle {gap * 1000 / w:.0f} ahead at {v * 1000 / w:.1f}/frame"
        if on_ground and s.t - last >= 0.3 and gap / max(0.2, v) - lead <= self.early:
            s.mem["j_last"] = s.t
            self.jumps += 1
            return self.press
        return ""


class BlocksKernel(Controller):
    """Falling-block games (Tetris and the like) on a rectangular well read cell by cell.
    params: box [left, top, right, bottom] of the well on the 0..999 grid, cols, rows, keys {left, right, rotate,
    drop}, hard (the drop key drops at once). Each new piece is placed where a standard heuristic (Dellacherie's
    features) likes it best; rotation and column are then reached closed-loop, one look at a time."""
    name = "blocks"
    W = (-4.5, 3.4, -3.2, -9.3, -7.9, -3.4)            # landing height, eroded cells, row/col transitions, holes, wells

    def __init__(self, params: dict, cfg: dict):
        p = dict(params or {})
        self.p = p
        box = [int(v) for v in p["box"]]
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 999 and 0 <= box[1] < box[3] <= 999):
            raise ValueError("blocks: box must be [left, top, right, bottom] on the 0-999 grid")
        self.box = box
        self.cols, self.rows = int(p.get("cols") or 10), int(p.get("rows") or 20)
        if not (4 <= self.cols <= 30 and 8 <= self.rows <= 40):
            raise ValueError("blocks: cols 4-30 and rows 8-40")
        k = p.get("keys") or {}
        self.keys = {"left": k.get("left") or "ArrowLeft", "right": k.get("right") or "ArrowRight",
                     "rotate": k.get("rotate") or "ArrowUp", "drop": k.get("drop") or "ArrowDown"}
        self.hard = bool(p.get("hard"))
        self.stack = None                                # settled cells
        self.plan = None                                 # (target shape, target column)
        self.top = None                                  # top row of the piece at the last look
        self.wait_until = -1.0
        self.turns = 0
        self.pieces = 0
        self.misses = 0                                  # looks in a row without a falling piece
        self.seen = "board not read yet"

    def describe(self):
        return f"blocks {self.p}"

    def status(self):
        return f"blocks {self.box} {self.cols}x{self.rows} ({self.seen}; {self.pieces} pieces planned)"

    def _read(self, s: S):
        """Occupied cells: a cell's centre colour far from the well's usual (empty) colour."""
        L, T, R, B = self.box
        h, w = s.view.shape[:2]
        cw, ch = (R - L) / self.cols, (B - T) / self.rows
        ys = np.clip(((T + (np.arange(self.rows) + 0.5) * ch) * h / 1000).astype(int), 0, h - 1)
        xs = np.clip(((L + (np.arange(self.cols) + 0.5) * cw) * w / 1000).astype(int), 0, w - 1)
        px = s.view[ys[:, None], xs[None, :]].astype(np.int16)
        empty = np.median(px[: max(3, self.rows // 4)].reshape(-1, 3), axis=0)
        return np.abs(px - empty).max(-1) > 60

    @staticmethod
    def _norm(cells):
        r0, c0 = min(r for r, _ in cells), min(c for _, c in cells)
        return frozenset((r - r0, c - c0) for r, c in cells)

    def _rotations(self, shape):
        out, cur = [], shape
        for _ in range(4):
            if cur not in out:
                out.append(cur)
            cur = self._norm({(c, -r) for r, c in cur})
        return out

    def _place(self, board, shape, col):
        """Drop `shape` at column `col` from the top: the board after it lands (None if it does not fit)."""
        rows, cols = board.shape
        if max(c for _, c in shape) + col >= cols:
            return None, 0
        r = -1
        while all(r + 1 + dr < rows and not board[r + 1 + dr, col + dc] for dr, dc in shape):
            r += 1
        if r < 0:
            return None, 0
        b = board.copy()
        for dr, dc in shape:
            b[r + dr, col + dc] = True
        return b, r

    def _value(self, board, shape, col):
        b, r = self._place(board, shape, col)
        if b is None:
            return None
        rows, cols = b.shape
        full = b.all(1)
        cleared = int(full.sum())
        eroded = cleared * sum(1 for dr, _ in shape if full[r + dr])
        b = np.vstack([np.zeros((cleared, cols), bool), b[~full]])
        height = rows - (r + (max(dr for dr, _ in shape)) / 2.0)
        padded = np.hstack([np.ones((rows, 1), bool), b, np.ones((rows, 1), bool)])
        row_tr = int((padded[:, 1:] != padded[:, :-1]).sum())
        colpad = np.vstack([b, np.ones((1, cols), bool)])
        col_tr = int((colpad[1:] != colpad[:-1]).sum())
        filled_above = np.maximum.accumulate(b, axis=0)
        holes = int((filled_above & ~b).sum())
        wells = 0
        for c in range(cols):
            for rr in range(rows):
                if b[rr, c]:
                    break
                lw = c == 0 or b[rr, c - 1]
                rw = c == cols - 1 or b[rr, c + 1]
                if lw and rw:
                    depth = 1
                    while rr + depth < rows and not b[rr + depth, c]:
                        depth += 1
                    wells += depth * (depth + 1) // 2
                    break
        f = (height, eroded, row_tr, col_tr, holes, wells)
        return sum(w * x for w, x in zip(self.W, f))

    def _choose(self, shape):
        best = None
        for rot in self._rotations(shape):
            width = max(c for _, c in rot) + 1
            for col in range(self.cols - width + 1):
                v = self._value(self.stack, rot, col)
                if v is not None and (best is None or v > best[0]):
                    best = (v, rot, col)
        return None if best is None else best[1:]

    def _piece(self, occ):
        """The falling piece: the highest group of exactly four new cells (not in the settled stack)."""
        new = occ & ~self.stack
        seen, groups = set(), []
        for r0, c0 in zip(*np.nonzero(new)):
            if (r0, c0) in seen:
                continue
            group, todo = [], [(r0, c0)]
            seen.add((r0, c0))
            while todo:
                r, c = todo.pop()
                group.append((int(r), int(c)))
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and new[nr, nc] and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        todo.append((nr, nc))
            if len(group) == 4:
                groups.append(group)
        return min(groups, key=lambda g: min(r for r, _ in g)) if groups else None

    def step(self, s: S) -> str:
        occ = self._read(s)
        if self.stack is None or self.stack.shape != occ.shape:
            self.stack = np.zeros_like(occ)
        piece = self._piece(occ)
        self.misses = self.misses + 1 if piece is None else 0
        if piece is None:
            self.seen = f"no falling piece seen ({int(occ.sum())} cells filled)"
            if s.t >= self.wait_until:
                # line clears, a new game: what is there is the stack, except a piece still entering at the top
                top_rows = self.stack[:4] & occ[:4]
                self.stack = occ.copy()
                self.stack[:4] = top_rows
            return ""
        self.stack = occ.copy()
        for r, c in piece:
            self.stack[r, c] = False
        top = min(r for r, _ in piece)
        if self.plan is None or self.top is None or top < self.top - 1:
            self.plan = self._choose(self._norm(piece))  # a new piece: plan where it goes
            self.turns = 0
            self.pieces += 1
        self.top = top
        if self.plan is None:
            self.seen = "no placement fits"
            return ""
        shape, col = self.plan
        cur = self._norm(piece)
        cur_col = min(c for _, c in piece)
        self.seen = f"piece at column {cur_col}, target column {col}, {int(self.stack.sum())} cells in the stack"
        if s.t < self.wait_until:
            return ""
        if cur != shape:
            self.turns += 1
            if self.turns > 6:                           # this rotation cannot be reached here: keep the one we have
                self.plan = (cur, min(col, self.cols - (max(c for _, c in cur) + 1)))
                return ""
            self.wait_until = s.t + 0.35                 # the next look may still precede the rotation
            return f"tap {self.keys['rotate']}"
        if cur_col != col:
            n = abs(cur_col - col)
            self.wait_until = s.t + 0.2 + 0.15 * n
            return f"tap {self.keys['left' if col < cur_col else 'right']} {n}"
        if self.hard:
            self.wait_until = s.t + 0.4
            return f"tap {self.keys['drop']}"
        self.wait_until = s.t + 0.55
        return f"tap {self.keys['drop']} 4"              # one key press is one step down in most of these games


class PaddleKernel(Controller):
    """Paddle games (Pong, Breakout, catching): keep the paddle where the ball will arrive.
    params: side (where the paddle is: bottom, top, left, right), keys {minus, plus} (minus = left or up),
    mouse (true: move the pointer instead of keys), paddle / ball (colours, optional), launch (key that serves).
    The ball is the small moving thing that will reach the paddle's line first; its path is folded off the walls."""
    name = "paddle"
    SIDES = {"bottom": ("y", 1), "top": ("y", -1), "left": ("x", -1), "right": ("x", 1)}

    def __init__(self, params: dict, cfg: dict):
        p = dict(params or {})
        self.p = p
        self.side = str(p.get("side") or "bottom").lower()
        if self.side not in self.SIDES:
            raise ValueError("paddle: side must be bottom, top, left or right")
        k = p.get("keys") or {}
        horizontal = self.side in ("bottom", "top")
        self.minus = k.get("minus") or k.get("left" if horizontal else "up") or ("ArrowLeft" if horizontal else "ArrowUp")
        self.plus = k.get("plus") or k.get("right" if horizontal else "down") or ("ArrowRight" if horizontal else "ArrowDown")
        self.mouse = bool(p.get("mouse"))
        self.paddle_c, self.ball_c = p.get("paddle"), p.get("ball")
        self.launch = p.get("launch")
        self.gain = 1.0                                  # hold milliseconds per grid unit to cover; adapted
        self.last = None                                 # (t, paddle position, direction held)
        self.dirs: list[int] = []                        # direction sent at each step: -1 minus, 1 plus, 0 none
        self.agency: dict = {}                           # (colour, across bucket) -> moved with our keys
        self.pad = None                                  # (along, across) of the paddle last seen
        self.no_ball = 0.0
        self.last_launch = -9.0
        self.seen = "paddle not found yet"

    def describe(self):
        return f"paddle {self.p}"

    def status(self):
        top = sorted(self.agency.items(), key=lambda kv: -kv[1])[:3]
        return f"paddle {self.p} ({self.seen}; gain {self.gain:.2f}; agency {top})"

    def _along(self, b):
        return (b.x, b.y) if self.side in ("bottom", "top") else (b.y, b.x)

    def _find_paddle(self, s: S):
        cands = s.find(self.paddle_c) if self.paddle_c else s.things()
        out = []
        for b in cands:
            ln, th = (b.w, b.h) if self.side in ("bottom", "top") else (b.h, b.w)
            a, c = self._along(b)
            edge = c if self.SIDES[self.side][1] > 0 else 1000 - c
            if 25 <= ln <= 500 and ln >= 1.8 * th and edge >= 600:
                out.append((b, a, c))
        if not out:
            return None
        # the paddle is the one that moves with our keys: the frames in hand ran under the reply before last
        held = self.dirs[-2] if len(self.dirs) >= 2 else 0
        for b, a, c in out:
            va = b.vx if self.side in ("bottom", "top") else b.vy
            k = (b.name, int(c // 40))
            if held and abs(va) > 0.5:
                self.agency[k] = self.agency.get(k, 0.0) + (1.0 if va * held > 0 else -0.5)
            elif held:
                self.agency[k] = self.agency.get(k, 0.0) - 0.2
        sign = self.SIDES[self.side][1]
        best = max(out, key=lambda o: (self.agency.get((o[0].name, int(o[2] // 40)), 0.0), sign * o[2]))
        if self.agency.get((best[0].name, int(best[2] // 40)), 0.0) < 2.0 and self.pad is not None:
            near = [o for o in out if abs(o[2] - self.pad[1]) < 60]
            if near:
                return min(near, key=lambda o: abs(o[1] - self.pad[0]))
        return best

    def _find_ball(self, s: S, pad):
        cands = s.find(self.ball_c) if self.ball_c else s.things()
        best = None
        sign = self.SIDES[self.side][1]
        for b in cands:
            if pad is not None and b is pad[0]:
                continue
            if not (b.w <= 60 and b.h <= 60 and b.n >= 2 and 0.3 <= (b.w + 1) / (b.h + 1) <= 3.0):
                continue
            if math.hypot(b.vx, b.vy) < 3.0:
                continue
            a, c = self._along(b)
            if pad is not None:
                plen = pad[0].w if self.side in ("bottom", "top") else pad[0].h
                if abs(c - pad[2]) < 30 and abs(a - pad[1]) < plen / 2 + 30:
                    continue                             # a piece of the paddle itself
            va, vc = (b.vx, b.vy) if self.side in ("bottom", "top") else (b.vy, b.vx)
            line = pad[2] if pad is not None else (950 if sign > 0 else 50)
            gap = (line - c) * sign
            closing = vc * sign
            t = gap / closing if closing > 0.3 and gap > -20 else 1e6 + abs(gap)
            if best is None or t < best[0]:
                best = (t, b, a, va)
        return best

    @staticmethod
    def _fold(x, lo=15.0, hi=985.0):
        span = hi - lo
        m = (x - lo) % (2 * span)
        return lo + (m if m <= span else 2 * span - m)

    def step(self, s: S) -> str:
        cmd, d = self._decide(s)
        self.dirs = (self.dirs + [d])[-4:]
        return cmd

    def _decide(self, s: S):
        pad = self._find_paddle(s)
        if pad is None:
            self.seen = "paddle not found"
            return "", 0
        b, pos, across = pad
        self.pad = (pos, across)
        ball = self._find_ball(s, pad)
        lead = s.lead_frames
        if ball is None:
            self.no_ball += 0.2
            target = 500.0
            self.seen = f"paddle at {pos:.0f}, no moving ball"
            if self.launch and self.no_ball >= 1.0 and s.t - self.last_launch >= 1.5:
                self.last_launch = s.t
                self.last = (s.t, pos, 0)
                return f"tap {self.launch}", 0
        else:
            self.no_ball = 0.0
            t, bl, a, va = ball
            target = self._fold(a + va * t) if t < 1e5 else self._fold(a + va * lead)
            self.seen = (f"paddle at {pos:.0f}, ball at {bl.x},{bl.y} moving {bl.vx:.1f},{bl.vy:.1f}, "
                         f"aiming at {target:.0f}" + (f" ({t:.0f} frames)" if t < 1e5 else " (moving away)"))
        if self.mouse:
            self.last = (s.t, pos, 0)
            x, y = (target, across) if self.side in ("bottom", "top") else (across, target)
            return f"move {int(min(999, max(0, x)))} {int(min(999, max(0, y)))}", 0
        width = (b.w if self.side in ("bottom", "top") else b.h)
        delta = target - pos
        tol = max(8.0, 0.3 * width)
        prev = self.dirs[-1] if self.dirs else 0
        if prev and abs(delta) > tol:                   # the last hold overshot or fell short: adjust the gain
            self.gain = max(0.1, self.gain * 0.75) if delta * prev < 0 else min(5.0, self.gain * 1.15)
        if abs(delta) <= tol:
            self.last = (s.t, pos, 0)
            return "", 0
        ms = int(min(300, max(50, abs(delta) * self.gain)))
        self.last = (s.t, pos, 1)
        return f"hold {self.plus if delta > 0 else self.minus} {ms}", (1 if delta > 0 else -1)


KERNELS = {"field": FieldKernel, "cycle": CycleKernel, "click": ClickKernel, "merge": MergeKernel,
           "jump": JumpKernel, "blocks": BlocksKernel, "paddle": PaddleKernel}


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
# Coach-written code, sandboxed.
#
# The model is not an adversary; it is careless and it does not follow style rules. The sandbox is there
# so that careless code cannot stall a step (a decision over 90 s ends the game), reach the process, or
# raise through step(). It must NOT throw away harmless Python: in the five recorded real-model sessions
# (v6 ... v7.1, 3 minutes a game) 23 controllers were rejected for `lambda` (20), `getattr` (2) and `type`
# (1) alone, 11 of the 13 coach replies in one Cavebots game among them, although the prompt forbade all
# three. So everything that is merely unusual is now accepted and made safe instead:
#   * lambda, while, try/except, global/nonlocal, small classes: allowed; a line budget AND a time budget
#     per call end any loop, and `except:` / `except BaseException` are narrowed to `except Exception`
#     so that the budget (a BaseException) cannot be swallowed;
#   * `import math` and friends: the statement is dropped and the names are bound to the real modules
#     (a short whitelist, itertools without its endless iterators); any other import is still refused
#     with a message the coach can act on;
#   * getattr / hasattr / type: guarded versions (no dunder names, type() with one argument only);
#   * attributes starting with two underscores stay forbidden (the only way out of the sandbox).
import bisect as _bisect
import collections as _collections
import functools as _functools
import heapq as _heapq
import itertools as _itertools
import statistics as _statistics
import typing as _typing


class _Budget(BaseException):
    """A controller call ran out of lines or time. BaseException: `except Exception` cannot catch it."""


class _FiniteItertools:
    """`itertools` for controllers without the endless iterators (count, cycle, repeat without a count): a
    C-level loop over one of those never comes back to Python code, so no line or time budget could end it."""
    accumulate, chain, combinations, compress = (_itertools.accumulate, _itertools.chain, _itertools.combinations,
                                                 _itertools.compress)
    dropwhile, filterfalse, groupby, islice = (_itertools.dropwhile, _itertools.filterfalse, _itertools.groupby,
                                               _itertools.islice)
    permutations, product, starmap, takewhile = (_itertools.permutations, _itertools.product, _itertools.starmap,
                                                 _itertools.takewhile)
    zip_longest, combinations_with_replacement = _itertools.zip_longest, _itertools.combinations_with_replacement

    @staticmethod
    def repeat(obj, times):
        return _itertools.repeat(obj, min(int(times), 200000))


class _TimeStub:
    """`time` for controllers: clocks only (a sleeping controller would hold the reply back)."""
    perf_counter = staticmethod(time.perf_counter)
    monotonic = staticmethod(time.monotonic)
    time = staticmethod(time.time)

    @staticmethod
    def sleep(_seconds=0):
        return None


def _safe_range(*a):
    r = range(*[int(v) for v in a])
    if len(r) > 200000:
        raise ValueError("range is too long for a controller (limit 200000)")
    return r


def _safe_getattr(obj, name, *default):
    if not isinstance(name, str) or name.startswith("__"):
        if default:
            return default[0]
        raise AttributeError(f"attribute {name!r} is not available in a controller")
    return getattr(obj, name, *default)


def _safe_hasattr(obj, name):
    return isinstance(name, str) and not name.startswith("__") and hasattr(obj, name)


def _safe_type(*a):
    if len(a) != 1:
        raise TypeError("type() takes one argument in a controller")
    return type(a[0])


_SAFE = {k: getattr(builtins, k) for k in (
    "abs", "min", "max", "len", "sorted", "enumerate", "zip", "int", "float", "round", "sum", "any",
    "all", "list", "dict", "tuple", "set", "frozenset", "bool", "str", "isinstance", "issubclass", "reversed",
    "map", "filter", "divmod", "pow", "next", "iter", "callable", "chr", "ord", "repr", "format", "slice", "hash",
    "bin", "hex", "oct", "property", "staticmethod", "classmethod",
    "Exception", "ValueError", "IndexError", "KeyError", "ZeroDivisionError", "TypeError", "AttributeError",
    "RuntimeError", "StopIteration", "ArithmeticError", "OverflowError", "NameError", "AssertionError",
    "LookupError", "NotImplementedError", "UnboundLocalError", "FloatingPointError")}
_SAFE.update({"print": lambda *a, **k: None, "range": _safe_range, "getattr": _safe_getattr,
              "hasattr": _safe_hasattr, "type": _safe_type, "__build_class__": builtins.__build_class__})
_MODULES = {"math": math, "itertools": _FiniteItertools, "functools": _functools, "collections": _collections,
            "statistics": _statistics, "heapq": _heapq, "bisect": _bisect, "typing": _typing,
            "time": _TimeStub}                           # "random": one seeded generator per controller
_BAD_NODES = (ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.With, ast.AsyncWith, ast.AsyncFor)
if hasattr(ast, "TryStar"):
    _BAD_NODES += (ast.TryStar,)
_STRICT_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Try, ast.Lambda)
_STRICT_NAMES = {"getattr", "hasattr", "type"}           # use_soft_sandbox False: the v7.1 rules
_BAD_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "setattr", "delattr",
              "object", "super", "dir", "__import__", "breakpoint", "exit", "quit", "memoryview", "help"}
_BAD_ATTRS = {"gi_frame", "gi_code", "cr_frame", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
              "tb_frame", "tb_next", "func_globals", "mro"}
MAX_LINES = 20000
MAX_CALL_S = 1.0                  # a controller call is cut off here whatever its Python code is doing (a stall guard,
                                  # not a pace limit: calls over 60 ms are counted in `slow` and reported to the coach)
MAX_SRC = 8000


class _Soften(ast.NodeTransformer):
    """Rewrites what can be made safe; raises ValueError (text for the coach) for what cannot."""

    def __init__(self, rng):
        self.binds: dict = {}
        self.rng = rng

    def _module(self, name: str):
        root = name.split(".")[0]
        if root == "random":
            return self.rng
        if root not in _MODULES or name != root:
            raise ValueError(f"import {name} is not available in a controller; math and random are already "
                             "there (no import needed)")
        return _MODULES[root]

    def visit_Import(self, node):
        for a in node.names:
            self.binds[(a.asname or a.name).split(".")[0]] = self._module(a.name)
        return ast.copy_location(ast.Pass(), node)

    def visit_ImportFrom(self, node):
        mod = self._module(node.module or "")
        for a in node.names:
            if a.name == "*" or a.name.startswith("__") or not hasattr(mod, a.name):
                raise ValueError(f"from {node.module} import {a.name} is not available in a controller")
            self.binds[a.asname or a.name] = getattr(mod, a.name)
        return ast.copy_location(ast.Pass(), node)

    def visit_ExceptHandler(self, node):
        self.generic_visit(node)

        def narrow(t):
            if t is None or (isinstance(t, ast.Name) and t.id == "BaseException"):
                return ast.copy_location(ast.Name(id="Exception", ctx=ast.Load()), node)
            if isinstance(t, ast.Tuple):
                t.elts = [narrow(e) for e in t.elts]
            return t

        node.type = narrow(node.type)
        return node


def compile_code(src: str):
    """Source of `def control(s): ...` -> callable. Raises ValueError with a message the coach can act on."""
    src = src.strip()
    strict = not OPTIONS["use_soft_sandbox"]
    limit = 4000 if strict else MAX_SRC                  # 4000: the v7.1 limit
    if len(src) > limit:
        raise ValueError(f"controller too long ({len(src)} chars; limit {limit})")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise ValueError(f"syntax error line {e.lineno}: {e.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, _BAD_NODES) or (strict and isinstance(node, _STRICT_NODES)):
            raise ValueError(f"{type(node).__name__} is not allowed in a controller")
        if isinstance(node, ast.Name) and (node.id in _BAD_NAMES or (strict and node.id in _STRICT_NAMES)):
            raise ValueError(f"{node.id} is not allowed in a controller")
        if strict and isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("attributes starting with _ are not allowed")
        if isinstance(node, ast.Try) and node.finalbody:
            # a `finally` runs while the budget's exception passes through it, and `continue` or `return`
            # there would swallow it
            raise ValueError("finally is not allowed in a controller")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _BAD_ATTRS):
            raise ValueError(f"attribute {node.attr} is not allowed in a controller")
    soften = _Soften(random.Random(0))
    tree = ast.fix_missing_locations(soften.visit(tree))
    env = {"__builtins__": _SAFE, "__name__": "controller", "math": math, "random": soften.rng}
    env.update(soften.binds)
    try:
        _limited(lambda _: exec(compile(tree, "<controller>", "exec"), env), None)   # noqa: S102 - restricted above
    except _Budget:
        raise ValueError("the controller's top-level code runs too long") from None
    except Exception as e:  # noqa: BLE001 - top-level code of the controller failed
        raise ValueError(f"{type(e).__name__} while loading the controller: {e}"[:200]) from None
    fn = env.get("control")
    if not callable(fn):
        raise ValueError("define def control(s): returning one line of commands")
    return fn


def _limited(fn, arg):
    count = [0]
    deadline = time.perf_counter() + MAX_CALL_S

    def tracer(frame, event, a):
        if frame.f_code.co_filename != "<controller>":
            return None                                   # our own code and the library: not traced line by line
        count[0] += 1
        if count[0] > MAX_LINES or (not count[0] & 127 and time.perf_counter() > deadline):
            raise _Budget()
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(arg)
    finally:
        sys.settrace(old)


def _as_command(out) -> str:
    """What control(s) returned -> one command line. A list of commands is joined; anything else is ''."""
    if isinstance(out, str):
        return out
    if isinstance(out, (list, tuple)) and out and all(isinstance(v, str) for v in out):
        return "; ".join(v for v in out if v.strip())
    return ""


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
            self.last_error = "too slow: one call may run 20000 lines or 1 s (no big loops over pixels)"
            return ""
        except RecursionError:
            self.errors += 1
            self.last_error = "RecursionError: the controller recursed without end"
            return ""
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            return ""
        if time.perf_counter() - t0 > 0.06:
            self.slow += 1
        return _as_command(out)
