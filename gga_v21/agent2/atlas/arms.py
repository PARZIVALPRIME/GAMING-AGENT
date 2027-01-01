"""Arms: small code players that need no model. Each arm turns an observation into a harness Action.

Two kinds:
  * motifs   - fixed or periodic input patterns built from the brief's controls (hold a direction, tap the
               action key at a period, zigzag, accelerate-and-steer, fire while circling ...). They run as
               `sequence` programs, so reply latency does not matter.
  * reactive - one cheap look per grid point at what moves on screen (frame difference blobs): aim and fire
               at movers, click movers, sweep clicks over the playfield.
The bandit in core.py decides which arm plays, from measured progress. An arm never has to be good on every
game; it has to be cheap to try.
"""
from __future__ import annotations

import math
import re

from gga.protocol import Action

CHUNK = 24          # frames per program chunk (1.2 s); re-issued one grid point before it ends
PAUSE_WORDS = r"pause|mute|restart|retry|menu|quit|fullscreen|full screen|deselect|sell"
ACTION_WORDS = (r"fire|shoot|jump|flap|dash|attack|boost|thrust|throw|roll|accelerat|hop|kick|swing|launch|serve|"
                r"bomb|special|slow|shield|punch|swap|switch|toggle|dive|reverse|duck|arm|release|pulse|grenade|use")
NAMED = {"space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter", "shift": "Shift", "ctrl": "Control",
         "control": "Control", "tab": "Tab"}


def action_keys(controls: str) -> list[str]:
    """Keys the brief ties to an action verb, in order of mention (first alternative of 'Z or B')."""
    out: list[str] = []
    for clause in re.split(r"[.;]|\band\b|,", controls or ""):
        low = clause.lower()
        if re.search(PAUSE_WORDS, low) or not re.search(ACTION_WORDS, low):
            continue
        for m in re.finditer(r"\b(Space(?:bar)?|Enter|Return|Shift|Ctrl|Control|Tab|[A-Z0-9])\b", clause):
            tok = m.group(1)
            k = NAMED.get(tok.lower(), tok.lower() if len(tok) == 1 else tok)
            if len(tok) == 1 and not tok.isupper() and not tok.isdigit():
                continue
            if tok in ("A", "I") and not re.search(r"\b[A-Z]\b.*\b[A-Z]\b|\bkey\b|\bpress\b|\bhold\b", clause):
                continue                                        # the article / pronoun, not a key
            if k not in out:
                out.append(k)
            break                                               # the first key of the clause; "or B" is an alias
    return out[:4]


def _step(keys, buttons, xy, frames):
    s = {"keys": list(keys), "buttons": list(buttons), "duration_frames": int(frames)}
    if xy is not None:
        s["x"], s["y"] = int(xy[0]), int(xy[1])
    return s


class Arm:
    name = "arm"
    reactive = False

    def reset(self, ctx) -> None:
        self.f0 = None

    def act(self, ctx):
        raise NotImplementedError


class Motif(Arm):
    """state(f) -> (keys, buttons, xy) for frame f since the arm started; played as run-length encoded chunks."""

    def __init__(self, name, fn):
        self.name, self.fn, self.f0 = name, fn, None

    def act(self, ctx):
        obs = ctx.obs
        if self.f0 is None:
            self.f0 = obs.frame or 0
        elif (obs.program_left_s or 0.0) > 0.21:
            return None                                         # the chunk is still running: skip keeps it
        f = (obs.frame or 0) + 4 - self.f0                       # the reply takes effect at the next grid point
        steps, cur, n = [], None, 0
        for i in range(CHUNK):
            st = self.fn(f + i, ctx)
            st = (tuple(st[0]), tuple(st[1]), st[2])
            if st == cur:
                n += 1
            else:
                if cur is not None:
                    steps.append(_step(cur[0], cur[1], cur[2], n))
                cur, n = st, 1
        steps.append(_step(cur[0], cur[1], cur[2], n))
        return Action("sequence", {"steps": steps}, {"atlas": self.name})


# ---- pattern builders -------------------------------------------------------------------------------------
def hold(*keys):
    return lambda f, c: (keys, (), None)


def tap(key, period, down=2):
    return lambda f, c: (((key,) if f % period < down else ()), (), None)


def zigzag(a, b, period):
    return lambda f, c: (((a,) if (f // period) % 2 == 0 else (b,)), (), None)


def cycle(keys, each):
    return lambda f, c: ((keys[(f // each) % len(keys)],), (), None)


def mouse_hold(fx=0.5, fy=0.5):
    return lambda f, c: ((), ("left",), (c.W * fx, c.H * fy))


def mouse_circle(period=40, r=0.28, button=True):
    def fn(f, c):
        a = 2 * math.pi * (f % period) / period
        return (), (("left",) if button else ()), (c.W / 2 + math.cos(a) * r * min(c.W, c.H), c.H / 2 + math.sin(a) * r * min(c.W, c.H))
    return fn


def mouse_taps(period=6, fx=0.5, fy=0.5):
    return lambda f, c: ((), (("left",) if f % period < 2 else ()), (c.W * fx, c.H * fy))


def plus(*fns):
    def fn(f, c):
        keys, buttons, xy = [], [], None
        for g in fns:
            k, b, p = g(f, c)
            keys += [x for x in k if x not in keys]
            buttons += [x for x in b if x not in buttons]
            xy = xy if xy is not None else p
        return tuple(keys[:8]), tuple(buttons), xy
    return fn


# ---- reactive arms ----------------------------------------------------------------------------------------
class AimFire(Arm):
    """Pointer on the nearest mover to the centre (or the biggest), left button held; circle-strafe if keys."""
    reactive = True

    def __init__(self, move_keys, name="aim_fire", strafe=True, fire_keys=()):
        self.name, self.mk, self.strafe, self.fk = name, move_keys, strafe, tuple(fire_keys)
        self.last = None

    def act(self, ctx):
        f = ctx.obs.frame or 0
        keys = list(self.fk)
        order = [k for k in (self.mk.get("up"), self.mk.get("right"), self.mk.get("down"), self.mk.get("left")) if k]
        if self.strafe and order:
            keys.append(order[(f // 12) % len(order)])
        tgt = None
        if ctx.movers:
            cx, cy = (self.last or (ctx.W / 2, ctx.H / 2))
            best = min(ctx.movers[:12], key=lambda m: (m[0] - ctx.W / 2) ** 2 + (m[1] - ctx.H / 2) ** 2 - 40.0 * m[2])
            tgt = (best[0], best[1])
        if tgt is None:
            a = 2 * math.pi * (f % 60) / 60
            tgt = (ctx.W / 2 + math.cos(a) * 0.25 * ctx.W, ctx.H / 2 + math.sin(a) * 0.25 * ctx.H)
        self.last = tgt
        x, y = min(ctx.W - 1, max(0, tgt[0])), min(ctx.H - 1, max(0, tgt[1]))
        return Action("sequence", {"steps": [_step(keys, ("left",), (x, y), 6)]}, {"atlas": self.name})


class ClickMovers(Arm):
    """Click what moves (biggest first, not the same spot twice in a row); with nothing moving, sweep a grid."""
    reactive = True

    def __init__(self, name="click_movers", grid=(8, 5)):
        self.name, self.grid, self.i, self.prev = name, grid, 0, None

    def act(self, ctx):
        pts = []
        for m in ctx.movers[:6]:
            if self.prev is None or abs(m[0] - self.prev[0]) + abs(m[1] - self.prev[1]) > 12:
                pts.append((m[0], m[1]))
            if len(pts) == 2:
                break
        while len(pts) < 2:
            gx, gy = self.grid
            k = self.i % (gx * gy)
            self.i += 1
            pts.append((ctx.W * (0.08 + 0.84 * ((k % gx) + 0.5) / gx), ctx.H * (0.10 + 0.82 * ((k // gx) + 0.5) / gy)))
        self.prev = pts[0]
        steps = []
        for x, y in pts:
            x, y = min(ctx.W - 1, max(0, x)), min(ctx.H - 1, max(0, y))
            steps += [_step((), ("left",), (x, y), 1), _step((), (), (x, y), 1)]
        return Action("sequence", {"steps": steps}, {"atlas": self.name})


class ClickGrid(Arm):
    """Systematic click sweep over the playfield (clickers, tower defence, menus of buttons): 2 clicks per reply."""
    reactive = True

    def __init__(self, name="click_grid", grid=(12, 8)):
        self.name, self.grid, self.i = name, grid, 0

    def act(self, ctx):
        gx, gy = self.grid
        steps = []
        for _ in range(2):
            k = (self.i * 7) % (gx * gy)                        # 7 is coprime with the cell count: a spread-out order
            self.i += 1
            x, y = ctx.W * (0.04 + 0.92 * ((k % gx) + 0.5) / gx), ctx.H * (0.06 + 0.88 * ((k // gx) + 0.5) / gy)
            steps += [_step((), ("left",), (x, y), 1), _step((), (), (x, y), 1)]
        return Action("sequence", {"steps": steps}, {"atlas": self.name})


# ---- the portfolio for one game ---------------------------------------------------------------------------
FAMILIES = {
    "shooter": r"shoot|fire\b|firing|blast|destroy|enem|alien|invader|bullet|laser|asteroid|rocks?\b|waves? of|kill",
    "runner": r"\brun|runner|jump|hop|platform|climb|obstacle|hurdle|rooftop|flap|endless",
    "racing": r"\brac|drive|driving|car\b|road|lap\b|steer|throttle|highway|track",
    "dodge": r"dodge|avoid|survive|stay alive|falling|evade|as long as",
    "collect": r"collect|pick up|gather|catch|coins?|orbs?|eat\b",
    "click": r"click|tower|build|buy|upgrade|place|tap the|idle|incremental|shop|spawn|defen[cs]e",
}


def families(text: str) -> dict[str, int]:
    low = (text or "").lower()
    return {k: len(re.findall(p, low)) for k, p in FAMILIES.items()}


def build(brief, W: int, H: int, limit: int = 9) -> list[Arm]:
    """Arms for this brief, most promising first. `brief` is kestrel.brief.Brief."""
    text = brief.description + " " + brief.controls
    fam = families(text)
    mk = dict(brief.move_keys or {})
    L, R, U, D = mk.get("left"), mk.get("right"), mk.get("up"), mk.get("down")
    acts = [k for k in action_keys(brief.controls) if k not in (L, R, U, D)]
    a1 = acts[0] if acts else None
    low = brief.controls.lower()
    pointer = bool(brief.pointer)
    mouse_fire = pointer and bool(re.search(r"(click|mouse|button)[^.;]*(fire|shoot|throw|attack)|(fire|shoot|throw|attack)[^.;]*(click|mouse|button)|aim", low))
    jump = next((k for k in acts if re.search(r"\b%s\b[^.;]*(jump|flap|hop)|(jump|flap|hop)[^.;]*\b%s\b" % (re.escape(k), re.escape(k)), brief.controls, re.I)), None)
    if jump is None and U and re.search(r"jump", low):
        jump = U
    cand: list[tuple[float, Arm]] = []

    def add(score, arm):
        if all(arm.name != a.name for _, a in cand):
            cand.append((score, arm))

    fire = plus(*[hold(k) for k in acts[:2]]) if acts else None
    # shooters: keep the trigger down and keep moving
    if fire or mouse_fire:
        base = 3.0 + fam["shooter"]
        if mouse_fire:
            add(base + 1.5, AimFire(mk, "aim_fire", strafe=bool(mk), fire_keys=acts[:1] if not brief.fire_hold else ()))
            add(base + 0.2, Motif("fire_circle", plus(mouse_circle(), *( [cycle([k for k in (U, R, D, L) if k], 10)] if mk else []))))
            add(base - 0.5, Motif("fire_center", mouse_hold()))
        if fire and L and R:
            add(base + 1.0, Motif("fire_zigzag", plus(fire, zigzag(L, R, 14))))
            add(base + 0.4, Motif("fire_sweep_slow", plus(fire, zigzag(L, R, 40))))
        if fire and L and U:
            add(base + 0.8, Motif("fire_spin_thrust", plus(fire, hold(L), tap(U, 30, 6))))
            add(base + 0.3, Motif("fire_spin", plus(fire, hold(L))))
        if fire and len([k for k in (U, R, D, L) if k]) == 4:
            add(base + 0.6, Motif("fire_orbit", plus(fire, cycle([U, R, D, L], 12))))
        if fire:
            add(base - 0.8, Motif("fire_hold", fire))
            add(base - 1.0, Motif("fire_tap", plus(*[tap(k, 4) for k in acts[:2]])))
    # runners / platformers / flappers
    jk = jump or a1 or U
    if jk:
        base = 2.0 + fam["runner"]
        fwd = hold(R) if R else (lambda f, c: ((), (), None))
        add(base + 0.6, Motif("run_jump_12", plus(fwd, tap(jk, 12, 3))))
        add(base + 0.4, Motif("run_jump_24", plus(fwd, tap(jk, 24, 4))))
        add(base + 0.2, Motif("tap_8", tap(jk, 8, 2)))
        add(base + 0.0, Motif("run_jumphold", plus(fwd, tap(jk, 20, 10))))
        if L and R:
            add(base - 0.2, Motif("jump_zigzag", plus(zigzag(L, R, 20), tap(jk, 10, 4))))
    # racing
    if U and L and R:
        base = 1.5 + 1.5 * fam["racing"]
        add(base + 0.5, Motif("accel_wiggle", plus(hold(U), lambda f, c: (((L,) if f % 16 < 2 else (R,) if f % 16 in (8, 9) else ()), (), None))))
        add(base + 0.3, Motif("accel", hold(U)))
    # dodge / collect with movement only
    if L and R:
        base = 1.5 + fam["dodge"] + 0.5 * fam["collect"]
        add(base + 0.4, Motif("zigzag_10", zigzag(L, R, 10)))
        add(base + 0.2, Motif("zigzag_30", zigzag(L, R, 30)))
        if U and D:
            add(base + 0.3, Motif("orbit_12", cycle([U, R, D, L], 12)))
            add(base + 0.1, Motif("orbit_30", cycle([U, R, D, L], 30)))
        add(base - 0.3, Motif("hold_right", hold(R)))
        add(base - 0.4, Motif("hold_left", hold(L)))
    if U and not (L and R):
        add(1.0, Motif("hold_up", hold(U)))
    # pointer games
    if pointer:
        base = 1.5 + fam["click"]
        add(base + 0.8 + (1.0 if fam["shooter"] else 0.0), ClickMovers())
        add(base + 0.5, ClickGrid())
        add(base - 0.2, Motif("click_center", mouse_taps()))
        if re.search(r"hold", low):
            add(base + 0.1, Motif("hold_click_1s", lambda f, c: ((), (("left",) if f % 30 < 20 else ()), (c.W / 2, c.H / 2))))
            add(base + 0.0, Motif("hold_click_2s", lambda f, c: ((), (("left",) if f % 50 < 40 else ()), (c.W / 2, c.H / 2))))
    if pointer and (brief.drag or re.search(r"drag|hold the mouse|hold the (left )?(mouse )?button", low)):
        base = 2.5 + fam["click"]
        def wave(ax, period, amp):
            def fn(f, c):
                a = math.sin(2 * math.pi * (f % period) / period) * amp
                return (), ("left",), ((c.W * (0.5 + (a if ax == "x" else 0.0)), c.H * (0.5 + (a if ax == "y" else 0.0))))
            return fn
        add(base + 0.6, Motif("drag_wave_y", wave("y", 60, 0.30)))
        add(base + 0.4, Motif("drag_wave_x", wave("x", 60, 0.30)))
        add(base + 0.2, Motif("drag_wave_y_fast", wave("y", 24, 0.20)))
    if a1 and not cand:
        add(1.0, Motif("tap_8", tap(a1, 8, 2)))
    cand.sort(key=lambda x: -x[0])
    keep = [a for i, (sc, a) in enumerate(cand) if i < 3 or sc >= 2.5]      # the top three, and whatever the brief supports
    return keep[:limit]
