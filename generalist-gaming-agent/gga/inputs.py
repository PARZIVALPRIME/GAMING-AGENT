"""Input programs: desired keyboard, mouse-button and pointer states, each held
for a duration, executed on the game clock while the agent thinks.

A step is the complete set of keys and buttons to hold (anything else is
released), an optional pointer target, and how long to hold before the next
step. A program's last state persists until the next program or WATCHDOG_S
after the program ends, then everything is released; `skip` changes nothing
and does not extend it. A new program replaces the running one. The baseline
it starts from is what is held now, less what the replaced program would have
released itself (its last step's state): a replaced press or click is
released, and a key_down whose program has completed stays down. The nine
single-action tools compile to short programs that keep the baseline. A whole
program, key names included, is validated before any input is dispatched.

The host (gga/browser.py) supplies `page`, `viewport`, `elapsed()`, `frame`,
`episode_frame`, `frame_limit` and `run_frames()` (gga/lockstep.py). No task
runs programs on the clock: a program waits until the game is advanced
(advance()). Step i starts round(sum of the earlier steps' durations in frames)
frames after the program's start (a duration_ms counts as ms * FPS / 1000
frames, ties to even), and a step that would undo a change made in the same
inter-frame gap (a press then its release, a release then a re-press, a
button-held move then that button's release, a press then a move carrying
that button) or move the pointer a second time in it starts one frame later,
with every step after it (the Shift that a shifted character is typed with,
_press, is not a change): a game that reads input once per frame sees every
change, and a burst of moves cannot stall the game (each costs the page a
round trip). A move to where the pointer already is dispatches nothing. The
driver (gga/game.py) holds back the steps due at a grid frame, so a reply
arriving for that point replaces them (start_at_point); once the host's
`frame_limit` (the budget's last episode frame) has run, no program step goes
out, its release included: no frame would see it.
"""
from __future__ import annotations

import logging
import math
from fractions import Fraction
from typing import Any

from . import lockstep as ls
from .protocol import BUTTONS, DROPPED, MAX_HOLD_MS, MAX_KEYS, MAX_STEPS, max_hold_frames, normalize_key, valid_key

DEFAULT_HOLD_MS = 100
CLICK_MS = 100                        # button-down of a click, like a person's: engines that read
                                      # input once per frame (~10 fps under software rendering) miss 17 ms
DRAG_STEP_PX = 20                     # a drag's pointer moves are this long or less, rounded to pixels, one per frame,
                                      # so a game that follows the pointer a cell a frame keeps up
MAX_HELD_KEYS = MAX_KEYS              # in total, counting keys already held
WATCHDOG_S = MAX_HOLD_MS / 1000       # a program's last state outlives its end this long
MODIFIERS = frozenset("Shift ShiftLeft ShiftRight Control ControlLeft ControlRight Alt AltLeft "
                      "AltRight AltGraph Meta MetaLeft MetaRight".split())

# Some different names are one physical key (one KeyboardEvent.code, which
# Playwright and the page track): a shifted character and its key ("!" and "1"),
# a code name and its character ("Slash" and "/"), a left modifier and its plain
# name ("ShiftLeft" and "Shift"). Held keys go by the physical key, each held
# under the normalized name it was first pressed with.
SHIFTED, UNSHIFTED = '~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"   # a US keyboard's shifted characters
_ONE_KEY = {**dict(zip(SHIFTED, UNSHIFTED)),
            **dict(zip("Backquote Minus Equal BracketLeft BracketRight Backslash Semicolon Quote "
                       "Comma Period Slash".split(), "`-=[]\\;',./")),
            **{m + "Left": m for m in ("Shift", "Control", "Alt", "Meta")}}
# what a printable key types with Shift held: "a" -> "A", "1" -> "!", "/" -> "?"
_WITH_SHIFT = {**dict(zip(UNSHIFTED, SHIFTED)), **{c: c.upper() for c in "abcdefghijklmnopqrstuvwxyz"}}
_SHIFTS = frozenset({"Shift", "ShiftLeft", "ShiftRight"})
log = logging.getLogger(__name__)


def _key(name: str) -> str:
    """The physical key of a normalized name: "!" -> "1", "Slash" -> "/"."""
    return _ONE_KEY.get(name, name)


def _keys_of(step: dict[str, Any]) -> list[str]:
    """A step's keys, normalized, one name per key (the first), in order."""
    names: dict[str, str] = {}
    for name in map(normalize_key, step.get("keys", [])):
        names.setdefault(_key(name), name)
    return list(names.values())


def crashed(exc: BaseException) -> bool:
    """True for dead-browser errors ('target closed', page crash, a session
    known lost) that a relaunch can fix, as opposed to timeouts or bad parameters."""
    text = str(exc).lower()
    return ("crash" in text or "browser session lost" in text
            or ("internal error" in text and "page.capturescreenshot" in text)
            or ("closed" in text and any(
                w in text for w in ("target", "browser", "context", "page"))))


def navigating(exc: BaseException) -> bool:
    """A page evaluate cut short by a navigation (a game reloading itself)."""
    text = str(exc)
    return "context was destroyed" in text or "Cannot find context" in text


def _ms(params: dict, name: str, default: int | None = None, minimum: int = 1) -> int:
    ms = int(params[name] if default is None else params.get(name, default))
    if not minimum <= ms <= MAX_HOLD_MS:
        raise ValueError(f"{name} must be between {minimum} and {MAX_HOLD_MS}")
    return ms


def _point(params: dict, w: int, h: int,
           names: tuple[str, str] = ("x", "y")) -> tuple[int, int]:
    if any(name not in params for name in names):
        raise ValueError(f"{names[0]} and {names[1]} must be supplied together")
    x, y = int(params[names[0]]), int(params[names[1]])
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"({x}, {y}) is outside the {w}x{h} viewport")
    return x, y


def drag_moves(x: int, y: int, x2: int, y2: int) -> int:
    """How many even moves a drag from (x, y) to (x2, y2) makes: steps of at most DRAG_STEP_PX."""
    return max(1, math.ceil(math.hypot(x2 - x, y2 - y) / DRAG_STEP_PX))


def _thousandths(step: dict[str, Any]) -> int:
    """A step's duration in thousandths of a frame (exact, so rounding is too)."""
    if "duration_frames" in step:
        return int(step["duration_frames"]) * 1000
    return int(step.get("duration_ms", 0)) * ls.FPS


def schedule(steps: list[dict[str, Any]], f0: int, keys: set[str], buttons: set[str],
             pointer: tuple[int, int] | None = None,
             gap: tuple[set[str], set[str], set[str] | None] | None = None
             ) -> tuple[list[int], int, int]:
    """Start frames for `steps` begun at frame f0 from the held state (keys,
    buttons, pointer), and the program's end frame, after the one-frame rule
    (module docstring); `gap` is what already changed since frame f0 ran
    (keys, buttons, and the buttons held during its pointer move, None if the
    pointer has not moved). Returns (starts, end, frames the rule added)."""
    cum, nominal = 0, []
    for step in steps:
        nominal.append(round(Fraction(cum, 1000)))
        cum += _thousandths(step)
    end = round(Fraction(cum, 1000))
    keys, buttons = set(map(_key, keys)), set(buttons)
    changed_k, changed_b = (set(), set()) if gap is None else (set(gap[0]), set(gap[1]))
    moved = None if gap is None or gap[2] is None else set(gap[2])
    at, shift, starts = f0, 0, []
    for nom, step in zip(nominal, steps):
        f = f0 + nom + shift
        nk, nb = set(map(_key, _keys_of(step))), set(step.get("buttons", []))
        target = (int(step["x"]), int(step["y"])) if "x" in step else None
        kept = buttons & nb
        moves = target is not None and target != pointer
        if f == at and ((keys ^ nk) & changed_k or (buttons ^ nb) & changed_b
                        or (buttons - nb) & (moved or set())
                        or (moves and (moved is not None or kept & changed_b))):
            shift += 1
            f += 1
        if f != at:
            at, changed_k, changed_b, moved = f, set(), set(), None
        if moves:
            moved = kept
        changed_k |= keys ^ nk
        changed_b |= buttons ^ nb
        keys, buttons, pointer = nk, nb, target or pointer
        starts.append(f)
    return starts, f0 + end + shift, shift


class Inputs:
    """The page's input state and the programs that drive it."""

    def __init__(self, host: Any) -> None:
        self.host = host
        self.keys: set[str] = set()                      # keys down right now
        self.buttons: set[str] = set()                   # mouse buttons down
        self.pointer: list[int] | None = None            # where the pointer was last moved
        self._ends = 0.0                                 # when the running steps finish
        # the program as (start frame, step), and the frame its last state is released
        self._lprog: list[tuple[int, dict[str, Any]]] | None = None
        self._lnext = 0                                  # its first step not yet applied
        self._lend = 0                                   # the frame its last step ends
        self._lrelease = 0
        self._ltool: str | None = None                   # the tool it came from
        self._lagent = False                             # an agent's program (not a start policy)
        # the frame inputs last went out at, the keys and buttons changed since it ran, and the
        # buttons held during its pointer move (None: no move); schedule()'s gap
        self._gap = (-1, set(), set(), None)
        self.drops: list[dict[str, Any]] = []            # programs lost to an input failure, for Game
        self.lost: str | None = None                     # the tool whose program a browser death cut
        self.input_timeouts = 0                          # moves and wheel turns the page did not confirm (episode)
        self._documents = 0                              # documents the page has loaded (new_document)
        self._sent: dict[str, str] = {}                  # held key -> the name it went down as (_press)

    def held(self) -> dict[str, Any]:
        return {"keys": sorted(self.keys), "buttons": sorted(self.buttons),
                "pointer": None if self.pointer is None else list(self.pointer)}

    def program_left(self) -> float:
        return max(0.0, self._ends - self.host.elapsed())

    def program(self, origin: int = 0) -> list[dict[str, Any]]:
        """The running program from the step held now, in frames since `origin`;
        the last entry ends where its state is released, and stays until then.
        [] before the first program and once that state is released."""
        prog = self._lprog
        if prog is None:
            return []
        out = []
        for i in range(max(self._lnext - 1, 0), len(prog)):
            start, step = prog[i]
            end = prog[i + 1][0] if i + 1 < len(prog) else self._lrelease
            out.append({"keys": _keys_of(step), "buttons": list(step.get("buttons", [])),
                        "x": step.get("x"), "y": step.get("y"),
                        "start_frame": start - origin, "end_frame": end - origin})
        return out

    def at_stake(self) -> str | None:
        """The tool whose program losing the page now would cut, one
        that has not ended or still holds its last state (a finished tap
        loses nothing)."""
        if self._lprog is None or not (self.host.frame < self._lend or self.keys or self.buttons):
            return None
        return self._ltool

    def new_document(self) -> None:
        """The page loaded a new document (a reload, an address change), which
        has not seen the pointer: the next move goes out."""
        self.pointer = None
        self._documents += 1

    def reset(self) -> None:
        """The browser died: nothing is held any more, and no program runs
        (what it cut stays known through a relaunch that fails and is retried)."""
        self.lost = self.at_stake() or self.lost
        self.keys.clear()
        self._sent.clear()
        self.buttons.clear()
        self.pointer = None
        self._lprog = None
        self._ends = self.host.elapsed()
        self._gap = (-1, set(), set(), None)

    def cancel(self) -> None:
        self._lprog = None
        self._ends = self.host.elapsed()

    async def _evaluate(self, js: str, arg: Any = None) -> Any:
        """A page evaluate that a navigation in progress does not fail (None
        then): the input events themselves need no page context."""
        try:
            return await (self.host.page.evaluate(js, arg) if arg is not None else self.host.page.evaluate(js))
        except Exception as exc:
            if not navigating(exc):
                raise
            return None

    async def focus(self) -> None:
        """Keyboard-focus the game canvas; clicks elsewhere steal focus."""
        await self._evaluate("document.querySelector('canvas')?.focus()")

    async def release(self) -> None:
        await self.apply({})

    async def release_raw(self) -> None:
        """Release every key and button with input events only (no page
        evaluate, which a broken page may not answer), each on its own."""
        kb, mouse = self.host.page.keyboard, self.host.page.mouse
        frame = self.host.frame
        if self._gap[0] != frame:
            self._gap = (frame, set(), set(), None)
        _, gap_keys, gap_buttons, _ = self._gap
        for key in sorted(self.keys, key=lambda k: (k in MODIFIERS, k)):
            try:
                await kb.up(self._sent.pop(key, key))
            except Exception:
                pass
            self.keys.discard(key)
            gap_keys.add(_key(key))
        for button in sorted(self.buttons):
            try:
                await mouse.up(button=button)
            except Exception:
                pass
            gap_buttons.add(button)
            self.buttons.discard(button)

    async def perform(self, steps: list[dict[str, Any]]) -> None:
        """Run steps to their end, inline (start policies)."""
        end = await self._lock_start(steps, None, agent=False)
        await self.advance(end - self.host.frame)
        # nothing of it remains, its end included (a first load times it before the episode clock)
        self._lprog, self._ends = None, 0.0

    def check_static(self, tool: str, params: dict[str, Any]) -> None:
        """Everything about a reply that does not depend on the held state
        (its params already checked against the tool schema): key names, keys
        per step, pointer bounds, durations, the step count. Reads no input
        state, so any thread may call it."""
        if tool != "skip":
            self._validate(self.steps(tool, params, baseline=(set(), set()), physical=(set(), set())), tool)

    def _validate(self, steps: list[dict[str, Any]], tool: str | None = None) -> None:
        if not 1 <= len(steps) <= MAX_STEPS:
            raise ValueError(f"a program has 1..{MAX_STEPS} steps")
        for i, step in enumerate(steps):
            try:
                self.check(step)
            except ValueError as exc:             # a sequence's step is named, as the schema's refusals do
                if tool != "sequence":
                    raise
                raise ValueError(f"sequence.steps[{i}]: {exc}") from None

    # -- programs ------------------------------------------------------------
    async def start_at_point(self, tool: str, params: dict[str, Any]) -> dict[str, Any]:
        """At a grid frame whose due steps the driver held back: start
        a reply's program there, or (skip, a refusal) let the running one go on.
        Returns {} or {"ok": False, "error"} for a refusal (the held-state
        limits), plus "replaced" when a program was cut short (its last step,
        held back at this frame, included when it would press, scroll or move;
        _adds). A failed input
        drops the program (self.drops); a crash propagates."""
        if tool != "skip":
            try:
                steps = self.steps(tool, params)
                self._validate(steps, tool)
            except ValueError as exc:
                await self._lock_apply_due()
                return {"ok": False, "error": str(exc)}
            prog, before = self._lprog, (set(self.keys), set(self.buttons))
            # cut short: it had not ended, or its last step, due at this very frame, would have
            # pressed or moved something (a last step that only releases ends it here)
            cut = prog is not None and self._lagent and (
                self.host.frame < self._lend or any(map(self._adds, (s for _, s in prog[self._lnext:]))))
            old = self._ltool
            await self._lock_start(steps, tool)
            if cut:
                released = {"keys": sorted(before[0] - self.keys),
                            "buttons": sorted(before[1] - self.buttons)}
                log.info("%s replaced %s at frame %d, releasing %s", tool, old, self.host.frame, released)
                return {"replaced": {"tool": old, "released": released}}
            return {}
        await self._lock_apply_due()
        return {}

    def _adds(self, step: dict[str, Any]) -> bool:
        """Would this not yet applied step press a key or button, scroll, or move the pointer?"""
        held = set(map(_key, self.keys))
        return bool(set(map(_key, _keys_of(step))) - held or set(step.get("buttons", ())) - self.buttons
                    or step.get("wheel") or ("x" in step and [int(step["x"]), int(step["y"])] != self.pointer))

    async def _lock_start(self, steps: list[dict[str, Any]], tool: str | None,
                          agent: bool = True) -> int:
        """Replace the program; steps whose start has come are applied now.
        Returns the frame the program ends on."""
        f0 = self.host.frame
        frame, gk, gb, gm = self._gap
        starts, end, shift = schedule(steps, f0, self.keys, self.buttons,
                                      None if self.pointer is None else tuple(self.pointer),
                                      (gk, gb, gm) if frame == f0 else None)
        if shift:
            log.info("%s: the one-frame rule delayed steps by %d frame(s)", tool or "start policy", shift)
        self._lprog, self._lnext = list(zip(starts, steps)), 0
        self._ltool, self._lagent = tool, agent
        self._lend, self._lrelease = end, end + ls.frames(WATCHDOG_S)
        self._ends = self.host.elapsed() + (end - f0) / ls.FPS
        await self._lock_apply_due()
        return end

    async def drop(self, code: str, error: BaseException) -> None:
        """Lose the running program: release everything by input events only,
        so frames and observations go on, and record why (the agent sees the
        code and its fixed reason, gga.protocol.DROPPED; the error, which can
        name the game's files, goes to the log)."""
        tool = self._ltool if self._lprog is not None else None
        self._lprog, self._lnext, self._ends = None, 0, self.host.elapsed()
        await self.release_raw()
        self.drops.append({"tool": tool, "code": code, "reason": DROPPED[code]})
        log.warning("dropped the %s program: %s: %s", tool, DROPPED[code], error)

    async def _lock_apply_due(self) -> None:
        limit = self.host.frame_limit
        if limit is not None and self.host.episode_frame >= limit:
            return                        # the budget's last frame has run: no frame would see an input
        prog = self._lprog
        while (prog is not None and self._lprog is prog and self._lnext < len(prog)
               and prog[self._lnext][0] <= self.host.frame):
            try:
                await self.apply(prog[self._lnext][1])
            except Exception as exc:
                if crashed(exc) or not (self._lagent and self._lprog is prog):
                    raise
                await self.drop("input_failed", exc)
                return
            if self._lprog is prog:
                self._lnext += 1
        if (prog is not None and self._lprog is prog and self._lnext == len(prog)
                and self.host.frame >= self._lrelease):
            self._lprog = None            # the last state outlived the agent: release it
            try:
                await self.release()
            except Exception as exc:
                if crashed(exc) or not self._lagent:
                    raise
                self._lprog = prog        # drop() reports it and releases by input events only
                await self.drop("release_failed", exc)

    async def advance(self, n: int, hold_last: bool = False) -> None:
        """Run the game n frames, applying each program step on its frame; with
        hold_last, steps due on the last frame are left for the caller (the
        driver at a grid point)."""
        target = self.host.frame + max(0, n)
        await self._lock_apply_due()
        while self.host.frame < target:
            stop = target
            prog = self._lprog
            if prog is not None:
                stop = min(stop, prog[self._lnext][0] if self._lnext < len(prog) else self._lrelease)
            await self.host.run_frames(max(1, stop - self.host.frame))
            if hold_last and self.host.frame >= target:
                break
            await self._lock_apply_due()

    # -- steps ---------------------------------------------------------------
    def check(self, step: dict[str, Any]) -> None:
        w, h = self.host.viewport
        keys, buttons = step.get("keys", []), step.get("buttons", [])
        if not (isinstance(keys, list) and all(isinstance(k, str) for k in keys)):
            raise ValueError("keys must be a list of key names")
        for key in keys:
            if not valid_key(key):
                raise ValueError(f"unknown key {key!r}: use a printable character or a key "
                                 "name such as ArrowLeft, Space, Enter, Shift, Escape, F5 "
                                 "(gga.protocol.NAMED_KEYS)")
        if len(_keys_of(step)) > MAX_HELD_KEYS:
            raise ValueError(f"hold at most {MAX_HELD_KEYS} keys at once (counting keys already held)")
        if not (isinstance(buttons, list) and set(buttons) <= set(BUTTONS)):
            raise ValueError(f"buttons are {', '.join(BUTTONS)}")
        if "x" in step or "y" in step:
            _point(step, w, h)
        if "wheel" in step:                   # scroll; Control or Meta with the wheel zooms the page
            if not any(step["wheel"]):
                raise ValueError("scroll needs dx or dy")
            if {"Control", "ControlRight", "Meta", "MetaRight"} & set(map(_key, _keys_of(step))):
                raise ValueError("scroll with Control or Meta held would zoom the page: release them first")
        if "duration_ms" in step and "duration_frames" in step:
            raise ValueError("a step takes duration_ms or duration_frames, not both")
        if "duration_ms" not in step and "duration_frames" not in step:
            raise ValueError("a step needs a duration: duration_ms or duration_frames")
        if "duration_frames" not in step:
            _ms(step, "duration_ms", minimum=0)
        else:
            frames = int(step["duration_frames"])
            if not 0 <= frames <= max_hold_frames():
                raise ValueError(f"duration_frames must be between 0 and {max_hold_frames()}")

    async def apply(self, step: dict[str, Any]) -> None:
        """Move the held keys, mouse buttons, and pointer to the step's state.

        Successful calls are recorded immediately so a partial Playwright
        failure leaves an honest held-state report. Dropped buttons come up
        before the move; retained buttons stay down for intentional drags;
        keyboard modifiers and newly pressed buttons follow the move. Modifiers
        go down before and come up after the other keys.
        """
        w, h = self.host.viewport
        key_order = dict.fromkeys(sorted(_keys_of(step), key=lambda k: k not in MODIFIERS))
        keys = set(map(_key, key_order))                 # physical keys; held ones keep their name
        buttons = set(step.get("buttons", []))
        kb, mouse = self.host.page.keyboard, self.host.page.mouse
        target = _point(step, w, h) if "x" in step or "y" in step else None
        frame = self.host.frame
        if self._gap[0] != frame:
            self._gap = (frame, set(), set(), None)
        _, gap_keys, gap_buttons, _ = self._gap
        for button in sorted(self.buttons - buttons):
            await mouse.up(button=button)
            self.buttons.discard(button)
            gap_buttons.add(button)
        if target is not None and list(target) != self.pointer:
            # one move: a drag's path is one move per frame (steps())
            documents = self._documents
            await mouse.move(*target)
            # a document loaded meanwhile may not have had the move
            self.pointer = list(target) if documents == self._documents else None
            self._gap = (frame, gap_keys, gap_buttons, set(self.buttons))   # the gap's move
            if await self._evaluate(   # the page has the move before the next frame
                    "([x, y]) => globalThis.__ggaLockstep && globalThis.__ggaLockstep.pointerAt(x, y)",
                    list(target)) is False:
                self.input_timeouts += 1
        if keys != set(map(_key, self.keys)):
            await self.focus()
        for key in sorted((k for k in self.keys if _key(k) not in keys), key=lambda k: (k in MODIFIERS, k)):
            await kb.up(self._sent.pop(key, key))
            self.keys.discard(key)
            gap_keys.add(_key(key))
        for key in key_order:
            if _key(key) not in map(_key, self.keys):
                await self._press(kb, key)
                gap_keys.add(_key(key))
        for button in sorted(buttons - self.buttons):
            await mouse.down(button=button)
            self.buttons.add(button)
            gap_buttons.add(button)
        if "wheel" in step:                   # last: it goes out with the keys this step holds
            await mouse.wheel(*step["wheel"])
            if await self._evaluate(   # the page has it before the next frame
                    "() => globalThis.__ggaLockstep && globalThis.__ggaLockstep.wheelSeen()") is False:
                self.input_timeouts += 1

    async def _press(self, kb: Any, key: str) -> None:
        """Press `key` as a US keyboard types it. With Shift held a printable
        key goes down as its shifted character ("a" as "A", "1" as "!"); a
        shifted character ("!", ">") pressed without Shift is typed with Shift,
        which goes down just before it and comes up just after (so the page
        sees shiftKey and the character, as when a person types it). The key
        comes up under the name it went down as (_sent)."""
        shift = any(k in _SHIFTS for k in self.keys)
        sent = _WITH_SHIFT.get(_key(key), key) if shift else key
        typed = not shift and key in SHIFTED
        if typed:
            await kb.down("Shift")
        try:
            await kb.down(sent)
        finally:
            if typed:
                await kb.up("Shift")
        self.keys.add(key)
        self._sent[key] = sent

    def baseline(self) -> tuple[set[str], set[str]]:
        """What a new program keeps: what is held now, less what the running
        program would have released itself (keys and buttons not in its last
        step); once a program has completed that is everything held."""
        keys, buttons = set(self.keys), set(self.buttons)
        if self._lprog is not None:
            last = self._lprog[-1][1]
            keys = {k for k in keys if _key(k) in map(_key, _keys_of(last))}
            buttons &= set(last.get("buttons", []))
        return keys, buttons

    def steps(self, tool: str, p: dict[str, Any], baseline: tuple[set, set] | None = None,
              physical: tuple[set, set] | None = None) -> list[dict[str, Any]]:
        """Every single-action tool is a short program that keeps the baseline
        held (baseline()); `sequence` is the program itself. What a tool
        presses is released first if it is physically down (a press is a
        transition; re-holding dispatches nothing) and released at the end."""
        base_keys, base_buttons = self.baseline() if baseline is None else baseline
        down_keys, down_buttons = (self.keys, self.buttons) if physical is None else physical
        held_keys, held_buttons = sorted(base_keys), sorted(base_buttons)

        def keep(**state: Any) -> dict[str, Any]:
            return {"keys": held_keys, "buttons": held_buttons, **state}

        def at(x: Any, y: Any) -> dict[str, int]:
            return {"x": int(x), "y": int(y)}

        def press(hold_ms: int, keys: list[str] = [], buttons: list[str] = [],
                  **where: int) -> list[dict[str, Any]]:
            pressed = set(map(_key, keys))
            rest_keys = [k for k in held_keys if _key(k) not in pressed]
            rest_buttons = [b for b in held_buttons if b not in buttons]
            # released where the pointer is: moving first would drag whatever is held
            again = bool(pressed & set(map(_key, down_keys))) or any(b in down_buttons for b in buttons)
            release = [keep(keys=rest_keys, buttons=rest_buttons, duration_ms=0)] if again else []
            return [*release,
                    keep(keys=[*rest_keys, *keys], buttons=[*rest_buttons, *buttons],
                         duration_ms=hold_ms, **where),
                    # The pointer is already at its target; releasing needs no second move.
                    keep(keys=rest_keys, buttons=rest_buttons, duration_ms=0)]

        if tool == "sequence":
            return list(p["steps"])
        if tool == "click":
            return press(CLICK_MS, buttons=[p.get("button", "left")], **at(p["x"], p["y"]))
        if tool == "move":
            return [keep(**at(p["x"], p["y"]), duration_ms=0)]
        if tool == "scroll":
            return [keep(**at(p["x"], p["y"]), wheel=[int(p.get("dx", 0)), int(p["dy"])], duration_ms=0)]
        if tool == "drag":
            hold = _ms(p, "hold_ms", DEFAULT_HOLD_MS)
            *start, down, up = press(hold, buttons=[p.get("button", "left")], **at(p["x"], p["y"]))
            (x, y), (x2, y2) = (p["x"], p["y"]), (p["x2"], p["y2"])
            # the hold in frames, then one move per frame, then the release
            down = {k: v for k, v in down.items() if k != "duration_ms"}
            down["duration_frames"] = max(1, round(Fraction(hold * ls.FPS, 1000)))
            if (x, y) == (x2, y2):
                return [*start, down, up]
            n = drag_moves(x, y, x2, y2)
            moves = [{**down, **at(round(x + (x2 - x) * i / n), round(y + (y2 - y) * i / n)), "duration_frames": 1}
                     for i in range(1, n + 1)]
            return [*start, down, *moves, up]
        if tool == "press_key":
            return press(_ms(p, "hold_ms", DEFAULT_HOLD_MS), keys=[normalize_key(p["key"])])
        if tool == "hold_keys":
            return press(_ms(p, "duration_ms"), keys=_keys_of(p))
        if tool == "key_down":
            key = normalize_key(p["key"])
            return [keep(keys=[*[k for k in held_keys if _key(k) != _key(key)], key], duration_ms=0)]
        if tool == "key_up":
            key = normalize_key(p["key"])
            self.check({"keys": [key], "duration_ms": 0})    # checked like key_down's: its step holds no key
            return [keep(keys=[k for k in held_keys if _key(k) != _key(key)], duration_ms=0)]
        if tool == "wait":
            if "release_inputs" in p and not isinstance(p["release_inputs"], bool):
                raise ValueError("release_inputs must be a boolean")
            if p.get("release_inputs") is True:
                return [{"keys": [], "buttons": [], "duration_ms": _ms(p, "duration_ms")}]
            return [keep(duration_ms=_ms(p, "duration_ms"))]
        raise ValueError(f"unknown tool: {tool}")
