"""Commands -> harness actions. One small text DSL is shared by the coach, its controllers, the
kernels and the scripted layers, and compiled here into `sequence` programs.

Every rule below is taken from gga/inputs.py and gga/protocol.py (API 1.3):
  * a sequence step is the COMPLETE held state; a new program keeps a key down if it lists it again
    (no release/re-press), so re-sending the same open hold is free and re-arms the 10 s watchdog;
  * a program's last state stays held up to 10 s after it ends, then everything is released;
  * every reply except skip replaces the running program (a click cut short is released);
  * at most 8 keys; 200 steps; durations 0..10000 ms; x and y together, inside the viewport;
  * step i starts round(sum of earlier durations in frames) after the program start (20 fps), so
    durations are given in frames (duration_frames) to be exact.

DSL (coordinates on the 0..999 grid of the game area; chain with ';'):
    hold KEYS [MS]            keys joined by + ; "Mouse X Y" inside KEYS holds the left button at X Y
                              ("RMouse X Y" the right one); without MS the hold stays (open hold)
    tap KEY [N]               N presses (2 frames down, 1 up)
    click X Y | rclick X Y | clicks X Y N | move X Y [MS] | drag X1 Y1 X2 Y2 | wait MS | type TEXT
"""
from __future__ import annotations

import re

from gga.protocol import Action, normalize_key, valid_key, validate

FPS = 20
MAX_STEPS = 200
MAX_PROGRAM_FRAMES = 20 * 6           # a timed program never runs longer than 6 s
_ALIAS = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
          "spacebar": "Space", "space": "Space", "enter": "Enter", "return": "Enter", "esc": "Escape",
          "escape": "Escape", "shift": "Shift", "ctrl": "Control", "control": "Control", "tab": "Tab",
          "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft", "arrowright": "ArrowRight",
          "backspace": "Backspace", "alt": "Alt", "delete": "Delete"}
_LMB = {"mouse", "lmb", "leftmouse", "mouseleft", "click", "leftclick", "mouse1"}
_RMB = {"rmouse", "rmb", "rightmouse", "mouseright", "rightclick", "mouse2"}


def key(tok: str) -> str | None:
    """A key name the harness accepts, or None."""
    t = str(tok).strip().strip("'\"`")
    if not t:
        return None
    t = _ALIAS.get(t.lower(), t)
    return normalize_key(t) if valid_key(t) else None


def _frames(ms) -> int:
    return max(0, int(round(float(ms) * FPS / 1000.0)))


class Mapper:
    """0..999 grid over the game area <-> viewport pixels."""

    def __init__(self, width: int, height: int, box=None):
        self.W, self.H = int(width), int(height)
        self.box = box or (0, 0, self.W, self.H)       # in viewport pixels

    def px(self, gx, gy) -> tuple[int, int]:
        x0, y0, x1, y1 = self.box
        x = x0 + (float(gx) + 0.5) * (x1 - x0) / 1000.0
        y = y0 + (float(gy) + 0.5) * (y1 - y0) / 1000.0
        return min(max(int(x), 0), self.W - 1), min(max(int(y), 0), self.H - 1)


def parse(text: str) -> list[tuple]:
    """DSL text -> ops. Unknown commands and bad arguments are dropped, never raised."""
    ops = []
    for part in re.split(r"[;\n]+", str(text or "")):
        toks = part.strip().strip("`").split()
        if not toks:
            continue
        verb, args = toks[0].lower().rstrip(":"), toks[1:]
        try:
            if verb in ("click", "rclick", "lclick"):
                ops.append(("click", float(args[0]), float(args[1]), "right" if verb == "rclick" else "left"))
            elif verb == "clicks":
                ops.append(("clicks", float(args[0]), float(args[1]), min(40, max(1, int(float(args[2]))))))
            elif verb in ("move", "hover", "aim"):
                ops.append(("move", float(args[0]), float(args[1]), float(args[2]) if len(args) > 2 else 0.0))
            elif verb == "drag":
                x1, y1, x2, y2 = (float(v) for v in args[:4])    # fewer than four numbers: dropped
                ops.append(("drag", x1, y1, x2, y2))
            elif verb in ("wait", "sleep", "pause"):
                ops.append(("wait", float(args[0]) if args else 200.0))
            elif verb in ("tap", "press", "key"):
                k = key(args[0])
                n = min(30, max(1, int(float(args[1])))) if len(args) > 1 else 1
                if k:
                    ops.append(("tap", k, n))
            elif verb == "type":
                for ch in " ".join(args)[:40]:
                    k = key("Space" if ch == " " else ch)
                    if k:
                        ops.append(("tap", k, 1))
            elif verb in ("hold", "keys"):
                keys, button, xy, ms, nums = [], None, None, None, []
                flat = re.split(r"[+\s,]+", " ".join(args))
                i = 0
                while i < len(flat):
                    t = flat[i]
                    if not t:
                        i += 1
                        continue
                    low = t.lower()
                    if low in _LMB or low in _RMB:
                        button = "right" if low in _RMB else "left"
                        if i + 2 < len(flat) and _num(flat[i + 1]) and _num(flat[i + 2]):
                            xy = (float(flat[i + 1]), float(flat[i + 2]))
                            i += 2
                    elif _num(t):
                        nums.append(float(t))
                    else:
                        k = key(t)
                        if k and k not in keys:
                            keys.append(k)
                    i += 1
                # a single leftover digit with no keys is the digit key; otherwise numbers are the duration
                if nums and not keys and button is None and len(nums) == 1 and nums[0] in range(10):
                    keys.append(str(int(nums[0])))
                elif nums:
                    ms = nums[-1]
                if keys or button:
                    ops.append(("hold", tuple(keys[:8]), button, xy, ms))
        except (IndexError, ValueError, OverflowError):
            continue
    # numbers a model can write but an input cannot use (inf, nan, 1e30) drop the whole command
    return [op for op in ops if all(not isinstance(v, float) or (v == v and abs(v) < 1e6) for v in _flat(op))]


def _flat(op):
    for v in op:
        if isinstance(v, tuple):
            yield from _flat(v)
        else:
            yield v


def _num(t: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", t))


def compile_ops(ops: list[tuple], m: Mapper, pointer=None) -> tuple[list[dict], bool]:
    """ops -> sequence steps (duration_frames). Returns (steps, open_hold): open_hold is True when the
    program ends in a hold without a duration (it stays until replaced)."""
    steps: list[dict] = []
    open_hold = False

    def add(keys=(), buttons=(), xy=None, frames=0):
        st = {"keys": list(keys), "buttons": list(buttons), "duration_frames": int(max(0, frames))}
        if xy is not None:
            st["x"], st["y"] = m.px(*xy)
        steps.append(st)

    for op in ops:
        open_hold = False
        kind = op[0]
        if kind == "click":
            add((), (), (op[1], op[2]), 0)                 # arrive first: hover effects, then press
            add((), (op[3],), (op[1], op[2]), 2)
            add((), (), None, 1)
        elif kind == "clicks":
            for _ in range(op[3]):
                add((), ("left",), (op[1], op[2]), 1)
                add((), (), None, 1)
        elif kind == "move":
            add((), (), (op[1], op[2]), _frames(op[3]))
        elif kind == "drag":
            x1, y1, x2, y2 = op[1:5]
            add((), (), (x1, y1), 1)
            add((), ("left",), (x1, y1), 2)
            n = max(2, min(30, int((abs(x2 - x1) + abs(y2 - y1)) / 25)))
            for i in range(1, n + 1):
                add((), ("left",), (x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n), 1)
            add((), (), None, 1)
        elif kind == "wait":
            add((), (), None, max(1, _frames(op[1])))
        elif kind == "tap":
            for _ in range(op[2]):
                add((op[1],), (), None, 2)
                add((), (), None, 1)
        elif kind == "hold":
            _, keys, button, xy, ms = op
            if ms is None:
                add(keys, (button,) if button else (), xy, 0)
                open_hold = True
            else:
                add(keys, (button,) if button else (), xy, max(1, _frames(ms)))
        if len(steps) >= MAX_STEPS - 4:
            break
    steps = steps[:MAX_STEPS]
    if steps and not open_hold and (steps[-1]["keys"] or steps[-1]["buttons"]):
        add((), (), None, 0)                               # timed programs end released
    total = 0
    for st in steps:                                       # cap the timed part
        room = MAX_PROGRAM_FRAMES - total
        if st["duration_frames"] > room:
            st["duration_frames"] = max(0, room)
        total += st["duration_frames"]
    return steps, open_hold


def frames_of(steps: list[dict]) -> int:
    return sum(int(s.get("duration_frames", 0)) for s in steps)


def sequence(steps: list[dict], meta: dict | None = None) -> Action:
    return Action("sequence", {"steps": steps}, meta or {})


def skip(meta: dict | None = None) -> Action:
    return Action("skip", {}, meta or {})


def checked(steps: list[dict], m: Mapper) -> bool:
    """The harness's own arrival check (gga.protocol.validate) on a program: True when it would be accepted.
    The compiler above is written to pass it; this is the net under it, so a refusal can only come from the
    state held at the grid point (more than 8 keys down), never from the shape of what we send."""
    try:
        validate("sequence", {"steps": steps}, m.W, m.H)
        return True
    except Exception:  # noqa: BLE001
        return False


def from_text(text: str, m: Mapper, meta: dict | None = None):
    """DSL text -> (Action or None, frames of its timed part, open_hold)."""
    steps, open_hold = compile_ops(parse(text), m)
    if not steps or not checked(steps, m):
        return None, 0, False
    return sequence(steps, meta), frames_of(steps), open_hold


def state_key(steps: list[dict]) -> tuple:
    """Identity of an open hold (to avoid re-sending the same state every step)."""
    last = steps[-1] if steps else {}
    return (tuple(sorted(last.get("keys", []))), tuple(sorted(last.get("buttons", []))),
            last.get("x"), last.get("y"), len(steps))
