"""The contract between game gateway and agent: observations, actions, tools.

Every game exposes the same universal action space (keyboard + pointer), so
agents need no per-game code and games need no per-game tool definitions.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

from . import lockstep as ls

API_VERSION = "1.3"        # Observation, Action and tools(); bumped on any change to what agents must
                           # send or handle (a report field added to last_action, such as "notice", is not)
MAX_HOLD_MS = 10_000
# last_action["notice"] in local runs (gga/runner.py, gga/game.py main): why the harness
# played skip in place of the agent's reply, which never ends the game there.
NOTICES = {
    "decision_timeout": "your step() took over {limit_s:g} s, so skip was played in its place and its "
                        "reply was discarded (the evaluation service ends the game here)",
    "agent_exception": "your step() raised {error_class}, so skip was played in its place",
    "unusable_reply": "your step() returned an unusable reply, so skip was played in its place",
    "agent_restarted": "the agent process exited and was started again with a new Agent(), so skip "
                       "was played in its place",
}
LOAD_SETTLE_S = 5.0        # game time a mid-episode reload or relaunch spends loading (gga/browser.py)
# last_action["dropped"] entries are {"tool", "code", "reason"}: why the harness lost a
# program, the reason fixed per code (reload and relaunch restart the game from its start)
DROPPED = {
    "reload": ("the page left the game (a link or a navigation); the game was loaded again from its start"
               f" (at least {LOAD_SETTLE_S:g} s of game time pass while it loads)"),
    "relaunch": ("the browser crashed and was relaunched; the game restarted from its start"
                 f" (at least {LOAD_SETTLE_S:g} s of game time pass while it loads)"),
    "input_failed": "an input failed",
    "release_failed": "releasing the held state failed",
}
MAX_STEPS = 200            # a sequence's steps: 10 s of one-frame steps at 20 fps
MAX_KEYS = 8               # keys held at once (counting keys already held)
HISTORY_FRAMES = 8           # `history`: at most this many frames, evenly spread since the last look
BUTTONS = ("left", "middle", "right")

# Key names an action may use: any printable ASCII character ("a", "1", "/";
# a capital letter is sent as its lowercase key: hold Shift for a capital; a
# shifted character such as "!" or ">" is typed with Shift, as on a US
# keyboard) or one of these KeyboardEvent.key / .code names (Chromium's US layout).
# Case-insensitive aliases such as "space", "up", "esc" and "ctrl" are also accepted, and typed
# whitespace: "\n", "\r" and "\r\n" are Enter, "\t" is Tab and a no-break space is Space.
NAMED_KEYS = frozenset("""
    Alt AltGraph AltLeft AltRight ArrowDown ArrowLeft ArrowRight ArrowUp
    AudioVolumeDown AudioVolumeMute AudioVolumeUp Backquote Backslash
    Backspace BracketLeft BracketRight CapsLock Comma ContextMenu Control
    ControlLeft ControlRight Delete Digit0 Digit1 Digit2 Digit3 Digit4
    Digit5 Digit6 Digit7 Digit8 Digit9 End Enter Equal Escape F1 F10 F11 F12
    F2 F3 F4 F5 F6 F7 F8 F9 Home Insert KeyA KeyB KeyC KeyD KeyE KeyF KeyG
    KeyH KeyI KeyJ KeyK KeyL KeyM KeyN KeyO KeyP KeyQ KeyR KeyS KeyT KeyU
    KeyV KeyW KeyX KeyY KeyZ MediaPlayPause MediaTrackNext
    MediaTrackPrevious Meta MetaLeft MetaRight Minus NumLock Numpad0 Numpad1
    Numpad2 Numpad3 Numpad4 Numpad5 Numpad6 Numpad7 Numpad8 Numpad9
    NumpadAdd NumpadDecimal NumpadDivide NumpadEnter NumpadMultiply
    NumpadSubtract PageDown PageUp Pause Period PrintScreen Quote ScrollLock
    Semicolon Shift ShiftLeft ShiftRight Slash Space Tab
""".split())
# Playwright key names are case-sensitive; models often send "space" or "up".
_CANONICAL_KEYS = {k.lower(): k for k in NAMED_KEYS if not (len(k) == 4 and k.startswith("Key"))
                   and not (len(k) == 6 and k.startswith("Digit"))}
_KEY_ALIASES = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft",
                "right": "ArrowRight", "spacebar": "Space", "return": "Enter",
                "esc": "Escape", "ctrl": "Control", "del": "Delete"}
_TYPED_KEYS = {" ": "Space", "\xa0": "Space", "\t": "Tab", "\n": "Enter", "\r": "Enter", "\r\n": "Enter"}


def normalize_key(key: str) -> str:
    """A key name as the harness holds and lists it (held, program): "KeyW" is
    "w", "space" is "Space", "A" is "a", "\\n" is "Enter"."""
    key = str(key)
    if key in _TYPED_KEYS:                # typed whitespace would not survive strip()
        return _TYPED_KEYS[key]
    key = key.strip()
    if len(key) <= 1:
        # "W" would arrive as event.key "W" with Shift up, which games checking
        # for "w" miss; hold Shift for a capital.
        return key.lower() if "A" <= key <= "Z" else key
    low = key.lower()
    if len(low) == 4 and low.startswith("key") and low[3].isalpha():
        return low[3]                     # KeyboardEvent.code style: KeyW -> w
    if len(low) == 6 and low.startswith("digit") and "0" <= low[5] <= "9":
        return low[5]                     # Digit1 -> 1
    if low[0] == "f" and low[1:].isascii() and low[1:].isdigit() and 1 <= int(low[1:]) <= 24:
        return "F" + low[1:]              # f4 -> F4
    return _KEY_ALIASES.get(low) or _CANONICAL_KEYS.get(low, key)


class EpisodeEnded(RuntimeError):
    """An observation crossed the deadline or arrived after the episode stopped."""


@dataclass(slots=True)
class Observation:
    """What the agent sees each turn: one grid point of the game.

    The game runs at info["fps"] (20) frames per second on a fixed grid of
    decision points every info["grid_frames"] (4) frames; protocol.rules()
    says when a reply takes effect.

    image           the grid point's frame, JPEG at the game's viewport size
                    (info width x height), drawn before the inputs applied
                    there (page HTML or CSS that reacts to input may already
                    show them)
    elapsed_s       game seconds since this game's episode started; it starts
                    again near 0 when the same Agent is handed the next game
    info            the game brief: description, controls, remaining_s (game
                    seconds left; if the game renders much slower than real
                    time, the episode can end sooner, shortly before its
                    wall-clock allowance runs out), width and height (the
                    viewport); game_id, title and genre for the published
                    sample games only; the clock and limits: fps, grid_frames,
                    watchdog_frames, max_keys, max_steps
    frames          the frames since the previous grid point, oldest first, as
                    (elapsed_s, jpeg), the last one `image` (a frame whose
                    picture is not drawn within 5 s, 1 s just after such a
                    frame, shows the previous frame's)
    held            {"keys": [...], "buttons": [...], "pointer": [x, y] or None}
                    down after your reply's inputs; the pointer is None until
                    moved, and again after the page navigates (a reload, an
                    address change)
    program_left_s  seconds of the running program still to come
    last_action     how your previous reply went ({} before the first):
                    {"tool", "ok", "error"}, ok false when it was refused;
                    "received_frame" (the frame it counted as received at: the
                    frames run when it arrived, or the frames a full-speed game
                    would have run since the observation was handed out,
                    whichever is later), "run_frame" (the frames run),
                    "wall_latency_s" (handout to reply, wall clock; None without
                    a handout to time it from) and "frame" (the grid frame it
                    took effect at); "replaced" {"tool", "released"} when it cut
                    a program short (a last step due at that grid frame
                    included, when it would have pressed, scrolled or moved);
                    "dropped" [{"tool", "code", "reason"}, ...] the programs the
                    harness lost since your previous reply (code "reload" or
                    "relaunch": the game restarted from its start;
                    "input_failed" or "release_failed": an input, or the release
                    of the held state, failed; the reason a fixed text, DROPPED;
                    tool None when nothing was running); and in local runs
                    "notice" when the harness played skip in place of your reply
                    (NOTICES; the evaluation service sends none): a reply step()
                    returned is then not played, so do not count it as played
    frame           the episode frame this observation shows
    program         the running program from the step held now: a list of
                    {"keys", "buttons", "x", "y", "start_frame", "end_frame"} in
                    episode frames (x, y None without a pointer target); the
                    last entry ends where its state is released (watchdog) and
                    stays until then, even with no keys or buttons; [] before
                    the first program and once that state is released
    history         the frames between your previous observation and `frames`,
                    oldest first, as (elapsed_s, jpeg), at the size of `image`:
                    all of them up to HISTORY_FRAMES (8); otherwise 8 evenly
                    spread from the first after your previous observation to the
                    last before `frames`; never a frame handed out before; []
                    for a reply within one grid point. An entry's episode frame
                    is round(elapsed_s * info["fps"]). Do not keep whole
                    observations: frames are large.
    """
    image: bytes
    elapsed_s: float
    info: dict[str, Any] = field(default_factory=dict)
    frames: list[tuple[float, bytes]] = field(default_factory=list)
    held: dict[str, Any] = field(default_factory=dict)
    program_left_s: float = 0.0
    last_action: dict[str, Any] = field(default_factory=dict)
    frame: int | None = None
    program: list[dict[str, Any]] = field(default_factory=list)
    history: list[tuple[float, bytes]] = field(default_factory=list)


@dataclass(slots=True)
class Action:
    """One decision: a tool name from `tools()` and its parameters.

    meta holds the agent's own notes (model text, token usage). It is logged
    and never sent to the game; params and meta must contain only JSON values
    (str, int, float, bool, None, lists and dicts with string keys).
    """
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def notice(cause: str, limit_s: float = 0.0, error_class: str = "") -> str:
    """The fixed text of last_action["notice"] for `cause` (NOTICES); the limit is
    the caller's (gga.agent_worker.DECISION_LIMIT_S)."""
    return NOTICES[cause].format(limit_s=limit_s, error_class=str(error_class)[:64])


def fallback_action(meta: dict[str, Any] | None = None) -> Action:
    """What is played for a turn without a usable reply (an agent exception, an
    unusable answer): `skip`, so the running program plays on to its end (up
    to MAX_STEPS steps of MAX_HOLD_MS each, about 2000 s); the watchdog bounds
    only how long its last state stays held after that."""
    return Action("skip", {}, meta or {})


neutral_wait = fallback_action             # its API 1.1 name


def minutes_arg(text: str) -> float:
    """--minutes (gga/game.py, gga/runner.py and gga/gateway.py): positive; a cap of none is initialize's alone."""
    minutes = float(text)
    if not (math.isfinite(minutes) and minutes > 0):
        raise argparse.ArgumentTypeError(f"--minutes must be a positive number, not {text}")
    return minutes


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


def _conform(schema: dict[str, Any], value: Any, where: str) -> Any:
    """`value` checked against the subset of JSON Schema tools() uses, with
    integral floats as ints, tuples as lists and a known parameter sent as null
    left out (a required one is then missing); ValueError names the problem."""
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{where} must be one of {', '.join(map(str, schema['enum']))}, not {value!r}")
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{where} must be an object, not {type(value).__name__}")
        props = schema["properties"]
        value = {k: v for k, v in value.items() if not (v is None and k in props)}
        unknown = [k for k in value if k not in props]
        if unknown:
            raise ValueError(f"{where} has no parameter {unknown[0]!r}; "
                             + (f"it takes {', '.join(props)}" if props else "it takes none"))
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            raise ValueError(f"{where} needs {missing[0]!r}")
        for key, needs in schema.get("dependentRequired", {}).items():
            if key in value and any(n not in value for n in needs):
                raise ValueError(f"{where}: {key} and {', '.join(needs)} must be supplied together")
        return {k: _conform(props[k], v, f"{where}.{k}") for k, v in value.items()}
    if kind == "integer":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where} must be an integer, not {value!r}")
        if not schema.get("minimum", value) <= value <= schema.get("maximum", value):
            raise ValueError(f"{where} must be between {schema['minimum']} and {schema['maximum']}, "
                             f"not {value}")
    elif kind == "boolean" and not isinstance(value, bool):
        raise ValueError(f"{where} must be true or false, not {value!r}")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{where} must be a string, not {value!r}")
        if len(value) > schema.get("maxLength", len(value)):
            raise ValueError(f"{where} is longer than {schema['maxLength']} characters")
    elif kind == "array":
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{where} must be a list, not {type(value).__name__}")
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ValueError(f"{where} must have {schema.get('minItems', 0)} to "
                             f"{schema.get('maxItems', len(value))} items")
        return [_conform(schema.get("items", {}), v, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def check_action(tool: str, params: Any, width: int, height: int) -> dict[str, Any]:
    """An action's params checked against the tool's published schema (unknown
    or missing parameters, types, bounds); returns them normalized."""
    specs = {t.name: t for t in tools(width, height)}
    if tool not in specs:
        raise ValueError(f"unknown tool: {tool}; the tools are {', '.join(specs)}")
    return _conform(specs[tool].parameters, {} if params is None else params, tool)


def validate(tool: str, params: Any, width: int, height: int) -> dict[str, Any]:
    """A reply checked as the harness checks it on arrival: check_action, then its
    program's key names, keys per step, pointer bounds and durations
    (gga.inputs.Inputs.check_static); returns the checked params (key names as
    sent: the harness normalizes them when it plays them), a ValueError names the
    problem. It can still be refused at its grid point for the state held there
    (more than max_keys down, a wheel with Control or Meta held)."""
    from .inputs import Inputs                 # it imports this module
    params = check_action(tool, params, width, height)
    Inputs(SimpleNamespace(viewport=(width, height))).check_static(tool, params)
    return params


def valid_key(name: str) -> bool:
    """A key name the harness accepts: printable ASCII or one of NAMED_KEYS, once
    normalized (normalize_key: aliases such as "space" or "esc", any case)."""
    if not isinstance(name, str):
        return False
    name = normalize_key(name)
    return (len(name) == 1 and " " <= name <= "~") or name in NAMED_KEYS


@runtime_checkable
class Agent(Protocol):
    """The submission contract: one decision per call, given pixels and tools.

    One instance may play several games in a row (the evaluation service builds
    a single Agent for its whole run): a new game shows as obs.elapsed_s
    starting again near 0 (or, after a game that ended at its first
    observation, as the same elapsed_s with last_action {}).
    """

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action: ...


def _xy(width: int, height: int) -> dict[str, Any]:
    return {
        "x": {"type": "integer", "minimum": 0, "maximum": width - 1},
        "y": {"type": "integer", "minimum": 0, "maximum": height - 1},
    }


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }




_KEY = {"type": "string", "maxLength": 32}
_MS = {"type": "integer", "minimum": 1, "maximum": MAX_HOLD_MS}
_MS0 = {"type": "integer", "minimum": 0, "maximum": MAX_HOLD_MS}
_WHEEL = {"type": "integer", "minimum": -3000, "maximum": 3000}


def max_hold_frames() -> int:
    return ls.frames(MAX_HOLD_MS / 1000)


def rules() -> str:
    """The timing rules, for the `skip` and `sequence` descriptions: the
    evaluation service forwards tool descriptions verbatim, and agents are
    told the rules (they have no other global text)."""
    fps, grid_frames, hold = ls.FPS, ls.CADENCE, MAX_HOLD_MS // 1000
    ms = 1000 * grid_frames // fps
    return (f"Timing: the game keeps running while you decide, at {fps} frames per second "
            f"(obs.info fps). Grid points come every {grid_frames} frames ({ms} ms; obs.info grid_frames). "
            "Your reply counts as received at the frame the game had reached when it arrived, or, if "
            "the game renders slower than real time, at the frame it would have reached at full speed "
            "since your observation was handed out (whichever is later), and takes effect at the "
            f"first grid point after that frame (the next one only if it arrives within at most "
            f"{grid_frames - 1} frames, {1000 * (grid_frames - 1) // fps} ms, of your observation), and "
            "your next observation is that grid point (unless the episode ends first): obs.frame is its "
            "frame, its image is that frame as drawn before the inputs applied there (page HTML or CSS "
            "that reacts to input, such as :hover, may already show them); held, program and last_action "
            "are the state after those inputs. A reply replaces what is left of the running program "
            "(obs.program); skip and a refused reply (last_action ok false) leave it running. If an "
            "input fails, or the game is reloaded or relaunched (it restarts from its start, on the same "
            "grid), the running program is dropped and "
            "every key and button is released (last_action.dropped). Keys and buttons the replaced program "
            "pressed and would have released are released. A program's last state stays held for "
            f"{ls.frames(hold)} frames ({hold} s; obs.info watchdog_frames) after it ends unless a "
            "reply changes it (skip does not extend it), then everything is released. Steps start on "
            "frames; a step starts one frame later, with every step after it, if it would undo a press or "
            "release made since the previous frame, release a button that frame's move carried, move the "
            "pointer with a button pressed in that frame, or move the pointer a second time in that frame. "
            "obs.info remaining_s counts game time; if the game renders much slower than real time, the "
            "episode can end sooner, shortly before its wall-clock allowance runs out.")


def tools(width: int, height: int) -> list[ToolSpec]:
    """The universal action space, with pointer bounds set to the viewport."""
    xy = _xy(width, height)
    button = {"enum": list(BUTTONS)}
    keys = {"type": "array", "items": _KEY, "maxItems": MAX_KEYS}
    sequence_step = _obj({"keys": keys,
                          "buttons": {"type": "array", "items": {"enum": list(BUTTONS)},
                                      "maxItems": len(BUTTONS)},
                          **xy, "duration_ms": _MS0,
                          "duration_frames": {"type": "integer", "minimum": 0,
                                              "maximum": max_hold_frames()}}, [])
    sequence_step["dependentRequired"] = {"x": ["y"], "y": ["x"]}
    timing = rules()
    fps, hold = ls.FPS, MAX_HOLD_MS // 1000
    frames = (f" Durations: every step needs exactly one of duration_ms or duration_frames (0 is "
              f"allowed; the last step's state stays held until a reply changes it, at most {hold} s after "
              f"it ends; to release then, end with a step that holds nothing, duration 0). "
              f"Step i starts "
              f"round(sum of the earlier steps' durations in frames) frames after the program's "
              f"start, a duration_ms counting as duration_ms * {fps} / 1000 frames (ties to even).")
    return [
        # No unit in any description: an agent may reuse them verbatim with
        # x/y bounds of its own grid (scroll's dx and dy are wheel deltas, not
        # coordinates).
        ToolSpec("click", "Click at coordinates x, y (button: left unless given).",
                 _obj({**xy, "button": button}, ["x", "y"])),
        ToolSpec("move", "Move/hover the pointer to x, y without clicking.",
                 _obj(dict(xy), ["x", "y"])),
        ToolSpec("drag",
                 "Press at x, y, hold for hold_ms, move to x2, y2, release "
                 "(button: left unless given). "
                 "Use identical start and end coordinates for a held click. The pointer then moves "
                 "once per frame in short, even steps (a longer drag takes more frames; obs.program "
                 "shows them; none when the points are identical), and the button comes up the frame "
                 "after the last move: reply skip until it has (a reply that replaces it earlier "
                 "releases the button where the pointer is).",
                 _obj({**xy, "x2": xy["x"], "y2": xy["y"], "hold_ms": _MS, "button": button},
                      ["x", "y", "x2", "y2"])),
        ToolSpec("scroll", "Turn the mouse wheel at x, y: dy down (negative: up; 100 is one notch of "
                 "a mouse wheel), dx right (negative: left). The pointer moves there first. Refused while "
                 "Control or Meta is held, and when dx and dy are both 0.",
                 _obj({**xy, "dx": _WHEEL, "dy": _WHEEL}, ["x", "y", "dy"])),
        ToolSpec("press_key",
                 "Press a keyboard key (e.g. ArrowLeft, Space, Enter, w), "
                 "holding it for hold_ms before release (default 100, a tap; "
                 "to keep moving, hold longer or use sequence).",
                 _obj({"key": _KEY, "hold_ms": _MS}, ["key"])),
        ToolSpec("hold_keys",
                 "Hold several keys simultaneously for duration_ms, then release "
                 f"them (at most {MAX_KEYS} held in total, counting keys already down).",
                 _obj({"keys": {**keys, "minItems": 1}, "duration_ms": _MS}, ["keys", "duration_ms"])),
        ToolSpec("key_down",
                 "Hold a key down until key_up releases it or a later program does not hold it "
                 f"(a program's last state is released {MAX_HOLD_MS // 1000} s after it ends "
                 "unless a reply other than skip comes).",
                 _obj({"key": _KEY}, ["key"])),
        ToolSpec("key_up", "Release a key held by key_down.",
                 _obj({"key": _KEY}, ["key"])),
        ToolSpec("wait", "Replace the running program and wait duration_ms: keys and buttons that "
                 "program would have released itself come up, the rest stays held (release_inputs "
                 "true: release everything). To let the running program go on, reply skip instead.",
                 _obj({"duration_ms": _MS, "release_inputs": {"type": "boolean"}}, ["duration_ms"])),
        ToolSpec("sequence",
                 "Run a timed program while you think: each step is the COMPLETE "
                 "set of keys and mouse buttons to hold (anything else is released; "
                 f"at most {MAX_KEYS} keys), an optional pointer target x, y (both or neither), and how "
                 "long to hold it before the next step. A step with only a pointer target moves the pointer "
                 "and releases everything; to keep keys or buttons, list them again. "
                 "Returns at once; a new reply replaces what is left of it. In every tool, null counts "
                 "as leaving an optional parameter out."
                 + frames + " " + timing,
                 _obj({"steps": {"type": "array", "minItems": 1, "maxItems": MAX_STEPS,
                                 "items": sequence_step}},
                      ["steps"])),
        ToolSpec("skip", "Change nothing: the running program (obs.program) plays on, and the "
                 "state it holds stays held. " + timing,
                 _obj({}, [])),
    ]
