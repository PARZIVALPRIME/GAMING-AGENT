"""Read the organizers' brief (description + controls) without a model.

This is the only game-specific text an agent gets, and it is available at frame 0, long before
any model answers. It yields: the keys the game uses, how to start/restart, whether the pointer
matters, and colour words bound to roles ("avoid orange squares" -> orange is bad).
"""
from __future__ import annotations

import re

COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "magenta", "cyan", "teal",
           "white", "black", "grey", "gray", "brown", "gold", "golden", "silver", "lime", "turquoise")
_BAD = r"avoid|dodge|evade|don'?t touch|do not touch|stay away|keep away|escape|flee|beware|hazard|danger|deadly|kills?"
_GOOD = r"collect|pick(?:ing)? up|gather|grab|eat|catch|get|take|reach|heal|bonus|power-?ups?|coins?"
_PATH = (r"stay (on|over|in|inside)|keep [^.;,]{0,24}\b(on|over|inside)\b|follow|remain on|ride|along|"
         r"\b(track|road|lane|path|line|rail|trail|route)\b")
_FOE = r"shoot|destroy|kill|attack|hit|blast|fire at|defeat|pop|smash|break|clear"
_AVOID = (r"\b(?:avoid\w*|dodg\w*|evad\w*|don'?t (?:touch|hit|get hit)|do not (?:touch|hit|get hit)|stay away|keep away|"
          r"hit by|crash\w* into)\b")
_IS_PLAYER = r"\b(?:guide|control|steer|move|you are|you're|play as|drive|fly|pilot)\s+(?:the |a |an |your )?(?:\w+ )?$"
_KEY_WORDS = {
    "space": "Space", "spacebar": "Space", "space bar": "Space", "enter": "Enter", "return": "Enter",
    "shift": "Shift", "ctrl": "Control", "control": "Control", "escape": "Escape", "esc": "Escape", "tab": "Tab",
    "up arrow": "ArrowUp", "down arrow": "ArrowDown", "left arrow": "ArrowLeft", "right arrow": "ArrowRight",
}


# "Score is time spent on the line", "scored on how long you stay", "the seconds your Core survives": the score
# itself is how long an attempt lasts, so a longer attempt is a better one by the game's own counter.
_SCORED = re.compile(r"\bscor\w*|\bpoints?\b|\bgoal\b|\bobjective\b|\baim is\b")
_LASTING = re.compile(r"\b(time spent|how long|as long as|long as possible|longest|seconds?|surviv\w*|stay(?:ing)? alive|"
                      r"time (?:alive|survived|on)|last(?:s|ed)?)\b")
# ... unless being quick is the point (a lap time, time left on a clock, fewest moves): there shorter is better.
_QUICK = re.compile(r"\b(fast(?:er|est)?|quick(?:er|est|ly)?|best time|lap\w*|time trial|speed ?run\w*|fewest|least|"
                    r"as few|shortest|remaining|left|finish\w*|complet\w*|under|within|before)\b")


def _score_is_duration(low: str) -> bool:
    return any(_SCORED.search(part) and _LASTING.search(part) and not _QUICK.search(part)
               for part in re.split(r"[.;!?\n]+", low))


class Brief:
    def __init__(self, description: str = "", controls: str = "", words: bool = False):
        self.words = words
        self.description, self.controls = str(description or ""), str(controls or "")
        text = (self.description + " " + self.controls)
        low = text.lower()
        c = self.controls.lower()
        self.arrows = bool(re.search(r"arrow", low))
        self.wasd = bool(re.search(r"\bwasd\b|\bw\s*[,/]?\s*a\s*[,/]?\s*s\s*[,/]?\s*d\b", low))
        self.move_keys = self._move_keys(low)
        self.action_keys = self._action_keys(text)
        self.pointer = bool(re.search(r"\bclick|\bmouse|\bpointer|\bcursor|\bdrag|\btap\b|\bhover|\bbutton", c))
        self.aim = bool(re.search(r"aim|move the mouse|mouse to (aim|look|turn)|cursor to aim", c))
        self.fire_hold = bool(re.search(r"hold (the )?(left )?(mouse|button|click)", c))
        self.drag = "drag" in c
        self.turn_based = bool(re.search(r"turn-based|turn based|one (grid )?step per press|each move|per move|"
                                         r"\bpuzzle\b|\bcard|\bboard\b|\bchess\b|solitaire|\bmatch-?3\b", low))
        self.explicit_turns = bool(re.search(r"\bturn[- ]based\b", low)) and not re.search(
            r"\b(?:not|isn't|never) (?:a )?turn[- ]based\b|\breal[- ]time\b", low)
        # The score is how long an attempt lasts (see _score_is_duration). Read from the description only.
        self.survival = _score_is_duration(str(description or "").lower())
        self.start = self._start(c)
        self.restart = self._restart(c) or self.start
        self.roles = self._roles(low)

    # -- keys -----------------------------------------------------------------
    def _move_keys(self, low: str) -> dict:
        keys = {}
        if self.arrows:
            keys = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
        elif self.wasd:
            keys = {"left": "a", "right": "d", "up": "w", "down": "s"}
        if re.search(r"\ba\s*(/|and|or|,)\s*d\b", low) and not keys:
            keys = {"left": "a", "right": "d"}
        if re.search(r"left (and|/|or) right arrow|arrow keys? to steer|steer", low) and self.arrows and \
                not re.search(r"up|down|jump|thrust|accelerat|fly|move in|all four|four direction", low):
            keys = {"left": "ArrowLeft", "right": "ArrowRight"}
        return keys

    def _action_keys(self, text: str) -> list[str]:
        out = []
        low = text.lower()
        for word, name in _KEY_WORDS.items():
            if re.search(r"\b" + re.escape(word) + r"\b", low) and name not in out:
                out.append(name)
        # single capital letters named as keys: "press R", "Q, W, E or R", "the X key"
        for m in re.finditer(r"(?:press|hit|tap|hold|key|keys|use|with)\s+((?:'?[A-Z0-9]'?(?:\s*(?:,|/|or|and)\s*)?)+)", text):
            for ch in re.findall(r"[A-Z0-9]", m.group(1)):
                k = ch.lower()
                if k not in out:
                    out.append(k)
        return out

    def _start(self, c: str) -> list[str]:
        """Start inputs in the order to try, as DSL commands ('@button' = find and click a button)."""
        out = []
        first = re.split(r"[.;]", c)[0]
        for chunk in (first, c):
            if re.search(r"(click|press|hit|tap|push|select)[^.;]{0,25}\b(play|start|begin|ok|go|new game|continue)\b|"
                         r"\b(play|start)\b button|click to (start|play|begin)", chunk) and not re.search(
                             r"(press|hit|tap) (space|enter|any key)[^.;]{0,12}(to )?(start|begin|play)", chunk):
                out.append("@button")
            if re.search(r"press space|hit space|space[^.;]{0,20}\b(start|begin|play)|\b(start|begin|play)[^.;]{0,20}space", chunk):
                out.append("tap Space")
            if re.search(r"press enter|enter to (start|begin|play)", chunk):
                out.append("tap Enter")
            if re.search(r"any key", chunk):
                out.append("tap Space")
            if re.search(r"click (anywhere|the screen|to)", chunk):
                out.append("click 500 500")
        out = [o for i, o in enumerate(out) if o not in out[:i]]
        seen, uniq = set(), []
        for o in out:
            if o not in seen:
                seen.add(o)
                uniq.append(o)
        return uniq

    def _restart(self, c: str) -> list[str]:
        out = []
        m = re.search(r"press\s+'?([a-z])'?\s+to\s+(restart|retry|play again|try again)", c)
        if m:
            out.append(f"tap {m.group(1)}")
        m = re.search(r"(restart|retry|again)[^.]*?press\s+'?([a-z])'?\b", c)
        if m:
            out.append(f"tap {m.group(2)}")
        if re.search(r"(again|after dying|after a (death|defeat|battle)|menu returns)[^.]*click|click[^.]*again", c):
            out.append("@button")
        if re.search(r"(space)[^.]*(again|after dying|restart)|(again|after dying)[^.]*space", c):
            out.append("tap Space")
        return [o for i, o in enumerate(out) if o not in out[:i]]

    # -- colour roles -----------------------------------------------------------
    def _roles(self, low: str) -> dict:
        """{'bad': [...], 'good': [...], 'path': [...], 'foe': [...]} of colour words, from the clause each
        colour word appears in."""
        roles = {"bad": [], "good": [], "path": [], "foe": []}
        for clause in re.split(r"[.;,]| and | but | while ", low):
            cols = [w for w in COLOURS if re.search(r"\b" + w + r"\b", clause)]
            if not cols:
                continue
            order = (("path", _PATH), ("bad", _BAD), ("foe", _FOE), ("good", _GOOD))
            if self.words:
                cols = [w for w in cols if not re.search(_IS_PLAYER, re.split(r"\b" + w + r"\b", clause)[0])]
                order = (("bad", _AVOID),) + order
            for role, pat in order:
                if re.search(pat, clause):
                    for col in cols:
                        if all(col not in v for v in roles.values()):
                            roles[role].append(col)
                    break
        return {k: v for k, v in roles.items() if v}

    def summary(self) -> str:
        return (f"move={self.move_keys} action={self.action_keys} pointer={self.pointer} aim={self.aim} "
                f"turn={self.turn_based} start={self.start} restart={self.restart} roles={self.roles}")
