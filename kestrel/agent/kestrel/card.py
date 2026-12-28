"""Game card (cfg use_card): one text-only model call turns the brief into facts the agent acts on.

The brief is the only game-specific text a hidden game sends, and regexes over it miss things ("Tap to fly through
the gaps between pipes" names no key word for a one-button game). At t=0, while the first screenshot is still being
taken, one no-thinking request returns a small JSON card: what kind of game it is, whether it waits for moves, how
the score works (bigger or smaller is better, per attempt or added up, time survived), how to start and restart,
which keys move and act, and which things to name for the object tracker. About 1-3 s; never on the step path.
"""
from __future__ import annotations

import json
import re
import time

from . import act
from .coach import Coach

FAMILIES = ("shooter", "platformer", "runner", "flappy", "racing", "dodge", "puzzle", "grid", "roguelike", "board",
            "cards", "clicker", "idle", "tower_defense", "strategy", "paddle", "blocks", "merge", "rhythm", "physics",
            "sports", "other")

CARD_SYSTEM = f"""You read the brief of a browser game an AI will play from screenshots, and fill in a JSON card. Reply with the JSON object only.
{{"family": one of {list(FAMILIES)},
 "turn_based": true ONLY if nothing on screen moves or counts down while the player does nothing (board/card games, roguelikes stepping one tile per press); real-time puzzles (timers, falling pieces) are false,
 "score": {{"what": "the quantity the brief calls the score, in a few words",
            "direction": "max" or "min" (min only if a smaller value is better, like a finishing time),
            "per_attempt": true if it starts again from zero after a game over, false if it keeps adding up,
            "survival": true if the score IS how long you stay alive or on track}},
 "start": [commands that start the game], "restart": [commands that start it again after a game over],
 "move": {{"left": KEY, "right": KEY, "up": KEY, "down": KEY}} (only the keys that exist),
 "action": [other KEYS the game uses], "mouse": "none" | "aim" | "click" | "drag",
 "objects": [one-word names of the kinds of things to track on screen, the player first, at most 6],
 "avoid": [names of things that hurt], "collect": [names of things to get],
 "tactic": "one sentence: how a good player scores"}}
Commands: tap KEY | @button (click the start/play button). KEY: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift or one character."""

_DEFAULT = {"family": "other", "turn_based": False,
            "score": {"what": "", "direction": "max", "per_attempt": None, "survival": False},
            "start": [], "restart": [], "move": {}, "action": [], "mouse": "none", "objects": [], "avoid": [],
            "collect": [], "tactic": ""}


def _cmds(v) -> list[str]:
    out = []
    for c in (v if isinstance(v, list) else [v] if isinstance(v, str) else []):
        c = str(c).strip()
        if re.match(r"(click|clicks|rclick|move|drag)\b", c, re.I):
            continue                                    # the card sees no screen: its coordinates would be invented
        if c == "@button" or (c and act.parse(c)):
            out.append(c[:40])
    return out[:4]


def _key(v):
    k = act.key(v) if isinstance(v, str) else None
    return k


def _words(v, n=6) -> list[str]:
    out = []
    for w in (v if isinstance(v, list) else []):
        w = re.sub(r"[^a-z0-9_]+", "_", str(w).strip().lower()).strip("_")
        if w and w not in out:
            out.append(w[:20])
    return out[:n]


def parse_card(text: str) -> dict | None:
    """The model's reply -> a validated card, or None when no JSON object can be read."""
    s = str(text or "")
    s = re.sub(r"(?s)<think>.*?</think>", "", s)
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        raw = json.loads(s[a:b + 1])
    except ValueError:
        try:
            raw = json.loads(re.sub(r",\s*([}\]])", r"\1", s[a:b + 1]).replace("'", '"'))
        except ValueError:
            return None
    if not isinstance(raw, dict) or not ({"family", "score", "turn_based"} & set(raw)):
        return None                                     # some other JSON (a KERNEL binding, say), not a card
    card = json.loads(json.dumps(_DEFAULT))
    fam = str(raw.get("family", "other")).strip().lower().replace(" ", "_").replace("-", "_")
    card["family"] = fam if fam in FAMILIES else "other"
    card["turn_based"] = bool(raw.get("turn_based"))
    sc = raw.get("score") if isinstance(raw.get("score"), dict) else {}
    card["score"]["what"] = str(sc.get("what", ""))[:80]
    card["score"]["direction"] = "min" if str(sc.get("direction", "max")).lower().startswith("min") else "max"
    pa = sc.get("per_attempt")
    card["score"]["per_attempt"] = pa if isinstance(pa, bool) else None
    card["score"]["survival"] = bool(sc.get("survival"))
    card["start"], card["restart"] = _cmds(raw.get("start")), _cmds(raw.get("restart"))
    mv = raw.get("move") if isinstance(raw.get("move"), dict) else {}
    card["move"] = {d: _key(mv[d]) for d in ("left", "right", "up", "down") if _key(mv.get(d))}
    card["action"] = [k for k in (_key(v) for v in (raw.get("action") or [])[:6]) if k]
    m = str(raw.get("mouse", "none")).lower()
    card["mouse"] = m if m in ("none", "aim", "click", "drag") else "none"
    card["objects"] = _words(raw.get("objects"))
    card["avoid"], card["collect"] = _words(raw.get("avoid")), _words(raw.get("collect"))
    card["tactic"] = str(raw.get("tactic", ""))[:200]
    return card


def gate_words(card: dict) -> str:
    """Words that open the coach's game-kind prompt lines (coach._GATES) for this card's family."""
    return {"runner": "runner jump", "flappy": "flap bird jump", "blocks": "falling block tetris",
            "paddle": "paddle ball", "merge": "tile merge 2048", "platformer": "jump"}.get(card.get("family"), "")


def summary(card: dict) -> str:
    sc = card["score"]
    how = ("time survived" if sc["survival"] else sc["what"] or "?") + \
          (", smaller is better" if sc["direction"] == "min" else "") + \
          ("" if sc["per_attempt"] is None else ", per attempt" if sc["per_attempt"] else ", adds up")
    parts = [f"{card['family']}{' (turn-based)' if card['turn_based'] else ''}", f"score: {how}"]
    if card["objects"]:
        parts.append("track: " + ", ".join(card["objects"]))
    if card["avoid"]:
        parts.append("avoid: " + ", ".join(card["avoid"]))
    if card["collect"]:
        parts.append("collect: " + ", ".join(card["collect"]))
    if card["tactic"]:
        parts.append("tactic: " + card["tactic"])
    return "; ".join(parts)


class Card(Coach):
    """The card request: text only, no thinking, one JSON object back."""

    def _run(self, gen, images, text, meta):
        t0 = time.time()
        out, err, card = "", None, None
        try:
            body = {"model": self.cfg["llm_model"], "temperature": 0.0, "top_p": 1.0, "top_k": 1,
                    "max_tokens": int(self.cfg.get("card_tokens", 400)), "skip_special_tokens": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "system", "content": CARD_SYSTEM}, {"role": "user", "content": text}]}
            msg = self._post(body, float(self.cfg.get("card_timeout_s", 20.0)))["choices"][0].get("message") or {}
            out = (msg.get("content") or "").strip()
            card = parse_card(out)
            self.stats["calls"] += 1
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
            self.stats["errors"] += 1
        took = time.time() - t0
        self.stats["seconds"] += took
        with self._lock:
            self._busy = False
            if gen != self._gen:
                return
            self._result = {"fields": {"CARD": card}, "raw": out, "error": err, "took_s": took, "meta": meta}
