"""Final A, "simple first" (cfg use_simple, default off): one stateful model conversation per game for games
that WAIT or are SLOW (basics.Basics.tempo), with the CPU carrying out and checking every move.

Thesis (benchmark, handoff/benchmark_concentration.py): a plain look-think-act loop with a weaker model scores
about 0.50 on the slow games; Kestrel scores about 0.13 there. So in those games the model plays directly:
  * each reply is a short action script (PLAN, up to `simple_max_moves` moves) played by turnq.MoveQueue: a
    move is sent once the screen settled from the last one and is checked (no change twice -> stop);
  * the next turn shows the new screenshot with what each move did, the score before and after, and the
    experiment graph's facts about this exact screen (xgraph.report) - the conversation keeps its own past;
  * WAIT games think long (the game waits); SLOW games think short; LOOP names a spot the CPU clicks at
    `simple_loop_hz` while the model thinks (idle and clicker games: the model only chooses purchases).
No tournament, no judge, no bandit. FAST games stay with v14b's reflex players (core decides who plays).
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error

from PIL import Image

from . import act, marks
from .coach import DSL_DOC, Coach, data_url, grid_image
from .turnq import MoveQueue, split_moves

SIMPLE_SYSTEM = f"""You are playing a browser game that waits for you or moves slowly: a puzzle, board, card, turn-based, menu-driven, idle or management game. You see a screenshot with a faint 0-999 grid (magenta lines every 100). The harness carries out your moves one at a time, waits until the screen settles after each, and tells you exactly what each move changed. The score is the BEST value reached within the time limit, so make steady progress; never quit, never press pause, never open links, settings, credits or 'more games'.

{DSL_DOC}

Rules:
- Title, menu, dialog, tutorial or game-over screen: click PLAY / START / CONTINUE / OK / RETRY (the easiest level), or press the key the screen asks for. Name entry: type a short name, then Enter.
- Use the controls the brief names. Never drag unless the brief says drag. Click the exact centre of a button or tile.
- If a move changed nothing, it is not legal here: try something else. Inputs listed in FACTS as changing nothing must not be repeated.
- Idle or clicker game: put the main thing to click in LOOP (the harness clicks it several times a second while you think), and use PLAN for purchases and upgrades.
- Two built-in players are far stronger than you on their games; bind one with a KERNEL line when the game is exactly that:
  a classic 2048-style 4x4 sliding merge board with arrow keys: KERNEL: {{"type":"merge","box":[LEFT,TOP,RIGHT,BOTTOM]}}
  falling blocks (Tetris) in a well: KERNEL: {{"type":"blocks","box":[LEFT,TOP,RIGHT,BOTTOM],"cols":10,"rows":20,"keys":{{"left":KEY,"right":KEY,"rotate":KEY,"drop":KEY}},"hard":false}}
  (box = the board's outer edges on the 0-999 grid). Otherwise KERNEL: none.

Reply with exactly these lines:
SCORE: <the brief's score as shown on screen, one number, or ?>
SCREEN: <menu | playing | dialog | gameover> and what you see, one line
GOAL: <what the next moves achieve, one line>
PLAN: <1 to @N@ commands separated by ';'>
LOOP: <click X Y to repeat while you think, or none>
KERNEL: <none, or the JSON above>"""

_FIELD = re.compile(r"^\s*[*#\-\s]*(SCORE|SCREEN|GOAL|PLAN|LOOP|RULES|KERNEL)\s*\**\s*:\s*\**\s*(.*)$", re.I)
_LOOP = re.compile(r"click\s+(\d{1,3})\s+(\d{1,3})", re.I)


def parse(text: str) -> dict:
    out: dict = {}
    for line in str(text or "").splitlines():
        m = _FIELD.match(line)
        if m:
            k = m.group(1).upper()
            out.setdefault(k, m.group(2).strip().strip("`").strip())
    kern = out.get("KERNEL", "") or ""
    out["KERNEL_SPEC"] = None
    if "{" in kern:
        try:
            spec = json.loads(kern[kern.index("{"):kern.rindex("}") + 1])
            if isinstance(spec, dict) and spec.get("type") in ("merge", "blocks"):
                out["KERNEL_SPEC"] = spec
        except ValueError:
            pass
    loop = _LOOP.search(out.get("LOOP", "") or "")
    out["LOOP_XY"] = (int(loop.group(1)), int(loop.group(2))) if loop else None
    return out


class Talk(Coach):
    """One growing conversation per game. Past user turns keep their text; only the newest carries images."""

    def new_game(self, brief: str | None = None):
        super().new_game(None)
        self.turns: list[dict] = []
        self.brief = brief or ""

    def _run(self, gen, images, text, meta):
        t0 = time.time()
        out, err = "", None
        try:
            side = int(self.cfg.get("llm_image_side", 1024))
            content = [{"type": "image_url", "image_url": {"url": data_url(grid_image(im, side))}} for im in images]
            content.append({"type": "text", "text": text})
            sys_text = SIMPLE_SYSTEM.replace("@N@", str(int(self.cfg.get("simple_max_moves", 10))))
            keep = int(self.cfg.get("simple_memory_turns", 12))
            msgs = [{"role": "system", "content": sys_text}] + self.turns[-2 * keep:] + [{"role": "user", "content": content}]
            think = int(meta.get("think", 0))
            reply = int(self.cfg.get("simple_reply_tokens", 400))
            body = {"model": self.cfg["llm_model"], "messages": msgs, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                    "max_tokens": think + reply, "skip_special_tokens": True,
                    "chat_template_kwargs": {"enable_thinking": think > 0}}
            body.update(self.cfg.get("llm_extra_body") or {})
            timeout = float(self.cfg.get("simple_timeout_s", 60.0))
            ch = self._post(body, timeout)["choices"][0]
            msg = ch.get("message") or {}
            out = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
            if "PLAN" not in out.upper() or ch.get("finish_reason") == "length":
                thought = (msg.get("reasoning_content") or "").strip()
                fb = json.loads(json.dumps(body))
                fb.update(temperature=0.0, top_p=1.0, top_k=1, max_tokens=reply,
                          chat_template_kwargs={"enable_thinking": False})
                fb["messages"][-1]["content"][-1]["text"] += (
                    "\n\nYOUR ANALYSIS SO FAR (unfinished):\n" + thought[-2500:] + "\n\nNow reply in the required format.")
                left = max(5.0, timeout - (time.time() - t0))
                out = ((self._post(fb, left)["choices"][0].get("message") or {}).get("content") or "").strip()
                out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
                self.stats["fallbacks"] += 1
            self.stats["calls"] += 1
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
            self.stats["errors"] += 1
            if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)) and self.stats["errors"] % 3 == 0:
                self.ready = False
        took = time.time() - t0
        self.stats["seconds"] += took
        with self._lock:
            self._busy = False
            if gen != self._gen:
                return
            if out:
                self.turns += [{"role": "user", "content": text[-3000:]}, {"role": "assistant", "content": out[:1500]}]
                del self.turns[:-60]
            self._result = {"fields": parse(out) if out else {}, "raw": out, "error": err, "took_s": took, "meta": meta}


class SimpleLane:
    """Plays one game through the conversation. step() returns a command line, '' to wait, or None when the
    lane has nothing to do this grid point (core then lets the usual players act)."""

    def __init__(self, cfg: dict, talk, log=lambda *a: None, allow_drag: bool = False):
        self.cfg, self.talk, self.log = cfg, talk, log
        self.allow_drag = allow_drag
        self.q: MoveQueue | None = None
        self.report = ""
        self.asked_t = -1e9
        self.asks = 0
        self.replies = 0
        self.loop_xy = None
        self.loop_t = -1e9
        self.loop_clicks = 0
        self.score_before = None
        self.plan_text = ""
        self.moves_made = 0
        self.moves_planned = 0
        self.last_reply = {}
        self.dropped = 0
        self.marks: list = []
        self.mark_uses = 0
        self.mark_misses = 0

    def wants_ask(self) -> bool:
        return self.q is None and not self.talk.busy

    def ask(self, image: Image.Image, t: float, remaining: float, tempo: str, score, facts: str, brief: str,
            event: str = "") -> bool:
        think = int(self.cfg.get({"WAIT": "simple_think_wait", "MENU": "simple_think_menu"}.get(tempo, "simple_think_slow"), 0))
        lines = []
        if self.asks == 0:
            lines.append(f"Brief: {brief}")
        lines.append(f"Time {t:.0f}s, {remaining:.0f}s left. Score now: {score if score is not None else '?'}"
                     + (f" (before your last plan: {self.score_before})" if self.asks and self.score_before is not None else ""))
        if self.report:
            lines.append(f"Your last plan: {self.report}")
        if self.loop_xy:
            lines.append(f"LOOP in use: click {self.loop_xy[0]} {self.loop_xy[1]} ({self.loop_clicks} clicks so far).")
        if event:
            lines.append(f"Note: {event}")
        if facts:
            lines.append(facts)
        self.marks = []
        if self.cfg.get("use_marks"):
            try:
                self.marks = marks.find(image, int(self.cfg.get("marks_max", 40)))
            except Exception as e:  # noqa: BLE001
                self.log(f"marks error: {type(e).__name__}: {e}"[:200])
            if self.marks:
                image = marks.draw(image, self.marks)
                lines.append(marks.MARKS_NOTE)
        lines.append("This is the screen now. Reply in the required format.")
        ok = self.talk.ask([image], "\n".join(lines), {"t": t, "think": think, "why": "simple"})
        if ok:
            self.asks += 1
            self.asked_t = t
            self.score_before = score
            self.report = ""
        return ok

    def take(self, r: dict) -> str | None:
        """A reply: returns its SCORE text (for the score filter); installs the plan and loop."""
        f = r.get("fields") or {}
        self.replies += 1
        self.last_reply = f
        plan = str(f.get("PLAN") or "")
        if self.marks:
            n_hash = plan.count("#")
            plan, bad = marks.resolve(plan, self.marks)
            self.mark_uses += n_hash
            self.mark_misses += bad
            lp = str(f.get("LOOP") or "")
            if "#" in lp:
                lp, _ = marks.resolve(lp, self.marks)
                m = _LOOP.search(lp)
                f["LOOP_XY"] = (int(m.group(1)), int(m.group(2))) if m else None
        if not self.allow_drag:
            kept = [p for p in re.split(r"[;\n]+", plan) if p.strip() and not p.strip().lower().startswith("drag")]
            self.dropped += plan.count("drag") - sum(p.count("drag") for p in kept)
            plan = "; ".join(kept)
        items = split_moves(plan, int(self.cfg.get("simple_max_moves", 10)))
        self.plan_text = plan
        self.q = MoveQueue(items, self.cfg) if items else None
        self.moves_planned += len(items)
        if not items:
            self.report = "no usable command in PLAN; write commands from the command list."
        loop = f.get("LOOP_XY")
        if loop != self.loop_xy:
            self.loop_xy = loop
            if loop:
                self.log(f"simple: loop click at {loop}")
        self.log(f"simple ({r.get('took_s', 0):.1f}s): SCREEN={str(f.get('SCREEN'))[:50]} SCORE={f.get('SCORE')} "
                 f"PLAN={plan[:90]} LOOP={loop}")
        return f.get("SCORE")

    def step(self, t: float, view, sig, delta: float, lag: float, program_left: float) -> str | None:
        if self.q is not None:
            if program_left > 0:
                return ""
            cmd = self.q.step(t, view, sig, delta, lag)
            if cmd is None:
                self.report = self.q.report()
                self.moves_made += len(self.q.made)
                self.q = None
                return self._loop(t) or ""
            return cmd
        return self._loop(t)

    def _loop(self, t: float) -> str | None:
        if self.loop_xy is None:
            return None
        hz = float(self.cfg.get("simple_loop_hz", 6.0))
        n = 3
        if t - self.loop_t < n / max(hz, 0.5) - 1e-6:
            return None
        self.loop_t = t
        self.loop_clicks += n
        return f"clicks {self.loop_xy[0]} {self.loop_xy[1]} {n}"

    def summary(self) -> str:
        return (f"asks {self.asks}, replies {self.replies}, moves {self.moves_made}/{self.moves_planned}, "
                f"loop clicks {self.loop_clicks}, drags dropped {self.dropped}, marks used {self.mark_uses} "
                f"(unknown {self.mark_misses})")
