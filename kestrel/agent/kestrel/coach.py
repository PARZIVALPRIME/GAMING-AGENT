"""The coach: one vision-language model, called in the background, never on the step() path.

It reads screenshots + the brief + what happened, and answers in a fixed text format. Its most
valuable outputs are a KERNEL binding or CODE (a controller that then plays at 5 Hz without it),
and, in turn-based games, the next move. step() only ever *polls* it.

Transport: OpenAI-compatible /v1/chat/completions (SGLang / vLLM / llama.cpp server). The request
parameters mirror the ones the public Qwen3.8-Flash-Next notebooks run with on this stack
(thinking via chat_template_kwargs, reasoning returned as reasoning_content).
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

DSL_DOC = """Commands (coordinates on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the thin magenta lines mark every 100; MS = milliseconds):
  click X Y | rclick X Y | clicks X Y N (N fast clicks) | move X Y [MS] | drag X1 Y1 X2 Y2
  tap KEY [N]              press KEY once (or N times)
  hold KEYS [MS]           hold keys joined by + for MS; without MS the hold continues until the next command
  hold KEYS+Mouse X Y [MS] also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS | type TEXT
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab.
Chain commands with ';' (they run in order, at most 6 s in total)."""

KERNEL_DOC = """KERNEL binds a built-in controller that plays every 0.2 s from the pixels (far faster than you). Give JSON on one line:
  {"type":"field","player":COLOUR,"good":[COLOURS],"bad":[COLOURS],"foe":[COLOURS],"path":COLOUR,"keys":{"left":KEY,"right":KEY,"up":KEY,"down":KEY},"aim":true|false,"fire":"mouse"|KEY|null,"keep":DISTANCE}
     moves the player toward good things and along the path colour, away from bad things (predicting their motion); with foes it lines up or aims the pointer (aim) and fires; keep = distance (0-999) to hold from foes, 0 = go to them. Give only the keys that move the player (two keys for left/right games). Leave out what does not apply.
  {"type":"click","targets":[COLOURS],"avoid":[COLOURS],"rate":N}   clicks the things of those colours (aim trainers, whack-a-mole, clickers)
  {"type":"cycle","keys":[KEYS]}                                   taps the keys in a cycle (2048-like merge games)
COLOUR is a word (red orange yellow green cyan blue purple pink brown white gray black) or [r,g,b] taken from COLOURS."""

CODE_DOC = """CODE is a Python controller for when no kernel fits. It runs every 0.2 s; control(s) returns one line of commands (the whole input state: keys, pointer and fire together), '' to keep the current input.
  s.find(colour, tol=40) -> blobs largest first; blob.x blob.y (centre) blob.w blob.h blob.n (pixels) blob.vx blob.vy (grid units per 50 ms) blob.name (colour word) blob.rgb
  s.things() -> every blob that is not background; s.moving() -> blobs that just changed; s.me() -> the blob that follows the movement keys (None until seen)
  s.lead(blob) -> (x,y) where it will be when the input lands; s.nearest(blobs, x, y); s.dist(a, b)
  s.col(colour, y0, y1) -> mean x of a colour in a horizontal band or None; s.share(colour, x0, y0, x1, y1) -> 0..1; s.pixel(x, y) -> (r,g,b)
  s.mem (dict kept between calls), s.t (seconds running), math, random. No imports, no while, no try, short code.
Example:
```python
def control(s):
    p = s.me() or s.nearest(s.find('white'), 500, 900)
    foes = s.find('red')
    if not p or not foes:
        return 'hold Space'
    f = s.nearest(foes, p.x, p.y)
    x, y = s.lead(f)
    return 'hold ArrowLeft+Space' if x < p.x - 15 else 'hold ArrowRight+Space' if x > p.x + 15 else 'hold Space'
```"""

# The prompt is v5.1's, word for word: it is the only one with a leaderboard result behind it (public 0.386).
# v6 reworded two lines (and v7.1, with them and the rest of v6, scored 0.352); they are kept as options:
#   cfg use_v6_scoring       the v6 SCORE instruction (with the v6 reading rules in parse_reply and core)
#   cfg use_free_code_prompt tells the coach that ordinary Python is fine in a controller (never tried on the
#                            leaderboard). The sandbox runs what the model writes whatever this line says.
_CODE_V51 = "math, random. No imports, no while, no try, short code."
_CODE_FREE = ("math and random are already there (no import needed). Plain Python only: no files, no network, "
              "no attributes starting with __. It runs five times a second: keep it short, no loops over pixels.")
_SCORE_V51 = "SCORE: the number shown as score/money/level, or ?"
_SCORE_V6 = 'SCORE: one numeric value for the CURRENT objective specified in the brief, only if visible or unambiguously computable from the screenshot. Never substitute best score, inventory, elapsed session time or a level number for a different objective. If unclear write ?.'
assert CODE_DOC.count(", " + _CODE_V51) == 1
# cfg use_jump_kernel: the one-button kernel (kernels.JumpKernel) is offered, and runners are pointed at it
_CYCLE_LINE = '  {"type":"cycle","keys":[KEYS]}                                   taps the keys in a cycle (2048-like merge games)'
_JUMP_LINE = ('\n  {"type":"jump","mode":"runner"|"flap","key":KEY|"click","player":COLOUR}  one-button games where the player stays at one x '
              'and the world scrolls left: runner presses KEY when an obstacle in the player\'s row is about to reach it '
              '(endless runners); flap presses KEY to keep the player in the gap of the next pipes (flappy games). '
              'Give player (its colour) for flap; it also restarts by pressing KEY when nothing moves.')
_RUNNER_V51 = "- Platformer / runner: move toward the goal (usually right), jump gaps and hazards; write CODE that jumps when a hazard is close ahead of the player."
# cfg use_blocks_kernel: the falling-block kernel (kernels.BlocksKernel)
_BLOCKS_LINE = ('\n  {"type":"blocks","box":[LEFT,TOP,RIGHT,BOTTOM],"cols":10,"rows":20,"keys":{"left":KEY,"right":KEY,"rotate":KEY,"drop":KEY},"hard":false}  '
                'falling-block games (Tetris-like): box = outer edges of the well (the playing field only) on the 0-999 grid, '
                'cols x rows = its cells; it reads the cells and places every piece itself. hard=true if the drop key drops at once.')
_BLOCKS_TACTIC = ("- Falling blocks (Tetris-like) in a rectangular well: MODE live and KERNEL blocks with the well's box and size; "
                  "keep it unless CONTROLLER says it cannot read the board.\n")
# cfg use_paddle_kernel: the paddle kernel (kernels.PaddleKernel)
_PADDLE_LINE = ('\n  {"type":"paddle","side":"bottom"|"top"|"left"|"right","keys":{"minus":KEY,"plus":KEY},"mouse":false,"launch":KEY|null}  '
                'paddle games (Pong, Breakout, catch what falls): side = where YOUR paddle is; minus/plus = the keys that move it '
                'left/up and right/down (or mouse true if the pointer moves it); launch = the key that serves a new ball. '
                'It finds the paddle and the ball itself and moves to where the ball will arrive.')
_PADDLE_TACTIC = "- Paddle / ball games (Pong, Breakout) and catching games: KERNEL paddle at once; keep it while the score rises.\n"
_RUNNER_JUMP = ("- One-button runner (only jump) or flappy game: KERNEL jump at once (runner or flap), then fix its binding if the score does not rise.\n"
                "- Platformer: move toward the goal (usually right), jump gaps and hazards; write CODE that jumps when a hazard is close ahead of the player.")

SYSTEM = f"""You are an expert video-game player and coach for a browser game you have never seen. It runs in real time and does not wait for you: your replies take seconds, so anything that needs reactions must be delegated to a controller that plays from the pixels five times a second. The score is the BEST value reached within the 10 minutes (points, money, levels, survival time ...); doing nothing scores 0, and after a game over the game should be restarted at once.

You get screenshots (oldest first, the last is NOW), the brief, COLOURS (what is on screen now, by colour), a log of what was tried, and your own notes from earlier.

{DSL_DOC}

{KERNEL_DOC}

{CODE_DOC}

How to decide:
- Menus, title, game-over, level-complete and dialog screens: STATE menu and an ACT that clicks the button or presses the key shown.
- Fast real-time games (shooters, dodging, racing, runners, paddle, catching, arena): bind a KERNEL if one fits, else write CODE. Take colours from COLOURS; the player is usually what moved with the keys. Check CONTROLLER (what it found, what it sent): if the player or the targets were not found, or the score is not rising, fix the binding.
- Turn-based games, puzzles, board and card games, anything where nothing moves until you act: MODE turns and one careful ACT; you are asked again as soon as the screen settles. One tap is one move.
- Clicker / idle / management / tower defence: MODE live, ACT with the clicks to make now (buy, build, upgrade, next wave); a click kernel for things to click fast.
- If the last inputs changed nothing, do something different. Never repeat an ACT that did nothing.

Tactics by kind of game (the score is the best value reached: after a game over start again at once):
- Clicker / idle / tycoon: clicks on the main button (clicks X Y 30), buy every upgrade as soon as it is affordable, open every tab; never reset or prestige.
- Tower defence: build beside the path near its start and at bends, upgrade with spare money, start the next wave early.
- Classic 4x4 2048 with arrow keys, beige empty squares and numbered pastel tiles: use MODE live and KERNEL {{"type":"merge","box":[LEFT,TOP,RIGHT,BOTTOM]}} (outer board edges on the 0-999 grid). It reads all cells and chooses legal merges. For other themes or rejected bindings use MODE turns or a cycle controller.
- Platformer / runner: move toward the goal (usually right), jump gaps and hazards; write CODE that jumps when a hazard is close ahead of the player.
- Shooter / arena: keep firing at the nearest enemy, keep moving, stay out of corners.
- Racing: hold accelerate; in top-down racers left/right ROTATE the car: steer by the angle between heading and road.
- Puzzle / board / cards / grid movement: MODE turns; work out the rule, make moves that make progress, chain several sure moves with ';' in one ACT, restart a level you cannot solve.
- Roguelike / adventure: explore, pick things up, take exits and stairs; do not walk into walls (each move may cost).
- Physics / golf / aiming: adjust direction and power from what the last shot did.
- Tutorials and dialogs: do exactly what the text says; the game often waits until you do.

Reply in exactly this format, one line each (CODE may span lines):
SCREEN: what is on screen now
STATE: menu | playing | gameover
SCORE: the number shown as score/money/level, or ?
LEARNED: rules and facts established so far, and what the last inputs did
PLAN: the tactic for the next 30 seconds
MODE: live | turns
ACT: one line of commands to run now
KERNEL: none | keep | {{json}}
CODE: none | keep | a ```python block"""

FIELDS = ("SCREEN", "STATE", "SCORE", "SCORE_BOX", "OBJECTS", "LEARNED", "PLAN", "MODE", "ACT", "KERNEL", "CODE")
_FIELD_RE = re.compile(r"^\s*[*#\-\s]*(" + "|".join(FIELDS) + r")\s*\**\s*:\s*\**\s*(.*)$", re.I)
# cfg use_looks: the coach names the things that matter with boxes; looks.py tracks them every step for controllers
_OBJECTS = ("OBJECTS: name x0 y0 x1 y1; name x0 y0 x1 y1 ... a tight box (0-999 grid, on the LAST screenshot) around ONE "
            "example of each kind of thing that matters: always the player, then enemies/hazards, pickups, goal, ball ... "
            "(one-word names), or keep if the earlier boxes are still right. Exactly like: "
            "OBJECTS: player 480 700 520 760; enemy 300 120 340 160; coin 610 400 630 420")
_LOOKS_API = ("\n  s.see(name) -> the thing you named in OBJECTS, found now by its looks (blob, with vx vy) or None; "
              "s.all(name) -> every thing that looks like it. Prefer these to colours: s.see('player'), s.all('enemy').")
# cfg use_skills: tested building blocks that return command lines, so a controller is a few lines of decisions
_SKILLS_API = ("  SKILLS (each returns a command line, '' when it does not apply; the movement keys come from the brief):\n"
               "  s.toward(target, extra='') hold the keys that move the player to target (blob or (x,y)); "
               "s.away(threats, radius=200) move away from the threats within radius (predicted); "
               "s.steer(target, avoid, radius=180) dodge first, else go to target; s.aim(target, fire=True) hold the mouse "
               "button on where target will be; s.both(a, b, ...) one command from several (first wins on opposite keys). "
               "'' means nothing applies (and keeps the current input), so always add a fallback with or. Example: "
               "return s.both(s.steer(s.see('coin'), s.all('enemy')), s.aim(s.see('enemy')))")

# v13 (cfg use_score_fix): the score the brief defines, never a speedometer (lab 5: "SCORE=? (... mph 40)" became 40)
_SCORE_FIX = ("SCORE: the quantity the BRIEF names as the score, as one number, or ? if it is not shown (never speed, "
              "lives, health, a timer or a best/high score unless the brief says that is the score)")
_SCORE_BOX = "SCORE_BOX: x0 y0 x1 y1 of a box around where that number is drawn (0-999 grid), or none"
_NOT_SCORE_UNITS = ("mph", "kmh", "km/h", "kph", "fps", "hp", "lives", "life", "health")
# v13 (cfg use_epoch_bandit): controllers are compared by the score they gained
_BANDIT_LINE = ("\n- CONTROLLERS lists every controller tried with the score it gained per minute, measured. The best one "
                "plays most of the time. Send an improved version of the best one (fix exactly what fails) rather than "
                "a new idea, unless all of them are near 0.")
_DECIDE_LAST = "- If the last inputs changed nothing, do something different. Never repeat an ACT that did nothing."
_MERGE_TACTIC = ("- Classic 4x4 2048 with arrow keys, beige empty squares and numbered pastel tiles: use MODE live and KERNEL "
                 "{\"type\":\"merge\",\"box\":[LEFT,TOP,RIGHT,BOTTOM]} (outer board edges on the 0-999 grid). It reads all cells "
                 "and chooses legal merges. For other themes or rejected bindings use MODE turns or a cycle controller.\n")
# v13 (cfg use_tactic_gate): a game-kind line goes into the prompt only when the brief mentions that kind of game
_GATES = {"jump": r"jump|flap|hop|leap|runner|obstacle|bird|dino",
          "blocks": r"tetr|block|piece|falling|clear.{0,20}(row|line)",
          "paddle": r"paddle|ball|bounce|brick|pong|catch",
          "merge": r"tile|merge|2048|slide"}


# cfg use_move_queue: several moves per turns-mode ACT, played on settled screens (turnq.MoveQueue)
_TURNS_V13 = ("- Turn-based games, puzzles, board and card games, anything where nothing moves until you act: MODE turns and "
              "one careful ACT; you are asked again as soon as the screen settles. One tap is one move.")
_TURNS_QUEUE = ("- Turn-based games, puzzles, board and card games, anything where nothing moves until you act: MODE turns. "
                "ACT may list up to 8 moves separated by ';' (tap ArrowUp; tap ArrowUp; tap ArrowLeft): they are played one "
                "at a time, each only after the screen has settled from the last, so no press is lost to an animation. "
                "The list stops early if a move changes nothing or the screen becomes another screen (new level, death, "
                "dialog), and you are asked again with a report. List every move you are sure of; one tap is one move.")


# cfg use_patient: games that wait for input get a planner's prompt, more thinking and longer memory
PATIENT_SYSTEM = f"""You are playing a browser game that WAITS for your input: a puzzle, board, card, turn-based or menu-driven game. Nothing on the board moves until you act, so you have time to think: use it to make every move count. The score is the BEST value reached within the 10 minutes of game time.

{DSL_DOC}

Each time you are asked you see the screen NOW (last screenshot), the brief, and what your previous moves did.
1. Work out the rules from the brief and from what your moves did. Keep them in LEARNED, and keep everything still true from your earlier LEARNED (it is your only memory).
2. Decide the goal for the next moves (what scores, what solves this level) and plan the moves that reach it.
3. ACT: up to 12 moves separated by ';' (for example: tap ArrowUp; tap ArrowUp; click 412 655; tap Space). One tap or one click is one move; clicks hit the exact centre of the thing on the 0-999 grid. The moves are played one at a time, each after the screen has settled from the last. The list stops early when a move changes nothing or the screen becomes another screen (new level, death, dialog), and you are asked again with a report.

Rules of thumb: never repeat a move that changed nothing; prefer moves that make sure progress; when a level cannot be solved any more, restart it the way the game allows; on menus, dialogs, tutorials and game-over screens click the button or press the key that starts or continues play. If the game moves by itself (real time), answer MODE: live.

Reply in exactly this format, one line each:
SCREEN: what is on the board now, briefly
STATE: menu | playing | gameover
SCORE: the number the brief names as the score, or ?
LEARNED: the rules and facts established so far (what each input does, what scores, what ends the game)
PLAN: the goal of the next moves and why
MODE: turns | live
ACT: the moves"""


def build_system(cfg: dict, brief: str | None = None) -> str:
    """The coach's system prompt. With use_tactic_gate and a brief, game-kind lines only where the brief calls for them."""
    low = (brief or "").lower()
    gate = bool(cfg.get("use_tactic_gate")) and brief is not None

    def want(kind):
        more = {"jump": r"|\bfly|flying|\bgaps?\b|pipe|\btap\b|gravity|endless|\brun\b|spike|helicopter|one.button",
                "blocks": "", "paddle": "", "merge": r"|2048|combine"}[kind] if cfg.get("use_wide_gate") else ""
        return not gate or re.search(_GATES[kind] + more, low) is not None

    assert SYSTEM.count("\n" + _SCORE_V51 + "\n") == 1 and SYSTEM.count(_MERGE_TACTIC) == 1
    system = SYSTEM
    if cfg.get("use_free_code_prompt") and cfg.get("use_soft_sandbox", True):
        system = system.replace(", " + _CODE_V51, ". " + _CODE_FREE)
    if cfg.get("use_v6_scoring"):
        system = system.replace("\n" + _SCORE_V51 + "\n", "\n" + _SCORE_V6 + "\n")
    elif cfg.get("use_score_fix"):
        system = system.replace("\n" + _SCORE_V51 + "\n", "\n" + _SCORE_FIX + "\n")
    if cfg.get("use_score_sensor"):
        line = next(x for x in system.splitlines() if x.startswith("SCORE: "))
        system = system.replace("\n" + line + "\n", "\n" + line + "\n" + _SCORE_BOX + "\n")
    if cfg.get("use_looks"):
        anchor = "\nLEARNED: rules and facts"
        api = "  s.lead(blob) -> (x,y)"
        assert system.count(anchor) == 1 and system.count(api) == 1
        system = system.replace(anchor, "\n" + _OBJECTS + anchor).replace(api, _LOOKS_API.lstrip("\n") + "\n" + api)
    if cfg.get("use_skills"):
        api = "  s.lead(blob) -> (x,y)"
        assert system.count(api) == 1
        system = system.replace(api, _SKILLS_API + "\n" + api)
    if cfg.get("use_epoch_bandit"):
        system = system.replace(_DECIDE_LAST, _DECIDE_LAST + _BANDIT_LINE)
    if cfg.get("use_move_queue"):
        assert system.count(_TURNS_V13) == 1
        system = system.replace(_TURNS_V13, _TURNS_QUEUE)
    if not want("merge"):
        system = system.replace(_MERGE_TACTIC, "")
    if cfg.get("use_jump_kernel") and want("jump"):
        assert system.count(_CYCLE_LINE) == 1 and system.count(_RUNNER_V51) == 1
        system = system.replace(_CYCLE_LINE, _CYCLE_LINE + _JUMP_LINE).replace(_RUNNER_V51, _RUNNER_JUMP)
    anchor = "- Tower defence:"
    if cfg.get("use_blocks_kernel") and want("blocks"):
        assert system.count(_CYCLE_LINE) == 1 and system.count(anchor) == 1
        system = system.replace(_CYCLE_LINE, _CYCLE_LINE + _BLOCKS_LINE).replace(anchor, _BLOCKS_TACTIC + anchor)
    if cfg.get("use_paddle_kernel") and want("paddle"):
        assert system.count(_CYCLE_LINE) == 1 and system.count(anchor) == 1
        system = system.replace(_CYCLE_LINE, _CYCLE_LINE + _PADDLE_LINE).replace(anchor, _PADDLE_TACTIC + anchor)
    return system


def parse_reply(text: str, strict_score: bool = False, lenient_code: bool = True, score_fix: bool = False,
                units_fix: bool = False) -> dict:
    """The coach's reply -> {field: value}. Tolerates bold, bullets, any case, and a fenced CODE block."""
    out: dict = {}
    code = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    body = text or ""
    if code:
        out["CODE"] = code.group(1).strip()
        body = body.replace(code.group(0), "")
    cur = None
    for line in body.splitlines():
        m = _FIELD_RE.match(line)
        if m:
            cur = m.group(1).upper()
            # v5.1 kept a fenced controller only when its first characters were "def": one that began with a
            # comment, an import or a constant was overwritten by the empty rest of the "CODE:" line, became
            # "none", and that removed the controller in play (lenient_code False: that rule)
            if cur == "CODE" and "CODE" in out and (("def control" in out["CODE"]) if lenient_code
                                                    else out["CODE"].startswith("def")):
                cur = None
                continue
            out[cur] = m.group(2).strip()
        elif cur and line.strip() and cur in ("LEARNED", "PLAN", "KERNEL"):
            out[cur] += " " + line.strip()
    if "CODE" in out and "def control" not in out["CODE"]:
        low = out["CODE"].strip().lower()
        out["CODE"] = "keep" if low.startswith("keep") else "none"
    k = out.get("KERNEL", "")
    if "{" in k:
        try:
            out["KERNEL"] = json.loads(k[k.index("{"): k.rindex("}") + 1])
        except ValueError:
            out["KERNEL"] = "none"
            out["KERNEL_ERROR"] = "KERNEL was not valid JSON"
    elif k:
        out["KERNEL"] = "keep" if k.strip().lower().startswith("keep") else "none"
    if strict_score:                                     # v6: the SCORE field must be one number and nothing else
        sc = re.fullmatch(r"\$?(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s+points?)?",
                          out.get("SCORE", "").strip(), re.I)
        out["SCORE_NUM"] = float(sc.group(1).replace(",", "")) if sc else None
    elif score_fix:                                      # v13: a leading number that is not a speed, lives ...; "?" is none
        text0 = out.get("SCORE", "").strip()
        if units_fix:
            text0 = re.sub(r"^[*_`~\s]*(?:score\s*[:=]\s*)?[*_`~+\s]*", "", text0, flags=re.I).replace("*", "").replace("`", "")
            text0 = re.sub(r"^(\$?\d[\d,.]*)\s*/\s*\d[\d,.]*", r"\1", text0)
        tokens = text0.split()
        value = read_number(tokens[0].rstrip(".;"), units_fix) if tokens else None
        unit = tokens[1].lower().strip(".,;()") if len(tokens) > 1 else ""
        out["SCORE_NUM"] = value if value is not None and unit not in _NOT_SCORE_UNITS else None
    else:                                                # v5.1: the first number in the field
        sc = re.search(r"-?\d[\d,]*(?:\.\d+)?", out.get("SCORE", ""))
        out["SCORE_NUM"] = float(sc.group(0).replace(",", "")) if sc else None
    return out


def grid_image(img: Image.Image, side: int) -> Image.Image:
    """The picture the coach sees: the game area, long side `side`, with a faint 0..999 grid."""
    w, h = img.size
    k = side / max(w, h)
    if k < 1 or (k > 1 and max(w, h) < side // 2):
        img = img.resize((max(1, int(w * min(k, 3))), max(1, int(h * min(k, 3)))), Image.BILINEAR)
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    for i in range(1, 10):
        x, y = int(w * i / 10), int(h * i / 10)
        d.line([(x, 0), (x, h)], fill=(255, 0, 255), width=1)
        d.line([(0, y), (w, y)], fill=(255, 0, 255), width=1)
        d.text((x + 2, 1), str(i * 100), fill=(255, 0, 255))
        d.text((1, y + 1), str(i * 100), fill=(255, 0, 255))
    return img


def data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Coach:
    """One request in flight at most; results are picked up by poll()."""

    def __init__(self, cfg: dict, log=lambda *a: None):
        self.cfg, self.log = cfg, log
        self.url = str(cfg["llm_url"]).rstrip("/")
        self.system = build_system(cfg)
        self.ready = False
        self._ready_checked = 0.0
        self._lock = threading.Lock()
        self._busy = False
        self._result = None
        self._gen = 0                       # bumped on every new game: late replies of an old game are dropped
        self.history: list[dict] = []       # text-only past turns of this game
        self.stats = {"calls": 0, "errors": 0, "fallbacks": 0, "seconds": 0.0}

    # -- lifecycle ---------------------------------------------------------------
    def new_game(self, brief: str | None = None):
        with self._lock:
            self._gen += 1
            self._result = None
            self.history = []
        if brief is not None and self.cfg.get("use_tactic_gate"):
            self.system = build_system(self.cfg, brief)

    def available(self) -> bool:
        if self.ready:
            return True
        now = time.time()
        if now - self._ready_checked < 3.0:
            return False
        self._ready_checked = now
        threading.Thread(target=self._probe, daemon=True).start()
        return False

    def _probe(self):
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(self.url + path, timeout=2.0) as r:
                    if r.status == 200:
                        self.ready = True
                        self.log("coach: model server is up")
                        return
            except Exception:  # noqa: BLE001
                continue

    @property
    def busy(self) -> bool:
        return self._busy

    # -- one request --------------------------------------------------------------
    def ask(self, images: list[Image.Image], text: str, meta: dict) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
            gen = self._gen
        threading.Thread(target=self._run, args=(gen, images, text, meta), daemon=True).start()
        return True

    def poll(self):
        with self._lock:
            r, self._result = self._result, None
        return r

    def _post(self, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def _run(self, gen, images, text, meta):
        t0 = time.time()
        out = thought = ""
        err = None
        cut = False
        try:
            side = int(self.cfg["llm_image_side"])
            content = [{"type": "image_url", "image_url": {"url": data_url(grid_image(im, side))}} for im in images]
            content.append({"type": "text", "text": text})
            quick = bool(meta.get("quick_turn"))
            patient = bool(meta.get("patient")) and not quick
            system = (DSL_DOC + "\nYou are executing the coach's plan on a settled game board. "
                      "Use the brief, current screenshot and recent commands. Choose one legal move toward the objective, "
                      "not the last blocked move. On a menu, start or resume. Reply in exactly four lines: "
                      "SCREEN: short observation\nSTATE: playing/menu/gameover\nSCORE: current objective from the brief as one number, or ? if unclear\nACT: command."
                      ) if quick else (PATIENT_SYSTEM if patient else self.system)
            msgs = [{"role": "system", "content": system}] + ([] if quick else self.history[-(10 if patient else 6):]) + [{"role": "user", "content": content}]
            think, reply = int(self.cfg["coach_think_tokens"]), int(self.cfg["coach_reply_tokens"])
            if quick:
                think, reply = 0, 160
            elif patient:
                think = int(self.cfg.get("patient_think_tokens", 4000))
            elif meta.get("why") == "first look" and int(self.cfg.get("coach_first_think_tokens") or 0) > 0:
                # optional: a shorter think on the first look, so the first controller arrives sooner (measured
                # with the real model: the first reply took 33-35 s on Off Line and Cavebots). Off unless set.
                think = int(self.cfg["coach_first_think_tokens"])
            body = {"model": self.cfg["llm_model"], "messages": msgs, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                    "max_tokens": think + reply, "skip_special_tokens": True,
                    "chat_template_kwargs": {"enable_thinking": think > 0}}
            body.update(self.cfg.get("llm_extra_body") or {})
            timeout = float(self.cfg["coach_timeout_s"])
            ch = self._post(body, timeout)["choices"][0]
            msg = ch.get("message") or {}
            out = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
            thought = (msg.get("reasoning_content") or "").strip()
            if "SCREEN" not in out.upper() or ch.get("finish_reason") == "length":
                # thinking ate the budget: ask again without thinking, handing over the analysis so far
                self.stats["fallbacks"] += 1
                fb = json.loads(json.dumps(body))
                guard = bool(self.cfg.get("use_cut_guard"))
                fb.update(temperature=0.0, top_p=1.0, top_k=1,
                          max_tokens=int(self.cfg.get("coach_retry_tokens", 1800)) if guard else reply,
                          chat_template_kwargs={"enable_thinking": False})
                fb["messages"][-1]["content"][-1]["text"] += (
                    "\n\nYOUR ANALYSIS SO FAR (unfinished):\n" + thought[-3000:] +
                    "\n\nNow reply in exactly the required format.")
                left = max(5.0, timeout - (time.time() - t0))
                ch = self._post(fb, left)["choices"][0]
                out = ((ch.get("message") or {}).get("content") or "").strip()
                out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
            self.stats["calls"] += 1
            # v16 cut_guard: a program cut at the length limit is never read as "CODE: none"
            if self.cfg.get("use_cut_guard") and out.count("```") % 2 and "def control" in out[out.rindex("```"):]:
                if ch.get("finish_reason") == "length":
                    cut = True
                else:
                    out += "\n```"
        except Exception as e:  # noqa: BLE001 - the model server may be down, slow or restarting
            err = f"{type(e).__name__}: {e}"[:200]
            self.stats["errors"] += 1
            if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)) and self.stats["errors"] % 3 == 0:
                self.ready = False
        took = time.time() - t0
        self.stats["seconds"] += took
        with self._lock:
            self._busy = False
            if gen != self._gen:
                return                                  # that game is over
            if out and not meta.get("quick_turn"):
                self.history += [{"role": "user", "content": text[-2500:]}, {"role": "assistant", "content": out[:2500]}]
            self._result = {"fields": parse_reply(out, bool(self.cfg.get("use_v6_scoring")), bool(self.cfg.get("use_lenient_code", True)),
                                                   bool(self.cfg.get("use_score_fix")), bool(self.cfg.get("use_units_fix"))) if out else {}, "raw": out,
                            "error": err, "took_s": took, "meta": meta}
            if cut:
                self._result["fields"].update(CODE="keep", CODE_CUT=True)


ACTOR_SYSTEM = f"""You play a browser game in real time. The last screenshot is NOW. Reply with ONE line of commands to run right now; it plays for about a second, then you are asked again with a new screenshot.

{DSL_DOC}

Rules: reply with the command line only, no other words. Movement: short holds (200-800 ms) toward what the goal needs. Buttons and objects: click their exact centre on the grid. Menus, title and game-over screens: click the button or press the key that starts or continues the game. If RECENT INPUTS show your last commands changed nothing, do something different."""


class Actor(Coach):
    """The fast lane: one short no-thinking request per ~second, a single command line back. It runs
    alongside the coach (the server takes two requests at once) and plays whenever no controller does."""

    def _run(self, gen, images, text, meta):
        t0 = time.time()
        out, err = "", None
        try:
            side = int(self.cfg["actor_image_side"])
            content = [{"type": "image_url", "image_url": {"url": data_url(grid_image(im, side))}} for im in images]
            content.append({"type": "text", "text": text})
            hot = bool(meta.get("vary"))                 # after a replay: sample, the greedy line died here
            body = {"model": self.cfg["llm_model"], "temperature": 0.8 if hot else 0.0, "top_p": 0.95 if hot else 1.0,
                    "top_k": 20 if hot else 1, "max_tokens": int(self.cfg["actor_tokens"]), "skip_special_tokens": True,
                    "chat_template_kwargs": {"enable_thinking": False}, "stop": ["\n"],
                    "messages": [{"role": "system", "content": ACTOR_SYSTEM}, {"role": "user", "content": content}]}
            msg = (self._post(body, float(self.cfg["actor_timeout_s"]))["choices"][0].get("message") or {})
            out = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
            self.stats["calls"] += 1
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
            self.stats["errors"] += 1
            if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)) and self.stats["errors"] % 3 == 0:
                self.ready = False
        took = time.time() - t0
        self.stats["seconds"] += took
        line = ""
        for raw in out.splitlines():
            raw = re.sub(r"^\s*(ACT\s*:)?\s*", "", raw.strip().strip("`"), flags=re.I).strip()
            if raw and not raw.lower().startswith(("python", "text")):
                line = raw
                break
        with self._lock:
            self._busy = False
            if gen != self._gen:
                return
            self._result = {"fields": {"ACT": line} if line else {}, "raw": out, "error": err, "took_s": took,
                            "meta": meta}


SENSOR_SYSTEM = ("You read numbers off game screens. The image is a crop around a game's score display. Reply with "
                 "the score exactly as shown (for example 1250, 1.2K or 1:23), nothing else, or ? if no number is visible.")


def read_number(text: str, units_fix: bool = False):
    """'1,250' 1250; '$350' 350; '1.2K' 1200; '3M' 3e6; '1:23' 83 (a clock, in seconds); anything else None."""
    s = (text or "").strip().replace(",", "").replace(" ", "")
    m = re.fullmatch(r"\$?(-?\d+(?:\.\d+)?)([kmb]?)", s, re.I)
    if m and units_fix and m.group(2) == "m":           # a small m is metres (runners); millions are written M
        return float(m.group(1))
    if m:
        return float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m.group(2).lower()]
    m = re.fullmatch(r"(\d+):(\d{2})(?::(\d{2}))?", s)
    if m:
        a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
        return float(a * 3600 + b * 60 + int(c)) if c is not None else float(a * 60 + b)
    return None


class Sensor(Coach):
    """The score sensor (cfg use_score_sensor): reads the number in the score box, no thinking, a few tokens.
    A third lane: the server runs two requests at once, so a reading may wait for one of the others."""

    def _run(self, gen, images, text, meta):
        t0 = time.time()
        out, err, value = "", None, None
        try:
            content = [{"type": "image_url", "image_url": {"url": data_url(im)}} for im in images]
            content.append({"type": "text", "text": text})
            body = {"model": self.cfg["llm_model"], "temperature": 0.0, "top_p": 1.0, "top_k": 1, "max_tokens": 16,
                    "skip_special_tokens": True, "chat_template_kwargs": {"enable_thinking": False}, "stop": ["\n"],
                    "messages": [{"role": "system", "content": SENSOR_SYSTEM}, {"role": "user", "content": content}]}
            msg = (self._post(body, float(self.cfg.get("sensor_timeout_s", 6.0)))["choices"][0].get("message") or {})
            out = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
            value = read_number(out, bool(self.cfg.get("use_units_fix")))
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
            self._result = {"fields": {"VALUE": value}, "raw": out, "error": err, "took_s": took, "meta": meta}
