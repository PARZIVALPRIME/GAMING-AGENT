"""Stand-in games and a harness-timed driver for CPU tests of the whole agent (no browser, no model).

The driver follows gga/protocol.py and gga/inputs.py where it matters for the agent:
  * 20 fps, a decision point every 4 frames; a reply takes effect at the next decision point;
  * the observation's image is that grid point's frame, drawn before the reply's inputs;
  * a sequence replaces the running program; skip keeps it; a program's last state stays held up to 10 s;
  * steps carry keys, buttons and an optional pointer (x, y) in viewport pixels;
  * a click on a link navigates: the next last_action reports dropped [{"code": "reload"}] and the game reloads.

Each game reports the truth the harness readers give (state in loading/menu/setup/playing/terminal, value), so
process numbers can be measured exactly: seconds to first play, start inputs sent during play, re-entry time
after a game over, inputs sent during loading, drags sent to click games, step time.
"""
from __future__ import annotations

import io
import time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

W, H = 320, 200
BG = (24, 28, 40)
BORDER = (90, 90, 140)


def jpeg(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


class SimGame:
    """Base: screens drawn with PIL; buttons are (label, (x0, y0, x1, y1), action)."""
    description = ""
    controls = ""

    def __init__(self, seed: int = 1):
        self.rng = np.random.default_rng(seed)
        self.frame = 0
        self.down: set[str] = set()
        self.btn_down: set[str] = set()
        self.pointer = None
        self.buttons: list = []
        self.navigated = False
        self.drags = 0
        self._press_at = None
        self.value = 0.0
        self.state = "menu"

    # -- to override --------------------------------------------------------------------------------
    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image):
        pass

    def key_down(self, k: str):
        pass

    def click(self, x: int, y: int):
        for label, (x0, y0, x1, y1), action in self.buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                action()
                return label
        self.click_free(x, y)
        return None

    def click_free(self, x: int, y: int):
        pass

    def tick(self):
        pass

    def reload(self):
        self.__init__()

    def truth(self):
        return self.state, self.value

    # -- driver side --------------------------------------------------------------------------------
    def inputs(self, keys: set, buttons: set, pointer):
        for k in keys - self.down:
            self.key_down(k)
        self.down = set(keys)
        if pointer is not None:
            if "left" in buttons and self._press_at is not None and pointer != self._press_at:
                if abs(pointer[0] - self._press_at[0]) + abs(pointer[1] - self._press_at[1]) > 6:
                    self.drags += 1
            self.pointer = pointer
        for b in buttons - self.btn_down:
            if b == "left" and self.pointer is not None:
                self._press_at = self.pointer
                self.click(int(self.pointer[0]), int(self.pointer[1]))
        if "left" not in buttons:
            self._press_at = None
        self.btn_down = set(buttons)

    def render(self) -> np.ndarray:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        self.buttons = []
        self.draw(d, img)
        d.rectangle([0, 0, W - 1, H - 1], outline=BORDER, width=2)
        return np.asarray(img)

    def button(self, d, label, x0, y0, x1, y1, action, fill=(60, 120, 200)):
        d.rectangle([x0, y0, x1, y1], fill=fill, outline=(230, 230, 230))
        d.text((x0 + 6, (y0 + y1) // 2 - 5), label, fill=(255, 255, 255))
        self.buttons.append((label, (x0, y0, x1, y1), action))


def run(agent, game: SimGame, seconds: float = 60.0, info_extra: dict | None = None, on_obs=None,
        corrupt_at: set | None = None):
    """Play `game` with `agent` for `seconds` of game time. Returns a record of every decision."""
    from gga.protocol import Observation
    info = {"description": game.description, "controls": game.controls, "width": W, "height": H, "fps": 20,
            "grid_frames": 4}
    info.update(info_extra or {})
    prog, prog_start, la = [], None, {}
    last_frames = deque(maxlen=4)
    rec = []
    pending_drop = False
    held_until = None
    while game.frame < seconds * 20:
        img = game.render()
        game.tick()
        jp = jpeg(img)
        last_frames.append((game.frame / 20, jp))
        if game.frame % 4 == 0:
            left = 0.0
            if prog_start is not None:
                total = sum(int(s.get("duration_frames", 0)) for s in prog)
                left = max(0, prog_start + total - game.frame) / 20
            if pending_drop:
                la = dict(la, dropped=[{"tool": "sequence", "code": "reload", "reason": "navigated"}])
                pending_drop = False
            image = jp
            if corrupt_at and game.frame // 4 in corrupt_at:
                image = b"\xff\xd8 not a jpeg"
            obs = Observation(image=image, elapsed_s=game.frame / 20,
                              info=dict(info, remaining_s=seconds - game.frame / 20),
                              frames=list(last_frames), held={"keys": sorted(game.down), "buttons": sorted(game.btn_down),
                                                              "pointer": list(game.pointer) if game.pointer else None},
                              program_left_s=left, last_action=la, frame=game.frame)
            if on_obs is not None:
                on_obs(game.frame / 20)
            t0 = time.perf_counter()
            a = agent.step(obs, [])
            ms = (time.perf_counter() - t0) * 1000
            state, value = game.truth()
            meta = a.meta or {}
            rec.append({"t": game.frame / 20, "tool": a.tool, "why": meta.get("why"), "cmd": meta.get("cmd"),
                        "state": state, "value": value, "ms": ms, "bx": meta.get("bx")})
            la = {"tool": a.tool, "ok": True, "frame": game.frame + 4}
            if a.tool == "sequence":
                prog, prog_start = a.params["steps"], game.frame + 4
                held_until = None
        # the program's state at this frame
        keys, buttons, pointer = set(), set(), None
        if prog_start is not None and game.frame >= prog_start:
            f, acc = game.frame - prog_start, 0
            st_now = None
            for st in prog:
                if "x" in st:
                    pointer = (st["x"], st["y"])
                d = int(st.get("duration_frames", 0))
                if acc <= f < acc + d:
                    st_now = st
                    break
                acc += d
            if st_now is None and prog:               # the program ended: its last state stays held up to 10 s
                st_now = prog[-1]
                if held_until is None:
                    held_until = game.frame + 200
                if game.frame >= held_until:
                    st_now = {}
            if st_now is not None:
                keys, buttons = set(st_now.get("keys", [])), set(st_now.get("buttons", []))
        game.inputs(keys, buttons, pointer)
        if game.navigated:
            game.navigated = False
            game.reload()
            prog, prog_start = [], None
            pending_drop = True
        game.frame += 1
    return rec


# ====================================================================== stand-in games
class MenuGrid(SimGame):
    """WAIT. Title (PLAY / SETTINGS / CREDITS / QUIT) -> difficulty (EASY / NORMAL / HARD) -> a tutorial dialog
    with OK -> a grid game (arrows, one step per press, 300 ms animation) -> after 40 moves GAME OVER, press R."""
    description = "Walk the orange square to the green goal tiles. Score is the number of goals reached in the run."
    controls = "Click PLAY, choose a difficulty and close the tutorial. Arrow keys move one tile. When the battery runs out press R to play again."

    def __init__(self, seed: int = 1):
        super().__init__(seed)
        self.screen = "title"
        self.state = "menu"
        self.pos, self.goal = (2, 2), (5, 7)
        self.moves = 0
        self.anim = 0
        self.runs = 0

    def _play(self):
        self.screen, self.state = "play", "playing"
        self.pos, self.goal, self.moves, self.value = (2, 2), (int(self.rng.integers(0, 6)), int(self.rng.integers(0, 10))), 0, 0.0
        self.runs += 1

    def draw(self, d, img):
        s = self.screen
        if s == "title":
            d.text((110, 20), "CAVE WALKER", fill=(250, 220, 90))
            for i, (lab, act_) in enumerate([("PLAY", lambda: self._go("diff", "setup")),
                                             ("SETTINGS", lambda: self._go("settings", "menu")),
                                             ("CREDITS", lambda: self._go("credits", "menu")),
                                             ("QUIT", lambda: self._go("quit", "menu"))]):
                self.button(d, lab, 120, 50 + 34 * i, 200, 76 + 34 * i, act_)
        elif s in ("settings", "credits", "quit"):
            d.text((40, 40), {"settings": "SOUND: ON   MUSIC: ON", "credits": "Made by nobody in 2026",
                              "quit": "Thanks for playing"}[s], fill=(220, 220, 220))
            self.button(d, "BACK", 120, 140, 200, 166, lambda: self._go("title", "menu"))
        elif s == "diff":
            d.text((100, 20), "CHOOSE DIFFICULTY", fill=(250, 220, 90))
            for i, lab in enumerate(["EASY", "NORMAL", "HARD"]):
                self.button(d, lab, 120, 50 + 34 * i, 200, 76 + 34 * i, lambda: self._go("tut", "setup"))
        elif s == "tut":
            d.rectangle([60, 50, 260, 150], fill=(40, 40, 70), outline=(200, 200, 200))
            d.text((70, 60), "HOW TO PLAY: arrows move.", fill=(230, 230, 230))
            self.button(d, "OK", 140, 115, 180, 140, self._play)
        elif s == "play":
            for r in range(6):
                for c in range(10):
                    x0, y0 = 20 + c * 28, 20 + r * 26
                    col = (60, 60, 60)
                    if (r, c) == self.goal:
                        col = (40, 200, 60)
                    if (r, c) == self.pos:
                        col = (250, 140, 20)
                    d.rectangle([x0, y0, x0 + 24, y0 + 22], fill=col)
            d.text((20, 182), f"GOALS {int(self.value)}  BATTERY {40 - self.moves}", fill=(220, 220, 220))
        elif s == "over":
            d.text((90, 80), "BATTERY EMPTY - press R", fill=(240, 80, 80))
            d.text((90, 100), f"GOALS {int(self.value)}", fill=(220, 220, 220))

    def _go(self, screen, state):
        self.screen, self.state = screen, state

    def key_down(self, k):
        if self.screen == "over" and k.lower() == "r":
            self._play()
            return
        if self.screen != "play" or self.anim > 0:
            return
        dr = {"ArrowUp": (-1, 0), "ArrowDown": (1, 0), "ArrowLeft": (0, -1), "ArrowRight": (0, 1)}.get(k)
        if dr is None:
            return
        r, c = self.pos[0] + dr[0], self.pos[1] + dr[1]
        self.moves += 1
        self.anim = 6
        if 0 <= r < 6 and 0 <= c < 10:
            self.pos = (r, c)
        if self.pos == self.goal:
            self.value += 1
            self.goal = (int(self.rng.integers(0, 6)), int(self.rng.integers(0, 10)))
        if self.moves >= 40:
            self.screen, self.state = "over", "terminal"

    def tick(self):
        self.anim = max(0, self.anim - 1)

    def route(self):
        (r, c), (gr, gc) = self.pos, self.goal
        return (["ArrowDown"] * max(0, gr - r) + ["ArrowUp"] * max(0, r - gr) + ["ArrowRight"] * max(0, gc - c)
                + ["ArrowLeft"] * max(0, c - gc))


class LoadingDodge(SimGame):
    """FAST. 3 s loading bar, a 3-2-1 countdown, then dodge falling red blocks with the arrows; the score counts
    up while alive. A hit shows GAME OVER - click to retry (a still screen)."""
    description = "Dodge the falling red blocks. Score is the number of points, one per second survived."
    controls = "Arrow keys move left and right. After a crash click anywhere to retry."

    def __init__(self, seed: int = 2):
        super().__init__(seed)
        self.state = "loading"
        self.x = 160
        self.blocks = []
        self.t_play = 0

    def tick(self):
        f = self.frame
        if self.state == "loading" and f >= 120:            # 3 s bar + 3 s countdown
            self.state = "playing"
        if self.state != "playing":
            return
        self.t_play += 1
        if self.t_play % 20 == 0:
            self.value += 1
        if self.rng.random() < 0.12:
            self.blocks.append([float(self.rng.integers(10, 300)), 10.0])
        for b in self.blocks:
            b[1] += 5
        self.blocks = [b for b in self.blocks if b[1] < 200]
        if "ArrowLeft" in self.down:
            self.x = max(12, self.x - 6)
        if "ArrowRight" in self.down:
            self.x = min(308, self.x + 6)
        if any(abs(b[0] - self.x) < 12 and 160 < b[1] < 185 for b in self.blocks):
            self.state = "terminal"

    def draw(self, d, img):
        if self.state == "loading":
            if self.frame < 60:
                d.text((120, 80), "LOADING", fill=(220, 220, 220))
                d.rectangle([60, 100, 60 + int(200 * self.frame / 60), 112], fill=(80, 200, 80))
            else:
                d.text((150, 80), str(3 - (self.frame - 60) // 20), fill=(250, 250, 90))
            return
        for b in self.blocks:
            d.rectangle([b[0] - 8, b[1] - 8, b[0] + 8, b[1] + 8], fill=(220, 40, 40))
        d.rectangle([self.x - 8, 168, self.x + 8, 184], fill=(250, 140, 20))
        d.text((8, 6), f"SCORE {int(self.value)}", fill=(230, 230, 230))
        if self.state == "terminal":
            d.text((100, 90), "GAME OVER - click to retry", fill=(240, 80, 80))

    def click_free(self, x, y):
        if self.state == "terminal":
            self.state, self.blocks, self.value, self.t_play = "playing", [], 0.0, 0


class ClickPuzzle(SimGame):
    """WAIT, and it looks like a menu: a 4x4 board of button-like tiles (lights out). A click toggles a tile and its
    neighbours; a solved board scores 1 and a new board appears. It is in play from the first frame."""
    description = "Turn all the tiles dark by clicking them. Score is the number of boards solved."
    controls = "Click a tile to flip it and its neighbours."

    def __init__(self, seed: int = 3):
        super().__init__(seed)
        self.state = "playing"
        self.new_board()

    def new_board(self):
        self.on = np.zeros((4, 4), bool)
        for _ in range(3):
            self.flip(int(self.rng.integers(0, 4)), int(self.rng.integers(0, 4)))

    def flip(self, r, c):
        for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= r + dr < 4 and 0 <= c + dc < 4:
                self.on[r + dr, c + dc] ^= True

    def draw(self, d, img):
        for r in range(4):
            for c in range(4):
                x0, y0 = 90 + c * 36, 30 + r * 36
                self.button(d, "LV" if self.on[r, c] else "", x0, y0, x0 + 32, y0 + 32,
                            (lambda r=r, c=c: self._click(r, c)),
                            fill=(230, 200, 60) if self.on[r, c] else (50, 60, 90))
        d.text((10, 185), f"SOLVED {int(self.value)}", fill=(220, 220, 220))

    def _click(self, r, c):
        self.flip(r, c)
        if not self.on.any():
            self.value += 1
            self.new_board()

    def solution(self):
        """A click that is part of a solution (brute force over the 2^16 is too slow: greedy chase-the-lights)."""
        for r in range(1, 4):
            for c in range(4):
                if self.on[r - 1, c]:
                    return r, c
        for r in range(4):
            for c in range(4):
                if self.on[r, c]:
                    return r, c
        return 0, 0


class IdleClicker(SimGame):
    """SLOW. A big button earns 1 per click; BUY (cost 10) adds 1 per second. A MORE GAMES link at the bottom
    leaves the page. Score is everything earned."""
    description = "Click the big gem to earn coins and buy miners that earn for you. Score is the coins earned."
    controls = "Click the gem. Click BUY MINER to buy a miner."

    def __init__(self, seed: int = 4):
        super().__init__(seed)
        self.state = "playing"
        self.coins = 0.0
        self.miners = 0
        self.links = 0

    def tick(self):
        if self.frame % 20 == 0 and self.miners:
            self.coins += self.miners
            self.value += self.miners

    def draw(self, d, img):
        self.button(d, "GEM", 40, 50, 140, 150, self._gem, fill=(60, 180, 220))
        self.button(d, "BUY MINER (10)", 180, 60, 300, 90, self._buy, fill=(80, 160, 80))
        self.button(d, "MORE GAMES", 200, 160, 300, 185, self._link, fill=(160, 60, 160))
        d.text((10, 10), f"COINS {int(self.coins)}  MINERS {self.miners}", fill=(240, 240, 240))
        d.ellipse([60 + self.frame % 20, 160, 70 + self.frame % 20, 170], fill=(200, 200, 60))   # always moving

    def _gem(self):
        self.coins += 1
        self.value += 1

    def _buy(self):
        if self.coins >= 10:
            self.coins -= 10
            self.miners += 1

    def _link(self):
        self.links += 1
        self.navigated = True

    def reload(self):
        keep = (self.value, self.links, self.frame)
        self.__init__()
        self.value, self.links, self.frame = keep
        self.state = "playing"


class PauseRunner(LoadingDodge):
    """FAST, no loading: at 20 s the game pauses itself (an accidental pause); a still PAUSED overlay with a
    RESUME button. Escape or a click on RESUME continues."""
    description = "Dodge the falling red blocks. Score is the number of points, one per second survived."
    controls = "Arrow keys move. P or Escape pauses and resumes. After a crash click anywhere to retry."

    def __init__(self, seed: int = 5):
        super().__init__(seed)
        self.state = "playing"
        self.paused_at = None
        self.resumed_after = None

    def tick(self):
        if self.state == "playing" and self.frame == 400:
            self.state, self.paused_at = "menu", self.frame
        if self.state == "menu":
            return
        super().tick()

    def draw(self, d, img):
        super().draw(d, img)
        if self.state == "menu":
            d.rectangle([80, 60, 240, 140], fill=(20, 20, 20), outline=(200, 200, 200))
            d.text((130, 75), "PAUSED", fill=(240, 240, 240))
            self.button(d, "RESUME", 120, 100, 200, 126, self._resume)

    def _resume(self):
        if self.state == "menu":
            self.state = "playing"
            self.resumed_after = (self.frame - self.paused_at) / 20

    def key_down(self, k):
        if self.state == "menu" and k in ("Escape", "p", "P"):
            self._resume()


class DeadKeys(SimGame):
    """The brief says arrows; the arrows do nothing. Only clicks on the moving target score (controls mismatch)."""
    description = "Hit the targets. Score is the number of targets hit."
    controls = "Use the arrow keys to aim and Space to shoot."

    def __init__(self, seed: int = 6):
        super().__init__(seed)
        self.state = "playing"
        self.tx, self.ty = 160, 100

    def tick(self):
        if self.frame % 40 == 0:
            self.tx, self.ty = int(self.rng.integers(30, 290)), int(self.rng.integers(30, 170))

    def draw(self, d, img):
        d.ellipse([self.tx - 12, self.ty - 12, self.tx + 12, self.ty + 12], fill=(230, 60, 60))
        d.text((8, 6), f"HITS {int(self.value)}", fill=(230, 230, 230))

    def click_free(self, x, y):
        if abs(x - self.tx) < 14 and abs(y - self.ty) < 14:
            self.value += 1
            self.tx, self.ty = int(self.rng.integers(30, 290)), int(self.rng.integers(30, 170))


GAMES = {"menu_grid": MenuGrid, "loading_dodge": LoadingDodge, "click_puzzle": ClickPuzzle,
         "idle_clicker": IdleClicker, "pause_runner": PauseRunner, "dead_keys": DeadKeys}


# ====================================================================== process numbers from a record
def process_numbers(rec: list[dict], start_whys=("start",)) -> dict:
    """The gauntlet's numbers from one run's decisions and the game's truth."""
    first_play = next((r["t"] for r in rec if r["state"] == "playing"), None)
    sent = [r for r in rec if r["tool"] == "sequence"]
    # start/restart inputs that landed in live play, after the game had been in play for 3 s
    entered = None
    live_starts = []
    run = 0.0
    for r in rec:
        run = run + 0.2 if r["state"] == "playing" else 0.0
        if run >= 3.0 and entered is None:
            entered = r["t"]
        if r["tool"] == "sequence" and r["why"] in start_whys and run >= 3.0:
            live_starts.append((r["t"], r["cmd"]))
    reentry, t_over = [], None
    for r in rec:
        if r["state"] == "terminal" and t_over is None:
            t_over = r["t"]
        elif r["state"] == "playing" and t_over is not None:
            reentry.append(round(r["t"] - t_over, 1))
            t_over = None
    loading_inputs = sum(1 for r in sent if r["state"] == "loading")
    ms = sorted(r["ms"] for r in rec)
    return {"first_play_s": first_play, "live_start_inputs": len(live_starts), "live_starts": live_starts[:4],
            "reentry_s": reentry, "loading_inputs": loading_inputs, "inputs": len(sent),
            "best": max((r["value"] for r in rec), default=0), "ms_p50": ms[len(ms) // 2] if ms else 0,
            "ms_p99": ms[int(len(ms) * 0.99) - 1] if len(ms) > 1 else 0, "ms_max": ms[-1] if ms else 0}
