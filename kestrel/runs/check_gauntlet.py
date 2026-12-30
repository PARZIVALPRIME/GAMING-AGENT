"""v19 robustness gauntlet on CPU: the whole agent (KestrelAgent.step on JPEG frames, harness timing) against
stand-in games (local_eval/simgame.py) that each carry one of the failures that cost us most. No model, no browser.

    cd kestrel && PYTHONPATH=../harness python runs/check_gauntlet.py [--quick]

Arms: v14b (all v19 switches off) and basics (use_basics + use_xgraph). Final A's simple lane is checked with a
stand-in conversation that answers from the game's own state after `delay_s` of game time (it tests the plumbing:
plans played and checked move by move, the loop clicker, no drags, no start inputs into play), not the model.

Items (prompt section 6b) and what is measured here:
  1 menus      first play (s); start/restart inputs sent while the game had been in play >= 3 s; re-entry after a
               game over (s); inputs sent during loading/countdown; pause overlay resumed
  2 score      basics.score_values + ScoreTrack on the formats that went wrong (unit cases)
  3 controls   drags sent to click games; link clicks after the first navigation
  4 time       step ms p50 / p99 / max on this machine (1 shared core: an upper bound for Kaggle)
  5 stuck      watchdog fires when the brief's keys do nothing (dead_keys)
  6 crash      step errors, including corrupt JPEG observations
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
sys.path.insert(0, str(HERE.parent / "local_eval"))
from kestrel.basics import score_values, start_like                # noqa: E402
from kestrel.core import KestrelAgent                              # noqa: E402
from kestrel.ledger import ScoreTrack                              # noqa: E402
import simgame as SG                                                # noqa: E402

QUICK = "--quick" in sys.argv
OUT = {}
LAST = {}


def agent(sets: dict):
    os.environ["KESTREL_SET"] = ",".join(f"{k}={json.dumps(v)}" for k, v in sets.items())
    ag = KestrelAgent()
    ag.cfg.update(sets)
    return ag


V14B = {"use_llm": False, "log": False}
BASICS = {"use_llm": False, "log": False, "use_basics": True, "use_xgraph": True}


# ------------------------------------------------------------------ 2. score parsing (unit)
cases = {"600 155": 600.0, "1,250/2,000": 1250.0, "12m": 12.0, "x3": 3.0, "$1.2K": 1200.0, "Score: 340  Hi: 1200": 340.0,
         "**1250**": 1250.0, "~1200": 1200.0, "1:23": 83.0}
bad = {"45 mph": [], "3 lives": [], "HI 9000": [], "?": []}
wrong = [(k, score_values(k)) for k, v in cases.items() if not score_values(k) or score_values(k)[0] != v]
wrong += [(k, score_values(k)) for k in bad if score_values(k)]
assert not wrong, wrong
tr = ScoreTrack()
series = ["0", "10", "10", "HI 600 20", "600 30", "600 40", "6000", "50", "60", "0", "5", "10"]   # a misread, a reset
acc = [tr.add(i, score_values(s)) for i, s in enumerate(series)]
assert 6000 not in [v for v in acc if v is not None] and tr.best == 50, (acc, tr.best)
print(f"2. score: {len(cases)} formats read right, {len(bad)} non-scores refused; a 10x misread is never accepted; "
      f"best {tr.best} (a level counts once seen twice) kept across a reset")
assert start_like("tap Space") and start_like("click 500 600; wait 300; tap Enter") and not start_like(
    "hold d 500; click 760 640; wait 100; hold d 400; click 780 700") and not start_like("drag 1 2 3 4")
print("   start-like: taps and clicks are, the bounce_back hold/click combos and drags are not")


# ------------------------------------------------------------------ the stand-in conversation for Final A
class StubTalk:
    """Answers from the game's state `delay_s` of game time after it is asked (the plumbing, not the model)."""
    ready = True

    def __init__(self, game, delay_s=3.0):
        self.game, self.delay, self.now = game, delay_s, 0.0
        self._busy, self.due, self.reply, self.asked, self.texts = False, None, None, 0, []

    busy = property(lambda self: self._busy)

    def available(self):
        return True

    def new_game(self, *_a):
        pass

    def ask(self, imgs, text, meta):
        if self._busy:
            return False
        self.asked += 1
        self.texts.append(text)
        g = self.game
        plan, loop, screen = "wait 300", "none", "playing"
        gx = lambda x: int(x / SG.W * 1000)                       # noqa: E731
        gy = lambda y: int(y / SG.H * 1000)                       # noqa: E731
        if g.state in ("terminal", "menu") and not isinstance(g, SG.MenuGrid):
            screen = "gameover" if g.state == "terminal" else "menu"
            plan = f"click {gx(160)} {gy(113)}" if isinstance(g, SG.PauseRunner) and g.state == "menu" else "click 500 500"
        elif isinstance(g, SG.MenuGrid):
            if g.screen in ("title", "diff", "tut", "settings", "credits", "quit"):
                screen = "menu"
                b = {"title": (160, 63), "diff": (160, 63), "tut": (160, 127)}.get(g.screen, (160, 153))
                plan = f"click {gx(b[0])} {gy(b[1])}"
            elif g.screen == "over":
                screen, plan = "gameover", "tap r"
            else:
                plan = "; ".join(f"tap {k}" for k in g.route()[:8]) or "tap ArrowLeft"
        elif isinstance(g, SG.ClickPuzzle):
            moves = []
            on = g.on.copy()
            for _ in range(6):
                r, c = g.solution()
                moves.append(f"click {gx(90 + c * 36 + 16)} {gy(30 + r * 36 + 16)}")
                g.flip(r, c)
            g.on = on
            plan = "; ".join(moves[:3]) + "; drag 100 100 300 300"            # a drag the lane must drop
        elif isinstance(g, SG.IdleClicker):
            loop = f"click {gx(90)} {gy(100)}"
            plan = f"click {gx(240)} {gy(75)}" if g.coins >= 10 else "wait 500"
        self.reply = {"fields": {"SCORE": str(int(g.value)), "SCREEN": screen, "PLAN": plan, "LOOP": loop,
                                 "LOOP_XY": None}, "raw": "", "error": None, "took_s": self.delay, "meta": dict(meta)}
        from kestrel.simple import parse
        self.reply["fields"]["LOOP_XY"] = parse(f"LOOP: {loop}")["LOOP_XY"]
        # reply times of the real model (prompt section 2): no-think 0.15-0.5 s (+ image: 0.6 s here); short
        # thinking about 3 s; long thinking 2-36 s (8 s here)
        think = int(meta.get("think", 0))
        self.delay = 0.6 if think == 0 else (3.0 if think < 2000 else 8.0)
        self.reply["took_s"] = self.delay
        self.due = meta["t"] + self.delay
        self._busy = True
        return True

    def poll(self):
        if self._busy and self.now >= self.due:
            self._busy = False
            return self.reply
        return None


def play(name, sets, seconds, simple=False, corrupt=None):
    game = SG.GAMES[name]()
    ag = agent(dict(sets, use_simple=simple))
    stub = None
    if simple:
        stub = StubTalk(game)
        ag.talk = stub
    rec = SG.run(ag, game, seconds, on_obs=(lambda t: setattr(stub, "now", t)) if stub else None, corrupt_at=corrupt)
    LAST.update(rec=rec, ag=ag, stub=stub)
    pn = SG.process_numbers(rec)
    pn["step_errors"] = ag.errors
    pn["drags"] = game.drags
    if hasattr(game, "links"):
        pn["links"] = game.links
    if hasattr(game, "resumed_after"):
        pn["resumed_after_s"] = game.resumed_after
    b = ag.g.basics if ag.g is not None else None
    if b is not None:
        pn["tempo"], pn["watchdog"], pn["vetoes"] = b.tempo, list(b.events), b.vetoes
    if ag.g is not None and ag.g.simple is not None:
        pn["simple"] = ag.g.simple.summary()
    return pn


secs = {"menu_grid": 90, "loading_dodge": 60, "click_puzzle": 60, "idle_clicker": 60, "pause_runner": 45,
        "dead_keys": 50}
if QUICK:
    secs = {k: min(v, 40) for k, v in secs.items()}
ONLY = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--games=")), None)
if ONLY:
    secs = {k: v for k, v in secs.items() if k in ONLY}
ARMS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--arms=")), ["v14b", "basics", "finalA"])
for name, s in secs.items():
    for arm, sets in [(a, x) for a, x in (("v14b", V14B), ("basics", BASICS)) if a in ARMS]:
        pn = play(name, sets, s, corrupt={30, 31, 90} if name == "loading_dodge" else None)
        OUT[(name, arm)] = pn
        print(f"   {name:14s} {arm:7s} first play {pn['first_play_s']}s | start inputs in live play "
              f"{pn['live_start_inputs']} | re-entry {pn['reentry_s']} | loading inputs {pn['loading_inputs']} | "
              f"best {pn['best']} | drags {pn['drags']} | links {pn.get('links', '-')} | resumed "
              f"{pn.get('resumed_after_s', '-')} | ms p50/p99/max {pn['ms_p50']:.0f}/{pn['ms_p99']:.0f}/"
              f"{pn['ms_max']:.0f} | errors {pn['step_errors']} | tempo {pn.get('tempo', '-')} | watchdog "
              f"{pn.get('watchdog', '-')}", flush=True)
        if pn["live_starts"]:
            print(f"      live start inputs: {pn['live_starts']}")

for name in [n for n in secs if "finalA" in ARMS]:
    pn = play(name, BASICS, secs[name], simple=True, corrupt={30, 31, 90} if name == "loading_dodge" else None)
    OUT[(name, "finalA")] = pn
    print(f"   {name:14s} finalA  first play {pn['first_play_s']}s | start inputs in live play "
          f"{pn['live_start_inputs']} | re-entry {pn['reentry_s']} | best {pn['best']} | drags {pn['drags']} | "
          f"links {pn.get('links', '-')} | errors {pn['step_errors']} | tempo {pn.get('tempo')} | {pn.get('simple')}",
          flush=True)

Path(HERE / "gauntlet_last.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in OUT.items()}, indent=1,
                                                        default=str))
print("written runs/gauntlet_last.json")
