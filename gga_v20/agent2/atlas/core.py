"""Atlas: arms + meter + bandit on top of the proven Kestrel v12 stack.

Kestrel keeps doing what is proven (start step, restarts, crop, commit window, coach/actor, kernels, sample
solvers) and decides an action at every grid point. Atlas adds the part that was missing: it MEASURES.
The 10 minutes are cut into slots of play time. In each slot one arm plays: "K" (whatever Kestrel decided:
model, kernel or explorer) or one of the model-free code arms of arms.py. A meter turns each slot into a
reward (score gained per second when score readings exist, else screen novelty and deaths), and a UCB bandit
gives the remaining time to what measurably works. The score is the best value reached and a game over
costs nothing, so trying arms is cheap and keeping the best one is what pays.

Safety: Atlas never overrides Kestrel while a menu / start / game-over screen is handled, in turn-based
games, when a sample-game solver plays, or when Kestrel runs a specialised kernel (Tetris, 2048, paddle).
Any exception in Atlas returns Kestrel's own action.
"""
from __future__ import annotations

import builtins
import io
import re
import json
import math
import os
import time

import numpy as np
from PIL import Image

from gga.protocol import Action
from kestrel.core import KestrelAgent
from kestrel.kernels import BlocksKernel, PaddleKernel
from kestrel.merge import MergeKernel

from . import arms as armlib
from .llm import ScoreReader

DEFAULTS = {
    "enabled": True,
    "slot_s": 10.0,            # play seconds per screening slot
    "exploit_s": 40.0,         # play seconds per slot once every arm was tried
    "max_arms": 6,             # code arms screened per game (plus K)
    "screen_share": 0.35,      # screening ends at this share of the episode at the latest
    "k_first": 2,              # K's slots before the first code arm (the model needs time for its first look)
    "ucb_c": 0.35,
    "k_every": 3,              # K gets a slot after this many code-arm slots while screening
    "death_penalty": 0.25,     # model-free reward lost per game over in a slot
    "dead_cut_s": 5.0,         # a code arm whose screen does not move this long is cut
    "min_gain": 1.15,          # a code arm must beat K's mean reward by this factor to take over in the endgame
    "score_reads": True,       # ask the model for the score number at slot boundaries (needs the server)
    "oracle": False,           # LAB ONLY: read the true score the lab exposes (tests the bandit, not the meter)
    "oracle_noise": 0.0,       # LAB ONLY: probability that an oracle reading is dropped
    "stale_s": 25.0,           # play seconds without any progress before the restart inputs are tried again
    "probe_gap_s": 40.0,       # at least this long between two restart probes
    "max_probes": 8,
    "bind_paddle_from_brief": False,   # lab: the paddle kernel bound blind played worse than Kestrel's explorer
    "k_share_blind": 0.75,     # without any measured score gain, K keeps this share of the exploit slots
    "log_path": "",
}


def load_cfg(here: str) -> dict:
    cfg = dict(DEFAULTS)
    p = os.path.join(here, "atlas_config.json")
    if os.path.exists(p):
        try:
            cfg.update(json.load(open(p)))
        except Exception:
            pass
    for item in filter(None, os.environ.get("ATLAS_SET", "").split(",")):
        k, _, v = item.partition("=")
        try:
            cfg[k.strip()] = json.loads(v)
        except Exception:
            cfg[k.strip()] = v
    return cfg


def small(jpeg: bytes, side: int = 320) -> np.ndarray:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (side, side))
    im = im.convert("RGB")
    w, h = im.size
    k = max(w, h) / side
    if k > 1.05:
        im = im.resize((max(1, round(w / k)), max(1, round(h / k))), Image.BILINEAR)
    return np.asarray(im)


def movers(prev: np.ndarray, cur: np.ndarray, W: int, H: int, cell: int = 6) -> tuple[list[tuple[float, float, int]], float]:
    """Blobs of change between two small frames: [(x, y, cells)] in viewport pixels, biggest first; and the
    share of the screen that changed."""
    if prev is None or prev.shape != cur.shape:
        return [], 1.0
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2) > 20
    h, w = d.shape
    gh, gw = h // cell, w // cell
    g = d[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).sum(axis=(1, 3)) >= 2
    share = float(g.mean()) if g.size else 0.0
    if share > 0.35 or not g.any():
        return [], share
    seen = np.zeros_like(g)
    out = []
    ys, xs = np.nonzero(g)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack, cells = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < gh and 0 <= xx < gw and g[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        cy = sum(c[0] for c in cells) / len(cells)
        cx = sum(c[1] for c in cells) / len(cells)
        out.append(((cx + 0.5) * cell * W / w, (cy + 0.5) * cell * H / h, len(cells)))
        if len(out) >= 40:
            break
    out.sort(key=lambda b: -b[2])
    return out, share


class HudMeter:
    """Model-free progress signal: counter-like screen cells.

    A score display is a small patch that sits still, changes, and sits still again with NEW content. A sprite
    passing over a patch leaves the old content behind; a scrolling background never sits still. So per cell
    (8x8 px of a ~480 px wide grey frame) we keep the last settled picture and count settled -> settled changes,
    and only in cells that do it repeatedly. Whole-screen transitions are ignored. The count per second is a
    proxy for "the score moved" that needs no model and no font.
    """

    def __init__(self, cell: int = 8, side: int = 480):
        self.cell, self.side = cell, side
        self.prev = self.stable = self.still = self.count = None
        self.events = 0            # steps in which a recurrent counter cell changed

    def _cells(self, m):
        gh, gw = m.shape[0] // self.cell, m.shape[1] // self.cell
        return m[:gh * self.cell, :gw * self.cell].reshape(gh, self.cell, gw, self.cell).sum(axis=(1, 3))

    def update(self, jpeg: bytes) -> int:
        im = Image.open(io.BytesIO(jpeg))
        im.draft("L", (self.side, self.side))
        im = im.convert("L")
        w, h = im.size
        k = max(w, h) / self.side
        if k > 1.05:
            im = im.resize((max(8, round(w / k)), max(8, round(h / k))), Image.BILINEAR)
        g = np.asarray(im).astype(np.int16)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev, self.stable = g, g.copy()
            self.still = np.zeros((g.shape[0] // self.cell, g.shape[1] // self.cell), np.int32)
            self.count = np.zeros_like(self.still)
            return 0
        chg = self._cells(np.abs(g - self.prev) > 14) >= 2
        self.prev = g
        self.still = np.where(chg, 0, self.still + 1)
        ready = self.still == 3
        hit = 0
        if ready.any():
            ev = ready & (self._cells(np.abs(g - self.stable) > 14) >= 2)
            up = np.repeat(np.repeat(ready, self.cell, axis=0), self.cell, axis=1)
            gh, gw = up.shape
            self.stable[:gh, :gw][up] = g[:gh, :gw][up]
            if ev.any() and ev.mean() < 0.04:                    # not a whole-screen transition
                hit = int((ev & (self.count >= 2)).any())
                self.count += ev
        self.events += hit
        return hit


class Ctx:
    """What an arm sees at one grid point."""
    __slots__ = ("obs", "W", "H", "movers", "share", "t")

    def __init__(self):
        self.obs, self.W, self.H, self.movers, self.share, self.t = None, 1600, 1000, [], 0.0, 0.0


class Portfolio:
    """Per game: the arms, the slot in progress and the bandit's books."""

    def __init__(self, brief, W, H, cfg, log, total_s, alog=None):
        self.cfg, self.log, self.total_s = cfg, log, total_s
        self.alog, self.tag = alog, brief.description[:60]
        self.arms = [None] + armlib.build(brief, W, H, int(cfg["max_arms"]))       # None = K
        self.names = ["K"] + [a.name for a in self.arms[1:]]
        n = len(self.arms)
        self.n, self.sum_r = [0] * n, [0.0] * n
        self.queue = self._screen_order()
        self.cur = None                   # index of the arm of the running slot
        self.slot = None                  # dict of the running slot
        self.play_s = 0.0                 # eligible play seconds so far
        self.ctx = Ctx()
        self.ctx.W, self.ctx.H = W, H
        self.prev_small = None
        self.sigs: set[bytes] = set()
        self.hud = HudMeter()
        self.scores: list[tuple[float, float]] = []   # (game time, value)
        self.max_rate = {"score": 1e-9, "nov": 1e-9, "hud": 1e-9, "level": 1e-9}
        self.meter_live = False           # a positive score gain was seen: rewards come from the score
        self.history: list[dict] = []
        self.release = False
        self.still_s = 0.0
        self.deaths = 0
        self.last_progress_p = 0.0        # play_s when progress was last seen (score changed)
        self.last_probe_p = -1e9
        self.probes = 0
        self.last_score = None

    def _screen_order(self):
        order, k = [0] * int(self.cfg["k_first"]), 0
        for i in range(1, len(self.arms)):
            order.append(i)
            k += 1
            if k % int(self.cfg["k_every"]) == 0:
                order.append(0)
        return order

    # -- meter
    def score_at(self, t: float, tol: float = 4.0):
        best = None
        for ts, v in self.scores:
            if abs(ts - t) <= tol and (best is None or abs(ts - t) < abs(best[0] - t)):
                best = (ts, v)
        return None if best is None else best[1]

    def see(self, obs, first_frame: np.ndarray):
        c = self.ctx
        c.obs, c.t = obs, float(obs.elapsed_s)
        c.movers, c.share = movers(self.prev_small, first_frame, c.W, c.H)
        self.prev_small = first_frame
        g = np.asarray(Image.fromarray(first_frame).convert("L").resize((24, 15), Image.BILINEAR)) >> 5
        sig = g.tobytes()
        new = sig not in self.sigs
        if new and len(self.sigs) < 200000:
            self.sigs.add(sig)
        self.still_s = self.still_s + 0.2 if c.share < 0.0008 else 0.0
        return new

    # -- slots
    def begin(self, t: float):
        remaining = max(0.0, self.total_s - t)
        screening = bool(self.queue) and t < self.cfg["screen_share"] * self.total_s
        if screening:
            self.cur = self.queue.pop(0)
            length = self.cfg["slot_s"]
        else:
            self.queue = []
            tried = [i for i in range(len(self.arms)) if self.n[i] > 0] or [0]
            N = sum(self.n[i] for i in tried)
            means = {i: self.sum_r[i] / self.n[i] for i in tried}
            if remaining < 0.2 * self.total_s and self.meter_live:    # endgame: the best mean, K unless clearly beaten
                best = max(tried, key=lambda i: means[i])
                self.cur = best if (best == 0 or means[best] >= self.cfg["min_gain"] * means.get(0, 0.0)) else 0
            elif not self.meter_live:
                # nothing has measurably scored: novelty alone must not take the game away from Kestrel
                self.blind_i = getattr(self, "blind_i", 0) + 1
                # K plays in long unbroken blocks (an attempt that builds up must not be cut), then one code-arm slot
                period = max(2, round(1.0 / max(0.05, 1.0 - self.cfg["k_share_blind"])))
                others = [i for i in tried if i != 0]
                self.cur = max(others, key=lambda i: means[i]) if (others and self.blind_i % period == 0) else 0
            else:
                self.cur = max(tried, key=lambda i: means[i] + self.cfg["ucb_c"] * math.sqrt(math.log(N + 1) / self.n[i]))
            length = self.cfg["exploit_s"]
        arm = self.arms[self.cur]
        if arm is not None:
            arm.reset(self.ctx)
        self.slot = {"arm": self.names[self.cur], "t0": t, "p0": self.play_s, "len": length, "nov": 0, "act": 0, "steps": 0, "hud": 0, "deaths": 0, "t1": None}
        self.release = arm is None                                   # hand-over to K: drop what a code arm holds

    def end(self, t: float, why: str):
        s = self.slot
        if s is None:
            return
        s["t1"], s["why"], s["secs"] = t, why, max(0.2, self.play_s - s["p0"])
        s["idx"] = self.cur
        self.history.append(s)
        self.slot = None

    def settle(self, t: float, force: bool = False):
        """Turn finished slots into rewards once their score readings are in (or after 3 s without them)."""
        for s in self.history:
            if "r" in s:
                continue
            a, b = self.score_at(s["t0"]), self.score_at(s["t1"])
            if (a is None or b is None) and t - s["t1"] < 3.0 and not force:
                continue
            gain = None
            if a is not None and b is not None:
                gain = b - a
                if gain < 0:                                          # the score restarted with a new attempt
                    gain = max(0.0, b) if s["deaths"] else 0.0
                rate = gain / s["secs"]
                if rate > 0:
                    self.meter_live = True
                self.max_rate["score"] = max(self.max_rate["score"], rate)
                # the level reached counts too: the competition scores the best value of one attempt, so an arm
                # that gains fast but dies (the score starts again) must rank below one that keeps an attempt growing
                s["level"] = max([v for ts, v in self.scores if s["t0"] <= ts <= s["t1"] + 0.5] + [b])
                self.max_rate["level"] = max(self.max_rate["level"], s["level"])
            nrate = (s["nov"] + 0.5 * s["act"]) / s["secs"]
            self.max_rate["nov"] = max(self.max_rate["nov"], nrate)
            s["hrate"] = s["hud"] / s["secs"]
            self.max_rate["hud"] = max(self.max_rate["hud"], s["hrate"])
            s["gain"], s["nrate"] = gain, nrate
            s["r"] = None                                              # set in rewards()
            self._rewards()
            if self.alog:
                try:
                    self.alog.write(json.dumps({"brief": self.tag, **{k: v for k, v in s.items() if k not in ("idx", "r")}}) + "\n")
                except Exception:
                    pass
            self.log(f"atlas: slot {s['arm']:16s} {s['secs']:5.1f}s gain={gain} hud={s['hud']} nov/s={nrate:.2f} deaths={s['deaths']} ({s['why']})")

    def _rewards(self):
        """Recompute every reward on the current scale (the scale moves as better slots are seen)."""
        n = len(self.arms)
        self.n, self.sum_r = [0] * n, [0.0] * n
        for s in self.history:
            if "gain" not in s:
                continue
            # model-free reward: counter-like cells that changed (lab: Spearman 0.4-0.95 with the true gain per
            # slot on 9 of 10 games) and screen novelty, less a penalty per game over
            mf = 0.6 * min(1.0, s.get("hrate", 0.0) / self.max_rate["hud"]) + 0.4 * min(1.0, s["nrate"] / self.max_rate["nov"])
            mf = max(0.0, mf - self.cfg["death_penalty"] * s["deaths"])
            if self.meter_live and s["gain"] is not None:
                r = (0.55 * min(1.0, max(0.0, s["gain"] / s["secs"]) / self.max_rate["score"])
                     + 0.30 * min(1.0, max(0.0, s.get("level", 0.0)) / self.max_rate["level"]) + 0.15 * mf)
            elif self.meter_live:
                r = 0.5 * mf                                           # no reading for this slot: a cautious guess
            else:
                r = mf
            s["r"] = r
            self.n[s["idx"]] += 1
            self.sum_r[s["idx"]] += r

    def summary(self) -> str:
        rows = [f"{self.names[i]}:{self.n[i]}x{(self.sum_r[i] / self.n[i]):.2f}" for i in range(len(self.arms)) if self.n[i]]
        return f"meter={'score' if self.meter_live else 'novelty'} " + " ".join(rows)


class AtlasAgent(KestrelAgent):
    def __init__(self):
        super().__init__()
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.acfg = load_cfg(here)
        self.pf: Portfolio | None = None
        self._pf_game = None
        self.atlas_errors = 0
        self.reader = None
        if self.cfg.get("use_llm") and self.acfg["score_reads"] and not self.acfg["oracle"]:
            self.reader = ScoreReader(self.cfg["llm_url"], self.cfg["llm_model"], self.log)
        self._alog = None
        if self.acfg.get("log_path"):
            try:
                self._alog = open(self.acfg["log_path"], "a", buffering=1)
            except OSError:
                self._alog = None
        self.log("atlas ready: " + ", ".join(f"{k}={v}" for k, v in self.acfg.items() if k in ("enabled", "slot_s", "max_arms", "oracle")))

    def _brief_kernel(self):
        """Bind the proven paddle player from the brief alone (no model needed); else Kestrel's own binding."""
        try:
            b = self.g.brief
            text = (b.description + " " + b.controls).lower()
            if self.acfg["bind_paddle_from_brief"] and self.cfg["use_kernels"] and self.cfg.get("use_paddle_kernel", True) and "ball" in text \
                    and re.search(r"paddle|brick|breakout|\bpong\b|table tennis", text):
                side = "left" if re.search(r"left paddle|your left", text) else ("right" if "right paddle" in text else "bottom")
                m = re.search(r"\b([A-Za-z])\b moves? (?:your |the )?(?:left |right )?paddle up(?: and|,)? \b([A-Za-z])\b moves? it down", b.controls, re.I)
                if m:
                    keys = {"minus": m.group(1).lower(), "plus": m.group(2).lower()}
                elif side == "bottom":
                    keys = {"minus": b.move_keys.get("left") or "ArrowLeft", "plus": b.move_keys.get("right") or "ArrowRight"}
                else:
                    keys = {"minus": b.move_keys.get("up") or "ArrowUp", "plus": b.move_keys.get("down") or "ArrowDown"}
                launch = "Space" if re.search(r"space[^.]*(launch|serve)|(launch|serve)[^.]*space", text) else None
                k = PaddleKernel({"type": "paddle", "side": side, "keys": keys, "launch": launch,
                                  "mouse": bool(not b.move_keys and not m and b.pointer)}, self.cfg)
                self.log(f"atlas: paddle player bound from the brief ({side}, {keys})")
                return k
        except Exception as e:  # noqa: BLE001
            self.log("atlas: paddle binding failed: " + repr(e)[:200])
        return super()._brief_kernel()

    # the harness calls this; nothing may raise from here
    def step(self, obs, tools):
        t0 = time.perf_counter()
        action = KestrelAgent.step(self, obs, tools)
        if not self.acfg["enabled"] or self.atlas_errors > 25:
            return action
        try:
            out = self._arbitrate(obs, action)
            if time.perf_counter() - t0 > 0.5:
                self.atlas_errors += 1                               # too slow this step: counts against Atlas
            return out
        except Exception as e:  # noqa: BLE001
            self.atlas_errors += 1
            if self.atlas_errors <= 5:
                self.log("atlas error: " + repr(e)[:300])
            return action

    def _finish(self):
        pf = self.pf
        if pf is None:
            return
        pf.end(pf.ctx.t, "game end")
        pf.settle(pf.ctx.t, force=True)
        self.log("atlas: " + pf.summary())
        if self._alog:
            self._alog.write(json.dumps({"brief": self._pf_game.brief.description[:60] if self._pf_game else "", "summary": pf.summary(), "slots": [{k: v for k, v in s.items() if k != "idx"} for s in pf.history]}) + "\n")

    def _arbitrate(self, obs, action):
        g = self.g
        if g is None:
            return action
        if g is not self._pf_game:                                    # a new game
            self._finish()
            self._pf_game = g
            total = float(obs.elapsed_s) + float((obs.info or {}).get("remaining_s") or 600.0)
            self.pf = Portfolio(g.brief, g.W if hasattr(g, "W") else self._viewport(obs, [])[0],
                                g.H if hasattr(g, "H") else self._viewport(obs, [])[1], self.acfg, self.log, total, self._alog)
            if self.reader:
                self.reader.new_game(g.brief.description)
            self.log("atlas: arms " + ", ".join(self.pf.names))
        pf = self.pf
        if self.solver is not None or len(pf.arms) <= 1:
            return action
        t = float(obs.elapsed_s)
        frame = small(obs.image)
        new_sig = pf.see(obs, frame)
        # --- meter input
        if self.acfg["oracle"]:
            rd = getattr(builtins, "__lab_reader__", None)
            if rd and rd.get("value") is not None and np.random.random() >= self.acfg["oracle_noise"]:
                pf.scores.append((t, float(rd["value"])))
        else:
            for ts, v in g.scores[-3:]:
                if not pf.scores or ts > pf.scores[-1][0]:
                    pf.scores.append((ts, float(v)))
            if self.reader:
                for ts, v in self.reader.poll():
                    pf.scores.append((ts, v))
                pf.scores.sort()
        del pf.scores[:-400]
        # --- may Atlas play now?
        special = isinstance(g.ctl, (BlocksKernel, PaddleKernel, MergeKernel)) or (g.ctl is None and isinstance(g.brief_kernel, PaddleKernel))
        eligible = g.phase == "play" and g.mode == "live" and not g.brief.turn_based and not special
        if not eligible:
            if pf.slot is not None:
                if g.phase != "play" and not getattr(pf, "probe_flag", False):
                    pf.slot["deaths"] += 1
                    pf.deaths += 1
                pf.probe_flag = False
                pf.end(t, "left play")
                self._ask_score(obs, t)
            pf.settle(t)
            return action
        pf.play_s += 0.2
        if pf.slot is None:
            pf.settle(t)
            pf.begin(t)
            self._ask_score(obs, t)
        s = pf.slot
        s["steps"] += 1
        s["hud"] += pf.hud.update(obs.image)
        if new_sig:
            s["nov"] += 1
        if pf.ctx.share >= 0.0008:
            s["act"] += 1
        if pf.scores and pf.scores[-1][1] != pf.last_score:
            pf.last_score, pf.last_progress_p = pf.scores[-1][1], pf.play_s
        arm = pf.arms[pf.cur]
        over = pf.play_s - s["p0"] >= s["len"]
        dead = arm is not None and pf.still_s >= self.acfg["dead_cut_s"] and pf.play_s - s["p0"] >= self.acfg["dead_cut_s"]
        if over or dead:
            pf.end(t, "dead screen" if dead and not over else "time")
            self._ask_score(obs, t)
            pf.settle(t)
            if (pf.meter_live and pf.play_s - pf.last_progress_p >= self.acfg["stale_s"]
                    and pf.play_s - pf.last_probe_p >= self.acfg["probe_gap_s"] and pf.probes < self.acfg["max_probes"]):
                # the score stands still under every arm: probably a game-over or menu screen that still moves.
                # Hand the game to Kestrel's start step with the brief's restart inputs.
                pf.last_probe_p, pf.probes = pf.play_s, pf.probes + 1
                pf.last_progress_p = pf.play_s
                restart = [c for c in g.brief.restart if c]
                g.start_list = restart + [c for c in g.start_list if c not in restart or c == "@button"]
                g.phase, g.start_wait, g.button_i, g.start_i = "start", None, 0, 0
                g.last_restart_t = g.t
                pf.probe_flag = True
                self.log(f"atlas: no progress for {self.acfg['stale_s']:.0f}s of play: restart probe {pf.probes}")
                return Action("wait", {"duration_ms": 50, "release_inputs": True}, {"atlas": "probe"})
            pf.begin(t)
            arm = pf.arms[pf.cur]
        if arm is None:                                               # K's slot
            if pf.release:
                pf.release = False
                if (obs.held or {}).get("keys") or (obs.held or {}).get("buttons"):
                    return Action("wait", {"duration_ms": 50, "release_inputs": True}, {"atlas": "release"})
            return action
        a = arm.act(pf.ctx)
        return a if a is not None else Action("skip", {}, {"atlas": arm.name})

    def _ask_score(self, obs, t):
        if self.reader:
            self.reader.ask(obs.image, t)
