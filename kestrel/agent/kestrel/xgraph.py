"""Experiment graph (cfg use_xgraph, default off): exact memory of what every input did on every screen of a
game that waits for input.

Why (measured, logs/testbed):
  * r1 black_hole_square/agent.log lines 8 and 13, 10 and 16, 15 and 20: the coach sent the same click on the
    board twice, 17 replies, score 0.083. Nothing told it what the click had done the first time.
  * r1 blarglike/agent.log lines 14, 18, 19, 21: "tap ArrowUp; tap ArrowUp; tap ArrowUp ..." in four replies
    while the score stood at 1-2; r2 patient arm: 10 plans, 49 moves in 4 minutes, score 1.
  * r1 bounce_back/agent.log: STATE=menu in 7 of 10 replies, each reply a new guess at leaving the "menu".
A game that waits is its own simulator: nothing happens between our inputs, so (screen, input) -> screen is a
fact that can be recorded once and never paid for again.

What this module is (CPU only, no model call):
  XGraph.observe(view, t, moving)   every step while the game waits: finds or creates the node of the settled
                                    screen and closes the edge of the input sent before it.
  XGraph.act(cmd, t)                an input was sent from the current node.
  is_noop(cmd)                      this input was tried twice on exactly this screen and changed nothing.
  loops(cmd)                        this input leads back to a screen already visited since the last new one.
  set_candidates / suggest()        systematic exploration: an untried input here, else the first step of the
                                    shortest known route to a screen that still has untried inputs.
  report()                          the facts about the current screen, as text for the model's prompt.
  transitions()                     the log (node, input, node) that wm.verify checks a world model against.

A node is a settled screen: a 48x48x3 grid of block means. Two screens are the same state when no more than
`max_diff` cells differ by more than `tol` (cells that change by themselves, a blinking cursor or a clock, are
learnt while nothing is sent and ignored). That separates two boards that differ in one tile and joins two
looks at one board through JPEG noise. Checks: runs/check_xgraph.py.
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np

SIDE = 48
_CLICK = re.compile(r"^(r?click|clicks|move)\s+(-?\d+(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)(.*)$", re.I)
_WAIT = re.compile(r"^wait\b", re.I)


def fine_sig(view: np.ndarray, side: int = SIDE) -> np.ndarray:
    """side x side x 3 block means of an RGB picture (any size from side x side up)."""
    a = np.asarray(view)
    if a.ndim == 2:
        a = a[:, :, None].repeat(3, 2)
    step = max(1, min(a.shape[0], a.shape[1]) // (4 * side))     # a 1000-line view is read every 5th pixel
    a = a[::step, ::step, :3].astype(np.float32)
    h, w = a.shape[:2]
    ys = (np.arange(side) * h) // side
    xs = (np.arange(side) * w) // side
    s = np.add.reduceat(np.add.reduceat(a, ys, axis=0), xs, axis=1)
    ny = np.diff(np.append(ys, h)).astype(np.float32)[:, None, None]
    nx = np.diff(np.append(xs, w)).astype(np.float32)[None, :, None]
    return s / np.maximum(1.0, ny * nx)


def canon(cmd: str, bucket: int = 12) -> str:
    """One spelling per input: waits dropped, clicks snapped to a `bucket` grid (0-999 units), keys as written.
    'click 463 322; wait 400' and 'click 465 320' are the same input."""
    parts = []
    for p in re.split(r"[;\n]+", str(cmd or "")):
        p = " ".join(p.strip().strip("`").split())
        if not p or _WAIT.match(p):
            continue
        m = _CLICK.match(p)
        if m:
            x = int(round(float(m.group(2)) / bucket) * bucket)
            y = int(round(float(m.group(3)) / bucket) * bucket)
            p = f"{m.group(1).lower()} {x} {y}{m.group(4).rstrip()}"
        else:
            head, _, rest = p.partition(" ")
            p = head.lower() + (" " + rest if rest else "")
        parts.append(p)
    return "; ".join(parts)


class XGraph:
    def __init__(self, cfg: dict | None = None):
        c = cfg or {}
        self.tol = float(c.get("xgraph_tol", 10.0))            # a cell differs when a channel mean moved this much
        self.max_diff = int(c.get("xgraph_max_diff", 1))       # this many differing cells are still the same state
        self.max_nodes = int(c.get("xgraph_max_nodes", 3000))
        self.settle_s = float(c.get("xgraph_settle_s", 0.35))  # an input's effect is read no sooner than this
        self.timeout_s = float(c.get("xgraph_timeout_s", 4.0))  # ... and given up on after this (never settled)
        self.sigs = np.zeros((0, SIDE, SIDE, 3), np.float32)
        self.coarse = np.zeros((0, 8, 8), np.float32)
        self.visits: list[int] = []
        self.cands: list[list[str]] = []                       # per node: inputs worth trying there, best first
        self.edges: dict[tuple[int, str], dict] = {}           # (node, input) -> {"n", "changed", "dst": {node: n}}
        self.volatile = np.zeros((SIDE, SIDE), np.int32)       # cells seen changing while nothing was sent
        self.cur = None                                        # node of the last settled screen
        self.pending = None                                    # (node, input, t sent)
        self.still = 0
        self.fresh = False                                     # the current still screen has been looked up
        self.trail: list[int] = []                             # nodes since the last never-seen screen
        self.log: list[tuple[int, str, int]] = []              # (node, input, node) in order
        self.vetoed = 0
        self.unsettled = 0

    # -- screens ------------------------------------------------------------------------------------------
    def _mask(self) -> np.ndarray:
        return self.volatile < 2

    def _find(self, s: np.ndarray):
        if not len(self.sigs):
            return None
        c = s.mean(-1).reshape(8, SIDE // 8, 8, SIDE // 8).mean((1, 3))
        near = np.nonzero(np.abs(self.coarse - c).mean((1, 2)) < 4.0)[0]
        if not len(near):
            return None
        diff = (np.abs(self.sigs[near] - s).max(-1) > self.tol) & self._mask()
        n = diff.sum((1, 2))
        i = int(n.argmin())
        return int(near[i]) if n[i] <= self.max_diff else None

    def _node(self, s: np.ndarray) -> tuple[int, bool]:
        i = self._find(s)
        if i is not None:
            return i, False
        if len(self.sigs) >= self.max_nodes:                   # full: the screen is nobody's; no edge is recorded
            return -1, False
        self.sigs = np.concatenate([self.sigs, s[None]])
        self.coarse = np.concatenate([self.coarse, s.mean(-1).reshape(8, SIDE // 8, 8, SIDE // 8).mean((1, 3))[None]])
        self.visits.append(0)
        self.cands.append([])
        return len(self.sigs) - 1, True

    def observe(self, view: np.ndarray, t: float, moving: bool):
        """Call every step while the game waits (turn mode, menus). `moving`: the picture changed since the last
        step. Returns the node of the settled screen, or None while the picture is moving."""
        if moving:
            self.still, self.fresh = 0, False
            if self.pending is not None and t - self.pending[2] > self.timeout_s:
                self.pending = None                            # an animation that never ends: no fact recorded
                self.unsettled += 1
            return None
        self.still += 1
        if self.still < 2 or (self.pending is not None and t - self.pending[2] < self.settle_s):
            return None
        if self.fresh and self.pending is None:
            return self.cur
        s = fine_sig(view)
        if self.pending is None and self.cur is not None and self.cur >= 0 and self.still >= 4:
            # nothing was sent and the picture is still: cells that differ from the node's own picture moved by
            # themselves between looks (a cursor that blinks, a clock) and must not split states
            self.volatile += (np.abs(self.sigs[self.cur] - s).max(-1) > self.tol)
        node, new = self._node(s)
        self.fresh = True
        if node < 0:
            self.cur, self.pending = None, None
            return None
        self.visits[node] += 1
        if self.pending is not None:
            src, a, _ = self.pending
            self.pending = None
            e = self.edges.setdefault((src, a), {"n": 0, "changed": 0, "dst": {}})
            e["n"] += 1
            e["changed"] += node != src
            e["dst"][node] = e["dst"].get(node, 0) + 1
            self.log.append((src, a, node))
            del self.log[:-5000]
        if new:
            self.trail = [node]
        elif not self.trail or self.trail[-1] != node:
            self.trail.append(node)
            del self.trail[:-200]
        self.cur = node
        return node

    def act(self, cmd: str, t: float):
        """An input goes out from the current settled screen."""
        a = canon(cmd)
        if a and self.cur is not None and self.cur >= 0 and self.fresh and self.pending is None:
            self.pending = (self.cur, a, t)
            self.fresh = False

    # -- facts --------------------------------------------------------------------------------------------
    def edge(self, cmd: str, node=None):
        node = self.cur if node is None else node
        return None if node is None else self.edges.get((node, canon(cmd)))

    def is_noop(self, cmd: str) -> bool:
        """Tried twice on exactly this screen, and the screen never changed."""
        e = self.edge(cmd)
        return e is not None and e["n"] >= 2 and e["changed"] == 0

    def dst(self, cmd: str, node=None):
        """Where this input leads from this screen, when it has always led to the same place."""
        e = self.edge(cmd, node)
        return next(iter(e["dst"])) if e is not None and len(e["dst"]) == 1 else None

    def loops(self, cmd: str) -> bool:
        """The input leads back to a screen already visited since the last never-seen one."""
        d = self.dst(cmd)
        return d is not None and d != self.cur and d in self.trail[:-1]

    def set_candidates(self, cands, node=None):
        """Inputs worth trying on this screen, best first (brief keys, marks the model ranked, probe keys)."""
        node = self.cur if node is None else node
        if node is not None and node >= 0:
            seen = set()                               # kept as written (exact coordinates); compared by canon
            self.cands[node] = [x for x in cands if canon(x) and not (canon(x) in seen or seen.add(canon(x)))]

    def untried(self, node=None) -> list[str]:
        node = self.cur if node is None else node
        if node is None or node < 0:
            return []
        return [c for c in self.cands[node] if (node, canon(c)) not in self.edges]

    def suggest(self):
        """Systematic exploration: (input, why). An untried input here; else the first step of the shortest
        known route (inputs that always led to the same screen) to a screen with untried inputs; else None."""
        if self.cur is None or self.cur < 0:
            return None
        here = self.untried()
        if here:
            return here[0], "untried here"
        out: dict[int, list[tuple[str, int]]] = {}
        for (src, a), e in self.edges.items():
            if len(e["dst"]) == 1:
                d = next(iter(e["dst"]))
                if d != src:
                    out.setdefault(src, []).append((a, d))
        first = {self.cur: None}
        q = deque([self.cur])
        while q:
            n = q.popleft()
            for a, d in out.get(n, ()):
                if d in first:
                    continue
                first[d] = a if first[n] is None else first[n]
                if self.untried(d):
                    return first[d], f"toward screen {d}, which has untried inputs"
                q.append(d)
        return None

    def transitions(self) -> list[tuple[int, str, int]]:
        return list(self.log)

    def report(self, limit: int = 10) -> str:
        """The facts about the current screen for the model's prompt ('' when there are none)."""
        if self.cur is None or self.cur < 0:
            return ""
        rows = []
        for (src, a), e in self.edges.items():
            if src != self.cur:
                continue
            if e["changed"] == 0:
                what = "changed NOTHING" + (f" ({e['n']} times)" if e["n"] > 1 else "")
            elif len(e["dst"]) == 1:
                d = next(iter(e["dst"]))
                what = f"changed the board (to board #{d}" + (", which you had already seen" if self.visits[d] > 1 else "") + ")"
            else:
                what = f"gave {len(e['dst'])} different results in {e['n']} tries (chance, or timing)"
            rows.append((e["changed"] == 0, f"  {a} -> {what}"))
        if not rows and self.visits[self.cur] <= 1:
            return ""
        rows.sort(key=lambda r: not r[0])
        head = (f"FACTS ABOUT THIS EXACT BOARD (#{self.cur}, seen {self.visits[self.cur]} times; recorded by the "
                "harness, not guessed):")
        tail = []
        if any(r[0] for r in rows):
            tail.append("Do not send an input listed as changing nothing.")
        if self.visits[self.cur] >= 3:
            tail.append("You keep coming back to this board: your recent moves undo each other. Choose an input "
                        "that is not listed.")
        return "\n".join([head] + [r[1] for r in rows[:limit]] + tail)

    def stats(self) -> dict:
        n = sum(e["n"] for e in self.edges.values())
        return {"nodes": len(self.sigs), "edges": len(self.edges), "inputs": n,
                "noop_inputs": sum(e["n"] for e in self.edges.values() if e["changed"] == 0),
                "repeated_noops": sum(e["n"] - 1 for e in self.edges.values() if e["changed"] == 0),
                "vetoed": self.vetoed, "unsettled": self.unsettled}
