"""World model as code, verified, then searched (design idea I2; NOT wired into core.py yet).

The only large gains Kestrel ever measured came from a hand-written game model plus a search: 2048 expectimax
(0.42 -> 0.71) and Tetris placement (0.03 -> 0.86). This module is the general form of that pattern for games
that wait: the model writes the RULES as a pure function over a text board, the harness checks the function
against every transition it has actually seen (xgraph.transitions + the text boards), and only a function that
reproduces them is searched. The model is never asked to see pixels in code, and its code never touches the
game until it has passed an exact test.

  compile_model(src)        `def step(board, action)` (+ optional `def score(board)`, `def done(board)`) -> Model,
                            through the controller sandbox (kernels.compile_code: no imports, budgeted).
  verify(model, log)        log = [(board, action, next_board)] -> (right, total, counterexamples).
  plan(model, board, actions, ...)   best-first search in the model: the shortest input list that reaches
                            done(board) or the highest score found within the budget.
A board is a tuple of equal-length strings (one character per cell). Checks: runs/check_xgraph.py part 5.
"""
from __future__ import annotations

import heapq
import time

from . import kernels

_HEAD = '''def score(board):
    return 0


def done(board):
    return False


'''
_GLUE = '''


def control(q):
    kind = q[0]
    if kind == "step":
        return step(list(q[1]), q[2])
    if kind == "score":
        return score(list(q[1]))
    return done(list(q[1]))
'''


def _board(b):
    return None if b is None else tuple("".join(r) if not isinstance(r, str) else r for r in b)


class Model:
    def __init__(self, fn):
        self._fn = fn
        self.errors = 0
        self.last_error = ""

    def _call(self, *q):
        try:
            return kernels._limited(self._fn, q)
        except kernels._Budget:
            self.errors += 1
            self.last_error = "ran too long"
        except Exception as e:  # noqa: BLE001 - the model's code failed on this board
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:160]
        return None

    def step(self, board, action):
        """The board after `action`, or None when the model says the input is illegal or does nothing."""
        out = self._call("step", board, action)
        try:
            out = _board(out)
        except Exception:  # noqa: BLE001
            return None
        if out is None or len(out) != len(board) or any(len(r) != len(board[0]) for r in out):
            return None
        return out

    def score(self, board) -> float:
        v = self._call("score", board)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0

    def done(self, board) -> bool:
        return bool(self._call("done", board))


def compile_model(src: str) -> Model:
    """Raises ValueError with a message the model can act on (the sandbox's own messages)."""
    if "def step" not in src:
        raise ValueError("define def step(board, action): returning the next board (a list of strings), or None")
    return Model(kernels.compile_code(_HEAD + src.strip() + _GLUE))


def verify(model: Model, log, limit: int = 3):
    """(right, total, counterexamples). A transition is right when step() gives exactly the board that followed;
    an input that changed nothing is right when step() gives None or the same board."""
    right, bad = 0, []
    for board, action, nxt in log:
        board, nxt = _board(board), _board(nxt)
        got = model.step(board, action)
        ok = (got == nxt) or (got is None and nxt == board)
        right += ok
        if not ok and len(bad) < limit:
            bad.append({"board": board, "action": action, "expected": nxt, "got": got})
    return right, len(log), bad


def plan(model: Model, board, actions, max_nodes: int = 20000, max_depth: int = 60, budget_s: float = 2.0):
    """(inputs, reached) with reached 'done' | 'best' | 'none'. Uniform-cost search over the model's boards:
    the shortest input list to a board where done() holds; if none is found within the budget, the list that
    reaches the highest score() seen (ties: shorter)."""
    start = _board(board)
    t_end = time.perf_counter() + budget_s
    seen = {start}
    heap = [(0, 0, start, ())]
    tick = 0
    best = (model.score(start), 0, ())
    while heap and len(seen) < max_nodes and time.perf_counter() < t_end:
        depth, _, b, path = heapq.heappop(heap)
        if depth and model.done(b):
            return list(path), "done"
        if depth >= max_depth:
            continue
        for a in actions:
            nb = model.step(b, a)
            if nb is None or nb in seen:
                continue
            seen.add(nb)
            tick += 1
            p = path + (a,)
            sc = model.score(nb)
            if sc > best[0]:
                best = (sc, len(p), p)
            heapq.heappush(heap, (depth + 1, tick, nb, p))
    if best[2]:
        return list(best[2]), "best"
    return [], "none"
