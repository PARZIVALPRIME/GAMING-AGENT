"""Board planners for classic 4x4 sliding merge puzzles: one-move greedy (v5.1) and a two-ply expectimax."""
from functools import lru_cache

import numpy as np


KEYS = ("ArrowLeft", "ArrowDown", "ArrowRight", "ArrowUp")
LINES = tuple(tuple(tuple(4 * y + x for x, y in line) for line in lines) for lines in (
    [[(x, y) for x in range(4)] for y in range(4)],
    [[(x, y) for y in reversed(range(4))] for x in range(4)],
    [[(x, y) for x in reversed(range(4))] for y in range(4)],
    [[(x, y) for y in range(4)] for x in range(4)],
))
COLORS = ((205, 193, 180), (238, 228, 218), (237, 224, 200), (242, 177, 121),
          (245, 149, 99), (246, 124, 95), (246, 94, 59), (237, 207, 114),
          (237, 204, 97), (237, 200, 80), (237, 197, 63), (237, 194, 46), (60, 58, 50))


@lru_cache(maxsize=4096)
def pack(line):
    tiles = [v for v in line if v]
    result, i = [], 0
    while i < len(tiles):
        merge = i + 1 < len(tiles) and tiles[i] == tiles[i + 1]
        result.append(tiles[i] + int(merge))
        i += 1 + int(merge)
    return tuple(result + [0] * (4 - len(result)))


def slide(board, direction):
    out = list(board)
    for indices in LINES[direction]:
        for i, v in zip(indices, pack(tuple(board[j] for j in indices))):
            out[i] = v
    return tuple(out)


def choose(board):
    # Fix a corner across decisions; reward rows that descend along a snake path.
    path = (12, 13, 14, 15, 11, 10, 9, 8, 4, 5, 6, 7, 3, 2, 1, 0)

    def value(b):
        chain = [b[i] for i in path]
        return (9 * b.count(0) + sum(v * (1.45 ** (9 - i)) for i, v in enumerate(chain))
                - 4 * sum(max(0, y - x) for x, y in zip(chain, chain[1:])))

    candidates = [(value(b), d) for d in range(4) if (b := slide(board, d)) != board]
    return max(candidates, default=(0, None))[1]


_PATH = (12, 13, 14, 15, 11, 10, 9, 8, 4, 5, 6, 7, 3, 2, 1, 0)
_W = tuple(1.45 ** (9 - i) for i in range(16))


@lru_cache(maxsize=200000)
def _value(b):
    chain = [b[i] for i in _PATH]
    return (9 * b.count(0) + sum(v * w for v, w in zip(chain, _W))
            - 4 * sum(max(0, y - x) for x, y in zip(chain, chain[1:])))


def _reply(b):
    """The best value one move from b (after a tile has appeared); a dead board is very bad."""
    best = None
    for d in range(4):
        a = slide(b, d)
        if a != b:
            v = _value(a)
            best = v if best is None or v > best else best
    return -1000.0 if best is None else best


def choose_deep(board):
    """Expectimax: our move, every tile the game may add (2: 90%, 4: 10%), our best reply."""
    best = (None, None)
    for d in range(4):
        a = slide(board, d)
        if a == board:
            continue
        empty = [i for i, v in enumerate(a) if v == 0]
        total = 0.0
        for i in empty:
            for t, p in ((1, 0.9), (2, 0.1)):
                total += p * _reply(a[:i] + (t,) + a[i + 1:])
        v = total / len(empty) if empty else _reply(a)
        if best[0] is None or v > best[0]:
            best = (v, d)
    return best[1]


class MergeKernel:
    source = ""

    def __init__(self, params, cfg):
        self.box = tuple(params["box"])
        if len(self.box) != 4 or not all(type(i) is int and 0 <= i <= 999 for i in self.box):
            raise ValueError("merge: expected four viewport-grid integers")
        x, y, r, b = self.box
        if min(r - x, b - y) < 100:
            raise ValueError("merge: board too small or reversed")
        self.deep = bool(cfg.get("use_merge_deep", True))
        self.colors = np.asarray(COLORS if self.deep else COLORS[:12], dtype=np.int32)
        self.misses = 0
        self.plan = choose_deep if self.deep else choose

    def describe(self):
        return f"merge board {self.box}"

    def read(self, s):
        x, y, r, b = self.box
        # Points off the digits (the yellow tiles 128..2048 differ by ~17 in blue: a digit or JPEG noise in a
        # sample read 256 as 128, and the planner merged tiles that do not merge). Median of six points.
        pts = ((.2, .2), (.8, .2), (.2, .8), (.8, .8), (.5, .17), (.5, .83)) if self.deep else \
            ((.27, .26), (.72, .27), (.27, .74))
        points = [[s.pixel(x + (col + u) * (r - x) / 4, y + (row + v) * (b - y) / 4) for u, v in pts]
                  for row in range(4) for col in range(4)]
        rgb = np.median(points, axis=1).astype(np.int32)
        dist = ((rgb[:, None, :] - self.colors) ** 2).sum(axis=2)
        tiles = tuple(map(int, dist.argmin(axis=1)))
        if dist.min(axis=1).max() > 20 ** 2 or tiles.count(0) > 14 or len(set(tiles)) < 2:
            return None
        return tiles

    def step(self, s):
        board = self.read(s)
        self.misses = self.misses + 1 if board is None else 0
        if self.deep and board is not None:
            # act on a settled board only: the same in two looks running (tiles caught mid-slide read as a
            # different, legal-looking board), and not the board our last move was made on (it has not landed)
            prev, self.prev = getattr(self, "prev", None), board
            if board != prev and s.first is not None and s.first.shape == s.view.shape:
                view, s.view = s.view, s.first          # the oldest frame of this look: settled if it agrees
                try:
                    prev = self.read(s)
                finally:
                    s.view = view
            if board != prev or (board == getattr(self, "sent_on", None) and self.waited < 4):
                self.waited = getattr(self, "waited", 0) + 1
                return ""
        d = self.plan(board) if board is not None else None
        if d is not None:
            self.sent_on, self.waited = board, 0
        return "" if d is None else f"tap {KEYS[d]}"
