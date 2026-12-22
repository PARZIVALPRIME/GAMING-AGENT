"""A one-move board planner for classic 4x4 sliding merge puzzles."""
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
          (237, 204, 97), (237, 200, 80), (237, 197, 63), (237, 194, 46))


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


class MergeKernel:
    source = ""

    def __init__(self, params, cfg):
        self.box = tuple(params["box"])
        if len(self.box) != 4 or not all(type(i) is int and 0 <= i <= 999 for i in self.box):
            raise ValueError("merge: expected four viewport-grid integers")
        x, y, r, b = self.box
        if min(r - x, b - y) < 100:
            raise ValueError("merge: board too small or reversed")
        self.colors = np.asarray(COLORS, dtype=np.int32)
        self.misses = 0

    def describe(self):
        return f"merge board {self.box}"

    def read(self, s):
        x, y, r, b = self.box
        # Off-centre samples avoid digits; median rejects a sample hitting a glyph.
        points = [[s.pixel(x + (col + u) * (r - x) / 4, y + (row + v) * (b - y) / 4)
                   for u, v in ((.27, .26), (.72, .27), (.27, .74))]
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
        d = choose(board) if board is not None else None
        return "" if d is None else f"tap {KEYS[d]}"
