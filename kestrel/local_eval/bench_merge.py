"""Paired pixel-only 2048 fixture. Not a competition game or score."""
import random
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from kestrel.kernels import S, make_kernel
from kestrel.merge import COLORS, KEYS, pack


def transition(board, direction):
    # Reference environment works in face values, not the policy's tile ranks.
    rot = np.rot90(board, -direction)
    result = np.zeros_like(rot)
    for r, row in enumerate(rot):
        pending = 0
        values = []
        for v in row[row > 0]:
            if pending == v:
                values.append(2 * v)
                pending = 0
            else:
                if pending:
                    values.append(pending)
                pending = v
        if pending:
            values.append(pending)
        result[r, :len(values)] = values
    return np.rot90(result, direction)


def play(seed, spec):
    rng = random.Random(seed)
    board = np.zeros((4, 4), dtype=int)

    def spawn():
        y, x = rng.choice(list(zip(*np.where(board == 0))))
        board[y, x] = 2 if rng.random() < .9 else 4

    spawn()
    spawn()
    ctl, s = make_kernel(spec, {}), S()
    for _ in range(500):
        colors = np.array([COLORS[int(v).bit_length() - 1 if v else 0] for v in board.flat])
        s.view = np.repeat(np.repeat(colors.reshape(4, 4, 3), 24, axis=0), 24, axis=1).astype(np.uint8)
        line = ctl.step(s)
        if not line:
            break
        new = transition(board, KEYS.index(line.split()[1]))
        if not np.array_equal(board, new):
            board = new
            spawn()
    return int(board.max())


if __name__ == "__main__":
    assert pack((1, 1, 1, 1)) == (2, 2, 0, 0)
    assert pack((1, 1, 2, 0)) == (2, 2, 0, 0)
    # Verify directions independently before using the benchmark for comparison.
    board = np.zeros((4, 4), dtype=int)
    board[1, 1] = 2
    for d, pos in enumerate(((1, 0), (3, 1), (1, 3), (0, 1))):
        assert transition(board, d)[pos] == 2
    for spec in ({"type": "cycle"}, {"type": "cycle", "keys": list(KEYS[:3])},
                 {"type": "merge", "box": [0, 0, 999, 999]}):
        scores = [play(seed, spec) for seed in range(16)]
        print(spec, "median peak tile", statistics.median(scores), "peaks", scores)
