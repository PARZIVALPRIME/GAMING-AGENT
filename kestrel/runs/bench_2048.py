"""Offline 2048 benchmark for merge.py planners: mean score and max tile over seeded games."""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from kestrel import merge  # noqa: E402


def spawn(b, rng):
    empty = [i for i, v in enumerate(b) if v == 0]
    if not empty:
        return b
    b = list(b)
    b[rng.choice(empty)] = 1 if rng.random() < 0.9 else 2
    return tuple(b)


def gain(before, direction):
    """Points of one move: each merge scores the value of the tile it makes."""
    pts = 0
    for idx in merge.LINES[direction]:
        tiles = [before[j] for j in idx if before[j]]
        i = 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                pts += 2 ** (tiles[i] + 1)
                i += 2
            else:
                i += 1
    return pts


def play(choose, seed, moves=3000):
    rng = random.Random(seed)
    b = spawn(spawn((0,) * 16, rng), rng)
    score, t0, n = 0, time.perf_counter(), 0
    for n in range(moves):
        d = choose(b)
        if d is None:
            break
        a = merge.slide(b, d)
        score += gain(b, d)
        b = spawn(a, rng)
    return score, 2 ** max(b), (time.perf_counter() - t0) / max(1, n) * 1000


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    for name in sys.argv[2:] or ["choose", "choose_deep"]:
        fn = getattr(merge, name)
        res = [play(fn, s) for s in range(games)]
        sc = sorted(r[0] for r in res)
        print(f"{name:12s} mean {sum(sc) / len(sc):8.0f}  median {sc[len(sc) // 2]:7d}  min {sc[0]:6d}  "
              f"max tile {max(r[1] for r in res)}  tiles {sorted(r[1] for r in res)}  {max(r[2] for r in res):.1f} ms/move")
